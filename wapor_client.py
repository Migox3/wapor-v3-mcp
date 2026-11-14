"""WaPOR v3 client wrapper around ``wapordl`` with verified scaling, nodata masking, and caching.

All variable metadata, scale factors, nodata handling, and FAO GISMGR 2.0 endpoints are
grounded in inspected ``wapordl 1.2.1`` source code and live GISMGR 2.0 responses
(see ``docs/API_NOTES.md`` and ``docs/TOOL_SPEC.md``).
"""

from __future__ import annotations

from datetime import date, datetime, timezone
import difflib
import hashlib
import json
import logging
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

# ---------------------------------------------------------------------------
# 1. Bootstrap Conda GDAL / PROJ paths on Windows before importing GDAL/wapordl
# ---------------------------------------------------------------------------


def _configure_conda_gdal_env() -> None:
    """Ensure GDAL plugins (e.g. netCDF) and PROJ data are discoverable without ``conda activate``."""
    prefix = Path(sys.prefix)
    lib_dir = prefix / "Library"
    if os.name == "nt" and lib_dir.is_dir():
        bin_dir = lib_dir / "bin"
        if bin_dir.is_dir():
            try:
                os.add_dll_directory(str(bin_dir))
            except OSError:
                pass
            current_path = os.environ.get("PATH", "")
            if str(bin_dir).lower() not in current_path.lower():
                os.environ["PATH"] = f"{bin_dir}{os.pathsep}{current_path}"

        gdal_plugins = lib_dir / "lib" / "gdalplugins"
        if gdal_plugins.is_dir():
            os.environ.setdefault("GDAL_DRIVER_PATH", str(gdal_plugins))

        gdal_data = lib_dir / "share" / "gdal"
        if gdal_data.is_dir():
            os.environ.setdefault("GDAL_DATA", str(gdal_data))

        proj_data = lib_dir / "share" / "proj"
        if proj_data.is_dir():
            os.environ.setdefault("PROJ_DATA", str(proj_data))
            os.environ.setdefault("PROJ_LIB", str(proj_data))

        # If rasterio/osgeo was already imported before wapor_client, re-register GDAL plugins.
        if gdal_plugins.is_dir():
            try:
                from osgeo import gdal as _gdal

                _gdal.SetConfigOption("GDAL_DRIVER_PATH", str(gdal_plugins))
                _gdal.AllRegister()
            except Exception:
                pass


_configure_conda_gdal_env()

import geopandas as gpd  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from pyproj import Geod, Transformer  # noqa: E402
import rasterio  # noqa: E402
from rasterio.features import geometry_mask  # noqa: E402
import requests  # noqa: E402
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon, box, mapping, shape  # noqa: E402
from shapely.ops import unary_union  # noqa: E402

import wapordl  # noqa: E402
from wapordl.bounding_boxes import L2_BB, L3_BBS  # noqa: E402
from wapordl.products import wapor3 as wapor3_product  # noqa: E402
from wapordl.toolbox import ogr_gdal, query as gismgr_query  # noqa: E402
from wapordl.variable_descriptions import WAPOR3_VARS  # noqa: E402

# Disable tqdm progress bars inside wapordl so headless MCP stdio runs stay clean.
ogr_gdal.use_tqdm = False

logger = logging.getLogger("wapor_mcp.client")

# ---------------------------------------------------------------------------
# 2. Verified Constants & Exceptions
# ---------------------------------------------------------------------------

GISMGR_WAPOR3_BASE = "https://data.apps.fao.org/gismgr/api/v2/catalog/workspaces/WAPOR-3"
WAPOR3_MIN_DATE = date(2018, 1, 1)

AREA_CAPS_KM2: dict[str, float] = {
    "L1": 500_000.0,  # ~300 m native resolution (~5.5M pixels max)
    "L2": 50_000.0,   # ~100 m native resolution (~5.0M pixels max)
    "L3": 2_500.0,    # 20 m / 10 m native resolution (~6.25M pixels max)
}
MAX_TIMESTEPS: int = 120

FREQUENCY_LABELS: dict[str, str] = {
    "E": "Daily",
    "D": "Dekadal (~10-day: days 1–10, 11–20, 21–end of month)",
    "M": "Monthly",
    "A": "Annual",
}

LEVEL_NOMINAL_RESOLUTION: dict[str, str] = {
    "L1": "~300 m (0.0029296875° WGS84, Global)",
    "L2": "~100 m (0.0009765625° WGS84, Africa & Near East)",
    "L3": "20 m (local UTM projection, 37 irrigated areas)",
}

VALID_STATS = ("mean", "min", "max", "median", "std")

_WGS84_GEOD = Geod(ellps="WGS84")
_L2_COVERAGE_GEOM = unary_union(
    [shape(feat["geometry"]) for feat in json.loads(L2_BB)["features"]]
)


class WaPORError(Exception):
    """Base error for WaPOR client operations."""


class WaPORValidationError(WaPORError):
    """Raised when user-supplied parameters fail validation (plain-language message)."""


class WaPORDataError(WaPORError):
    """Raised when FAO GISMGR 2.0 has no matching data or upstream calls fail."""


# ---------------------------------------------------------------------------
# 3. Variable Metadata & Unit Classification Helpers
# ---------------------------------------------------------------------------


def parse_variable_code(variable: str) -> dict[str, Any]:
    """Validate a WaPOR v3 variable code and return normalized metadata.

    Handles both 3-part codes (``L3-AETI-D``) and 4-part quality codes
    (``L1-QUAL-NDVI-D``), avoiding ``wapordl.wapor_dl``'s 3-token unpack bug.
    """
    if not isinstance(variable, str) or not variable.strip():
        raise WaPORValidationError(
            "Variable code must be a non-empty string such as 'L3-AETI-D' or 'L1-PCP-M'. "
            "Call list_variables() to see all valid WaPOR v3 variable codes."
        )
    code = variable.strip().upper()
    if code not in WAPOR3_VARS:
        suggestions = difflib.get_close_matches(code, sorted(WAPOR3_VARS.keys()), n=5, cutoff=0.45)
        hint = f" Closest valid codes: {', '.join(suggestions)}." if suggestions else ""
        if "UTM" in code:
            hint += " Use standard WGS84 WaPOR v3 codes without '-UTM-' (e.g. 'L1-AETI-D')."
        elif "AGBP" in code:
            hint += " Note: WaPOR v3 publishes biomass production as 'TBP' (e.g. 'L1-TBP-A', 'L2-TBP-A', 'L3-TBP-A')."
        raise WaPORValidationError(
            f"Unknown WaPOR v3 variable code '{variable}'.{hint} "
            "Call list_variables() to inspect all 57 verified WaPOR v3 codes."
        )

    raw_meta = WAPOR3_VARS[code]
    parts = code.split("-")
    level = parts[0]
    freq_code = parts[-1]
    var_stem = "-".join(parts[1:-1])

    # Strip whitespace to fix upstream typo in WAPOR3_VARS['L3-NBWP-A']['units'] (' kg/m³').
    unit = str(raw_meta["units"]).strip()
    long_name = str(raw_meta["long_name"]).strip()
    scale_factor = float(raw_meta["scale"])
    gsutil_uri = str(raw_meta["gsutiuri"]).strip()

    value_type, is_dekadal_rate, unit_note = _classify_unit_and_rate(
        code=code,
        var_stem=var_stem,
        freq_code=freq_code,
        long_name=long_name,
        unit=unit,
    )

    return {
        "code": code,
        "level": level,
        "variable_stem": var_stem,
        "frequency_code": freq_code,
        "frequency": FREQUENCY_LABELS[freq_code],
        "long_name": long_name,
        "unit": unit,
        "scale_factor": scale_factor,
        "value_type": value_type,
        "is_dekadal_rate": is_dekadal_rate,
        "unit_note": unit_note,
        "nominal_resolution": LEVEL_NOMINAL_RESOLUTION[level],
        "gsutil_uri": gsutil_uri,
    }


def _classify_unit_and_rate(
    *,
    code: str,
    var_stem: str,
    freq_code: str,
    long_name: str,
    unit: str,
) -> tuple[str, bool, str]:
    """Return ``(value_type, is_dekadal_rate, unit_note)`` with explicit rate-vs-total wording."""
    if freq_code == "D" and unit.endswith("/day"):
        base_qty = unit.rsplit("/", 1)[0]
        return (
            "daily_rate",
            True,
            (
                f"Dekadal {code} values are MEAN DAILY RATES in {unit} averaged over each dekad "
                f"(10 days for D1/D2; 8–11 days for D3), NOT {base_qty} dekadal totals. "
                f"Multiply each dekad rate by its number_of_days (or pass convert_dekad_to_total=True "
                f"in get_timeseries) to obtain {base_qty}/dekad totals."
            ),
        )
    if freq_code == "E" and unit.endswith("/day"):
        return (
            "daily_value",
            False,
            f"Daily {code} values represent 1-day quantities in {unit}.",
        )
    if freq_code == "M" and unit.endswith("/month"):
        return (
            "monthly_total",
            False,
            f"Monthly {code} values are accumulated monthly totals in {unit} (not daily rates).",
        )
    if freq_code == "A" and unit.endswith("/year"):
        return (
            "annual_total",
            False,
            f"Annual {code} values are accumulated annual totals in {unit} (not daily rates).",
        )
    if var_stem in ("GBWP", "NBWP"):
        return (
            "annual_ratio",
            False,
            f"Annual {code} values represent {long_name} ratios in {unit}.",
        )
    if var_stem == "TBP":
        return (
            "annual_total",
            False,
            f"Annual {code} values represent accumulated {long_name} in {unit}.",
        )
    return (
        "state_or_quality",
        False,
        f"{code} values represent {long_name} in {unit} (not a water or carbon flux rate).",
    )


def _parse_iso_date(value: str, label: str) -> date:
    """Validate strict YYYY-MM-DD calendar date strings."""
    if not isinstance(value, str) or len(value.strip()) != 10:
        raise WaPORValidationError(
            f"Invalid {label} '{value}': expected strict YYYY-MM-DD format (e.g. '2023-01-01')."
        )
    try:
        return date.fromisoformat(value.strip())
    except ValueError as exc:
        raise WaPORValidationError(
            f"Invalid {label} '{value}': {exc}. Expected a valid calendar date in YYYY-MM-DD format."
        ) from exc


def validate_period(start: str, end: str) -> tuple[str, str]:
    """Validate start and end date strings and return normalized ``(start_iso, end_iso)``."""
    start_dt = _parse_iso_date(start, "start date")
    end_dt = _parse_iso_date(end, "end date")

    if end_dt < start_dt:
        raise WaPORValidationError(
            f"End date ({end_dt.isoformat()}) is before start date ({start_dt.isoformat()}). "
            "Please provide start <= end."
        )
    if end_dt < WAPOR3_MIN_DATE:
        raise WaPORValidationError(
            f"Requested period ({start_dt.isoformat()} to {end_dt.isoformat()}) is before WaPOR v3 "
            f"archive start ({WAPOR3_MIN_DATE.isoformat()}). WaPOR v3 data begins in January 2018."
        )
    today_utc = datetime.now(timezone.utc).date()
    if start_dt > today_utc:
        raise WaPORValidationError(
            f"Start date ({start_dt.isoformat()}) is in the future (today is {today_utc.isoformat()} UTC)."
        )
    return start_dt.isoformat(), end_dt.isoformat()


def _parse_raster_url_dates(url: str, freq_code: str) -> dict[str, Any]:
    """Extract exact period start/end dates and day count from a WaPOR v3 raster URL.

    Uses ``pd.Timestamp.days_in_month`` (avoiding ``wapordl.date_func``'s deprecated
    ``daysinmonth`` attribute).
    """
    stem = os.path.split(url)[-1]
    token = stem.split(".")[-2]
    if freq_code == "D":
        year_s, month_s, dekad_raw = token.split("-")
        dekad_key = dekad_raw.upper()
        start_day = {"D1": "01", "D2": "11", "D3": "21", "1": "01", "2": "11", "3": "21"}[dekad_key]
        start_date = f"{year_s}-{month_s}-{start_day}"
        days_in_m = pd.Timestamp(start_date).days_in_month
        end_day = {"D1": "10", "D2": "20", "D3": f"{days_in_m:02d}", "1": "10", "2": "20", "3": f"{days_in_m:02d}"}[
            dekad_key
        ]
        end_date = f"{year_s}-{month_s}-{end_day}"
    elif freq_code == "M":
        year_s, month_s = token.split("-")
        start_date = f"{year_s}-{month_s}-01"
        days_in_m = pd.Timestamp(start_date).days_in_month
        end_date = f"{year_s}-{month_s}-{days_in_m:02d}"
    elif freq_code == "A":
        year_s = token
        start_date = f"{year_s}-01-01"
        end_date = f"{year_s}-12-31"
    elif freq_code == "E":
        year_s, month_s, day_s = token.split("-")
        start_date = end_date = f"{year_s}-{month_s}-{day_s}"
    else:
        raise WaPORValidationError(f"Unsupported temporal resolution code '{freq_code}'.")

    n_days = int((date.fromisoformat(end_date) - date.fromisoformat(start_date)).days + 1)
    return {
        "start_date": start_date,
        "end_date": end_date,
        "number_of_days": str(n_days),
        "temporal_resolution": {"E": "Day", "D": "Dekad", "M": "Month", "A": "Year"}[freq_code],
    }


def _geodesic_area_km2(geom: Polygon | MultiPolygon) -> float:
    """Compute exact WGS84 ellipsoidal area in km²."""
    area_m2, _ = _WGS84_GEOD.geometry_area_perimeter(geom)
    return abs(float(area_m2)) / 1_000_000.0


# ---------------------------------------------------------------------------
# 4. Main WaPORClient Class
# ---------------------------------------------------------------------------


class WaPORClient:
    """Thread-safe wrapper around ``wapordl`` and FAO GISMGR 2.0 with local disk caching."""

    def __init__(self, cache_dir: str | Path | None = None) -> None:
        base_dir = Path(__file__).resolve().parent
        self.cache_dir = Path(cache_dir) if cache_dir is not None else (base_dir / "cache")
        self.catalog_cache_dir = self.cache_dir / "_catalog"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.catalog_cache_dir.mkdir(parents=True, exist_ok=True)
        self._l3_regions_mem: list[dict[str, Any]] | None = None

    # ------------------------------------------------------------------
    # Tool 1: list_variables
    # ------------------------------------------------------------------
    def list_variables(
        self,
        level: str | None = None,
        frequency: str | None = None,
        search: str | None = None,
    ) -> dict[str, Any]:
        """Return verified WaPOR v3 variables filtered by level, frequency, or search term."""
        norm_level: str | None = None
        if level is not None and level.strip():
            norm_level = level.strip().upper()
            if norm_level not in ("L1", "L2", "L3"):
                raise WaPORValidationError(
                    f"Invalid level '{level}'. Choose one of 'L1' (~300 m Global), "
                    "'L2' (~100 m Africa & Near East), or 'L3' (20 m irrigated areas)."
                )

        norm_freq: str | None = None
        if frequency is not None and frequency.strip():
            freq_map = {
                "E": "E",
                "DAILY": "E",
                "DAY": "E",
                "D": "D",
                "DEKAD": "D",
                "DEKADAL": "D",
                "M": "M",
                "MONTH": "M",
                "MONTHLY": "M",
                "A": "A",
                "ANNUAL": "A",
                "YEAR": "A",
                "YEARLY": "A",
            }
            norm_freq = freq_map.get(frequency.strip().upper())
            if norm_freq is None:
                raise WaPORValidationError(
                    f"Invalid frequency '{frequency}'. Choose one of 'E' (daily), "
                    "'D' (dekadal), 'M' (monthly), or 'A' (annual)."
                )

        needle = search.strip().lower() if search and search.strip() else None

        items: list[dict[str, Any]] = []
        for code in sorted(WAPOR3_VARS.keys()):
            meta = parse_variable_code(code)
            if norm_level and meta["level"] != norm_level:
                continue
            if norm_freq and meta["frequency_code"] != norm_freq:
                continue
            if needle and needle not in code.lower() and needle not in meta["long_name"].lower():
                continue
            items.append(
                {
                    "variable": meta["code"],
                    "long_name": meta["long_name"],
                    "level": meta["level"],
                    "frequency_code": meta["frequency_code"],
                    "frequency": meta["frequency"],
                    "unit": meta["unit"],
                    "value_type": meta["value_type"],
                    "is_dekadal_rate": meta["is_dekadal_rate"],
                    "scale_factor": meta["scale_factor"],
                    "nominal_resolution": meta["nominal_resolution"],
                    "unit_note": meta["unit_note"],
                }
            )

        return {
            "source": "FAO WaPOR v3 (wapordl 1.2.1 verified catalog)",
            "count": len(items),
            "filters": {"level": norm_level, "frequency": norm_freq, "search": needle},
            "variables": items,
        }

    # ------------------------------------------------------------------
    # Tool 2: list_l3_regions
    # ------------------------------------------------------------------
    def _load_l3_regions_catalog(self) -> list[dict[str, Any]]:
        """Load all 37 Level-3 regions with exact WGS84 bounding boxes from GISMGR 2.0 (cached)."""
        if self._l3_regions_mem is not None:
            return self._l3_regions_mem

        cache_file = self.catalog_cache_dir / "l3_regions.json"
        if cache_file.is_file():
            try:
                cached = json.loads(cache_file.read_text(encoding="utf-8"))
                if isinstance(cached, list) and len(cached) > 0:
                    self._l3_regions_mem = cached
                    return cached
            except Exception:
                pass

        tiles_url = f"{GISMGR_WAPOR3_BASE}/grids/L3-GRID/tiles"
        regions: list[dict[str, Any]] = []
        try:
            raw_tiles = gismgr_query.collect_responses(
                tiles_url,
                info=["code", "caption", "epsg", "width", "height", "affineTransform"],
            )
            for code, caption, epsg, width, height, affine_raw in raw_tiles:
                affine = json.loads(affine_raw) if isinstance(affine_raw, str) else list(affine_raw)
                xmin_utm = float(affine[0])
                xres = float(affine[1])
                ymax_utm = float(affine[3])
                yres = float(affine[5])
                xmax_utm = xmin_utm + float(width) * xres
                ymin_utm = ymax_utm + float(height) * yres

                transformer = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)
                corners_utm = [
                    (xmin_utm, ymin_utm),
                    (xmax_utm, ymin_utm),
                    (xmax_utm, ymax_utm),
                    (xmin_utm, ymax_utm),
                ]
                lons, lats = zip(*(transformer.transform(x, y) for x, y in corners_utm))
                bbox_wgs84 = [
                    round(min(lons), 6),
                    round(min(lats), 6),
                    round(max(lons), 6),
                    round(max(lats), 6),
                ]
                regions.append(
                    {
                        "code": str(code),
                        "caption": str(caption),
                        "epsg": f"EPSG:{epsg}",
                        "pixel_size_m": abs(xres),
                        "bbox_wgs84": bbox_wgs84,
                    }
                )
            regions.sort(key=lambda r: r["code"])
            cache_file.write_text(json.dumps(regions, indent=2), encoding="utf-8")
            self._l3_regions_mem = regions
            return regions
        except Exception as exc:
            logger.warning("Falling back to hardcoded L3_BBS because live L3-GRID fetch failed: %s", exc)
            for code, coords in sorted(L3_BBS.items()):
                lons = [pt[0] for pt in coords]
                lats = [pt[1] for pt in coords]
                regions.append(
                    {
                        "code": code,
                        "caption": code,
                        "epsg": "UTM (offline fallback)",
                        "pixel_size_m": 20.0,
                        "bbox_wgs84": [
                            round(min(lons), 6),
                            round(min(lats), 6),
                            round(max(lons), 6),
                            round(max(lats), 6),
                        ],
                    }
                )
            self._l3_regions_mem = regions
            return regions

    def list_l3_regions(
        self,
        bbox_or_point: list[float] | None = None,
        search: str | None = None,
    ) -> dict[str, Any]:
        """List WaPOR v3 Level-3 regions, optionally filtered by spatial intersection or search text."""
        regions = self._load_l3_regions_catalog()

        query_geom = None
        if bbox_or_point is not None:
            if not isinstance(bbox_or_point, (list, tuple)) or len(bbox_or_point) not in (2, 4):
                raise WaPORValidationError(
                    "bbox_or_point must be either [lon, lat] (2 numbers) or "
                    "[xmin, ymin, xmax, ymax] (4 numbers) in WGS84 (EPSG:4326)."
                )
            vals = [float(v) for v in bbox_or_point]
            if len(vals) == 2:
                lon, lat = vals
                if not (-180.0 <= lon <= 180.0 and -90.0 <= lat <= 90.0):
                    raise WaPORValidationError(
                        f"Point [{lon}, {lat}] is outside valid WGS84 bounds (lon -180..180, lat -90..90)."
                    )
                query_geom = box(lon, lat, lon, lat)
            else:
                xmin, ymin, xmax, ymax = vals
                if xmin >= xmax or ymin >= ymax:
                    raise WaPORValidationError(
                        f"Invalid bounding box {vals}: expected xmin < xmax and ymin < ymax."
                    )
                if not (-180.0 <= xmin <= 180.0 and -180.0 <= xmax <= 180.0 and -90.0 <= ymin <= 90.0 and -90.0 <= ymax <= 90.0):
                    raise WaPORValidationError(
                        f"Bounding box {vals} is outside valid WGS84 bounds (lon -180..180, lat -90..90)."
                    )
                query_geom = box(xmin, ymin, xmax, ymax)

        needle = search.strip().lower() if search and search.strip() else None

        matched: list[dict[str, Any]] = []
        for reg in regions:
            if needle and needle not in reg["code"].lower() and needle not in reg["caption"].lower():
                continue
            if query_geom is not None:
                reg_box = box(*reg["bbox_wgs84"])
                if not reg_box.intersects(query_geom):
                    continue
            matched.append(reg)

        return {
            "source_url": f"{GISMGR_WAPOR3_BASE}/grids/L3-GRID/tiles",
            "total_l3_regions": len(regions),
            "matched_count": len(matched),
            "note": (
                "WaPOR v3 Level-3 (20 m) data is available only inside these irrigated project areas. "
                "If multiple L3 regions overlap your study area, pass l3_region='CODE' explicitly."
            ),
            "regions": matched,
        }

    # ------------------------------------------------------------------
    # Tool 3: get_dataset_info
    # ------------------------------------------------------------------
    def get_dataset_info(
        self,
        variable: str,
        l3_region: str | None = None,
    ) -> dict[str, Any]:
        """Query live FAO GISMGR 2.0 metadata for resolution, frequency, units, scale, and coverage."""
        var_meta = parse_variable_code(variable)
        code = var_meta["code"]
        level = var_meta["level"]
        endpoint_kind = "mosaicsets" if level == "L3" else "mapsets"
        dataset_url = f"{GISMGR_WAPOR3_BASE}/{endpoint_kind}/{code}"
        stats_url = f"{dataset_url}/stats"

        norm_l3: str | None = None
        l3_entry: dict[str, Any] | None = None
        if l3_region is not None and l3_region.strip():
            norm_l3 = l3_region.strip().upper()
            if level != "L3":
                raise WaPORValidationError(
                    f"l3_region ('{norm_l3}') is only applicable to Level-3 ('L3-*') variables, not '{code}'."
                )
            l3_map = {r["code"]: r for r in self._load_l3_regions_catalog()}
            if norm_l3 not in l3_map:
                raise WaPORValidationError(
                    f"Unknown Level-3 region code '{norm_l3}'. Call list_l3_regions() to see valid 3-letter codes."
                )
            l3_entry = l3_map[norm_l3]

        try:
            ds_resp = requests.get(dataset_url, timeout=20)
            ds_resp.raise_for_status()
            ds_json = ds_resp.json()["response"]

            st_resp = requests.get(stats_url, timeout=20)
            st_resp.raise_for_status()
            st_json = st_resp.json()["response"]

            rasters_url = f"{dataset_url}/rasters"
            if norm_l3:
                rasters_url += f"?filter=code:CONTAINS:{norm_l3};"
            r_resp = requests.get(rasters_url, timeout=20)
            r_resp.raise_for_status()
            r_items = r_resp.json()["response"].get("items", [])
        except requests.RequestException as exc:
            raise WaPORDataError(
                f"Failed to retrieve metadata for '{code}' from FAO GISMGR 2.0 ({dataset_url}): {exc}"
            ) from exc

        sample_item = r_items[0] if r_items else {}
        affine_raw = sample_item.get("affineTransform")
        if isinstance(affine_raw, str):
            try:
                affine = json.loads(affine_raw)
            except json.JSONDecodeError:
                affine = None
        else:
            affine = affine_raw
        srs_info = sample_item.get("srs") or {}
        extent_info = sample_item.get("extent") or {}
        dim_member = (
            sample_item.get("dimensions", [{}])[0].get("member", {})
            if sample_item.get("dimensions")
            else {}
        )

        # Normalize extent.wgs84 (can be JSON string, GeoJSON Polygon dict, or 4-float list)
        raw_wgs84 = extent_info.get("wgs84")
        if isinstance(raw_wgs84, str):
            try:
                raw_wgs84 = json.loads(raw_wgs84)
            except json.JSONDecodeError:
                raw_wgs84 = None
        if isinstance(raw_wgs84, dict) and raw_wgs84.get("type"):
            parsed_wgs84_bbox: list[float] | None = [round(v, 6) for v in shape(raw_wgs84).bounds]
        elif isinstance(raw_wgs84, (list, tuple)) and len(raw_wgs84) == 4:
            parsed_wgs84_bbox = [round(float(v), 6) for v in raw_wgs84]
        else:
            parsed_wgs84_bbox = None

        # Build verified resolution summary
        if isinstance(affine, (list, tuple)) and len(affine) >= 6:
            xres = abs(float(affine[1]))
            yres = abs(float(affine[5]))
            epsg_code = srs_info.get("epsg")
            unit_deg_or_m = "degrees" if str(epsg_code) == "4326" else "meters"
            resolution_detail = {
                "nominal": var_meta["nominal_resolution"],
                "pixel_size_x": xres,
                "pixel_size_y": yres,
                "pixel_size_unit": unit_deg_or_m,
                "crs_epsg": f"EPSG:{epsg_code}" if epsg_code else None,
            }
        else:
            resolution_detail = {
                "nominal": var_meta["nominal_resolution"],
                "pixel_size_x": l3_entry["pixel_size_m"] if l3_entry else None,
                "pixel_size_y": l3_entry["pixel_size_m"] if l3_entry else None,
                "pixel_size_unit": "meters" if level == "L3" else "degrees",
                "crs_epsg": l3_entry["epsg"] if l3_entry else ("EPSG:4326" if level in ("L1", "L2") else "UTM per L3 region"),
            }

        if level == "L1":
            spatial_coverage: dict[str, Any] = {
                "scope": "Global",
                "bbox_wgs84": parsed_wgs84_bbox or [-180.0, -90.0, 180.0, 90.0],
            }
        elif level == "L2":
            l2_bounds = [round(v, 6) for v in _L2_COVERAGE_GEOM.bounds]
            spatial_coverage = {
                "scope": "Africa and Near East (national/continental coverage)",
                "bbox_wgs84": parsed_wgs84_bbox or l2_bounds,
            }
        else:
            l3_all = self._load_l3_regions_catalog()
            spatial_coverage = {
                "scope": f"{len(l3_all)} specific irrigated areas (use list_l3_regions() for full list)",
                "selected_l3_region": l3_entry,
                "available_l3_region_count": len(l3_all),
            }

        rasters_stats = st_json.get("rasters", {})
        last_ingested = rasters_stats.get("lastIngested") or {}
        add_info = ds_json.get("additionalInfo") or {}

        return {
            "variable": code,
            "caption": ds_json.get("caption"),
            "long_name": var_meta["long_name"],
            "description": ds_json.get("description"),
            "level": level,
            "frequency_code": var_meta["frequency_code"],
            "frequency": var_meta["frequency"],
            "unit": (ds_json.get("measureUnit") or var_meta["unit"]).strip(),
            "value_type": var_meta["value_type"],
            "is_dekadal_rate": var_meta["is_dekadal_rate"],
            "unit_note": var_meta["unit_note"],
            "scale_factor": ds_json.get("scale", var_meta["scale_factor"]),
            "offset": ds_json.get("offset", 0.0),
            "nodata_value": sample_item.get("noDataValue"),
            "data_type": sample_item.get("dataType"),
            "spatial_resolution": resolution_detail,
            "spatial_coverage": spatial_coverage,
            "temporal_coverage": {
                "archive_start_nominal": "2018-01-01",
                "sample_earliest_page_start": dim_member.get("startDate"),
                "last_ingested_raster": last_ingested.get("code"),
                "last_ingested_updated_utc": last_ingested.get("updated"),
                "total_rasters_in_catalog": (rasters_stats.get("stats") or {}).get("n_rasters"),
            },
            "area_cap_km2_per_call": AREA_CAPS_KM2[level],
            "max_timesteps_per_call": MAX_TIMESTEPS,
            "citation": add_info.get("Citation"),
            "catalog_url": dataset_url,
            "queried_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }

    # ------------------------------------------------------------------
    # Region & Cache Internals for Statistics Tools
    # ------------------------------------------------------------------
    def _resolve_region(
        self,
        region: list[float] | str | dict[str, Any],
        level: str,
        l3_region: str | None = None,
    ) -> dict[str, Any]:
        """Validate ``region`` into a 2D WGS84 Shapely Polygon/MultiPolygon, enforce area caps, and resolve L3."""
        geom: Polygon | MultiPolygon | None = None
        region_kind = "unknown"

        # Case 1: JSON string (either "[xmin, ymin, xmax, ymax]" or GeoJSON string)
        if isinstance(region, str):
            stripped = region.strip()
            if stripped.startswith("[") or stripped.startswith("{"):
                try:
                    region = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise WaPORValidationError(
                        f"Region looks like JSON ('{stripped[:40]}...') but failed to parse: {exc}"
                    ) from exc

        # Case 2: Bounding box list/tuple [xmin, ymin, xmax, ymax]
        if isinstance(region, (list, tuple)):
            if len(region) != 4:
                raise WaPORValidationError(
                    f"Bounding box must have exactly 4 numbers [xmin, ymin, xmax, ymax] in WGS84, got {len(region)}."
                )
            try:
                xmin, ymin, xmax, ymax = [float(x) for x in region]
            except (TypeError, ValueError) as exc:
                raise WaPORValidationError(
                    f"Bounding box values must be numeric [xmin, ymin, xmax, ymax]: {exc}"
                ) from exc
            if not (np.isfinite([xmin, ymin, xmax, ymax]).all()):
                raise WaPORValidationError("Bounding box coordinates must be finite numbers.")
            if xmin >= xmax:
                raise WaPORValidationError(
                    f"Invalid bounding box: xmin ({xmin}) must be strictly less than xmax ({xmax})."
                )
            if ymin >= ymax:
                raise WaPORValidationError(
                    f"Invalid bounding box: ymin ({ymin}) must be strictly less than ymax ({ymax})."
                )
            if xmin < -180.0 or xmax > 180.0 or ymin < -90.0 or ymax > 90.0:
                raise WaPORValidationError(
                    f"Bounding box [{xmin}, {ymin}, {xmax}, {ymax}] is outside valid WGS84 "
                    "longitude (-180..180) or latitude (-90..90) bounds."
                )
            geom = box(xmin, ymin, xmax, ymax)
            region_kind = "bbox"

        # Case 3: Inline GeoJSON dict (Geometry, Feature, or FeatureCollection)
        elif isinstance(region, dict):
            gtype = region.get("type")
            try:
                if gtype == "FeatureCollection":
                    feats = region.get("features") or []
                    if not feats:
                        raise WaPORValidationError("GeoJSON FeatureCollection contains no features.")
                    geom = unary_union([shape(f["geometry"]) for f in feats if f.get("geometry")])
                elif gtype == "Feature":
                    if not region.get("geometry"):
                        raise WaPORValidationError("GeoJSON Feature has a null geometry.")
                    geom = shape(region["geometry"])
                elif gtype in ("Polygon", "MultiPolygon"):
                    geom = shape(region)
                else:
                    raise WaPORValidationError(
                        f"Unsupported GeoJSON type '{gtype}'. Provide a Polygon, MultiPolygon, "
                        "Feature, FeatureCollection, or [xmin, ymin, xmax, ymax] bounding box."
                    )
            except WaPORValidationError:
                raise
            except Exception as exc:
                raise WaPORValidationError(f"Invalid GeoJSON geometry: {exc}") from exc
            region_kind = "geojson_inline"

        # Case 4: File path (.geojson, .shp, .gpkg) or 3-letter L3 code hint
        elif isinstance(region, str):
            trimmed = region.strip()
            if len(trimmed) == 3 and trimmed.isalpha():
                raise WaPORValidationError(
                    f"Region '{trimmed}' looks like a 3-letter L3 region code rather than a study-area geometry. "
                    "Provide a bounding box [xmin, ymin, xmax, ymax] or GeoJSON polygon for your area of interest "
                    "(and optionally pass l3_region='" + trimmed.upper() + "')."
                )
            fpath = Path(trimmed)
            if not fpath.is_file():
                raise WaPORValidationError(
                    f"Region vector file not found: '{trimmed}'. Provide an existing .geojson/.shp/.gpkg path, "
                    "an inline GeoJSON object, or a [xmin, ymin, xmax, ymax] bounding box."
                )
            try:
                gdf = gpd.read_file(fpath)
                if gdf.empty:
                    raise WaPORValidationError(f"Vector file '{fpath.name}' contains no features.")
                if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
                    gdf = gdf.to_crs(epsg=4326)
                geom = unary_union(gdf.geometry.values)
            except WaPORValidationError:
                raise
            except Exception as exc:
                raise WaPORValidationError(f"Could not read vector file '{fpath.name}': {exc}") from exc
            region_kind = f"file:{fpath.name}"
        else:
            raise WaPORValidationError(
                "Invalid region type. Provide [xmin, ymin, xmax, ymax], an inline GeoJSON dict/string, "
                "or a path to a .geojson/.shp/.gpkg file."
            )

        # Force 2D polygon geometry and check validity
        if geom is None or geom.is_empty:
            raise WaPORValidationError("Region geometry is empty.")
        if not geom.is_valid:
            geom = geom.buffer(0)
        if isinstance(geom, GeometryCollection):
            polys = [g for g in geom.geoms if isinstance(g, (Polygon, MultiPolygon)) and not g.is_empty]
            if not polys:
                raise WaPORValidationError("Region geometry must be a Polygon or MultiPolygon (with non-zero area).")
            geom = unary_union(polys)
        if not isinstance(geom, (Polygon, MultiPolygon)):
            raise WaPORValidationError(
                f"Region geometry must be a Polygon or MultiPolygon, got '{geom.geom_type}'."
            )
        # Strip Z coordinates if 3D
        geom = shape(
            json.loads(
                gpd.GeoSeries([geom], crs="EPSG:4326").force_2d().to_json()
            )["features"][0]["geometry"]
        )

        b_xmin, b_ymin, b_xmax, b_ymax = geom.bounds
        if b_xmin < -180.0 or b_xmax > 180.0 or b_ymin < -90.0 or b_ymax > 90.0:
            raise WaPORValidationError(
                f"Region bounds {[round(x, 6) for x in geom.bounds]} fall outside WGS84 (-180..180, -90..90). "
                "Ensure coordinates are in [longitude, latitude] order (EPSG:4326)."
            )

        area_km2 = _geodesic_area_km2(geom)
        if area_km2 <= 0.0:
            raise WaPORValidationError("Region has zero area. Provide a non-degenerate polygon or bounding box.")
        cap_km2 = AREA_CAPS_KM2[level]
        if area_km2 > cap_km2:
            raise WaPORValidationError(
                f"Region area ({area_km2:,.2f} km²) exceeds the {level} per-call cap of {cap_km2:,.0f} km². "
                f"Use a smaller study area or switch to a coarser WaPOR level "
                f"(caps: L3={AREA_CAPS_KM2['L3']:,.0f} km², L2={AREA_CAPS_KM2['L2']:,.0f} km², "
                f"L1={AREA_CAPS_KM2['L1']:,.0f} km²)."
            )

        # Level-specific spatial coverage checks
        l3_used: str | None = None
        l3_caption: str | None = None
        overlapping_l3: list[dict[str, str]] = []
        overlap_warning: str | None = None

        if level == "L2":
            if not _L2_COVERAGE_GEOM.intersects(geom):
                raise WaPORValidationError(
                    "Selected region does not intersect WaPOR v3 Level-2 coverage (Africa and Near East). "
                    "Use a Level-1 ('L1-*') global variable instead."
                )
        elif level == "L3":
            l3_catalog = self._load_l3_regions_catalog()
            l3_by_code = {r["code"]: r for r in l3_catalog}

            candidates: list[tuple[float, str, str]] = []
            for entry in l3_catalog:
                entry_box = box(*entry["bbox_wgs84"])
                if entry_box.intersects(geom):
                    inter = entry_box.intersection(geom)
                    inter_km2 = _geodesic_area_km2(inter) if not inter.is_empty and inter.area > 0 else 0.0
                    candidates.append((inter_km2, entry["code"], entry["caption"]))

            # Sort by largest overlap area descending, then code ascending for determinism
            candidates.sort(key=lambda t: (-t[0], t[1]))
            overlapping_l3 = [{"code": c, "caption": cap} for _, c, cap in candidates]

            if l3_region is not None and l3_region.strip():
                req_code = l3_region.strip().upper()
                if req_code not in l3_by_code:
                    raise WaPORValidationError(
                        f"Unknown Level-3 region code '{req_code}'. Call list_l3_regions() for valid 3-letter codes."
                    )
                if req_code not in {c for _, c, _ in candidates}:
                    raise WaPORValidationError(
                        f"Selected region does not intersect Level-3 region '{req_code}' "
                        f"({l3_by_code[req_code]['caption']}, bbox {l3_by_code[req_code]['bbox_wgs84']})."
                    )
                l3_used = req_code
                l3_caption = l3_by_code[req_code]["caption"]
            else:
                if not candidates:
                    raise WaPORValidationError(
                        "Selected region does not intersect any of the 37 WaPOR v3 Level-3 irrigated areas. "
                        "Call list_l3_regions() to check L3 locations, or use 'L2-*' (100 m) / 'L1-*' (300 m)."
                    )
                _, l3_used, l3_caption = candidates[0]
                if len(candidates) > 1:
                    codes_str = ", ".join(f"{c} ({cap})" for _, c, cap in candidates)
                    overlap_warning = (
                        f"Region intersects {len(candidates)} Level-3 regions [{codes_str}]; "
                        f"using '{l3_used}' ({l3_caption}) with largest overlap. "
                        "Pass l3_region='CODE' to select a specific L3 region."
                    )

        return {
            "geometry": geom,
            "region_kind": region_kind,
            "bbox_wgs84": [round(x, 6) for x in geom.bounds],
            "area_km2": round(area_km2, 4),
            "l3_region_used": l3_used,
            "l3_region_caption": l3_caption,
            "overlapping_l3_regions": overlapping_l3,
            "l3_overlap_warning": overlap_warning,
        }

    def _fetch_or_load_raster(
        self,
        *,
        region_info: dict[str, Any],
        var_meta: dict[str, Any],
        start: str,
        end: str,
    ) -> dict[str, Any]:
        """Download COG subset via ``wapordl`` into ``cache/`` or reuse an existing cached file."""
        code = var_meta["code"]
        freq_code = var_meta["frequency_code"]
        l3_used = region_info["l3_region_used"]
        geom: Polygon | MultiPolygon = region_info["geometry"]

        if l3_used is not None and var_meta["level"] != "L3":
            raise WaPORValidationError(
                f"l3_region ('{l3_used}') applies only to Level-3 ('L3-*') variables, not '{code}'."
            )

        try:
            urls = list(
                wapor3_product.generate_urls(
                    code,
                    l3_region=l3_used,
                    period=[start, end],
                )
            )
        except Exception as exc:
            raise WaPORDataError(
                f"Failed to query FAO GISMGR 2.0 raster URLs for '{code}' ({start} to {end}): {exc}"
            ) from exc

        if len(urls) == 0:
            raise WaPORDataError(
                f"No WaPOR v3 rasters found for '{code}'"
                + (f" (L3 region {l3_used})" if l3_used else "")
                + f" overlapping {start} to {end}. Call get_dataset_info('{code}') to check available dates."
            )
        if len(urls) > MAX_TIMESTEPS:
            raise WaPORValidationError(
                f"Query matched {len(urls)} rasters ({var_meta['frequency']}), exceeding the cap of "
                f"{MAX_TIMESTEPS} timesteps per call. Shorten the [start, end] window or use a "
                "coarser temporal frequency ('-M' monthly or '-A' annual)."
            )

        raster_filenames = [os.path.split(u)[-1] for u in urls]
        key_payload = json.dumps(
            {
                "v": 1,
                "variable": code,
                "l3_region": l3_used,
                "wkb_hex": geom.wkb_hex,
                "rasters": raster_filenames,
            },
            sort_keys=True,
        )
        digest = hashlib.sha256(key_payload.encode("utf-8")).hexdigest()[:16]
        safe_prefix = f"{code}_{l3_used + '_' if l3_used else ''}{start}_{end}_{digest}"
        tif_path = self.cache_dir / f"{safe_prefix}.tif"
        meta_path = self.cache_dir / f"{safe_prefix}.meta.json"

        if tif_path.is_file() and meta_path.is_file():
            try:
                saved_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                with rasterio.open(tif_path) as src:
                    if src.count == len(urls):
                        return {
                            "tif_path": tif_path,
                            "meta": saved_meta,
                            "cache_hit": True,
                        }
            except Exception as exc:
                logger.warning("Re-downloading corrupted cache entry %s: %s", tif_path.name, exc)

        # Build per-band metadata list exactly as wapordl.wapor_dl does
        band_records: list[dict[str, Any]] = []
        md_urls: list[tuple[dict[str, str], str]] = []
        for u in urls:
            d_md = _parse_raster_url_dates(u, freq_code)
            band_md = {
                **d_md,
                "long_name": var_meta["long_name"],
                "units": var_meta["unit"],
                "overview": "NONE",
            }
            md_urls.append((band_md, u))
            band_records.append(
                {
                    "start_date": d_md["start_date"],
                    "end_date": d_md["end_date"],
                    "number_of_days": int(d_md["number_of_days"]),
                    "source_url": u,
                    "source_filename": os.path.split(u)[-1],
                }
            )

        # Verify overlap with actual dataset extent and determine native resolution
        try:
            remote_info = ogr_gdal.get_info(urls[0])
        except Exception as exc:
            raise WaPORDataError(f"Failed to read remote COG header for '{code}': {exc}") from exc

        wgs84_coords = (remote_info.get("wgs84Extent") or {}).get("coordinates", [[]])[0]
        if wgs84_coords:
            remote_poly = Polygon(wgs84_coords)
            if not remote_poly.intersects(geom):
                lbl = f"{code}.{l3_used}" if l3_used else code
                raise WaPORValidationError(
                    f"Selected region (bbox {region_info['bbox_wgs84']}) does not overlap "
                    f"the actual raster footprint of {lbl}."
                )

        xres, yres = remote_info["geoTransform"][1::4]

        with tempfile.TemporaryDirectory(dir=self.cache_dir, ignore_cleanup_errors=True) as tmpdir:
            tmp_dir_path = Path(tmpdir)
            cutline_path = tmp_dir_path / "cutline.geojson"
            cutline_geojson = {
                "type": "FeatureCollection",
                "features": [{"type": "Feature", "properties": {}, "geometry": mapping(geom)}],
            }
            cutline_path.write_text(json.dumps(cutline_geojson), encoding="utf-8")

            tmp_tif = tmp_dir_path / "download.tif"
            warp_kwargs = {
                "xRes": abs(float(xres)),
                "yRes": abs(float(yres)),
                "cutlineDSName": str(cutline_path),
            }
            try:
                out_fn, vrt_fn = ogr_gdal.cog_dl(
                    md_urls,
                    str(tmp_tif),
                    overview=-1,
                    warp_kwargs=warp_kwargs,
                    unit_conversion="none",
                )
                ogr_gdal.unlink_vsimems(vrt_fn)
            except Exception as exc:
                raise WaPORDataError(
                    f"Failed while downloading/clipping WaPOR v3 COG rasters for '{code}': {exc}"
                ) from exc

            Path(out_fn).replace(tif_path)

        download_date_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        meta_obj = {
            "cache_key": safe_prefix,
            "variable": code,
            "l3_region_used": l3_used,
            "l3_region_caption": region_info["l3_region_caption"],
            "requested_period": {"start": start, "end": end},
            "bbox_wgs84": region_info["bbox_wgs84"],
            "area_km2": region_info["area_km2"],
            "download_date": download_date_utc,
            "wapordl_version": getattr(wapordl, "__version__", "unknown"),
            "bands": band_records,
        }
        meta_path.write_text(json.dumps(meta_obj, indent=2), encoding="utf-8")
        return {
            "tif_path": tif_path,
            "meta": meta_obj,
            "cache_hit": False,
        }

    def _compute_band_arrays(
        self,
        *,
        tif_path: Path,
        meta: dict[str, Any],
        geom: Polygon | MultiPolygon,
        var_meta: dict[str, Any],
    ) -> dict[str, Any]:
        """Read raw raster bands, mask nodata inside ``geom``, and apply verified scale & offset."""
        expected_scale = float(var_meta["scale_factor"])

        with rasterio.open(tif_path) as src:
            # Project study-area geometry to the raster's CRS if needed (e.g. UTM on L3)
            if src.crs is not None and src.crs.to_epsg() != 4326:
                geom_in_raster_crs = (
                    gpd.GeoSeries([geom], crs="EPSG:4326").to_crs(src.crs).iloc[0]
                )
            else:
                geom_in_raster_crs = geom

            in_region_mask = geometry_mask(
                [mapping(geom_in_raster_crs)],
                out_shape=(src.height, src.width),
                transform=src.transform,
                all_touched=True,
                invert=True,
            )
            footprint_pixels = int(in_region_mask.sum())

            band_results: list[dict[str, Any]] = []
            scales_used: set[float] = set()
            offsets_used: set[float] = set()
            nodatas_used: set[float] = set()

            for b_idx, b_info in enumerate(meta["bands"], start=1):
                raw = src.read(b_idx).astype(np.float64)

                raw_nodata = src.nodatavals[b_idx - 1]
                nodata_val = float(raw_nodata) if raw_nodata is not None else -9999.0

                raw_scale = src.scales[b_idx - 1] if src.scales else None
                # GDAL defaults unset band scale to 1.0; always honor catalog scale if band scale is 1.0
                if raw_scale is None or (float(raw_scale) == 1.0 and expected_scale != 1.0):
                    scale_val = expected_scale
                else:
                    scale_val = float(raw_scale)

                raw_offset = src.offsets[b_idx - 1] if src.offsets else 0.0
                offset_val = float(raw_offset) if raw_offset is not None else 0.0

                scales_used.add(scale_val)
                offsets_used.add(offset_val)
                nodatas_used.add(nodata_val)

                valid_mask = in_region_mask & np.isfinite(raw) & (raw != nodata_val)
                valid_vals = raw[valid_mask] * scale_val + offset_val

                band_results.append(
                    {
                        "start_date": b_info["start_date"],
                        "end_date": b_info["end_date"],
                        "number_of_days": int(b_info["number_of_days"]),
                        "valid_values": valid_vals,
                        "valid_pixel_count": int(valid_vals.size),
                    }
                )

            raster_crs = str(src.crs) if src.crs else "EPSG:4326"

        return {
            "footprint_pixels": footprint_pixels,
            "raster_crs": raster_crs,
            "scale_factor_applied": sorted(scales_used)[0] if len(scales_used) == 1 else sorted(scales_used),
            "offset_applied": sorted(offsets_used)[0] if len(offsets_used) == 1 else sorted(offsets_used),
            "nodata_masked": sorted(nodatas_used)[0] if len(nodatas_used) == 1 else sorted(nodatas_used),
            "bands": band_results,
        }

    # ------------------------------------------------------------------
    # Tool 4: get_timeseries
    # ------------------------------------------------------------------
    def get_timeseries(
        self,
        region: list[float] | str | dict[str, Any],
        variable: str,
        start: str,
        end: str,
        stat: str = "mean",
        l3_region: str | None = None,
        convert_dekad_to_total: bool = False,
    ) -> dict[str, Any]:
        """Download (or load cached) WaPOR v3 data, apply scaling & nodata mask, and return a spatial time series."""
        norm_stat = stat.strip().lower() if isinstance(stat, str) else ""
        if norm_stat not in VALID_STATS:
            raise WaPORValidationError(
                f"Invalid statistic '{stat}'. Choose one of: {', '.join(VALID_STATS)}."
            )

        var_meta = parse_variable_code(variable)
        start_iso, end_iso = validate_period(start, end)
        region_info = self._resolve_region(region, var_meta["level"], l3_region=l3_region)

        if convert_dekad_to_total and not var_meta["is_dekadal_rate"]:
            raise WaPORValidationError(
                f"convert_dekad_to_total=True is only valid for dekadal ('-D') daily-rate variables "
                f"(such as 'L3-AETI-D' in mm/day or 'L3-NPP-D' in gC/m²/day), not '{var_meta['code']}' "
                f"({var_meta['unit']})."
            )

        fetched = self._fetch_or_load_raster(
            region_info=region_info,
            var_meta=var_meta,
            start=start_iso,
            end=end_iso,
        )
        computed = self._compute_band_arrays(
            tif_path=fetched["tif_path"],
            meta=fetched["meta"],
            geom=region_info["geometry"],
            var_meta=var_meta,
        )

        stat_funcs = {
            "mean": np.mean,
            "min": np.min,
            "max": np.max,
            "median": np.median,
            "std": np.std,
        }
        stat_fn = stat_funcs[norm_stat]

        if convert_dekad_to_total:
            base_qty = var_meta["unit"].rsplit("/", 1)[0]
            out_unit = f"{base_qty}/dekad"
            out_value_type = "dekad_total"
            out_unit_note = (
                f"Converted from native WaPOR v3 dekadal daily rates ({var_meta['unit']}) "
                f"to dekad totals ({out_unit}) by multiplying each dekad by its exact number_of_days (8–11 days)."
            )
        else:
            out_unit = var_meta["unit"]
            out_value_type = var_meta["value_type"]
            out_unit_note = var_meta["unit_note"]

        series: list[dict[str, Any]] = []
        for b in computed["bands"]:
            vals = b["valid_values"]
            n_days = b["number_of_days"]
            if vals.size == 0:
                val_out = None
            else:
                factor = float(n_days) if convert_dekad_to_total else 1.0
                val_out = round(float(stat_fn(vals) * factor), 6)
            series.append(
                {
                    "date": b["start_date"],
                    "start_date": b["start_date"],
                    "end_date": b["end_date"],
                    "number_of_days": n_days,
                    "value": val_out,
                    "valid_pixel_count": b["valid_pixel_count"],
                }
            )

        actual_start = series[0]["start_date"]
        actual_end = series[-1]["end_date"]

        result: dict[str, Any] = {
            "variable": var_meta["code"],
            "long_name": var_meta["long_name"],
            "statistic": norm_stat,
            "unit": out_unit,
            "value_type": out_value_type,
            "unit_note": out_unit_note,
            "requested_period": {"start": start_iso, "end": end_iso},
            "actual_period": {"start": actual_start, "end": actual_end},
            "n_timesteps": len(series),
            "region": {
                "bbox_wgs84": region_info["bbox_wgs84"],
                "area_km2": region_info["area_km2"],
                "footprint_pixels": computed["footprint_pixels"],
                "raster_crs": computed["raster_crs"],
                "l3_region_used": region_info["l3_region_used"],
                "l3_region_caption": region_info["l3_region_caption"],
                "overlapping_l3_regions": region_info["overlapping_l3_regions"],
            },
            "scaling_and_masking": {
                "scale_factor": computed["scale_factor_applied"],
                "offset": computed["offset_applied"],
                "nodata_value_masked": computed["nodata_masked"],
            },
            "download_date": fetched["meta"]["download_date"],
            "cache_hit": fetched["cache_hit"],
            "data": series,
        }
        if region_info["l3_overlap_warning"]:
            result["warning"] = region_info["l3_overlap_warning"]
        return result

    # ------------------------------------------------------------------
    # Tool 5: get_area_summary
    # ------------------------------------------------------------------
    def get_area_summary(
        self,
        region: list[float] | str | dict[str, Any],
        variable: str,
        start: str,
        end: str,
        l3_region: str | None = None,
    ) -> dict[str, Any]:
        """Compute scaled, nodata-masked mean, min, max, and valid-pixel count over an area and period."""
        var_meta = parse_variable_code(variable)
        start_iso, end_iso = validate_period(start, end)
        region_info = self._resolve_region(region, var_meta["level"], l3_region=l3_region)

        fetched = self._fetch_or_load_raster(
            region_info=region_info,
            var_meta=var_meta,
            start=start_iso,
            end=end_iso,
        )
        computed = self._compute_band_arrays(
            tif_path=fetched["tif_path"],
            meta=fetched["meta"],
            geom=region_info["geometry"],
            var_meta=var_meta,
        )

        bands = computed["bands"]
        non_empty_arrays = [b["valid_values"] for b in bands if b["valid_values"].size > 0]
        step_counts = [b["valid_pixel_count"] for b in bands]
        total_valid_obs = int(sum(step_counts))

        if not non_empty_arrays:
            summary_stats: dict[str, Any] = {
                "mean": None,
                "time_weighted_mean": None,
                "min": None,
                "max": None,
                "std": None,
                "valid_pixel_count": 0,
                "valid_pixels_per_timestep": {
                    "mean": 0.0,
                    "min": 0,
                    "max": 0,
                    "footprint_pixels": computed["footprint_pixels"],
                },
            }
            cumulative_info = None
        else:
            stacked = np.concatenate(non_empty_arrays)
            # Compute day-weighted mean of spatial means across valid timesteps
            weighted_num = 0.0
            weighted_days = 0
            cumulative_sum = 0.0
            for b in bands:
                if b["valid_values"].size > 0:
                    b_mean = float(np.mean(b["valid_values"]))
                    n_days = int(b["number_of_days"])
                    weighted_num += b_mean * n_days
                    weighted_days += n_days
                    if var_meta["unit"].endswith("/day"):
                        cumulative_sum += b_mean * n_days
                    elif var_meta["unit"].endswith(("/month", "/year")) or var_meta["variable_stem"] == "TBP":
                        cumulative_sum += b_mean

            tw_mean = round(weighted_num / weighted_days, 6) if weighted_days > 0 else None

            summary_stats = {
                "mean": round(float(np.mean(stacked)), 6),
                "time_weighted_mean": tw_mean,
                "min": round(float(np.min(stacked)), 6),
                "max": round(float(np.max(stacked)), 6),
                "std": round(float(np.std(stacked)), 6),
                "valid_pixel_count": total_valid_obs,
                "valid_pixels_per_timestep": {
                    "mean": round(float(np.mean(step_counts)), 2),
                    "min": int(min(step_counts)),
                    "max": int(max(step_counts)),
                    "footprint_pixels": computed["footprint_pixels"],
                },
            }

            if var_meta["unit"].endswith("/day"):
                base_qty = var_meta["unit"].rsplit("/", 1)[0]
                cumulative_info = {
                    "value": round(cumulative_sum, 6),
                    "unit": base_qty,
                    "total_days_covered": weighted_days,
                    "explanation": (
                        f"Sum of (spatial_mean_rate * number_of_days) across the {len(bands)} "
                        f"timestep(s) ({weighted_days} calendar days), giving accumulated {base_qty} "
                        f"distinct from the native {var_meta['unit']} rate."
                    ),
                }
            elif var_meta["unit"].endswith(("/month", "/year")):
                base_qty = var_meta["unit"].rsplit("/", 1)[0]
                cumulative_info = {
                    "value": round(cumulative_sum, 6),
                    "unit": base_qty,
                    "total_days_covered": weighted_days,
                    "explanation": (
                        f"Sum of spatial mean totals across the {len(bands)} timestep(s), "
                        f"giving total accumulated {base_qty} over the actual period."
                    ),
                }
            else:
                cumulative_info = None

        result: dict[str, Any] = {
            "variable": var_meta["code"],
            "long_name": var_meta["long_name"],
            "unit": var_meta["unit"],
            "value_type": var_meta["value_type"],
            "unit_note": var_meta["unit_note"],
            "requested_period": {"start": start_iso, "end": end_iso},
            "actual_period": {
                "start": bands[0]["start_date"],
                "end": bands[-1]["end_date"],
            },
            "n_timesteps": len(bands),
            "summary": summary_stats,
            "period_cumulative_total": cumulative_info,
            "region": {
                "bbox_wgs84": region_info["bbox_wgs84"],
                "area_km2": region_info["area_km2"],
                "footprint_pixels": computed["footprint_pixels"],
                "raster_crs": computed["raster_crs"],
                "l3_region_used": region_info["l3_region_used"],
                "l3_region_caption": region_info["l3_region_caption"],
                "overlapping_l3_regions": region_info["overlapping_l3_regions"],
            },
            "scaling_and_masking": {
                "scale_factor": computed["scale_factor_applied"],
                "offset": computed["offset_applied"],
                "nodata_value_masked": computed["nodata_masked"],
            },
            "download_date": fetched["meta"]["download_date"],
            "cache_hit": fetched["cache_hit"],
        }
        if region_info["l3_overlap_warning"]:
            result["warning"] = region_info["l3_overlap_warning"]
        return result

    # ------------------------------------------------------------------
    # Tool 6: manage_cache
    # ------------------------------------------------------------------
    def manage_cache(self, action: str = "status") -> dict[str, Any]:
        """Inspect or clear cached WaPOR v3 raster subsets in ``cache/``."""
        norm_action = action.strip().lower() if isinstance(action, str) else ""
        if norm_action not in ("status", "list", "clear"):
            raise WaPORValidationError(
                f"Invalid cache action '{action}'. Choose 'status', 'list', or 'clear'."
            )

        tif_files = sorted(self.cache_dir.glob("*.tif"))
        meta_files = sorted(self.cache_dir.glob("*.meta.json"))

        if norm_action == "clear":
            removed_files = 0
            freed_bytes = 0
            for fp in [*tif_files, *meta_files]:
                try:
                    freed_bytes += fp.stat().st_size
                    fp.unlink()
                    removed_files += 1
                except OSError:
                    pass
            return {
                "action": "clear",
                "cache_dir": str(self.cache_dir),
                "removed_files": removed_files,
                "freed_mb": round(freed_bytes / (1024 * 1024), 3),
            }

        total_bytes = sum(fp.stat().st_size for fp in [*tif_files, *meta_files] if fp.is_file())
        entries: list[dict[str, Any]] = []
        for mf in meta_files:
            try:
                m = json.loads(mf.read_text(encoding="utf-8"))
                tf = self.cache_dir / f"{m['cache_key']}.tif"
                size_mb = round(tf.stat().st_size / (1024 * 1024), 3) if tf.is_file() else 0.0
                entries.append(
                    {
                        "cache_key": m.get("cache_key"),
                        "variable": m.get("variable"),
                        "l3_region_used": m.get("l3_region_used"),
                        "requested_period": m.get("requested_period"),
                        "n_bands": len(m.get("bands", [])),
                        "download_date": m.get("download_date"),
                        "size_mb": size_mb,
                    }
                )
            except Exception:
                continue

        payload: dict[str, Any] = {
            "action": norm_action,
            "cache_dir": str(self.cache_dir),
            "cached_datasets": len(tif_files),
            "total_size_mb": round(total_bytes / (1024 * 1024), 3),
        }
        if norm_action == "list":
            payload["entries"] = entries
        else:
            payload["recent_entries"] = entries[-10:]
        return payload
