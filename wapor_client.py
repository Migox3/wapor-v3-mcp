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

logger = logging.getLogger("wapor_mcp.client")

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
            except OSError as exc:
                logger.debug("Could not register Conda DLL directory %s: %s", bin_dir, exc)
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
            except (ImportError, OSError, RuntimeError) as exc:
                logger.debug("Could not re-register GDAL plugins from %s: %s", gdal_plugins, exc)


_configure_conda_gdal_env()

import geopandas as gpd  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from pyproj import Geod, Transformer  # noqa: E402
from pyproj.exceptions import CRSError  # noqa: E402
import rasterio  # noqa: E402
from rasterio.features import geometry_mask  # noqa: E402
from contextlib import contextmanager
from datetime import timedelta
import threading
import time
from urllib3.util.retry import Retry
import requests  # noqa: E402
from requests.adapters import HTTPAdapter  # noqa: E402
from shapely.errors import ShapelyError  # noqa: E402
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon, box, mapping, shape  # noqa: E402
from shapely.ops import unary_union  # noqa: E402

import wapordl  # noqa: E402
from wapordl.bounding_boxes import L2_BB, L3_BBS  # noqa: E402
from wapordl.products import wapor3 as wapor3_product  # noqa: E402
from wapordl.toolbox import ogr_gdal, query as gismgr_query  # noqa: E402
from wapordl.variable_descriptions import WAPOR3_VARS  # noqa: E402

# Disable tqdm progress bars inside wapordl so headless MCP stdio runs stay clean.
ogr_gdal.use_tqdm = False

# ---------------------------------------------------------------------------
# 2. Verified Constants, Retry Helpers & File Locks
# ---------------------------------------------------------------------------

GISMGR_WAPOR3_BASE = "https://data.apps.fao.org/gismgr/api/v2/catalog/workspaces/WAPOR-3"
GISMGR_WAPOR2_BASE = "https://data.apps.fao.org/gismgr/api/v2/catalog/workspaces/WAPOR-2"
WAPOR3_MIN_DATE = date(2018, 1, 1)
WAPOR2_MIN_DATE = date(2009, 1, 1)
WAPOR2_MAX_DATE = date(2023, 12, 31)

DEFAULT_HTTP_TIMEOUT_S = 25.0
DEFAULT_HTTP_MAX_RETRIES = 3
DEFAULT_HTTP_BACKOFF_FACTOR = 0.75
DEFAULT_L3_CATALOG_TTL_HOURS = 24.0
DEFAULT_REPROCESSING_WINDOW_DAYS = 65  # ~6 dekads (FAO preliminary -> final reprocessing window)
DEFAULT_RECENT_RASTER_TTL_HOURS = 24.0

_CACHE_THREAD_LOCK = threading.RLock()


def _build_retry_session(
    max_retries: int = DEFAULT_HTTP_MAX_RETRIES,
    backoff_factor: float = DEFAULT_HTTP_BACKOFF_FACTOR,
) -> requests.Session:
    """Create a requests.Session with exponential backoff retry on transient FAO HTTP errors."""
    session = requests.Session()
    retry = Retry(
        total=max_retries,
        read=max_retries,
        connect=max_retries,
        backoff_factor=backoff_factor,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset(["GET", "HEAD", "OPTIONS"]),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def _retry_operation(
    func: Any,
    label: str,
    *,
    max_retries: int = DEFAULT_HTTP_MAX_RETRIES,
    backoff_factor: float = DEFAULT_HTTP_BACKOFF_FACTOR,
) -> Any:
    """Execute `func()` with exponential backoff retry on transient network/GDAL errors."""
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return func()
        except (WaPORValidationError, ValueError):
            raise
        except (
            requests.RequestException,
            OSError,
            RuntimeError,
            TimeoutError,
            rasterio.errors.RasterioError,
        ) as exc:
            last_exc = exc
            if attempt >= max_retries:
                break
            sleep_s = backoff_factor * (2**attempt)
            logger.warning(
                "Transient failure in %s (attempt %d/%d): %s — retrying in %.2fs",
                label,
                attempt + 1,
                max_retries + 1,
                exc,
                sleep_s,
            )
            time.sleep(sleep_s)
    assert last_exc is not None
    raise last_exc


@contextmanager
def _acquire_cache_lock(lock_path: Path, timeout_s: float = 60.0):
    """Cross-platform file + thread lock for atomic cache writes."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with _CACHE_THREAD_LOCK:
        fh = open(lock_path, "a+b")
        deadline = time.monotonic() + timeout_s
        locked = False
        try:
            while True:
                try:
                    if os.name == "nt":
                        import msvcrt

                        fh.seek(0)
                        msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    locked = True
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        logger.warning("Timed out waiting for cache lock %s; proceeding under thread lock.", lock_path)
                        break
                    time.sleep(0.05)
            yield
        finally:
            if locked:
                try:
                    if os.name == "nt":
                        import msvcrt

                        fh.seek(0)
                        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                except OSError as exc:
                    logger.debug("Could not unlock %s: %s", lock_path, exc)
            fh.close()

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


class WaPORValidationError(WaPORError, ValueError):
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
    """Thread-safe wrapper around ``wapordl`` and FAO GISMGR 2.0 with local disk caching, retries, locks, and TTLs."""

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        *,
        allow_file_paths: bool = True,
        l3_catalog_ttl_hours: float = DEFAULT_L3_CATALOG_TTL_HOURS,
        reprocessing_window_days: int = DEFAULT_REPROCESSING_WINDOW_DAYS,
        recent_raster_ttl_hours: float = DEFAULT_RECENT_RASTER_TTL_HOURS,
        http_timeout: float = DEFAULT_HTTP_TIMEOUT_S,
        http_max_retries: int = DEFAULT_HTTP_MAX_RETRIES,
        http_backoff_factor: float = DEFAULT_HTTP_BACKOFF_FACTOR,
    ) -> None:
        base_dir = Path(__file__).resolve().parent
        self.cache_dir = Path(cache_dir) if cache_dir is not None else (base_dir / "cache")
        self.catalog_cache_dir = self.cache_dir / "_catalog"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.catalog_cache_dir.mkdir(parents=True, exist_ok=True)
        self.allow_file_paths = bool(allow_file_paths)
        self.l3_catalog_ttl_hours = float(l3_catalog_ttl_hours)
        self.reprocessing_window_days = int(reprocessing_window_days)
        self.recent_raster_ttl_hours = float(recent_raster_ttl_hours)
        self.http_timeout = float(http_timeout)
        self.http_max_retries = int(http_max_retries)
        self.http_backoff_factor = float(http_backoff_factor)
        self._http = _build_retry_session(self.http_max_retries, self.http_backoff_factor)
        self._l3_regions_mem: list[dict[str, Any]] | None = None
        self._l3_regions_mem_loaded_at: float = 0.0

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
    # Tool 2: list_l3_regions (with configurable TTL & file lock)
    # ------------------------------------------------------------------
    def _is_catalog_file_fresh(self, cache_file: Path) -> bool:
        """Check if a cached catalog JSON file is within `self.l3_catalog_ttl_hours`."""
        if not cache_file.is_file():
            return False
        if self.l3_catalog_ttl_hours <= 0.0:
            return False
        try:
            age_hours = (time.time() - cache_file.stat().st_mtime) / 3600.0
            return age_hours <= self.l3_catalog_ttl_hours
        except OSError as exc:
            logger.debug("Could not stat catalog cache %s: %s", cache_file, exc)
            return False

    def _load_l3_regions_catalog(self, force_refresh: bool = False) -> list[dict[str, Any]]:
        """Load all 37 Level-3 regions with exact WGS84 bounding boxes from GISMGR 2.0 (cached with TTL)."""
        now_ts = time.time()
        if (
            not force_refresh
            and self._l3_regions_mem is not None
            and (
                self._l3_regions_mem_loaded_at == 0.0
                or (now_ts - self._l3_regions_mem_loaded_at) <= self.l3_catalog_ttl_hours * 3600.0
            )
        ):
            return self._l3_regions_mem

        cache_file = self.catalog_cache_dir / "l3_regions.json"
        lock_file = self.catalog_cache_dir / "l3_regions.lock"
        if not force_refresh and self._is_catalog_file_fresh(cache_file):
            try:
                cached = json.loads(cache_file.read_text(encoding="utf-8"))
                if isinstance(cached, list) and len(cached) > 0:
                    self._l3_regions_mem = cached
                    self._l3_regions_mem_loaded_at = now_ts
                    return cached
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("Corrupted L3 regions cache %s (%s); refreshing from GISMGR 2.0.", cache_file, exc)

        tiles_url = f"{GISMGR_WAPOR3_BASE}/grids/L3-GRID/tiles"
        regions: list[dict[str, Any]] = []
        try:
            raw_tiles = _retry_operation(
                lambda: gismgr_query.collect_responses(
                    tiles_url,
                    info=["code", "caption", "epsg", "width", "height", "affineTransform"],
                ),
                "gismgr_query.collect_responses(L3-GRID/tiles)",
                max_retries=self.http_max_retries,
                backoff_factor=self.http_backoff_factor,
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
            with _acquire_cache_lock(lock_file):
                tmp_file = cache_file.with_suffix(".tmp")
                tmp_file.write_text(json.dumps(regions, indent=2), encoding="utf-8")
                tmp_file.replace(cache_file)
            self._l3_regions_mem = regions
            self._l3_regions_mem_loaded_at = time.time()
            return regions
        except (
            requests.RequestException,
            OSError,
            RuntimeError,
            ValueError,
            KeyError,
            TypeError,
            CRSError,
        ) as exc:
            logger.warning("Falling back to cached or hardcoded L3_BBS because live L3-GRID fetch failed: %s", exc)
            if cache_file.is_file():
                try:
                    stale = json.loads(cache_file.read_text(encoding="utf-8"))
                    if isinstance(stale, list) and len(stale) > 0:
                        self._l3_regions_mem = stale
                        self._l3_regions_mem_loaded_at = time.time()
                        return stale
                except (OSError, json.JSONDecodeError) as read_exc:
                    logger.warning("Could not read stale L3 cache %s: %s", cache_file, read_exc)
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
            self._l3_regions_mem_loaded_at = time.time()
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
            if any(isinstance(v, bool) for v in bbox_or_point):
                raise WaPORValidationError("bbox_or_point coordinates must be numeric, not boolean.")
            try:
                vals = [float(v) for v in bbox_or_point]
            except (TypeError, ValueError) as exc:
                raise WaPORValidationError(f"bbox_or_point coordinates must be numeric: {exc}") from exc
            if not np.isfinite(vals).all():
                raise WaPORValidationError(f"bbox_or_point coordinates must be finite numbers, got {vals}.")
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
            ds_resp = self._http.get(dataset_url, timeout=self.http_timeout)
            ds_resp.raise_for_status()
            ds_json = ds_resp.json()["response"]

            st_resp = self._http.get(stats_url, timeout=self.http_timeout)
            st_resp.raise_for_status()
            st_json = st_resp.json()["response"]

            rasters_url = f"{dataset_url}/rasters"
            if norm_l3:
                rasters_url += f"?filter=code:CONTAINS:{norm_l3};"
            r_resp = self._http.get(rasters_url, timeout=self.http_timeout)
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
        *,
        allow_file_paths: bool | None = None,
    ) -> dict[str, Any]:
        """Validate ``region`` into a 2D WGS84 Shapely Polygon/MultiPolygon, enforce area caps, and resolve L3."""
        geom: Polygon | MultiPolygon | None = None
        region_kind = "unknown"
        permit_files = self.allow_file_paths if allow_file_paths is None else bool(allow_file_paths)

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
            if any(isinstance(x, bool) for x in region):
                raise WaPORValidationError(
                    "Bounding box values must be numeric [xmin, ymin, xmax, ymax], not boolean."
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
            except (ValueError, TypeError, KeyError, AttributeError, ShapelyError) as exc:
                logger.warning("Invalid inline GeoJSON geometry rejected: %s", exc)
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
            if not permit_files:
                raise WaPORValidationError(
                    "Local file paths are not accepted by this endpoint for security. "
                    "Please provide an inline GeoJSON Polygon/MultiPolygon or a [xmin, ymin, xmax, ymax] bounding box."
                )
            fpath = Path(trimmed)
            if not fpath.is_file():
                raise WaPORValidationError(
                    f"Region vector file not found: '{trimmed}'. Provide an existing .geojson/.shp/.gpkg path, "
                    "an inline GeoJSON object, or a [xmin, ymin, xmax, ymax] bounding box."
                )
            if fpath.suffix.lower() not in (".geojson", ".json", ".shp", ".gpkg", ".kml"):
                raise WaPORValidationError(
                    f"Unsupported vector file extension '{fpath.suffix}'. Accepted formats: .geojson, .shp, .gpkg."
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
            except (OSError, RuntimeError, ValueError, TypeError, KeyError, ShapelyError, CRSError) as exc:
                logger.warning("Could not read vector file '%s': %s", fpath.name, exc)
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

        centroid = geom.centroid
        return {
            "geometry": geom,
            "region_kind": region_kind,
            "bbox_wgs84": [round(x, 6) for x in geom.bounds],
            "centroid_lon": round(float(centroid.x), 6),
            "centroid_lat": round(float(centroid.y), 6),
            "area_km2": round(area_km2, 4),
            "area_ha": round(area_km2 * 100.0, 2),
            "l3_region_used": l3_used,
            "l3_region_caption": l3_caption,
            "overlapping_l3_regions": overlapping_l3,
            "l3_overlap_warning": overlap_warning,
        }

    def _is_raster_cache_expired(self, saved_meta: dict[str, Any], meta_path: Path) -> bool:
        """Return True if a cached raster overlaps FAO's ~6-dekad reprocessing window and its TTL expired.

        FAO WaPOR v3 reprocesses preliminary dekadal rasters into final rasters after ~6 dekads
        (~65 days). If the cached file contains bands whose `end_date` was within `reprocessing_window_days`
        of its `download_date` (or current UTC date), the cache entry expires after `recent_raster_ttl_hours`.
        """
        if self.recent_raster_ttl_hours <= 0.0:
            return True
        bands = saved_meta.get("bands") or []
        if not bands:
            return False
        try:
            last_band_end = max(date.fromisoformat(str(b["end_date"])) for b in bands if b.get("end_date"))
        except (ValueError, TypeError):
            return False

        dl_str = str(saved_meta.get("download_date") or "")
        try:
            dl_date = date.fromisoformat(dl_str[:10]) if len(dl_str) >= 10 else datetime.now(timezone.utc).date()
        except ValueError:
            dl_date = datetime.now(timezone.utc).date()

        days_since_band_at_download = (dl_date - last_band_end).days
        if days_since_band_at_download <= self.reprocessing_window_days:
            try:
                age_hours = (time.time() - meta_path.stat().st_mtime) / 3600.0
                if age_hours > self.recent_raster_ttl_hours:
                    logger.info(
                        "Cache entry %s overlaps FAO %d-day reprocessing window and is %.1fh old (> %.1fh TTL); refreshing.",
                        meta_path.name,
                        self.reprocessing_window_days,
                        age_hours,
                        self.recent_raster_ttl_hours,
                    )
                    return True
            except OSError as exc:
                logger.debug("Could not stat %s: %s", meta_path, exc)
                return True
        return False

    def _fetch_or_load_raster(
        self,
        *,
        region_info: dict[str, Any],
        var_meta: dict[str, Any],
        start: str,
        end: str,
        force_refresh: bool = False,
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
            urls = _retry_operation(
                lambda: list(
                    wapor3_product.generate_urls(
                        code,
                        l3_region=l3_used,
                        period=[start, end],
                    )
                ),
                f"wapor3_product.generate_urls({code}, {start}..{end})",
                max_retries=self.http_max_retries,
                backoff_factor=self.http_backoff_factor,
            )
        except (
            requests.RequestException,
            OSError,
            RuntimeError,
            ValueError,
            KeyError,
            TypeError,
        ) as exc:
            logger.warning("Failed to query FAO GISMGR 2.0 raster URLs for '%s' (%s to %s): %s", code, start, end, exc)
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
        lock_path = self.cache_dir / f"{safe_prefix}.lock"

        with _acquire_cache_lock(lock_path):
            if not force_refresh and tif_path.is_file() and meta_path.is_file():
                try:
                    saved_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    if not self._is_raster_cache_expired(saved_meta, meta_path):
                        with rasterio.open(tif_path) as src:
                            if src.count == len(urls):
                                return {
                                    "tif_path": tif_path,
                                    "meta": saved_meta,
                                    "cache_hit": True,
                                }
                except (OSError, json.JSONDecodeError, rasterio.errors.RasterioError) as exc:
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
                remote_info = _retry_operation(
                    lambda: ogr_gdal.get_info(urls[0]),
                    f"ogr_gdal.get_info({urls[0]})",
                    max_retries=self.http_max_retries,
                    backoff_factor=self.http_backoff_factor,
                )
            except (
                requests.RequestException,
                OSError,
                RuntimeError,
                ValueError,
                KeyError,
                TypeError,
                rasterio.errors.RasterioError,
            ) as exc:
                logger.warning("Failed to read remote COG header for '%s': %s", code, exc)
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

                def _run_cog_dl() -> None:
                    out_fn, vrt_fn = ogr_gdal.cog_dl(
                        md_urls,
                        str(tmp_tif),
                        overview=-1,
                        warp_kwargs=warp_kwargs,
                        unit_conversion="none",
                    )
                    ogr_gdal.unlink_vsimems(vrt_fn)
                    Path(out_fn).replace(tif_path)

                try:
                    _retry_operation(
                        _run_cog_dl,
                        f"ogr_gdal.cog_dl({code}, {len(md_urls)} bands)",
                        max_retries=self.http_max_retries,
                        backoff_factor=self.http_backoff_factor,
                    )
                except (
                    requests.RequestException,
                    OSError,
                    RuntimeError,
                    ValueError,
                    KeyError,
                    TypeError,
                    rasterio.errors.RasterioError,
                ) as exc:
                    logger.warning("Failed while downloading/clipping WaPOR v3 COG rasters for '%s': %s", code, exc)
                    raise WaPORDataError(
                        f"Failed while downloading/clipping WaPOR v3 COG rasters for '{code}': {exc}"
                    ) from exc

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
            tmp_meta = meta_path.with_suffix(".tmp")
            tmp_meta.write_text(json.dumps(meta_obj, indent=2), encoding="utf-8")
            tmp_meta.replace(meta_path)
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
        include_validation: bool = True,
        *,
        force_refresh: bool = False,
        allow_file_paths: bool | None = None,
    ) -> dict[str, Any]:
        """Download (or load cached) WaPOR v3 data, apply scaling & nodata mask, and return a spatial time series."""
        norm_stat = stat.strip().lower() if isinstance(stat, str) else ""
        if norm_stat not in VALID_STATS:
            raise WaPORValidationError(
                f"Invalid statistic '{stat}'. Choose one of: {', '.join(VALID_STATS)}."
            )

        var_meta = parse_variable_code(variable)
        start_iso, end_iso = validate_period(start, end)
        region_info = self._resolve_region(
            region, var_meta["level"], l3_region=l3_region, allow_file_paths=allow_file_paths
        )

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
            force_refresh=force_refresh,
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

        scale_disp = computed["scale_factor_applied"]
        offset_disp = computed["offset_applied"]
        raw_formula = f"{var_meta['code']} (raw_pixel * {scale_disp} + {offset_disp})"
        out_formula = (
            f"({raw_formula}) * number_of_days"
            if convert_dekad_to_total
            else raw_formula
        )

        result: dict[str, Any] = {
            "variable": var_meta["code"],
            "long_name": var_meta["long_name"],
            "data_source": "FAO WaPOR v3 (raw catalog raster via FAO GISMGR 2.0)",
            "is_derived": bool(convert_dekad_to_total),
            "source_variables": [var_meta["code"]],
            "formula": out_formula,
            "statistic": norm_stat,
            "unit": out_unit,
            "value_type": out_value_type,
            "unit_note": out_unit_note,
            "requested_period": {"start": start_iso, "end": end_iso},
            "actual_period": {"start": actual_start, "end": actual_end},
            "n_timesteps": len(series),
            "region": {
                "bbox_wgs84": region_info["bbox_wgs84"],
                "centroid_lon": region_info["centroid_lon"],
                "centroid_lat": region_info["centroid_lat"],
                "area_km2": region_info["area_km2"],
                "area_ha": region_info["area_ha"],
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
        if include_validation:
            from validation_module import build_compact_validation_context

            result["validation_context"] = build_compact_validation_context(
                region=region_info["bbox_wgs84"], variable=var_meta["code"]
            )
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
        include_validation: bool = True,
        *,
        force_refresh: bool = False,
        allow_file_paths: bool | None = None,
    ) -> dict[str, Any]:
        """Compute scaled, nodata-masked mean, min, max, and valid-pixel count over an area and period."""
        var_meta = parse_variable_code(variable)
        start_iso, end_iso = validate_period(start, end)
        region_info = self._resolve_region(
            region, var_meta["level"], l3_region=l3_region, allow_file_paths=allow_file_paths
        )

        fetched = self._fetch_or_load_raster(
            region_info=region_info,
            var_meta=var_meta,
            start=start_iso,
            end=end_iso,
            force_refresh=force_refresh,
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
                    "is_derived": True,
                    "source_variables": [var_meta["code"]],
                    "formula": f"sum(spatial_mean({var_meta['code']}) * number_of_days)",
                    "total_days_covered": weighted_days,
                    "explanation": (
                        f"Derived from raw {var_meta['code']}: sum of (spatial_mean_rate * number_of_days) across the "
                        f"{len(bands)} timestep(s) ({weighted_days} calendar days), giving accumulated {base_qty} "
                        f"distinct from the native {var_meta['unit']} rate."
                    ),
                }
            elif var_meta["unit"].endswith(("/month", "/year")):
                base_qty = var_meta["unit"].rsplit("/", 1)[0]
                cumulative_info = {
                    "value": round(cumulative_sum, 6),
                    "unit": base_qty,
                    "is_derived": True,
                    "source_variables": [var_meta["code"]],
                    "formula": f"sum(spatial_mean({var_meta['code']}))",
                    "total_days_covered": weighted_days,
                    "explanation": (
                        f"Derived from raw {var_meta['code']}: sum of spatial mean totals across the {len(bands)} "
                        f"timestep(s), giving total accumulated {base_qty} over the actual period."
                    ),
                }
            elif var_meta["variable_stem"] == "TBP":
                cumulative_info = {
                    "value": round(cumulative_sum, 6),
                    "unit": var_meta["unit"],
                    "is_derived": True,
                    "source_variables": [var_meta["code"]],
                    "formula": f"sum(spatial_mean({var_meta['code']}))",
                    "total_days_covered": weighted_days,
                    "explanation": (
                        f"Derived from raw {var_meta['code']}: sum of annual spatial mean biomass totals across the "
                        f"{len(bands)} timestep(s), giving total accumulated {var_meta['unit']} over the actual period."
                    ),
                }
            else:
                cumulative_info = None

        scale_disp = computed["scale_factor_applied"]
        offset_disp = computed["offset_applied"]
        result: dict[str, Any] = {
            "variable": var_meta["code"],
            "long_name": var_meta["long_name"],
            "data_source": "FAO WaPOR v3 (raw catalog raster via FAO GISMGR 2.0)",
            "is_derived": False,
            "source_variables": [var_meta["code"]],
            "formula": f"{var_meta['code']} (raw_pixel * {scale_disp} + {offset_disp})",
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
                "centroid_lon": region_info["centroid_lon"],
                "centroid_lat": region_info["centroid_lat"],
                "area_km2": region_info["area_km2"],
                "area_ha": region_info["area_ha"],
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
        if include_validation:
            from validation_module import build_compact_validation_context

            result["validation_context"] = build_compact_validation_context(
                region=region_info["bbox_wgs84"], variable=var_meta["code"]
            )
        return result

    # ------------------------------------------------------------------
    # Tool 6: manage_cache (with confirmation guard on clear)
    # ------------------------------------------------------------------
    def manage_cache(self, action: str = "status", *, confirm: bool = True) -> dict[str, Any]:
        """Inspect or clear cached WaPOR v3 raster subsets in ``cache/``."""
        norm_action = action.strip().lower() if isinstance(action, str) else ""
        if norm_action not in ("status", "list", "clear"):
            raise WaPORValidationError(
                f"Invalid cache action '{action}'. Choose 'status', 'list', or 'clear'."
            )

        tif_files = sorted(self.cache_dir.glob("*.tif"))
        meta_files = sorted(self.cache_dir.glob("*.meta.json"))

        if norm_action == "clear":
            allow_env = os.environ.get("WAPOR_ALLOW_CACHE_CLEAR", "").strip() == "1"
            if not confirm and not allow_env:
                raise WaPORValidationError(
                    "Clearing the raster cache requires explicit confirmation. "
                    "Pass confirm=True (or set environment variable WAPOR_ALLOW_CACHE_CLEAR=1) to delete cached files."
                )
            lock_file = self.cache_dir / "_clear.lock"
            removed_files = 0
            freed_bytes = 0
            with _acquire_cache_lock(lock_file):
                for fp in [*tif_files, *meta_files]:
                    try:
                        freed_bytes += fp.stat().st_size
                        fp.unlink()
                        removed_files += 1
                    except OSError as exc:
                        logger.warning("Could not remove cached file %s: %s", fp, exc)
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
            except (OSError, json.JSONDecodeError, KeyError) as exc:
                logger.warning("Skipping unreadable cache metadata file %s: %s", mf, exc)
                continue

        raw_tif_files = [fp for fp in tif_files if not fp.name.startswith("CUSTOM_")]
        payload: dict[str, Any] = {
            "action": norm_action,
            "cache_dir": str(self.cache_dir),
            "cached_datasets": len(raw_tif_files),
            "derived_rasters": len(tif_files) - len(raw_tif_files),
            "total_size_mb": round(total_bytes / (1024 * 1024), 3),
        }
        if norm_action == "list":
            payload["entries"] = entries
        else:
            payload["recent_entries"] = entries[-10:]
        return payload

    # ------------------------------------------------------------------
    # Live WaPOR v2 & v3 Catalog Discovery & Area Recommendation
    # ------------------------------------------------------------------
    def _query_live_workspace_catalog(self, workspace: str = "WAPOR-3", force_refresh: bool = False) -> dict[str, Any]:
        """Query live FAO GISMGR 2.0 workspace mapsets/mosaicsets with disk TTL caching."""
        ws = workspace.strip().upper()
        base_url = GISMGR_WAPOR3_BASE if ws == "WAPOR-3" else GISMGR_WAPOR2_BASE
        cache_file = self.catalog_cache_dir / f"workspace_{ws}.json"
        lock_file = self.catalog_cache_dir / f"workspace_{ws}.lock"

        if not force_refresh and self._is_catalog_file_fresh(cache_file):
            try:
                return json.loads(cache_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("Corrupted workspace cache %s: %s", cache_file, exc)

        items: list[dict[str, Any]] = []
        live_succeeded = False
        for endpoint in ("mapsets", "mosaicsets"):
            url = f"{base_url}/{endpoint}?limit=200"
            try:
                resp = self._http.get(url, timeout=self.http_timeout)
                if resp.status_code == 200:
                    body = resp.json().get("response") or {}
                    for it in body.get("items") or []:
                        items.append(
                            {
                                "code": it.get("code"),
                                "caption": it.get("caption"),
                                "endpoint": endpoint,
                            }
                        )
                    live_succeeded = True
            except requests.RequestException as exc:
                logger.warning("Live catalog query to %s failed: %s", url, exc)

        payload = {
            "workspace": ws,
            "catalog_url": base_url,
            "live_queried": live_succeeded,
            "queried_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "item_count": len(items),
            "items": items,
        }
        if live_succeeded and items:
            with _acquire_cache_lock(lock_file):
                tmp = cache_file.with_suffix(".tmp")
                tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                tmp.replace(cache_file)
        elif cache_file.is_file():
            try:
                return json.loads(cache_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("Could not read fallback workspace cache %s: %s", cache_file, exc)
        return payload

    def recommend_for_area(
        self,
        region: list[float] | str | dict[str, Any],
        start: str | None = None,
        end: str | None = None,
        *,
        allow_file_paths: bool | None = None,
    ) -> dict[str, Any]:
        """Detect live WaPOR v2 & v3 and L1/L2/L3 coverage for an area + period and recommend the optimal choice."""
        # Resolve geometry at broadest cap (L1) first
        reg_l1 = self._resolve_region(region, "L1", allow_file_paths=allow_file_paths)
        geom: Polygon | MultiPolygon = reg_l1["geometry"]
        area_km2 = float(reg_l1["area_km2"])
        area_ha = float(reg_l1["area_ha"])
        centroid_lon = float(reg_l1["centroid_lon"])
        centroid_lat = float(reg_l1["centroid_lat"])

        # Check L2 & L3 spatial eligibility
        in_l2_footprint = bool(_L2_COVERAGE_GEOM.intersects(geom))
        l2_eligible = in_l2_footprint and (area_km2 <= AREA_CAPS_KM2["L2"])

        l3_matches: list[dict[str, Any]] = []
        for entry in self._load_l3_regions_catalog():
            if box(*entry["bbox_wgs84"]).intersects(geom):
                l3_matches.append(entry)
        l3_eligible = bool(l3_matches) and (area_km2 <= AREA_CAPS_KM2["L3"])

        # Determine human-readable geographic location / country / scheme description
        if l3_matches:
            location_label = ", ".join(f"{r['caption']} (L3: {r['code']})" for r in l3_matches)
        elif in_l2_footprint:
            location_label = f"Africa / Near East Continental Footprint ({centroid_lon:.3f}°E, {centroid_lat:.3f}°N)"
        else:
            location_label = f"Global Level-1 Region ({centroid_lon:.3f}°E, {centroid_lat:.3f}°N)"

        # Evaluate requested date range against WaPOR v2 (2009-2023) vs WaPOR v3 (2018-present)
        parsed_start = _parse_iso_date(start, "start date") if (start is not None and str(start).strip()) else None
        parsed_end = _parse_iso_date(end, "end date") if (end is not None and str(end).strip()) else None
        if parsed_start is not None and parsed_end is not None and parsed_end < parsed_start:
            raise WaPORValidationError(
                f"End date ({parsed_end.isoformat()}) is before start date ({parsed_start.isoformat()}). "
                "Please provide start <= end."
            )
        req_end_dt = parsed_end if parsed_end is not None else datetime.now(timezone.utc).date()
        req_start_dt = (
            parsed_start
            if parsed_start is not None
            else (min(WAPOR2_MIN_DATE, req_end_dt) if req_end_dt < WAPOR3_MIN_DATE else date(2018, 1, 1))
        )

        v3_catalog = self._query_live_workspace_catalog("WAPOR-3")
        v2_catalog = self._query_live_workspace_catalog("WAPOR-2")

        v3_covers_dates = req_end_dt >= WAPOR3_MIN_DATE
        v2_covers_dates = (req_start_dt <= WAPOR2_MAX_DATE) and in_l2_footprint

        versions_detected = {
            "v3": {
                "workspace": "WAPOR-3",
                "catalog_url": GISMGR_WAPOR3_BASE,
                "live_catalog_verified": v3_catalog["live_queried"],
                "temporal_range": "2018-01-01 to present (actively updated every dekad)",
                "covers_area": True,
                "covers_requested_period": v3_covers_dates,
                "levels_covering_area": (
                    (["L3"] if l3_eligible else [])
                    + (["L2"] if l2_eligible else [])
                    + ["L1"]
                ),
            },
            "v2": {
                "workspace": "WAPOR-2",
                "catalog_url": GISMGR_WAPOR2_BASE,
                "live_catalog_verified": v2_catalog["live_queried"],
                "temporal_range": "2009-01-01 to 2023-12-31 (legacy archive; discontinued after 2023)",
                "covers_area": in_l2_footprint,
                "covers_requested_period": v2_covers_dates,
                "levels_covering_area": (["L2", "L1"] if in_l2_footprint else []),
            },
        }

        if req_end_dt < WAPOR3_MIN_DATE and in_l2_footprint:
            recommended_version = "WaPOR v2 (2009–2023 Legacy Archive)"
            version_reason = (
                f"Your requested period ({req_start_dt} to {req_end_dt}) is entirely prior to 2018-01-01. "
                "WaPOR v3 starts in January 2018, so pre-2018 historical baselines in Africa/Near East require WaPOR v2."
            )
        else:
            recommended_version = "WaPOR v3 (2018–Present, FAO GISMGR 2.0)"
            version_reason = (
                "WaPOR v3 is FAO's current, actively maintained release with improved ETLook energy-balance "
                "partitioning, Global L1 (~300 m) coverage, Africa/Near East L2 (~100 m), and 37 L3 (20 m) irrigated areas."
                + (
                    " Note: WaPOR v2 only covered 2009–2023 in Africa/Near East."
                    if req_start_dt < WAPOR3_MIN_DATE
                    else ""
                )
            )

        # Estimate pixel counts inside polygon at each resolution
        est_px = {
            "L3": max(1, int(round(area_km2 * 2500.0))) if l3_eligible else 0,
            "L2": max(1, int(round(area_km2 * 100.0))) if l2_eligible else 0,
            "L1": max(1, int(round(area_km2 * 11.11))),
        }

        if l3_eligible and area_km2 <= 250.0:
            rec_level = "L3"
            level_reason = (
                f"Study area ({area_ha:,.1f} ha / {area_km2:,.3f} km²) intersects WaPOR v3 Level-3 region "
                f"'{l3_matches[0]['code']}' ({l3_matches[0]['caption']}, {l3_matches[0]['pixel_size_m']:g} m in "
                f"{l3_matches[0]['epsg']}). At 20 m resolution (~0.04 ha/pixel), your polygon contains ~{est_px['L3']:,} "
                "pixels — ideal for 30 m inward edge buffering, field uniformity (CU, DU_lq, CV), and weak-zone detection."
            )
        elif l2_eligible:
            rec_level = "L2"
            level_reason = (
                f"Study area ({area_ha:,.1f} ha / {area_km2:,.3f} km²) is covered by WaPOR v3 Level-2 (~100 m, ~1 ha/pixel), "
                f"yielding ~{est_px['L2']:,} pixels."
                + (
                    " (Outside the 37 Level-3 20 m scheme footprints.)"
                    if not l3_matches
                    else f" (Exceeds 250 km² field-scale threshold or 2,500 km² L3 cap.)"
                )
            )
        else:
            rec_level = "L1"
            level_reason = (
                f"Study area ({area_ha:,.1f} ha / {area_km2:,.3f} km²) is covered by Global Level-1 (~300 m, ~9 ha/pixel), "
                f"yielding ~{est_px['L1']:,} pixels."
            )

        # Direct variables available for the covering levels
        covering_levels = versions_detected["v3"]["levels_covering_area"]
        direct_variables: list[dict[str, Any]] = []
        for code in sorted(WAPOR3_VARS.keys()):
            m = parse_variable_code(code)
            if m["level"] in covering_levels:
                direct_variables.append(
                    {
                        "variable": m["code"],
                        "stem": m["variable_stem"],
                        "long_name": m["long_name"],
                        "level": m["level"],
                        "frequency_code": m["frequency_code"],
                        "frequency": m["frequency"],
                        "unit": m["unit"],
                        "scale_factor": m["scale_factor"],
                        "nominal_resolution": m["nominal_resolution"],
                        "archive_start": "2018-01-01",
                    }
                )

        return {
            "study_area": {
                "area_km2": area_km2,
                "area_ha": area_ha,
                "centroid_lon": centroid_lon,
                "centroid_lat": centroid_lat,
                "bbox_wgs84": reg_l1["bbox_wgs84"],
                "location_context": location_label,
                "overlapping_l3_regions": l3_matches,
                "in_l2_footprint": in_l2_footprint,
            },
            "versions_detected": versions_detected,
            "recommendation": {
                "recommended_version": recommended_version,
                "version_rationale": version_reason,
                "recommended_level": rec_level,
                "level_rationale": level_reason,
                "estimated_pixels_by_level": est_px,
                "known_limits": [
                    f"Per-call area caps: L3 = {AREA_CAPS_KM2['L3']:,.0f} km², L2 = {AREA_CAPS_KM2['L2']:,.0f} km², L1 = {AREA_CAPS_KM2['L1']:,.0f} km².",
                    f"Per-call timestep cap: {MAX_TIMESTEPS} rasters.",
                    "Climate variables (RET and PCP) are published at Global Level 1 (L1-RET-*, L1-PCP-*) and are automatically co-registered when paired with L2/L3 ET layers.",
                    f"FAO reprocesses recent dekads over ~{self.reprocessing_window_days} days (~6 dekads); cached recent rasters automatically refresh after {self.recent_raster_ttl_hours:g}h.",
                ],
            },
            "direct_variables_count": len(direct_variables),
            "direct_variables": direct_variables,
        }
