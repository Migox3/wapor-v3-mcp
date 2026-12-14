"""Spatial weak-point, persistence, transpiration-fraction, and uniformity analysis
on cached FAO WaPOR v3 GeoTIFFs for any study-area polygon.

Capabilities exposed:
  1. Per-pixel spatial z-scores for a single dekad (`compute_dekad_zscores`, `get_dekad_zscores`).
  2. Edge exclusion by a caller-supplied inward buffer in meters (`compute_inward_buffer_mask`).
  3. Connected weak-point zones with exact area in hectares (`extract_connected_zones`).
  4. Temporal persistence across consecutive calendar dekads (`analyze_persistence`,
     `analyze_stack_persistence`).
  5. Transpiration fraction (`T / AETI`) and spatial uniformity (`CU`, `DU_lq`, `CV`)
     (`compute_transpiration_fraction`, `build_transpiration_fraction_stack`, `compute_uniformity`).

Reporting contract:
  Anomaly outputs strictly report ONLY:
    - WHERE (projected & WGS84 coordinates, bounding boxes, and grid indices),
    - WHEN (dekad start/end dates, day count, and consecutive dekad sequences),
    - HOW LARGE (area in hectares, pixel count, indicator values, and z-scores),
    - WHICH INDICATOR (exact variable/indicator code and physical unit).
  No agronomic, mechanical, or environmental causes are inferred or named.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import date
import json
import math
import os
from pathlib import Path
import sys
import tomllib
from typing import Any, Sequence

# ---------------------------------------------------------------------------
# 1. Bootstrap Conda GDAL / PROJ paths on Windows before importing rasterio
# ---------------------------------------------------------------------------


def _configure_conda_gdal_env() -> None:
    """Ensure Conda GDAL/PROJ data directories are discoverable without `conda activate`."""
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


_configure_conda_gdal_env()

import geopandas as gpd  # noqa: E402
import numpy as np  # noqa: E402
from pyproj import CRS, Geod, Transformer  # noqa: E402
import rasterio  # noqa: E402
from rasterio.features import geometry_mask  # noqa: E402
from rasterio.transform import Affine  # noqa: E402
import shapely  # noqa: E402
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon, box, mapping, shape  # noqa: E402
from shapely.ops import unary_union  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "weakpoints_config.toml"
DEFAULT_CACHE_DIR = REPO_ROOT / "cache"

_WGS84_GEOD = Geod(ellps="WGS84")

# Verified WaPOR v3 catalog scale factors and native units (grounded in WAPOR3_VARS / GISMGR 2.0)
_STEM_SCALE_FACTORS: dict[str, float] = {
    "AETI": 0.1,
    "E": 0.1,
    "T": 0.1,
    "I": 0.1,
    "PCP": 0.1,
    "RET": 0.1,
    "NPP": 0.001,
    "GBWP": 0.001,
    "NBWP": 0.001,
    "RSM": 0.001,
    "TBP": 1.0,
    "QUAL-NDVI": 1.0,
    "QUAL-LST": 1.0,
}

_STEM_DEKADAL_UNITS: dict[str, str] = {
    "AETI": "mm/day",
    "E": "mm/day",
    "T": "mm/day",
    "I": "mm/day",
    "PCP": "mm/day",
    "RET": "mm/day",
    "NPP": "gC/m²/day",
    "RSM": "%",
    "QUAL-NDVI": "d",
    "QUAL-LST": "d",
}


# ---------------------------------------------------------------------------
# 2. Single-File Threshold Configuration Loader
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WeakpointsConfig:
    """Immutable threshold configuration loaded from `weakpoints_config.toml`."""

    default_inward_buffer_m: float
    all_touched: bool
    weak_z_threshold: float
    z_ddof: int
    min_valid_pixels: int
    min_spatial_std: float
    connectivity: int
    min_zone_area_ha: float
    min_consecutive_dekads: int
    max_gap_days_between_consecutive_dekads: int
    min_aeti_for_t_fraction_mm_day: float
    clip_t_fraction_min: float
    clip_t_fraction_max: float
    min_mean_for_uniformity: float
    low_quarter_fraction: float
    min_christiansen_cu_pct: float
    min_low_quarter_du_pct: float
    max_spatial_cv: float
    establishment_end_fraction: float = 0.20
    development_end_fraction: float = 0.45
    peak_end_fraction: float = 0.80
    establishment_expected_max_t_frac: float = 0.40
    development_expected_min_t_frac: float = 0.35
    peak_expected_min_t_frac: float = 0.70
    senescence_expected_max_t_frac: float = 0.75
    min_dekads_for_growth_stages: int = 4
    min_season_days_for_growth_stages: int = 40
    magic_relative_tolerance_pct: float = 22.0
    magic_min_abs_tolerance: float = 0.35
    magic_max_area_ha: float = 2500.0
    magic_min_pixels: int = 3


def load_config(config_path: str | Path | None = None) -> WeakpointsConfig:
    """Load and validate all weak-point detection thresholds from the TOML config file."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Weakpoints configuration file not found: {path}")

    with path.open("rb") as fh:
        raw = tomllib.load(fh)

    edge = raw["edge_exclusion"]
    zcfg = raw["z_scores"]
    zones = raw["connected_zones"]
    pers = raw["persistence"]
    tu = raw["transpiration_and_uniformity"]
    gs = raw.get("growth_stages") or {}
    ms = raw.get("magic_selection") or {}

    cfg = WeakpointsConfig(
        default_inward_buffer_m=float(edge["default_inward_buffer_m"]),
        all_touched=bool(edge["all_touched"]),
        weak_z_threshold=float(zcfg["weak_z_threshold"]),
        z_ddof=int(zcfg["z_ddof"]),
        min_valid_pixels=int(zcfg["min_valid_pixels"]),
        min_spatial_std=float(zcfg["min_spatial_std"]),
        connectivity=int(zones["connectivity"]),
        min_zone_area_ha=float(zones["min_zone_area_ha"]),
        min_consecutive_dekads=int(pers["min_consecutive_dekads"]),
        max_gap_days_between_consecutive_dekads=int(pers["max_gap_days_between_consecutive_dekads"]),
        min_aeti_for_t_fraction_mm_day=float(tu["min_aeti_for_t_fraction_mm_day"]),
        clip_t_fraction_min=float(tu["clip_t_fraction_min"]),
        clip_t_fraction_max=float(tu["clip_t_fraction_max"]),
        min_mean_for_uniformity=float(tu["min_mean_for_uniformity"]),
        low_quarter_fraction=float(tu["low_quarter_fraction"]),
        min_christiansen_cu_pct=float(tu["min_christiansen_cu_pct"]),
        min_low_quarter_du_pct=float(tu["min_low_quarter_du_pct"]),
        max_spatial_cv=float(tu["max_spatial_cv"]),
        establishment_end_fraction=float(gs.get("establishment_end_fraction", 0.20)),
        development_end_fraction=float(gs.get("development_end_fraction", 0.45)),
        peak_end_fraction=float(gs.get("peak_end_fraction", 0.80)),
        establishment_expected_max_t_frac=float(gs.get("establishment_expected_max_t_frac", 0.40)),
        development_expected_min_t_frac=float(gs.get("development_expected_min_t_frac", 0.35)),
        peak_expected_min_t_frac=float(gs.get("peak_expected_min_t_frac", 0.70)),
        senescence_expected_max_t_frac=float(gs.get("senescence_expected_max_t_frac", 0.75)),
        min_dekads_for_growth_stages=int(gs.get("min_dekads_for_growth_stages", 4)),
        min_season_days_for_growth_stages=int(gs.get("min_season_days_for_growth_stages", 40)),
        magic_relative_tolerance_pct=float(ms.get("relative_tolerance_pct", 22.0)),
        magic_min_abs_tolerance=float(ms.get("min_abs_tolerance", 0.35)),
        magic_max_area_ha=float(ms.get("max_magic_area_ha", 2500.0)),
        magic_min_pixels=int(ms.get("min_magic_pixels", 3)),
    )

    if cfg.default_inward_buffer_m < 0.0:
        raise ValueError("default_inward_buffer_m must be >= 0.0.")
    if cfg.connectivity not in (4, 8):
        raise ValueError(f"connectivity must be 4 or 8, got {cfg.connectivity}.")
    if cfg.min_valid_pixels < 2:
        raise ValueError("min_valid_pixels must be >= 2.")
    if cfg.min_zone_area_ha < 0.0:
        raise ValueError("min_zone_area_ha must be >= 0.0.")
    if cfg.min_consecutive_dekads < 1:
        raise ValueError("min_consecutive_dekads must be >= 1.")
    if cfg.max_gap_days_between_consecutive_dekads < 1:
        raise ValueError("max_gap_days_between_consecutive_dekads must be >= 1.")
    if not (0.0 < cfg.low_quarter_fraction <= 1.0):
        raise ValueError("low_quarter_fraction must be in (0.0, 1.0].")
    if cfg.clip_t_fraction_min > cfg.clip_t_fraction_max:
        raise ValueError("clip_t_fraction_min must be <= clip_t_fraction_max.")
    if not (0.0 < cfg.establishment_end_fraction < cfg.development_end_fraction < cfg.peak_end_fraction < 1.0):
        raise ValueError("Growth stage end fractions must satisfy 0 < establishment < development < peak < 1.")

    return cfg


# ---------------------------------------------------------------------------
# 3. Cached GeoTIFF Discovery, Nodata Masking, and Scaling
# ---------------------------------------------------------------------------


@dataclass
class CachedRasterStack:
    """Scaled, nodata-masked multi-band raster stack loaded from `cache/`."""

    variable: str
    unit: str
    data: np.ndarray  # float64 array of shape (n_bands, height, width), NaN on nodata
    bands: list[dict[str, Any]]
    transform: Affine
    crs: str
    pixel_area_grid_ha: np.ndarray  # float64 array of shape (height, width)
    nominal_pixel_area_ha: float
    tif_path: Path | None
    cache_key: str | None
    l3_region_used: str | None
    download_date: str | None


def _expected_scale_and_unit(variable: str) -> tuple[float, str]:
    """Return verified WaPOR v3 `(scale_factor, unit)` for a variable code."""
    code = variable.strip().upper()
    parts = code.split("-")
    if len(parts) < 3:
        raise ValueError(f"Invalid WaPOR variable code '{variable}'.")
    freq = parts[-1]
    stem = "-".join(parts[1:-1])
    if stem not in _STEM_SCALE_FACTORS:
        raise ValueError(f"Unsupported WaPOR variable stem '{stem}' in '{variable}'.")
    scale = _STEM_SCALE_FACTORS[stem]

    if freq == "D" and stem in _STEM_DEKADAL_UNITS:
        unit = _STEM_DEKADAL_UNITS[stem]
    elif freq == "E" and stem in ("PCP", "RET"):
        unit = "mm/day"
    elif freq == "M" and stem in ("AETI", "E", "T", "I", "PCP", "RET"):
        unit = "mm/month"
    elif freq == "M" and stem == "NPP":
        unit = "gC/m²/month"
    elif freq == "A" and stem in ("AETI", "E", "T", "I", "PCP", "RET"):
        unit = "mm/year"
    elif freq == "A" and stem == "TBP":
        unit = "kg/ha"
    elif freq == "A" and stem in ("GBWP", "NBWP"):
        unit = "kg/m³"
    else:
        unit = _STEM_DEKADAL_UNITS.get(stem, "")
    return scale, unit


def load_polygon_wgs84(
    polygon_path: str | Path | None = None,
    geometry: Polygon | MultiPolygon | None = None,
) -> Polygon | MultiPolygon:
    """Load a 2D study-area Polygon/MultiPolygon in WGS84 (`EPSG:4326`)."""
    if geometry is not None:
        geom = geometry
    else:
        if polygon_path is None:
            raise ValueError("Either `geometry` or `polygon_path` must be provided.")
        fpath = Path(polygon_path)
        if not fpath.is_file():
            raise FileNotFoundError(f"Study-area GeoJSON file not found: {fpath}")
        gdf = gpd.read_file(fpath)
        if gdf.empty:
            raise ValueError(f"Study-area vector file '{fpath}' contains no features.")
        if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
            gdf = gdf.to_crs(epsg=4326)
        gdf = gdf.force_2d()
        geom = unary_union(gdf.geometry.values)

    if geom.is_empty:
        raise ValueError("Study-area geometry is empty.")
    if not geom.is_valid:
        geom = geom.buffer(0)
    if isinstance(geom, GeometryCollection):
        polys = [g for g in geom.geoms if isinstance(g, (Polygon, MultiPolygon)) and not g.is_empty]
        if not polys:
            raise ValueError("Study-area geometry contains no valid polygons.")
        geom = unary_union(polys)
    if not isinstance(geom, (Polygon, MultiPolygon)):
        raise ValueError(f"Study-area geometry must be Polygon or MultiPolygon, got {geom.geom_type}.")
    return geom


def compute_pixel_area_grid_ha(
    transform: Affine,
    shape_hw: tuple[int, int],
    crs: str | CRS,
) -> tuple[np.ndarray, float]:
    """Compute exact per-pixel area in hectares (`1 ha = 10,000 m²`) for projected or geographic grids."""
    height, width = shape_hw
    crs_obj = CRS.from_user_input(crs)
    if crs_obj.is_projected:
        det_units2 = abs(float(transform.a) * float(transform.e) - float(transform.b) * float(transform.d))
        fx = float(crs_obj.axis_info[0].unit_conversion_factor)
        fy = float(crs_obj.axis_info[1].unit_conversion_factor)
        area_ha = (det_units2 * fx * fy) / 10_000.0
        grid = np.full((height, width), area_ha, dtype=np.float64)
        return grid, float(area_ha)

    # Geographic CRS (e.g. EPSG:4326): compute exact WGS84 ellipsoidal area
    if abs(float(transform.b)) < 1e-15 and abs(float(transform.d)) < 1e-15:
        row_areas_ha = np.empty(height, dtype=np.float64)
        lon0 = float(transform.c)
        lon1 = lon0 + float(transform.a)
        for r in range(height):
            lat0 = float(transform.f) + r * float(transform.e)
            lat1 = float(transform.f) + (r + 1) * float(transform.e)
            poly = box(min(lon0, lon1), min(lat0, lat1), max(lon0, lon1), max(lat0, lat1))
            area_m2, _ = _WGS84_GEOD.geometry_area_perimeter(poly)
            row_areas_ha[r] = abs(float(area_m2)) / 10_000.0
        grid = np.repeat(row_areas_ha[:, np.newaxis], width, axis=1)
        return grid, float(np.mean(row_areas_ha))

    grid = np.empty((height, width), dtype=np.float64)
    for r in range(height):
        for c in range(width):
            corners = [
                transform * (c, r),
                transform * (c + 1, r),
                transform * (c + 1, r + 1),
                transform * (c, r + 1),
            ]
            area_m2, _ = _WGS84_GEOD.geometry_area_perimeter(Polygon(corners))
            grid[r, c] = abs(float(area_m2)) / 10_000.0
    return grid, float(np.mean(grid))


def load_cached_raster_stack(
    variable: str,
    *,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    polygon_path: str | Path | None = None,
    geometry: Polygon | MultiPolygon | None = None,
    start: str | None = None,
    end: str | None = None,
) -> CachedRasterStack:
    """Locate and load the cached GeoTIFF stack for `variable` covering the caller's study polygon.

    Masks per-band `nodata` (e.g. `-9999.0` on Int16 or `255.0` on Byte) BEFORE applying the
    verified WaPOR v3 scale factor and offset. Does not perform any network I/O.
    """
    code = variable.strip().upper()
    expected_scale, default_unit = _expected_scale_and_unit(code)
    cache_root = Path(cache_dir)
    if not cache_root.is_dir():
        raise FileNotFoundError(f"Cache directory does not exist: {cache_root}")

    geom_wgs84 = load_polygon_wgs84(polygon_path=polygon_path, geometry=geometry)
    target_bbox = [round(x, 6) for x in geom_wgs84.bounds]

    start_dt = date.fromisoformat(start) if start else None
    end_dt = date.fromisoformat(end) if end else None
    if start_dt and end_dt and end_dt < start_dt:
        raise ValueError(f"End date ({end}) is before start date ({start}).")

    candidates: list[tuple[tuple[int, int, str], Path, dict[str, Any]]] = []
    for meta_path in sorted(cache_root.glob("*.meta.json")):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if str(meta.get("variable", "")).upper() != code:
            continue

        cache_key = meta.get("cache_key") or meta_path.name[: -len(".meta.json")]
        tif_path = cache_root / f"{cache_key}.tif"
        if not tif_path.is_file():
            continue

        meta_bbox = meta.get("bbox_wgs84")
        exact_bbox_match = 0
        if isinstance(meta_bbox, list) and len(meta_bbox) == 4:
            if all(abs(float(a) - float(b)) <= 1e-4 for a, b in zip(meta_bbox, target_bbox)):
                exact_bbox_match = 1
            elif not box(*[float(v) for v in meta_bbox]).intersects(geom_wgs84):
                continue

        bands_meta = meta.get("bands") or []
        if not bands_meta:
            continue

        matching_bands = 0
        for b in bands_meta:
            b_start = date.fromisoformat(b["start_date"])
            b_end = date.fromisoformat(b["end_date"])
            if start_dt and b_end < start_dt:
                continue
            if end_dt and b_start > end_dt:
                continue
            matching_bands += 1

        if matching_bands == 0:
            continue

        dl_date = str(meta.get("download_date") or "")
        score = (exact_bbox_match, matching_bands, dl_date)
        candidates.append((score, tif_path, meta))

    if not candidates:
        raise FileNotFoundError(
            f"No cached GeoTIFF found in '{cache_root}' for variable '{code}' overlapping the target polygon"
            + (f" and period {start}..{end}" if (start or end) else "")
            + "."
        )

    candidates.sort(key=lambda item: item[0], reverse=True)
    _, selected_tif, selected_meta = candidates[0]

    with rasterio.open(selected_tif) as src:
        crs_str = str(src.crs) if src.crs else "EPSG:4326"
        transform = src.transform
        height, width = src.height, src.width

        # Verify raster footprint intersects polygon in raster CRS
        if src.crs is not None and src.crs.to_epsg() != 4326:
            geom_raster = gpd.GeoSeries([geom_wgs84], crs="EPSG:4326").to_crs(src.crs).iloc[0]
        else:
            geom_raster = geom_wgs84
        if not box(*src.bounds).intersects(geom_raster):
            raise FileNotFoundError(
                f"Cached GeoTIFF '{selected_tif.name}' does not overlap the target study polygon."
            )

        selected_bands: list[dict[str, Any]] = []
        scaled_layers: list[np.ndarray] = []

        for b_idx, b_info in enumerate(selected_meta["bands"], start=1):
            b_start = date.fromisoformat(b_info["start_date"])
            b_end = date.fromisoformat(b_info["end_date"])
            if start_dt and b_end < start_dt:
                continue
            if end_dt and b_start > end_dt:
                continue

            raw = src.read(b_idx).astype(np.float64)
            raw_nodata = src.nodatavals[b_idx - 1]
            nodata_val = float(raw_nodata) if raw_nodata is not None else -9999.0

            raw_scale = src.scales[b_idx - 1] if src.scales else None
            if raw_scale is None or (float(raw_scale) == 1.0 and expected_scale != 1.0):
                scale_val = expected_scale
            else:
                scale_val = float(raw_scale)

            raw_offset = src.offsets[b_idx - 1] if src.offsets else 0.0
            offset_val = float(raw_offset) if raw_offset is not None else 0.0

            valid = np.isfinite(raw) & (raw != nodata_val)
            scaled = np.full((height, width), np.nan, dtype=np.float64)
            scaled[valid] = raw[valid] * scale_val + offset_val

            scaled_layers.append(scaled)
            selected_bands.append(
                {
                    "band_index_in_tif": b_idx,
                    "start_date": str(b_info["start_date"]),
                    "end_date": str(b_info["end_date"]),
                    "number_of_days": int(b_info["number_of_days"]),
                    "scale_factor": scale_val,
                    "offset": offset_val,
                    "nodata_value": nodata_val,
                }
            )

    # Sort chronologically by start_date if needed
    order = sorted(range(len(selected_bands)), key=lambda i: selected_bands[i]["start_date"])
    ordered_bands = [selected_bands[i] for i in order]
    data_3d = np.stack([scaled_layers[i] for i in order], axis=0)

    area_grid_ha, nominal_area_ha = compute_pixel_area_grid_ha(transform, (height, width), crs_str)

    return CachedRasterStack(
        variable=code,
        unit=default_unit,
        data=data_3d,
        bands=ordered_bands,
        transform=transform,
        crs=crs_str,
        pixel_area_grid_ha=area_grid_ha,
        nominal_pixel_area_ha=nominal_area_ha,
        tif_path=selected_tif,
        cache_key=selected_meta.get("cache_key"),
        l3_region_used=selected_meta.get("l3_region_used"),
        download_date=selected_meta.get("download_date"),
    )


# ---------------------------------------------------------------------------
# 4. Capability (2): Edge Exclusion by an Inward Buffer Given as a Parameter
# ---------------------------------------------------------------------------


def _local_utm_crs_for_wgs84_geom(geom_wgs84: Polygon | MultiPolygon) -> CRS:
    """Determine local WGS84 UTM EPSG CRS from a WGS84 geometry's centroid."""
    centroid = geom_wgs84.centroid
    lon, lat = float(centroid.x), float(centroid.y)
    zone = int(math.floor((lon + 180.0) / 6.0) + 1)
    zone = max(1, min(60, zone))
    epsg = (32600 + zone) if lat >= 0.0 else (32700 + zone)
    return CRS.from_epsg(epsg)


def compute_inward_buffer_mask(
    geometry: Polygon | MultiPolygon,
    *,
    transform: Affine,
    out_shape: tuple[int, int],
    raster_crs: str | CRS,
    inward_buffer_m: float | None = None,
    geometry_crs: str | CRS = "EPSG:4326",
    all_touched: bool | None = None,
    config: WeakpointsConfig | None = None,
) -> dict[str, Any]:
    """Compute a 2D boolean interior mask after eroding `geometry` inward by `inward_buffer_m` meters.

    Args:
        geometry: Field boundary Polygon or MultiPolygon.
        transform: Raster affine transform.
        out_shape: Raster `(height, width)`.
        raster_crs: Coordinate reference system of the target raster grid.
        inward_buffer_m: Non-negative inward buffer distance in meters (`0.0` = no buffer).
            Defaults to `config.default_inward_buffer_m` when `None`.
        geometry_crs: CRS of `geometry` (defaults to `'EPSG:4326'`).
        all_touched: Optional override for rasterization inclusion rule; defaults to `config.all_touched`.
        config: Optional `WeakpointsConfig` instance; loaded from `weakpoints_config.toml` when `None`.
    """
    cfg = config if config is not None else load_config()
    buf_m = cfg.default_inward_buffer_m if inward_buffer_m is None else float(inward_buffer_m)
    if not math.isfinite(buf_m) or buf_m < 0.0:
        raise ValueError(
            f"inward_buffer_m must be a finite non-negative distance in meters (>= 0.0), got {inward_buffer_m!r}."
        )

    use_all_touched = cfg.all_touched if all_touched is None else bool(all_touched)
    src_crs_obj = CRS.from_user_input(geometry_crs)
    dst_crs_obj = CRS.from_user_input(raster_crs)

    geom_series = gpd.GeoSeries([geometry], crs=src_crs_obj).force_2d()
    unbuffered_in_raster = geom_series.to_crs(dst_crs_obj).iloc[0]

    if buf_m == 0.0:
        buffered_in_raster = unbuffered_in_raster
    else:
        if dst_crs_obj.is_projected:
            unit_factor = float(dst_crs_obj.axis_info[0].unit_conversion_factor)
            buf_in_crs_units = buf_m / unit_factor
            buffered_in_raster = unbuffered_in_raster.buffer(-buf_in_crs_units)
        else:
            geom_wgs84 = geom_series.to_crs("EPSG:4326").iloc[0]
            utm_crs = _local_utm_crs_for_wgs84_geom(geom_wgs84)
            eroded_utm = geom_series.to_crs(utm_crs).iloc[0].buffer(-buf_m)
            if eroded_utm.is_empty:
                buffered_in_raster = eroded_utm
            else:
                buffered_in_raster = gpd.GeoSeries([eroded_utm], crs=utm_crs).to_crs(dst_crs_obj).iloc[0]

    if buffered_in_raster.is_empty:
        raise ValueError(
            f"Inward buffer of {buf_m} m eroded the study-area polygon completely (zero remaining interior area)."
        )

    unbuffered_mask = geometry_mask(
        [mapping(unbuffered_in_raster)],
        out_shape=out_shape,
        transform=transform,
        all_touched=True,
        invert=True,
    )
    interior_mask = geometry_mask(
        [mapping(buffered_in_raster)],
        out_shape=out_shape,
        transform=transform,
        all_touched=use_all_touched,
        invert=True,
    )

    area_grid_ha, nominal_px_ha = compute_pixel_area_grid_ha(transform, out_shape, dst_crs_obj)
    unbuf_px = int(unbuffered_mask.sum())
    buf_px = int(interior_mask.sum())

    return {
        "mask": interior_mask,
        "unbuffered_all_touched_mask": unbuffered_mask,
        "buffered_geometry_raster_crs": buffered_in_raster,
        "inward_buffer_m": buf_m,
        "all_touched": use_all_touched,
        "unbuffered_pixel_count": unbuf_px,
        "buffered_pixel_count": buf_px,
        "excluded_edge_pixel_count": max(0, unbuf_px - buf_px),
        "buffered_area_ha": round(float(area_grid_ha[interior_mask].sum()), 6),
        "nominal_pixel_area_ha": round(nominal_px_ha, 6),
    }


# ---------------------------------------------------------------------------
# 5. Capability (1): Per-Pixel Z-Scores for One Dekad
# ---------------------------------------------------------------------------


def compute_dekad_zscores(
    values_2d: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
    indicator: str = "unknown",
    unit: str = "",
    start_date: str = "",
    end_date: str = "",
    number_of_days: int | None = None,
    inward_buffer_m: float | None = None,
    config: WeakpointsConfig | None = None,
) -> dict[str, Any]:
    """Compute per-pixel spatial z-scores `(x - mean) / std` for one dekad over valid interior pixels."""
    cfg = config if config is not None else load_config()
    arr = np.asarray(values_2d, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D raster array for dekad z-scores, got shape {arr.shape}.")

    if valid_mask is not None:
        mask_arr = np.asarray(valid_mask, dtype=bool)
        if mask_arr.shape != arr.shape:
            raise ValueError(
                f"valid_mask shape {mask_arr.shape} does not match values_2d shape {arr.shape}."
            )
        effective_valid = mask_arr & np.isfinite(arr)
    else:
        effective_valid = np.isfinite(arr)

    masked_values = np.full(arr.shape, np.nan, dtype=np.float64)
    masked_values[effective_valid] = arr[effective_valid]
    z_scores = np.full(arr.shape, np.nan, dtype=np.float64)

    valid_vals = arr[effective_valid]
    n_valid = int(valid_vals.size)

    if n_valid < cfg.min_valid_pixels:
        return {
            "indicator": indicator,
            "unit": unit,
            "start_date": start_date,
            "end_date": end_date,
            "number_of_days": number_of_days,
            "inward_buffer_m": inward_buffer_m,
            "values": masked_values,
            "z_scores": z_scores,
            "valid_mask": effective_valid,
            "weak_mask": np.zeros(arr.shape, dtype=bool),
            "spatial_mean": float(np.mean(valid_vals)) if n_valid > 0 else None,
            "spatial_std": None,
            "valid_pixel_count": n_valid,
            "weak_pixel_count": 0,
            "zero_variance": False,
            "insufficient_pixels": True,
            "weak_z_threshold": cfg.weak_z_threshold,
        }

    mean_val = float(np.mean(valid_vals))
    std_val = float(np.std(valid_vals, ddof=cfg.z_ddof))

    if std_val <= cfg.min_spatial_std:
        z_scores[effective_valid] = 0.0
        weak_mask = np.zeros(arr.shape, dtype=bool)
        zero_variance = True
    else:
        z_scores[effective_valid] = (arr[effective_valid] - mean_val) / std_val
        weak_mask = effective_valid & (z_scores <= cfg.weak_z_threshold)
        zero_variance = False

    return {
        "indicator": indicator,
        "unit": unit,
        "start_date": start_date,
        "end_date": end_date,
        "number_of_days": number_of_days,
        "inward_buffer_m": inward_buffer_m,
        "values": masked_values,
        "z_scores": z_scores,
        "valid_mask": effective_valid,
        "weak_mask": weak_mask,
        "spatial_mean": round(mean_val, 6),
        "spatial_std": round(std_val, 6),
        "valid_pixel_count": n_valid,
        "weak_pixel_count": int(weak_mask.sum()),
        "zero_variance": zero_variance,
        "insufficient_pixels": False,
        "weak_z_threshold": cfg.weak_z_threshold,
    }


def get_dekad_zscores(
    stack: CachedRasterStack,
    dekad_start_date: str,
    *,
    polygon_path: str | Path | None = None,
    geometry: Polygon | MultiPolygon | None = None,
    inward_buffer_m: float | None = None,
    config: WeakpointsConfig | None = None,
) -> dict[str, Any]:
    """Compute inward-buffered per-pixel spatial z-scores for one dekad from a `CachedRasterStack`."""
    cfg = config if config is not None else load_config()
    buf_m = cfg.default_inward_buffer_m if inward_buffer_m is None else float(inward_buffer_m)

    band_idx: int | None = None
    for idx, b in enumerate(stack.bands):
        if b["start_date"] == dekad_start_date:
            band_idx = idx
            break
    if band_idx is None:
        available = [b["start_date"] for b in stack.bands]
        raise ValueError(
            f"Dekad start_date '{dekad_start_date}' not found in '{stack.variable}' stack. "
            f"Available dekads: {available}"
        )

    geom_wgs84 = load_polygon_wgs84(polygon_path=polygon_path, geometry=geometry)
    buf_info = compute_inward_buffer_mask(
        geom_wgs84,
        transform=stack.transform,
        out_shape=stack.data.shape[1:],
        raster_crs=stack.crs,
        inward_buffer_m=buf_m,
        geometry_crs="EPSG:4326",
        config=cfg,
    )

    band_meta = stack.bands[band_idx]
    res = compute_dekad_zscores(
        stack.data[band_idx],
        valid_mask=buf_info["mask"],
        indicator=stack.variable,
        unit=stack.unit,
        start_date=band_meta["start_date"],
        end_date=band_meta["end_date"],
        number_of_days=band_meta["number_of_days"],
        inward_buffer_m=buf_m,
        config=cfg,
    )
    res["edge_exclusion"] = {
        "inward_buffer_m": buf_info["inward_buffer_m"],
        "unbuffered_pixel_count": buf_info["unbuffered_pixel_count"],
        "buffered_pixel_count": buf_info["buffered_pixel_count"],
        "excluded_edge_pixel_count": buf_info["excluded_edge_pixel_count"],
        "buffered_area_ha": buf_info["buffered_area_ha"],
    }
    res["transform"] = stack.transform
    res["crs"] = stack.crs
    return res


# ---------------------------------------------------------------------------
# 6. Capability (3): Connected Zones with Area in Hectares
# ---------------------------------------------------------------------------


def _neighbor_offsets_2d(connectivity: int) -> list[tuple[int, int]]:
    if connectivity == 4:
        return [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if connectivity == 8:
        return [
            (-1, -1),
            (-1, 0),
            (-1, 1),
            (0, -1),
            (0, 1),
            (1, -1),
            (1, 0),
            (1, 1),
        ]
    raise ValueError(f"Unsupported 2D connectivity {connectivity}; expected 4 or 8.")


def _label_connected_2d(mask: np.ndarray, connectivity: int) -> list[list[tuple[int, int]]]:
    """Return connected components of `True` pixels in row-major deterministic order."""
    height, width = mask.shape
    visited = np.zeros((height, width), dtype=bool)
    offsets = _neighbor_offsets_2d(connectivity)
    components: list[list[tuple[int, int]]] = []

    true_coords = np.argwhere(mask)
    for r0_raw, c0_raw in true_coords:
        r0, c0 = int(r0_raw), int(c0_raw)
        if visited[r0, c0]:
            continue
        visited[r0, c0] = True
        comp: list[tuple[int, int]] = []
        queue: deque[tuple[int, int]] = deque([(r0, c0)])
        while queue:
            r, c = queue.popleft()
            comp.append((r, c))
            for dr, dc in offsets:
                nr, nc = r + dr, c + dc
                if 0 <= nr < height and 0 <= nc < width and mask[nr, nc] and not visited[nr, nc]:
                    visited[nr, nc] = True
                    queue.append((nr, nc))
        components.append(comp)
    return components


def _round_coords_recursive(obj: Any, decimals: int = 6) -> Any:
    if isinstance(obj, (list, tuple)):
        if len(obj) == 2 and isinstance(obj[0], (int, float)) and isinstance(obj[1], (int, float)):
            return [round(float(obj[0]), decimals), round(float(obj[1]), decimals)]
        return [_round_coords_recursive(x, decimals) for x in obj]
    return obj


def _build_exact_pixel_contour_wgs84(
    rows: np.ndarray,
    cols: np.ndarray,
    transform: Affine,
    to_wgs84: Transformer | None,
) -> dict[str, Any] | None:
    """Dissolve a zone's exact raster pixels into a pixel-contoured WGS84 GeoJSON Polygon/MultiPolygon."""
    a, b, c_off = float(transform.a), float(transform.b), float(transform.c)
    d, e, f_off = float(transform.d), float(transform.e), float(transform.f)
    north_up = abs(b) < 1e-15 and abs(d) < 1e-15

    cells: list[Polygon] = []
    for r_val, c_val in zip(rows.tolist(), cols.tolist()):
        r_f, c_f = float(r_val), float(c_val)
        if north_up:
            x0 = c_off + c_f * a
            x1 = x0 + a
            y0 = f_off + r_f * e
            y1 = y0 + e
            cells.append(box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)))
        else:
            corners = [
                (c_off + c_f * a + r_f * b, f_off + c_f * d + r_f * e),
                (c_off + (c_f + 1.0) * a + r_f * b, f_off + (c_f + 1.0) * d + r_f * e),
                (c_off + (c_f + 1.0) * a + (r_f + 1.0) * b, f_off + (c_f + 1.0) * d + (r_f + 1.0) * e),
                (c_off + c_f * a + (r_f + 1.0) * b, f_off + c_f * d + (r_f + 1.0) * e),
            ]
            cells.append(Polygon(corners))

    if not cells:
        return None
    dissolved = unary_union(cells)
    if dissolved.is_empty:
        return None
    if to_wgs84 is not None:
        dissolved = shapely.transform(
            dissolved,
            lambda coords: np.column_stack(to_wgs84.transform(coords[:, 0], coords[:, 1])),
        )
    if not dissolved.is_valid:
        dissolved = dissolved.buffer(0)
    if isinstance(dissolved, GeometryCollection):
        polys = [g for g in dissolved.geoms if isinstance(g, (Polygon, MultiPolygon)) and not g.is_empty]
        if not polys:
            return None
        dissolved = unary_union(polys)
    if not isinstance(dissolved, (Polygon, MultiPolygon)) or dissolved.is_empty:
        return None
    gj = mapping(dissolved)
    return {
        "type": gj["type"],
        "coordinates": _round_coords_recursive(gj["coordinates"], 6),
    }


def _compute_spatial_footprint_geometry(
    rows: np.ndarray,
    cols: np.ndarray,
    transform: Affine,
    crs_str: str,
    to_wgs84: Transformer | None,
) -> dict[str, Any]:
    """Compute exact projected & WGS84 centroids, bounding boxes, and pixel-contoured polygon for a pixel set."""
    # Pixel centers: transform * (col + 0.5, row + 0.5)
    cols_c = cols.astype(np.float64) + 0.5
    rows_c = rows.astype(np.float64) + 0.5
    xs_center = float(transform.c) + cols_c * float(transform.a) + rows_c * float(transform.b)
    ys_center = float(transform.f) + cols_c * float(transform.d) + rows_c * float(transform.e)

    centroid_x = float(np.mean(xs_center))
    centroid_y = float(np.mean(ys_center))

    # Exact outer corners across all pixels in the zone
    corner_xs: list[np.ndarray] = []
    corner_ys: list[np.ndarray] = []
    for dc, dr in ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)):
        cc = cols.astype(np.float64) + dc
        rr = rows.astype(np.float64) + dr
        corner_xs.append(float(transform.c) + cc * float(transform.a) + rr * float(transform.b))
        corner_ys.append(float(transform.f) + cc * float(transform.d) + rr * float(transform.e))

    all_cx = np.concatenate(corner_xs)
    all_cy = np.concatenate(corner_ys)
    xmin_p, xmax_p = float(np.min(all_cx)), float(np.max(all_cx))
    ymin_p, ymax_p = float(np.min(all_cy)), float(np.max(all_cy))

    if to_wgs84 is not None:
        c_lon, c_lat = to_wgs84.transform(centroid_x, centroid_y)
        lons, lats = to_wgs84.transform(all_cx, all_cy)
        bbox_wgs84 = [
            round(float(np.min(lons)), 6),
            round(float(np.min(lats)), 6),
            round(float(np.max(lons)), 6),
            round(float(np.max(lats)), 6),
        ]
        centroid_lon = round(float(c_lon), 6)
        centroid_lat = round(float(c_lat), 6)
    else:
        centroid_lon = round(centroid_x, 6)
        centroid_lat = round(centroid_y, 6)
        bbox_wgs84 = [
            round(xmin_p, 6),
            round(ymin_p, 6),
            round(xmax_p, 6),
            round(ymax_p, 6),
        ]

    crs_obj = CRS.from_user_input(crs_str)
    proj_decimals = 2 if crs_obj.is_projected else 6
    contour_wgs84 = _build_exact_pixel_contour_wgs84(rows, cols, transform, to_wgs84)

    return {
        "crs": crs_str,
        "centroid_x": round(centroid_x, proj_decimals),
        "centroid_y": round(centroid_y, proj_decimals),
        "centroid_lon": centroid_lon,
        "centroid_lat": centroid_lat,
        "bbox_projected": [
            round(xmin_p, proj_decimals),
            round(ymin_p, proj_decimals),
            round(xmax_p, proj_decimals),
            round(ymax_p, proj_decimals),
        ],
        "bbox_wgs84": bbox_wgs84,
        "geometry_wgs84": contour_wgs84,
        "centroid_row": round(float(np.mean(rows)), 3),
        "centroid_col": round(float(np.mean(cols)), 3),
        "row_min": int(np.min(rows)),
        "row_max": int(np.max(rows)),
        "col_min": int(np.min(cols)),
        "col_max": int(np.max(cols)),
    }


def extract_connected_zones(
    z_scores_2d: np.ndarray,
    *,
    values_2d: np.ndarray | None = None,
    transform: Affine,
    crs: str | CRS,
    indicator: str,
    unit: str,
    start_date: str,
    end_date: str,
    number_of_days: int | None = None,
    pixel_area_grid_ha: np.ndarray | None = None,
    config: WeakpointsConfig | None = None,
) -> dict[str, Any]:
    """Extract connected weak-point zones (`z <= weak_z_threshold`) and compute exact areas in hectares.

    Reports strictly WHERE, WHEN, HOW LARGE, and WHICH INDICATOR for each zone >= `min_zone_area_ha`.
    """
    cfg = config if config is not None else load_config()
    z_arr = np.asarray(z_scores_2d, dtype=np.float64)
    if z_arr.ndim != 2:
        raise ValueError(f"Expected 2D z_scores_2d array, got shape {z_arr.shape}.")

    val_arr: np.ndarray | None = None
    if values_2d is not None:
        val_arr = np.asarray(values_2d, dtype=np.float64)
        if val_arr.shape != z_arr.shape:
            raise ValueError(f"values_2d shape {val_arr.shape} does not match z_scores_2d {z_arr.shape}.")

    crs_obj = CRS.from_user_input(crs)
    crs_str = crs_obj.to_string()
    to_wgs84 = (
        Transformer.from_crs(crs_obj, "EPSG:4326", always_xy=True)
        if crs_obj.to_epsg() != 4326
        else None
    )

    if pixel_area_grid_ha is not None:
        area_grid_ha = np.asarray(pixel_area_grid_ha, dtype=np.float64)
    else:
        area_grid_ha, _ = compute_pixel_area_grid_ha(transform, z_arr.shape, crs_obj)

    weak_mask = np.isfinite(z_arr) & (z_arr <= cfg.weak_z_threshold)
    raw_components = _label_connected_2d(weak_mask, cfg.connectivity)

    kept_records: list[tuple[list[tuple[int, int]], dict[str, Any]]] = []
    filtered_speckle_count = 0

    for comp in raw_components:
        rows = np.array([rc[0] for rc in comp], dtype=np.int32)
        cols = np.array([rc[1] for rc in comp], dtype=np.int32)
        area_ha = float(area_grid_ha[rows, cols].sum())

        if area_ha + 1e-12 < cfg.min_zone_area_ha:
            filtered_speckle_count += 1
            continue

        loc = _compute_spatial_footprint_geometry(rows, cols, transform, crs_str, to_wgs84)
        comp_z = z_arr[rows, cols]

        if val_arr is not None:
            comp_vals = val_arr[rows, cols]
            finite_vals = comp_vals[np.isfinite(comp_vals)]
            mean_val = round(float(np.mean(finite_vals)), 6) if finite_vals.size else None
            min_val = round(float(np.min(finite_vals)), 6) if finite_vals.size else None
            max_val = round(float(np.max(finite_vals)), 6) if finite_vals.size else None
        else:
            mean_val = min_val = max_val = None

        rec: dict[str, Any] = {
            # Which indicator
            "indicator": indicator,
            "unit": unit,
            # When
            "start_date": start_date,
            "end_date": end_date,
            "number_of_days": number_of_days,
            # How large
            "area_ha": round(area_ha, 6),
            "pixel_count": int(len(comp)),
            "mean_value": mean_val,
            "min_value": min_val,
            "max_value": max_val,
            "mean_z_score": round(float(np.mean(comp_z)), 6),
            "min_z_score": round(float(np.min(comp_z)), 6),
            # Where
            **loc,
        }
        kept_records.append((comp, rec))

    # Deterministic sort: largest area_ha first, then most negative mean_z_score, then row/col
    kept_records.sort(
        key=lambda item: (
            -item[1]["area_ha"],
            item[1]["mean_z_score"],
            item[1]["row_min"],
            item[1]["col_min"],
        )
    )

    zone_labels = np.zeros(z_arr.shape, dtype=np.int32)
    zones_out: list[dict[str, Any]] = []
    for zone_id, (comp, rec) in enumerate(kept_records, start=1):
        for r, c in comp:
            zone_labels[r, c] = zone_id
        zones_out.append({"zone_id": zone_id, **rec})

    total_weak_area_ha = round(float(sum(z["area_ha"] for z in zones_out)), 6)
    return {
        "indicator": indicator,
        "unit": unit,
        "start_date": start_date,
        "end_date": end_date,
        "number_of_days": number_of_days,
        "connectivity": cfg.connectivity,
        "weak_z_threshold": cfg.weak_z_threshold,
        "min_zone_area_ha": cfg.min_zone_area_ha,
        "zone_count": len(zones_out),
        "filtered_subthreshold_component_count": filtered_speckle_count,
        "total_zone_area_ha": total_weak_area_ha,
        "zone_labels": zone_labels,
        "zones": zones_out,
    }


# ---------------------------------------------------------------------------
# 7. Capability (4): Persistence Across Consecutive Dekads
# ---------------------------------------------------------------------------


def analyze_persistence(
    dekad_results: Sequence[dict[str, Any]],
    *,
    transform: Affine,
    crs: str | CRS,
    indicator: str,
    unit: str,
    pixel_area_grid_ha: np.ndarray | None = None,
    config: WeakpointsConfig | None = None,
) -> dict[str, Any]:
    """Analyze weak-pixel persistence across consecutive calendar dekads.

    A pixel `(r, c)` at dekad `t` is marked persistent iff it belongs to a contiguous run of
    calendar-consecutive dekads (gap <= `max_gap_days_between_consecutive_dekads`) of length
    `>= min_consecutive_dekads` during which `z_scores[t, r, c] <= weak_z_threshold`.
    Connected spatiotemporal persistent zones with footprint area `>= min_zone_area_ha` are
    reported strictly by WHERE, WHEN, HOW LARGE, and WHICH INDICATOR.
    """
    cfg = config if config is not None else load_config()
    if len(dekad_results) == 0:
        raise ValueError("dekad_results must contain at least one dekad record.")

    ordered = sorted(dekad_results, key=lambda d: str(d["start_date"]))
    n_dekads = len(ordered)
    shape_hw = np.asarray(ordered[0]["z_scores"]).shape
    height, width = shape_hw

    crs_obj = CRS.from_user_input(crs)
    crs_str = crs_obj.to_string()
    to_wgs84 = (
        Transformer.from_crs(crs_obj, "EPSG:4326", always_xy=True)
        if crs_obj.to_epsg() != 4326
        else None
    )

    if pixel_area_grid_ha is not None:
        area_grid_ha = np.asarray(pixel_area_grid_ha, dtype=np.float64)
    else:
        area_grid_ha, _ = compute_pixel_area_grid_ha(transform, shape_hw, crs_obj)

    z_stack = np.empty((n_dekads, height, width), dtype=np.float64)
    val_stack = np.full((n_dekads, height, width), np.nan, dtype=np.float64)
    weak_stack = np.zeros((n_dekads, height, width), dtype=bool)
    any_valid_mask = np.zeros((height, width), dtype=bool)

    for t, item in enumerate(ordered):
        z2d = np.asarray(item["z_scores"], dtype=np.float64)
        if z2d.shape != shape_hw:
            raise ValueError(f"Inconsistent raster shape at dekad {item['start_date']}: {z2d.shape} vs {shape_hw}.")
        z_stack[t] = z2d
        any_valid_mask |= np.isfinite(z2d)
        weak_stack[t] = np.isfinite(z2d) & (z2d <= cfg.weak_z_threshold)
        if item.get("values") is not None:
            val_stack[t] = np.asarray(item["values"], dtype=np.float64)

    # Check calendar consecutiveness between adjacent dekads
    consec_to_next = np.zeros(max(0, n_dekads - 1), dtype=bool)
    calendar_gaps: list[dict[str, Any]] = []
    for t in range(n_dekads - 1):
        prev_end = date.fromisoformat(str(ordered[t]["end_date"]))
        next_start = date.fromisoformat(str(ordered[t + 1]["start_date"]))
        gap_days = (next_start - prev_end).days
        if gap_days <= 0:
            raise ValueError(
                f"Overlapping or duplicate dekads detected: {ordered[t]['start_date']}..{ordered[t]['end_date']} "
                f"followed by {ordered[t + 1]['start_date']}."
            )
        if gap_days <= cfg.max_gap_days_between_consecutive_dekads:
            consec_to_next[t] = True
        else:
            calendar_gaps.append(
                {
                    "after_end_date": str(ordered[t]["end_date"]),
                    "before_start_date": str(ordered[t + 1]["start_date"]),
                    "gap_days": int(gap_days),
                }
            )

    # Forward & backward pass along time to compute exact maximal consecutive run length per (t, r, c)
    fwd = np.zeros((n_dekads, height, width), dtype=np.int32)
    fwd[0] = weak_stack[0].astype(np.int32)
    for t in range(1, n_dekads):
        if consec_to_next[t - 1]:
            fwd[t] = np.where(weak_stack[t], fwd[t - 1] + 1, 0)
        else:
            fwd[t] = weak_stack[t].astype(np.int32)

    run_len = np.zeros((n_dekads, height, width), dtype=np.int32)
    run_len[n_dekads - 1] = fwd[n_dekads - 1]
    for t in range(n_dekads - 2, -1, -1):
        if consec_to_next[t]:
            run_len[t] = np.where(weak_stack[t] & weak_stack[t + 1], run_len[t + 1], fwd[t])
        else:
            run_len[t] = fwd[t]

    max_consecutive_2d = np.max(run_len, axis=0).astype(np.int32)
    weak_count_2d = np.sum(weak_stack, axis=0).astype(np.int32)
    persistent_3d = run_len >= cfg.min_consecutive_dekads
    persistent_2d = max_consecutive_2d >= cfg.min_consecutive_dekads

    # Connected spatiotemporal episodes over persistent_3d
    spatial_offsets = _neighbor_offsets_2d(cfg.connectivity)
    visited_3d = np.zeros((n_dekads, height, width), dtype=bool)
    raw_episodes: list[list[tuple[int, int, int]]] = []

    for t0_raw, r0_raw, c0_raw in np.argwhere(persistent_3d):
        t0, r0, c0 = int(t0_raw), int(r0_raw), int(c0_raw)
        if visited_3d[t0, r0, c0]:
            continue
        visited_3d[t0, r0, c0] = True
        comp_3d: list[tuple[int, int, int]] = []
        queue: deque[tuple[int, int, int]] = deque([(t0, r0, c0)])

        while queue:
            t, r, c = queue.popleft()
            comp_3d.append((t, r, c))
            # Spatial neighbors within same dekad t
            for dr, dc in spatial_offsets:
                nr, nc = r + dr, c + dc
                if (
                    0 <= nr < height
                    and 0 <= nc < width
                    and persistent_3d[t, nr, nc]
                    and not visited_3d[t, nr, nc]
                ):
                    visited_3d[t, nr, nc] = True
                    queue.append((t, nr, nc))
            # Temporal neighbors at the SAME pixel (r, c) across consecutive calendar dekads
            if t > 0 and consec_to_next[t - 1] and persistent_3d[t - 1, r, c] and not visited_3d[t - 1, r, c]:
                visited_3d[t - 1, r, c] = True
                queue.append((t - 1, r, c))
            if (
                t + 1 < n_dekads
                and consec_to_next[t]
                and persistent_3d[t + 1, r, c]
                and not visited_3d[t + 1, r, c]
            ):
                visited_3d[t + 1, r, c] = True
                queue.append((t + 1, r, c))

        raw_episodes.append(comp_3d)

    kept_episodes: list[tuple[set[tuple[int, int]], dict[str, Any]]] = []
    for comp_3d in raw_episodes:
        unique_rc = sorted({(r, c) for _, r, c in comp_3d})
        rows = np.array([rc[0] for rc in unique_rc], dtype=np.int32)
        cols = np.array([rc[1] for rc in unique_rc], dtype=np.int32)
        footprint_area_ha = float(area_grid_ha[rows, cols].sum())

        if footprint_area_ha + 1e-12 < cfg.min_zone_area_ha:
            continue

        active_ts = sorted({t for t, _, _ in comp_3d})
        comp_set = set(comp_3d)
        core_rc = [(r, c) for r, c in unique_rc if all((t, r, c) in comp_set for t in active_ts)]
        if core_rc:
            core_rows = np.array([rc[0] for rc in core_rc], dtype=np.int32)
            core_cols = np.array([rc[1] for rc in core_rc], dtype=np.int32)
            core_area_ha = float(area_grid_ha[core_rows, core_cols].sum())
        else:
            core_area_ha = 0.0

        t_arr = np.array([trc[0] for trc in comp_3d], dtype=np.int32)
        r_arr = np.array([trc[1] for trc in comp_3d], dtype=np.int32)
        c_arr = np.array([trc[2] for trc in comp_3d], dtype=np.int32)

        ep_z = z_stack[t_arr, r_arr, c_arr]
        ep_vals = val_stack[t_arr, r_arr, c_arr]
        finite_vals = ep_vals[np.isfinite(ep_vals)]

        loc = _compute_spatial_footprint_geometry(rows, cols, transform, crs_str, to_wgs84)
        dekad_dates = [str(ordered[t]["start_date"]) for t in active_ts]

        rec: dict[str, Any] = {
            # Which indicator
            "indicator": indicator,
            "unit": unit,
            # When
            "start_date": str(ordered[active_ts[0]]["start_date"]),
            "end_date": str(ordered[active_ts[-1]]["end_date"]),
            "dekad_start_dates": dekad_dates,
            "consecutive_dekad_count": len(active_ts),
            "max_pixel_consecutive_dekads": int(np.max(max_consecutive_2d[rows, cols])),
            # How large
            "area_ha": round(footprint_area_ha, 6),
            "pixel_count": len(unique_rc),
            "core_area_ha": round(core_area_ha, 6),
            "core_pixel_count": len(core_rc),
            "mean_value": round(float(np.mean(finite_vals)), 6) if finite_vals.size else None,
            "min_value": round(float(np.min(finite_vals)), 6) if finite_vals.size else None,
            "max_value": round(float(np.max(finite_vals)), 6) if finite_vals.size else None,
            "mean_z_score": round(float(np.mean(ep_z)), 6),
            "min_z_score": round(float(np.min(ep_z)), 6),
            # Where
            **loc,
        }
        kept_episodes.append((set(unique_rc), rec))

    kept_episodes.sort(
        key=lambda item: (
            -item[1]["consecutive_dekad_count"],
            -item[1]["area_ha"],
            item[1]["start_date"],
            item[1]["row_min"],
            item[1]["col_min"],
        )
    )

    persistent_zone_labels = np.zeros(shape_hw, dtype=np.int32)
    persistent_zones_out: list[dict[str, Any]] = []
    for p_id, (rc_set, rec) in enumerate(kept_episodes, start=1):
        for r, c in rc_set:
            if persistent_zone_labels[r, c] == 0:
                persistent_zone_labels[r, c] = p_id
        persistent_zones_out.append({"persistent_zone_id": p_id, **rec})

    return {
        "indicator": indicator,
        "unit": unit,
        "period_start": str(ordered[0]["start_date"]),
        "period_end": str(ordered[-1]["end_date"]),
        "n_dekads": n_dekads,
        "calendar_gaps": calendar_gaps,
        "min_consecutive_dekads": cfg.min_consecutive_dekads,
        "weak_z_threshold": cfg.weak_z_threshold,
        "min_zone_area_ha": cfg.min_zone_area_ha,
        "max_consecutive_dekads": max_consecutive_2d,
        "weak_dekad_count": weak_count_2d,
        "persistent_pixel_mask": persistent_2d,
        "persistent_zone_labels": persistent_zone_labels,
        "any_valid_mask": any_valid_mask,
        "persistent_zone_count": len(persistent_zones_out),
        "persistent_zones": persistent_zones_out,
    }


def analyze_stack_persistence(
    stack: CachedRasterStack,
    *,
    polygon_path: str | Path | None = None,
    geometry: Polygon | MultiPolygon | None = None,
    inward_buffer_m: float | None = None,
    config: WeakpointsConfig | None = None,
) -> dict[str, Any]:
    """Compute inward-buffered per-dekad z-scores, connected zones, and persistence for a `CachedRasterStack`."""
    cfg = config if config is not None else load_config()
    buf_m = cfg.default_inward_buffer_m if inward_buffer_m is None else float(inward_buffer_m)
    geom_wgs84 = load_polygon_wgs84(polygon_path=polygon_path, geometry=geometry)
    buf_info = compute_inward_buffer_mask(
        geom_wgs84,
        transform=stack.transform,
        out_shape=stack.data.shape[1:],
        raster_crs=stack.crs,
        inward_buffer_m=buf_m,
        geometry_crs="EPSG:4326",
        config=cfg,
    )

    dekad_z_records: list[dict[str, Any]] = []
    dekad_zone_summaries: list[dict[str, Any]] = []

    for idx, b in enumerate(stack.bands):
        z_res = compute_dekad_zscores(
            stack.data[idx],
            valid_mask=buf_info["mask"],
            indicator=stack.variable,
            unit=stack.unit,
            start_date=b["start_date"],
            end_date=b["end_date"],
            number_of_days=b["number_of_days"],
            inward_buffer_m=buf_m,
            config=cfg,
        )
        dekad_z_records.append(z_res)

        zones_res = extract_connected_zones(
            z_res["z_scores"],
            values_2d=z_res["values"],
            transform=stack.transform,
            crs=stack.crs,
            indicator=stack.variable,
            unit=stack.unit,
            start_date=b["start_date"],
            end_date=b["end_date"],
            number_of_days=b["number_of_days"],
            pixel_area_grid_ha=stack.pixel_area_grid_ha,
            config=cfg,
        )
        dekad_zone_summaries.append(
            {
                "start_date": b["start_date"],
                "end_date": b["end_date"],
                "number_of_days": b["number_of_days"],
                "spatial_mean": z_res["spatial_mean"],
                "spatial_std": z_res["spatial_std"],
                "valid_pixel_count": z_res["valid_pixel_count"],
                "weak_pixel_count": z_res["weak_pixel_count"],
                "zone_count": zones_res["zone_count"],
                "total_zone_area_ha": zones_res["total_zone_area_ha"],
                "zones": zones_res["zones"],
            }
        )

    pers = analyze_persistence(
        dekad_z_records,
        transform=stack.transform,
        crs=stack.crs,
        indicator=stack.variable,
        unit=stack.unit,
        pixel_area_grid_ha=stack.pixel_area_grid_ha,
        config=cfg,
    )
    pers["edge_exclusion"] = {
        "inward_buffer_m": buf_info["inward_buffer_m"],
        "unbuffered_pixel_count": buf_info["unbuffered_pixel_count"],
        "buffered_pixel_count": buf_info["buffered_pixel_count"],
        "excluded_edge_pixel_count": buf_info["excluded_edge_pixel_count"],
        "buffered_area_ha": buf_info["buffered_area_ha"],
    }
    pers["dekads"] = dekad_zone_summaries
    return pers


# ---------------------------------------------------------------------------
# 8. Capability (5): Transpiration Fraction and Spatial Uniformity
# ---------------------------------------------------------------------------


def compute_transpiration_fraction(
    t_values_2d: np.ndarray,
    aeti_values_2d: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
    start_date: str = "",
    end_date: str = "",
    number_of_days: int | None = None,
    config: WeakpointsConfig | None = None,
) -> dict[str, Any]:
    """Compute per-pixel transpiration fraction `T / AETI` and field-level partitioning statistics."""
    cfg = config if config is not None else load_config()
    t_arr = np.asarray(t_values_2d, dtype=np.float64)
    aeti_arr = np.asarray(aeti_values_2d, dtype=np.float64)
    if t_arr.shape != aeti_arr.shape or t_arr.ndim != 2:
        raise ValueError(
            f"t_values_2d shape {t_arr.shape} and aeti_values_2d shape {aeti_arr.shape} must be matching 2D grids."
        )

    both_finite = np.isfinite(t_arr) & np.isfinite(aeti_arr)
    if valid_mask is not None:
        mask_arr = np.asarray(valid_mask, dtype=bool)
        if mask_arr.shape != t_arr.shape:
            raise ValueError(f"valid_mask shape {mask_arr.shape} does not match raster shape {t_arr.shape}.")
        interior_valid = mask_arr & both_finite
    else:
        interior_valid = both_finite

    above_aeti_floor = interior_valid & (aeti_arr >= cfg.min_aeti_for_t_fraction_mm_day)
    low_aeti_excluded = int(interior_valid.sum() - above_aeti_floor.sum())

    t_frac = np.full(t_arr.shape, np.nan, dtype=np.float64)
    if np.any(above_aeti_floor):
        raw_ratio = t_arr[above_aeti_floor] / aeti_arr[above_aeti_floor]
        t_frac[above_aeti_floor] = np.clip(raw_ratio, cfg.clip_t_fraction_min, cfg.clip_t_fraction_max)

    valid_ratios = t_frac[above_aeti_floor]
    n_valid = int(valid_ratios.size)

    if n_valid == 0:
        return {
            "indicator": "T_fraction",
            "unit": "ratio",
            "start_date": start_date,
            "end_date": end_date,
            "number_of_days": number_of_days,
            "t_fraction": t_frac,
            "valid_mask": above_aeti_floor,
            "valid_pixel_count": 0,
            "low_aeti_excluded_pixel_count": low_aeti_excluded,
            "mean_t_fraction": None,
            "median_t_fraction": None,
            "std_t_fraction": None,
            "min_t_fraction": None,
            "max_t_fraction": None,
            "area_ratio_t_over_aeti": None,
        }

    sum_t = float(np.sum(t_arr[above_aeti_floor]))
    sum_aeti = float(np.sum(aeti_arr[above_aeti_floor]))
    area_ratio = float(np.clip(sum_t / sum_aeti, cfg.clip_t_fraction_min, cfg.clip_t_fraction_max))

    return {
        "indicator": "T_fraction",
        "unit": "ratio",
        "start_date": start_date,
        "end_date": end_date,
        "number_of_days": number_of_days,
        "t_fraction": t_frac,
        "valid_mask": above_aeti_floor,
        "valid_pixel_count": n_valid,
        "low_aeti_excluded_pixel_count": low_aeti_excluded,
        "mean_t_fraction": round(float(np.mean(valid_ratios)), 6),
        "median_t_fraction": round(float(np.median(valid_ratios)), 6),
        "std_t_fraction": round(float(np.std(valid_ratios, ddof=cfg.z_ddof)), 6),
        "min_t_fraction": round(float(np.min(valid_ratios)), 6),
        "max_t_fraction": round(float(np.max(valid_ratios)), 6),
        "area_ratio_t_over_aeti": round(area_ratio, 6),
    }


def build_transpiration_fraction_stack(
    t_stack: CachedRasterStack,
    aeti_stack: CachedRasterStack,
    *,
    config: WeakpointsConfig | None = None,
) -> CachedRasterStack:
    """Build a multi-dekad `T_fraction` (`T / AETI`) `CachedRasterStack` from aligned `T` and `AETI` stacks."""
    cfg = config if config is not None else load_config()
    if t_stack.data.shape[1:] != aeti_stack.data.shape[1:]:
        raise ValueError(
            f"Grid shape mismatch between {t_stack.variable} {t_stack.data.shape[1:]} "
            f"and {aeti_stack.variable} {aeti_stack.data.shape[1:]}."
        )
    if CRS.from_user_input(t_stack.crs) != CRS.from_user_input(aeti_stack.crs):
        raise ValueError(f"CRS mismatch between {t_stack.crs} and {aeti_stack.crs}.")
    if not all(abs(float(a) - float(b)) <= 1e-6 for a, b in zip(t_stack.transform, aeti_stack.transform)):
        raise ValueError("Affine transform mismatch between T and AETI cached stacks.")

    aeti_by_date = {b["start_date"]: (idx, b) for idx, b in enumerate(aeti_stack.bands)}
    common_layers: list[np.ndarray] = []
    common_bands: list[dict[str, Any]] = []

    for t_idx, tb in enumerate(t_stack.bands):
        s_date = tb["start_date"]
        if s_date not in aeti_by_date:
            continue
        a_idx, ab = aeti_by_date[s_date]
        if tb["end_date"] != ab["end_date"]:
            raise ValueError(
                f"Dekad end_date mismatch on {s_date}: T={tb['end_date']} vs AETI={ab['end_date']}."
            )
        tf_res = compute_transpiration_fraction(
            t_stack.data[t_idx],
            aeti_stack.data[a_idx],
            start_date=s_date,
            end_date=tb["end_date"],
            number_of_days=tb["number_of_days"],
            config=cfg,
        )
        common_layers.append(tf_res["t_fraction"])
        common_bands.append(
            {
                "start_date": s_date,
                "end_date": tb["end_date"],
                "number_of_days": int(tb["number_of_days"]),
            }
        )

    if not common_layers:
        raise ValueError("No overlapping dekad dates found between T and AETI stacks.")

    return CachedRasterStack(
        variable="T_fraction",
        unit="ratio",
        data=np.stack(common_layers, axis=0),
        bands=common_bands,
        transform=aeti_stack.transform,
        crs=aeti_stack.crs,
        pixel_area_grid_ha=aeti_stack.pixel_area_grid_ha.copy(),
        nominal_pixel_area_ha=aeti_stack.nominal_pixel_area_ha,
        tif_path=None,
        cache_key=None,
        l3_region_used=aeti_stack.l3_region_used,
        download_date=aeti_stack.download_date,
    )


def compute_uniformity(
    values_2d: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
    indicator: str = "unknown",
    unit: str = "",
    start_date: str = "",
    end_date: str = "",
    number_of_days: int | None = None,
    config: WeakpointsConfig | None = None,
) -> dict[str, Any]:
    """Compute Christiansen's Uniformity (`CU`), Low-Quarter `DU_lq`, and spatial `CV` over valid pixels."""
    cfg = config if config is not None else load_config()
    arr = np.asarray(values_2d, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D raster array for uniformity, got shape {arr.shape}.")

    if valid_mask is not None:
        mask_arr = np.asarray(valid_mask, dtype=bool)
        if mask_arr.shape != arr.shape:
            raise ValueError(f"valid_mask shape {mask_arr.shape} does not match array shape {arr.shape}.")
        vals = arr[mask_arr & np.isfinite(arr)]
    else:
        vals = arr[np.isfinite(arr)]

    n_valid = int(vals.size)
    if n_valid < cfg.min_valid_pixels:
        return {
            "indicator": indicator,
            "unit": unit,
            "start_date": start_date,
            "end_date": end_date,
            "number_of_days": number_of_days,
            "valid_pixel_count": n_valid,
            "mean": round(float(np.mean(vals)), 6) if n_valid > 0 else None,
            "std": None,
            "min": round(float(np.min(vals)), 6) if n_valid > 0 else None,
            "max": round(float(np.max(vals)), 6) if n_valid > 0 else None,
            "low_quarter_mean": None,
            "cu_pct": None,
            "du_lq_pct": None,
            "cv": None,
            "cv_pct": None,
            "insufficient_pixels": True,
            "insufficient_mean": False,
            "benchmark_flags": {
                "cu_below_min_benchmark": None,
                "du_lq_below_min_benchmark": None,
                "cv_above_max_benchmark": None,
            },
        }

    mean_val = float(np.mean(vals))
    std_val = float(np.std(vals, ddof=cfg.z_ddof))
    min_val = float(np.min(vals))
    max_val = float(np.max(vals))

    sorted_vals = np.sort(vals)
    n_lq = max(1, int(math.floor(n_valid * cfg.low_quarter_fraction)))
    lq_mean = float(np.mean(sorted_vals[:n_lq]))

    if mean_val < cfg.min_mean_for_uniformity:
        return {
            "indicator": indicator,
            "unit": unit,
            "start_date": start_date,
            "end_date": end_date,
            "number_of_days": number_of_days,
            "valid_pixel_count": n_valid,
            "mean": round(mean_val, 6),
            "std": round(std_val, 6),
            "min": round(min_val, 6),
            "max": round(max_val, 6),
            "low_quarter_mean": round(lq_mean, 6),
            "cu_pct": None,
            "du_lq_pct": None,
            "cv": None,
            "cv_pct": None,
            "insufficient_pixels": False,
            "insufficient_mean": True,
            "benchmark_flags": {
                "cu_below_min_benchmark": None,
                "du_lq_below_min_benchmark": None,
                "cv_above_max_benchmark": None,
            },
        }

    mad = float(np.mean(np.abs(vals - mean_val)))
    cu_pct = max(0.0, 100.0 * (1.0 - mad / mean_val))
    du_lq_pct = max(0.0, 100.0 * (lq_mean / mean_val))
    cv = std_val / mean_val
    cv_pct = 100.0 * cv

    return {
        "indicator": indicator,
        "unit": unit,
        "start_date": start_date,
        "end_date": end_date,
        "number_of_days": number_of_days,
        "valid_pixel_count": n_valid,
        "mean": round(mean_val, 6),
        "std": round(std_val, 6),
        "min": round(min_val, 6),
        "max": round(max_val, 6),
        "low_quarter_mean": round(lq_mean, 6),
        "cu_pct": round(cu_pct, 4),
        "du_lq_pct": round(du_lq_pct, 4),
        "cv": round(cv, 6),
        "cv_pct": round(cv_pct, 4),
        "insufficient_pixels": False,
        "insufficient_mean": False,
        "benchmark_flags": {
            "cu_below_min_benchmark": bool(cu_pct < cfg.min_christiansen_cu_pct),
            "du_lq_below_min_benchmark": bool(du_lq_pct < cfg.min_low_quarter_du_pct),
            "cv_above_max_benchmark": bool(cv > cfg.max_spatial_cv),
        },
    }


# ---------------------------------------------------------------------------
# 9. Polygon-Agnostic Multi-Indicator Weakpoints Analysis Entry Point
# ---------------------------------------------------------------------------


def analyze_polygon_weakpoints(
    *,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    polygon_path: str | Path | None = None,
    geometry: Polygon | MultiPolygon | None = None,
    inward_buffer_m: float | None = None,
    variables: Sequence[str] = ("L3-AETI-D", "L3-T-D", "L3-NPP-D"),
    include_t_fraction: bool = True,
    start: str | None = None,
    end: str | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run polygon-agnostic weak-point, persistence, transpiration-fraction, and uniformity analysis.

    Returns a compact JSON-serializable report containing ONLY factual location (`where`),
    timing (`when`), extent/magnitude (`how large`), and variable/metric (`which indicator`) records.
    """
    cfg = load_config(config_path)
    buf_m = cfg.default_inward_buffer_m if inward_buffer_m is None else float(inward_buffer_m)
    if not math.isfinite(buf_m) or buf_m < 0.0:
        raise ValueError(
            f"inward_buffer_m must be a finite non-negative distance in meters (>= 0.0), got {inward_buffer_m!r}."
        )
    geom_wgs84 = load_polygon_wgs84(polygon_path=polygon_path, geometry=geometry)

    stacks: dict[str, CachedRasterStack] = {}
    for var_code in variables:
        code_up = var_code.strip().upper()
        stacks[code_up] = load_cached_raster_stack(
            code_up,
            cache_dir=cache_dir,
            polygon_path=None,
            geometry=geom_wgs84,
            start=start,
            end=end,
        )

    ordered_stacks: list[CachedRasterStack] = [stacks[v.strip().upper()] for v in variables]

    t_fraction_dekad_series: list[dict[str, Any]] = []
    # Match any level's T and AETI dekadal stacks (e.g. L3-T-D & L3-AETI-D, L2-T-D & L2-AETI-D, L1-T-D & L1-AETI-D)
    t_code_found = next((k for k in stacks if k.endswith("-T-D")), None)
    aeti_code_found = next((k for k in stacks if k.endswith("-AETI-D")), None)

    if include_t_fraction and t_code_found and aeti_code_found:
        tf_stack = build_transpiration_fraction_stack(
            stacks[t_code_found], stacks[aeti_code_found], config=cfg
        )
        ordered_stacks.append(tf_stack)

        try:
            buf_tf = compute_inward_buffer_mask(
                geom_wgs84,
                transform=tf_stack.transform,
                out_shape=tf_stack.data.shape[1:],
                raster_crs=tf_stack.crs,
                inward_buffer_m=buf_m,
                geometry_crs="EPSG:4326",
                config=cfg,
            )
            if buf_tf["buffered_pixel_count"] < cfg.min_valid_pixels:
                buf_tf = compute_inward_buffer_mask(
                    geom_wgs84,
                    transform=tf_stack.transform,
                    out_shape=tf_stack.data.shape[1:],
                    raster_crs=tf_stack.crs,
                    inward_buffer_m=0.0,
                    geometry_crs="EPSG:4326",
                    all_touched=True,
                    config=cfg,
                )
        except ValueError:
            buf_tf = compute_inward_buffer_mask(
                geom_wgs84,
                transform=tf_stack.transform,
                out_shape=tf_stack.data.shape[1:],
                raster_crs=tf_stack.crs,
                inward_buffer_m=0.0,
                geometry_crs="EPSG:4326",
                all_touched=True,
                config=cfg,
            )

        t_stk = stacks[t_code_found]
        a_stk = stacks[aeti_code_found]
        t_by_date = {b["start_date"]: i for i, b in enumerate(t_stk.bands)}
        a_by_date = {b["start_date"]: i for i, b in enumerate(a_stk.bands)}
        for b in tf_stack.bands:
            t_i = t_by_date[b["start_date"]]
            a_i = a_by_date[b["start_date"]]
            tf_stat = compute_transpiration_fraction(
                t_stk.data[t_i],
                a_stk.data[a_i],
                valid_mask=buf_tf["mask"],
                start_date=b["start_date"],
                end_date=b["end_date"],
                number_of_days=b["number_of_days"],
                config=cfg,
            )
            t_fraction_dekad_series.append(
                {
                    k: v
                    for k, v in tf_stat.items()
                    if k not in ("t_fraction", "valid_mask")
                }
            )

    indicators_report: dict[str, Any] = {}
    first_edge_info: dict[str, Any] | None = None

    for stk in ordered_stacks:
        eff_buf_m = buf_m
        try:
            buf_info = compute_inward_buffer_mask(
                geom_wgs84,
                transform=stk.transform,
                out_shape=stk.data.shape[1:],
                raster_crs=stk.crs,
                inward_buffer_m=eff_buf_m,
                geometry_crs="EPSG:4326",
                config=cfg,
            )
            if buf_info["buffered_pixel_count"] < cfg.min_valid_pixels and eff_buf_m > 0.0:
                eff_buf_m = 0.0
                buf_info = compute_inward_buffer_mask(
                    geom_wgs84,
                    transform=stk.transform,
                    out_shape=stk.data.shape[1:],
                    raster_crs=stk.crs,
                    inward_buffer_m=0.0,
                    geometry_crs="EPSG:4326",
                    all_touched=True,
                    config=cfg,
                )
        except ValueError:
            eff_buf_m = 0.0
            buf_info = compute_inward_buffer_mask(
                geom_wgs84,
                transform=stk.transform,
                out_shape=stk.data.shape[1:],
                raster_crs=stk.crs,
                inward_buffer_m=0.0,
                geometry_crs="EPSG:4326",
                all_touched=True,
                config=cfg,
            )

        if first_edge_info is None:
            first_edge_info = {
                "inward_buffer_m": buf_info["inward_buffer_m"],
                "all_touched": buf_info["all_touched"],
                "unbuffered_pixel_count": buf_info["unbuffered_pixel_count"],
                "buffered_pixel_count": buf_info["buffered_pixel_count"],
                "excluded_edge_pixel_count": buf_info["excluded_edge_pixel_count"],
                "buffered_area_ha": buf_info["buffered_area_ha"],
                "nominal_pixel_area_ha": buf_info["nominal_pixel_area_ha"],
                "crs": stk.crs,
            }

        pers_res = analyze_stack_persistence(
            stk,
            polygon_path=None,
            geometry=geom_wgs84,
            inward_buffer_m=eff_buf_m,
            config=cfg,
        )

        uniformity_series: list[dict[str, Any]] = []
        for b_idx, b in enumerate(stk.bands):
            u_res = compute_uniformity(
                stk.data[b_idx],
                valid_mask=buf_info["mask"],
                indicator=stk.variable,
                unit=stk.unit,
                start_date=b["start_date"],
                end_date=b["end_date"],
                number_of_days=b["number_of_days"],
                config=cfg,
            )
            uniformity_series.append(u_res)

        is_tf = stk.variable == "T_fraction"
        src_vars = (
            [t_code_found, aeti_code_found]
            if (is_tf and t_code_found and aeti_code_found)
            else [stk.variable]
        )
        ind_formula = (
            f"clip({t_code_found} / {aeti_code_found}, {cfg.clip_t_fraction_min}, {cfg.clip_t_fraction_max}) "
            f"where {aeti_code_found} >= {cfg.min_aeti_for_t_fraction_mm_day} mm/day"
            if (is_tf and t_code_found and aeti_code_found)
            else f"{stk.variable} (raw_pixel * scale_factor + offset)"
        )
        indicators_report[stk.variable] = {
            "indicator": stk.variable,
            "is_derived": is_tf,
            "source_variables": src_vars,
            "formula": ind_formula,
            "unit": stk.unit,
            "l3_region_used": stk.l3_region_used,
            "download_date": stk.download_date,
            "cache_key": stk.cache_key,
            "period_start": pers_res["period_start"],
            "period_end": pers_res["period_end"],
            "n_dekads": pers_res["n_dekads"],
            "calendar_gaps": pers_res["calendar_gaps"],
            "persistent_zone_count": pers_res["persistent_zone_count"],
            "persistent_zones": pers_res["persistent_zones"],
            "dekads": pers_res["dekads"],
            "uniformity": uniformity_series,
        }

    return {
        "is_derived": True,
        "data_source": "Derived spatial diagnostics computed strictly from raw FAO WaPOR v3 GeoTIFFs",
        "source_variables": [v.strip().upper() for v in variables],
        "formulas": {
            "z_score": "(pixel_value - interior_mean) / interior_std",
            "cu_pct": "100 * (1 - mean(|pixel_value - mean|) / mean)",
            "du_lq_pct": "100 * (mean_of_lowest_25pct_pixels / mean)",
            "cv_pct": "100 * (std / mean)",
            "T_fraction": (
                f"clip({t_code_found} / {aeti_code_found}, {cfg.clip_t_fraction_min}, {cfg.clip_t_fraction_max}) "
                f"where {aeti_code_found} >= {cfg.min_aeti_for_t_fraction_mm_day} mm/day"
                if (t_code_found and aeti_code_found)
                else "clip(T / AETI, 0.0, 1.0)"
            ),
        },
        "config_file": str(Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH),
        "thresholds": {
            "default_inward_buffer_m": cfg.default_inward_buffer_m,
            "inward_buffer_m_applied": first_edge_info["inward_buffer_m"] if first_edge_info else buf_m,
            "all_touched": cfg.all_touched,
            "weak_z_threshold": cfg.weak_z_threshold,
            "z_ddof": cfg.z_ddof,
            "min_valid_pixels": cfg.min_valid_pixels,
            "min_spatial_std": cfg.min_spatial_std,
            "connectivity": cfg.connectivity,
            "min_zone_area_ha": cfg.min_zone_area_ha,
            "min_consecutive_dekads": cfg.min_consecutive_dekads,
            "max_gap_days_between_consecutive_dekads": cfg.max_gap_days_between_consecutive_dekads,
            "min_aeti_for_t_fraction_mm_day": cfg.min_aeti_for_t_fraction_mm_day,
            "clip_t_fraction_bounds": [cfg.clip_t_fraction_min, cfg.clip_t_fraction_max],
            "min_mean_for_uniformity": cfg.min_mean_for_uniformity,
            "low_quarter_fraction": cfg.low_quarter_fraction,
            "min_christiansen_cu_pct": cfg.min_christiansen_cu_pct,
            "min_low_quarter_du_pct": cfg.min_low_quarter_du_pct,
            "max_spatial_cv": cfg.max_spatial_cv,
        },
        "edge_exclusion": first_edge_info,
        "transpiration_fraction_summary": t_fraction_dekad_series,
        "indicators": indicators_report,
    }


# ---------------------------------------------------------------------------
# 10. Growth-Stage Analysis (Establishment, Development, Peak, Senescence)
# ---------------------------------------------------------------------------


def compute_growth_stage_analysis(
    aeti_series: Sequence[dict[str, Any]],
    t_series: Sequence[dict[str, Any]] | None = None,
    *,
    aeti_is_daily_rate: bool = True,
    t_is_daily_rate: bool = True,
    config: WeakpointsConfig | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Split a cropping season into 4 phenological growth phases and compute per-phase AETI, T, and T/AETI.

    Phases (configured in `weakpoints_config.toml` under `[growth_stages]`):
      1. `establishment`: [0.00, establishment_end_fraction) of cumulative season days
      2. `development`  : [establishment_end_fraction, development_end_fraction)
      3. `peak`         : [development_end_fraction, peak_end_fraction)
      4. `senescence`   : [peak_end_fraction, 1.00]

    Never invents data:
      - If a phase has 0 matching timesteps, its values are reported as `None` with a warning.
      - If `t_series` is not provided, `T` and `T/AETI` are reported as `None` with a clear warning.
      - If the window has fewer than `min_dekads_for_growth_stages` timesteps or fewer than
        `min_season_days_for_growth_stages` calendar days, a top-level warning is returned.
    """
    cfg = config if config is not None else load_config(config_path)
    ordered_aeti = sorted(
        [r for r in aeti_series if r.get("start_date") is not None],
        key=lambda r: str(r["start_date"]),
    )
    if not ordered_aeti:
        raise ValueError("aeti_series must contain at least one timestep record with 'start_date'.")

    t_by_date: dict[str, dict[str, Any]] = {}
    if t_series is not None:
        for tr in t_series:
            if tr.get("start_date") is not None:
                t_by_date[str(tr["start_date"])] = tr

    total_days = sum(max(1, int(r.get("number_of_days") or 10)) for r in ordered_aeti)
    n_steps = len(ordered_aeti)

    warnings: list[str] = []
    if n_steps < cfg.min_dekads_for_growth_stages or total_days < cfg.min_season_days_for_growth_stages:
        warnings.append(
            f"Selected window contains only {n_steps} timestep(s) ({total_days} days), which is shorter than "
            f"the recommended minimum season length ({cfg.min_dekads_for_growth_stages} timesteps / "
            f"{cfg.min_season_days_for_growth_stages} days in weakpoints_config.toml). "
            "Some growth phases may contain 0 or 1 timestep."
        )
    if t_series is None:
        warnings.append(
            "Transpiration (T) series was not provided; per-phase T and T/AETI cannot be computed."
        )

    phase_specs = [
        (
            "establishment",
            "1. Establishment (Initial)",
            0.0,
            cfg.establishment_end_fraction,
            f"T/AETI <= {cfg.establishment_expected_max_t_frac:.2f} (soil evaporation dominant)",
        ),
        (
            "development",
            "2. Crop Development",
            cfg.establishment_end_fraction,
            cfg.development_end_fraction,
            f"T/AETI >= {cfg.development_expected_min_t_frac:.2f} (canopy expansion)",
        ),
        (
            "peak",
            "3. Peak Canopy (Mid-Season)",
            cfg.development_end_fraction,
            cfg.peak_end_fraction,
            f"T/AETI >= {cfg.peak_expected_min_t_frac:.2f} (full canopy transpiration)",
        ),
        (
            "senescence",
            "4. Senescence (Late-Season)",
            cfg.peak_end_fraction,
            1.000001,
            f"T/AETI <= {cfg.senescence_expected_max_t_frac:.2f} (maturation & harvest drying)",
        ),
    ]

    # Assign each timestep to a growth phase by its midpoint cumulative day fraction
    phase_buckets: dict[str, list[dict[str, Any]]] = {p[0]: [] for p in phase_specs}
    cum_days = 0
    timestep_assignments: list[dict[str, Any]] = []

    for row in ordered_aeti:
        s_date = str(row["start_date"])
        e_date = str(row.get("end_date") or s_date)
        days = max(1, int(row.get("number_of_days") or 10))
        mid_frac = (cum_days + 0.5 * days) / float(max(1, total_days))
        cum_days += days

        assigned_phase = "senescence"
        for p_id, _, f_lo, f_hi, _ in phase_specs:
            if f_lo <= mid_frac < f_hi:
                assigned_phase = p_id
                break

        a_val = row.get("value")
        a_val_f = float(a_val) if (a_val is not None and np.isfinite(float(a_val))) else None
        if a_val_f is not None:
            a_rate = a_val_f if aeti_is_daily_rate else (a_val_f / float(days))
            a_tot = (a_val_f * float(days)) if aeti_is_daily_rate else a_val_f
        else:
            a_rate = a_tot = None

        t_row = t_by_date.get(s_date)
        t_val = t_row.get("value") if t_row is not None else None
        t_val_f = float(t_val) if (t_val is not None and np.isfinite(float(t_val))) else None
        if t_val_f is not None:
            t_rate = t_val_f if t_is_daily_rate else (t_val_f / float(days))
            t_tot = (t_val_f * float(days)) if t_is_daily_rate else t_val_f
        else:
            t_rate = t_tot = None

        if a_rate is not None and t_rate is not None and a_rate >= cfg.min_aeti_for_t_fraction_mm_day:
            step_tf = float(np.clip(t_rate / a_rate, cfg.clip_t_fraction_min, cfg.clip_t_fraction_max))
        else:
            step_tf = None

        rec = {
            "start_date": s_date,
            "end_date": e_date,
            "number_of_days": days,
            "season_midpoint_fraction": round(mid_frac, 4),
            "phase_id": assigned_phase,
            "aeti_rate_mm_day": round(a_rate, 4) if a_rate is not None else None,
            "aeti_total_mm": round(a_tot, 4) if a_tot is not None else None,
            "t_rate_mm_day": round(t_rate, 4) if t_rate is not None else None,
            "t_total_mm": round(t_tot, 4) if t_tot is not None else None,
            "t_over_aeti": round(step_tf, 4) if step_tf is not None else None,
        }
        phase_buckets[assigned_phase].append(rec)
        timestep_assignments.append(rec)

    phases_out: list[dict[str, Any]] = []
    for p_id, p_label, f_lo, f_hi, bench_note in phase_specs:
        items = phase_buckets[p_id]
        if not items:
            warnings.append(f"Growth phase '{p_id}' has 0 timesteps in the selected date window.")
            phases_out.append(
                {
                    "phase_id": p_id,
                    "phase_label": p_label,
                    "season_fraction_range": [round(f_lo, 2), round(min(1.0, f_hi), 2)],
                    "start_date": None,
                    "end_date": None,
                    "timestep_count": 0,
                    "total_days": 0,
                    "aeti_mean_rate_mm_day": None,
                    "aeti_total_mm": None,
                    "t_mean_rate_mm_day": None,
                    "t_total_mm": None,
                    "e_plus_i_total_mm": None,
                    "t_over_aeti_fraction": None,
                    "t_over_aeti_pct": None,
                    "expected_benchmark": bench_note,
                    "warning": "No timesteps fell within this growth stage fraction.",
                }
            )
            continue

        p_days = sum(it["number_of_days"] for it in items)
        valid_a = [it for it in items if it["aeti_total_mm"] is not None]
        valid_t = [it for it in items if it["t_total_mm"] is not None]

        if valid_a:
            a_days = sum(it["number_of_days"] for it in valid_a)
            a_tot_sum = sum(float(it["aeti_total_mm"]) for it in valid_a)
            a_mean_rate = a_tot_sum / float(max(1, a_days))
        else:
            a_tot_sum = a_mean_rate = None

        if valid_t:
            t_days = sum(it["number_of_days"] for it in valid_t)
            t_tot_sum = sum(float(it["t_total_mm"]) for it in valid_t)
            t_mean_rate = t_tot_sum / float(max(1, t_days))
        else:
            t_tot_sum = t_mean_rate = None

        if (
            a_tot_sum is not None
            and t_tot_sum is not None
            and a_mean_rate is not None
            and a_mean_rate >= cfg.min_aeti_for_t_fraction_mm_day
            and a_tot_sum > 0.0
        ):
            tf_ratio = float(np.clip(t_tot_sum / a_tot_sum, cfg.clip_t_fraction_min, cfg.clip_t_fraction_max))
            tf_pct = round(tf_ratio * 100.0, 2)
            e_plus_i = round(max(0.0, a_tot_sum - t_tot_sum), 4)
        else:
            tf_ratio = tf_pct = e_plus_i = None

        phases_out.append(
            {
                "phase_id": p_id,
                "phase_label": p_label,
                "season_fraction_range": [round(f_lo, 2), round(min(1.0, f_hi), 2)],
                "start_date": items[0]["start_date"],
                "end_date": items[-1]["end_date"],
                "timestep_count": len(items),
                "total_days": int(p_days),
                "aeti_mean_rate_mm_day": round(a_mean_rate, 4) if a_mean_rate is not None else None,
                "aeti_total_mm": round(a_tot_sum, 4) if a_tot_sum is not None else None,
                "t_mean_rate_mm_day": round(t_mean_rate, 4) if t_mean_rate is not None else None,
                "t_total_mm": round(t_tot_sum, 4) if t_tot_sum is not None else None,
                "e_plus_i_total_mm": e_plus_i,
                "t_over_aeti_fraction": round(tf_ratio, 4) if tf_ratio is not None else None,
                "t_over_aeti_pct": tf_pct,
                "expected_benchmark": bench_note,
                "warning": None,
            }
        )

    # Whole-season totals
    has_any_aeti = any(p["aeti_total_mm"] is not None for p in phases_out)
    season_aeti_mm = (
        sum(p["aeti_total_mm"] for p in phases_out if p["aeti_total_mm"] is not None)
        if has_any_aeti
        else None
    )
    has_any_t = any(p["t_total_mm"] is not None for p in phases_out)
    season_t_mm = sum(p["t_total_mm"] for p in phases_out if p["t_total_mm"] is not None) if has_any_t else None
    if season_aeti_mm is not None and season_t_mm is not None and season_aeti_mm > 0:
        season_tf = float(np.clip(season_t_mm / season_aeti_mm, cfg.clip_t_fraction_min, cfg.clip_t_fraction_max))
    else:
        season_tf = None

    return {
        "is_derived": True,
        "data_source": "Derived 4-phase crop growth-stage aggregates computed strictly from raw FAO WaPOR v3 dekadal series",
        "formulas": {
            "phase_aeti_total_mm": "sum(raw_AETI_rate_mm_day * number_of_days)",
            "phase_t_total_mm": "sum(raw_T_rate_mm_day * number_of_days)",
            "phase_e_plus_i_total_mm": "max(0, phase_aeti_total_mm - phase_t_total_mm)",
            "phase_t_over_aeti_pct": "100 * clip(phase_t_total_mm / phase_aeti_total_mm, 0.0, 1.0)",
            "phase_assignment": (
                f"midpoint_day / total_season_days mapped to "
                f"[0..{cfg.establishment_end_fraction}, {cfg.establishment_end_fraction}..{cfg.development_end_fraction}, "
                f"{cfg.development_end_fraction}..{cfg.peak_end_fraction}, {cfg.peak_end_fraction}..1.00]"
            ),
        },
        "period_start": ordered_aeti[0]["start_date"],
        "period_end": ordered_aeti[-1].get("end_date") or ordered_aeti[-1]["start_date"],
        "total_timesteps": n_steps,
        "total_days": total_days,
        "thresholds_used": {
            "establishment_end_fraction": cfg.establishment_end_fraction,
            "development_end_fraction": cfg.development_end_fraction,
            "peak_end_fraction": cfg.peak_end_fraction,
            "min_aeti_for_t_fraction_mm_day": cfg.min_aeti_for_t_fraction_mm_day,
            "min_dekads_for_growth_stages": cfg.min_dekads_for_growth_stages,
            "min_season_days_for_growth_stages": cfg.min_season_days_for_growth_stages,
        },
        "season_totals": {
            "aeti_total_mm": round(season_aeti_mm, 4) if season_aeti_mm is not None else None,
            "t_total_mm": round(season_t_mm, 4) if season_t_mm is not None else None,
            "e_plus_i_total_mm": (
                round(max(0.0, season_aeti_mm - season_t_mm), 4)
                if (season_aeti_mm is not None and season_t_mm is not None)
                else None
            ),
            "seasonal_t_over_aeti_fraction": round(season_tf, 4) if season_tf is not None else None,
            "seasonal_t_over_aeti_pct": round(season_tf * 100.0, 2) if season_tf is not None else None,
        },
        "phases": phases_out,
        "timesteps": timestep_assignments,
        "warnings": warnings,
    }
