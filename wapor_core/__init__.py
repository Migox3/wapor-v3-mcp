"""Shared core package (`wapor_core`) for the FAO WaPOR v3 MCP Server, FastAPI Backend, and Explorer UI.

Unifies:
  - `wapor_client` (catalog discovery, live v2/v3 recommendations, COG clipping, retries, file locks, TTLs)
  - `weakpoints` (inward buffer, spatial z-scores, connected weak zones, persistence, uniformity, growth stages)
  - `validation_module` (FAO reference manifest and geodesic validation lookup)
  - Polygon-agnostic high-level workflows:
      1. `run_derived_indicators_analysis` (T/AETI, E/AETI, AETI/RET, 1-AETI/RET, NPP/AETI, NPP/T, AETI-PCP)
      2. `run_growth_stage_analysis` (Establishment, Development, Peak, Senescence AETI, T, T/AETI)
      3. `run_spatial_weakpoints_analysis` (CU, DU_lq, CV, connected weak zones & persistence for ANY polygon)
      4. `magic_select_connected_area` (data-driven connected pixel flood-fill by NDVI/NPP/AETI similarity)
      5. `generate_qgis_project_qgs` (ready-to-open QGIS .qgs project file + PyQGIS script)
"""

from __future__ import annotations

from collections import deque
import logging
import math
from pathlib import Path
import sys
from typing import Any, Callable, Sequence
from xml.sax.saxutils import escape as _xml_escape

logger = logging.getLogger("wapor_mcp.core")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from wapor_client import (  # noqa: E402
    AREA_CAPS_KM2,
    MAX_TIMESTEPS,
    VALID_STATS,
    WAPOR2_MAX_DATE,
    WAPOR2_MIN_DATE,
    WAPOR3_MIN_DATE,
    WaPORClient,
    WaPORDataError,
    WaPORError,
    WaPORValidationError,
    _geodesic_area_km2,
    parse_variable_code,
    validate_period,
)
import weakpoints as wp  # noqa: E402
from weakpoints import (  # noqa: E402
    CachedRasterStack,
    WeakpointsConfig,
    analyze_persistence,
    analyze_polygon_weakpoints,
    analyze_stack_persistence,
    build_transpiration_fraction_stack,
    compute_dekad_zscores,
    compute_growth_stage_analysis,
    compute_inward_buffer_mask,
    compute_pixel_area_grid_ha,
    compute_transpiration_fraction,
    compute_uniformity,
    extract_connected_zones,
    get_dekad_zscores,
    load_cached_raster_stack,
    load_config,
)

import geopandas as gpd  # noqa: E402
import numpy as np  # noqa: E402
from pyproj import CRS, Transformer  # noqa: E402
import rasterio  # noqa: E402
from rasterio.features import shapes as rio_shapes  # noqa: E402
from rasterio.warp import Resampling, reproject  # noqa: E402
import requests  # noqa: E402
from shapely.geometry import MultiPolygon, Point, Polygon, box, mapping, shape  # noqa: E402
from shapely.ops import unary_union  # noqa: E402

from wapor_core.formula import (  # noqa: E402
    ALLOWED_FUNCTIONS,
    FormulaAdviceError,
    compute_custom_formula,
    parse_and_validate_formula,
    parse_natural_formula_text,
    preview_custom_formula,
)


# ---------------------------------------------------------------------------
# 1. Derived Indicator Specifications (Definitions, Formulas, Units, Limits)
# ---------------------------------------------------------------------------

DERIVED_INDICATOR_SPECS: dict[str, dict[str, Any]] = {
    "T_OVER_AETI": {
        "id": "T_OVER_AETI",
        "name": "Transpiration Fraction (T / AETI)",
        "formula": "TF = T / AETI",
        "unit": "ratio (0–1)",
        "numerator_stem": "T",
        "denominator_stem": "AETI",
        "plain_definition": (
            "Proportion of total consumed water (AETI = E + T + I) that goes into productive crop "
            "transpiration (T) rather than non-beneficial soil evaporation (E) or canopy interception (I)."
        ),
        "how_to_read": (
            "High values (>= 0.65–0.85 during full canopy) indicate dense crop cover where water drives biomass growth. "
            "Low values (< 0.35) indicate bare/wet soil evaporation dominance (early emergence, fallow, or sparse stand)."
        ),
        "limits": (
            "Masked on pixels where AETI < 0.2 mm/day (weakpoints_config.toml) to avoid division by near-zero "
            "bare-soil flux and 0.1 mm/day quantization noise. Clipped to physical bounds [0.0, 1.0]."
        ),
    },
    "E_OVER_AETI": {
        "id": "E_OVER_AETI",
        "name": "Non-Beneficial Soil Evaporation Fraction (E / AETI)",
        "formula": "EF = E / AETI",
        "unit": "ratio (0–1)",
        "numerator_stem": "E",
        "denominator_stem": "AETI",
        "plain_definition": (
            "Proportion of total evapotranspiration (AETI) lost directly via bare/wet soil or open-water "
            "evaporation (E) without driving crop photosynthesis."
        ),
        "how_to_read": (
            "Low values (< 0.25) indicate closed canopy or efficient irrigation; high values (>= 0.55) indicate "
            "over half of consumed water evaporates from exposed soil."
        ),
        "limits": (
            "Masked where AETI < 0.2 mm/day and clipped to [0.0, 1.0]. Excludes canopy interception loss (I)."
        ),
    },
    "AETI_OVER_RET": {
        "id": "AETI_OVER_RET",
        "name": "Relative Evapotranspiration (AETI / RET)",
        "formula": "ET_rel = AETI / RET",
        "unit": "ratio",
        "numerator_stem": "AETI",
        "denominator_stem": "RET",
        "plain_definition": (
            "Ratio of actual evapotranspiration (AETI) to FAO Penman-Monteith reference evapotranspiration (RET), "
            "representing the effective actual crop coefficient (K_act = K_s * K_c)."
        ),
        "how_to_read": (
            "Values >= 0.75–1.15 during mid-season indicate adequate water supply meeting atmospheric demand. "
            "Values < 0.45 during mid-season indicate water deficit or sparse canopy."
        ),
        "limits": (
            "RET is a Global Level-1 (~30 km) climate grid (L1-RET-*); when paired with 20 m L3 or 100 m L2 AETI, "
            "RET is bilinearly resampled onto the finer AETI grid and does not capture sub-field microclimate."
        ),
    },
    "WATER_DEFICIT_INDEX": {
        "id": "WATER_DEFICIT_INDEX",
        "name": "Evaporative Water Stress / Deficit Index (1 - AETI / RET)",
        "formula": "WSI = max(0, 1 - AETI / RET)",
        "unit": "index (0–1)",
        "numerator_stem": "AETI",
        "denominator_stem": "RET",
        "plain_definition": (
            "Relative gap between atmospheric evaporative demand (RET) and actual evapotranspiration (AETI), "
            "clamped to [0.0, 1.0] (0 = no evaporative deficit, 1 = maximum deficit)."
        ),
        "how_to_read": (
            "Values < 0.25 during mid-season indicate well-watered canopy; values >= 0.55 indicate strong "
            "evaporative gap or sparse/bare cover."
        ),
        "limits": (
            "RET is a Global Level-1 (~30 km) grid; high values during early emergence or post-harvest reflect "
            "low crop coefficient (Kc) rather than mid-season water stress."
        ),
    },
    "BIOMASS_WP": {
        "id": "BIOMASS_WP",
        "name": "Biomass Water Productivity (0.2222 * NPP / AETI)",
        "formula": "GBWP_calc = (0.2222 * NPP_gC_m2) / AETI_mm",
        "unit": "kgDM/m³",
        "numerator_stem": "NPP",
        "denominator_stem": "AETI",
        "plain_definition": (
            "Kilograms of dry matter biomass produced per cubic meter (m³) of total water consumed (AETI), "
            "using FAO WaPOR's standard conversion (1 gC/m² NPP = 22.22 kgDM/ha; 1 mm AETI = 10 m³/ha)."
        ),
        "how_to_read": (
            "Higher values (>= 1.8–2.5 kgDM/m³ for C3 crops; higher for C4 crops) indicate higher biomass gain "
            "per unit of water consumed. Lower values (< 1.0 kgDM/m³) indicate high evaporation loss or canopy stress."
        ),
        "limits": (
            "Assumes standard C3/general carbon-to-dry-matter conversion (22.22 kgDM/ha per gC/m²). "
            "Does not apply crop-specific harvest index (HI) or grain moisture corrections."
        ),
    },
    "NET_BIOMASS_WP": {
        "id": "NET_BIOMASS_WP",
        "name": "Net Transpiration Water Productivity (0.2222 * NPP / T)",
        "formula": "NBWP_calc = (0.2222 * NPP_gC_m2) / T_mm",
        "unit": "kgDM/m³",
        "numerator_stem": "NPP",
        "denominator_stem": "T",
        "plain_definition": (
            "Kilograms of dry matter biomass produced per cubic meter (m³) of beneficial crop transpiration (T)."
        ),
        "how_to_read": (
            "Isolates physiological crop canopy efficiency from soil evaporation losses. If NBWP is high while "
            "GBWP is low, reducing soil evaporation (E) can improve overall water productivity."
        ),
        "limits": "Masked when T < 0.1 mm/day to avoid division by near-zero transpiration during fallow/emergence.",
    },
    "WATER_BALANCE_AETI_MINUS_PCP": {
        "id": "WATER_BALANCE_AETI_MINUS_PCP",
        "name": "Net Blue-Water Consumption Balance (AETI - PCP)",
        "formula": "ET_blue_net = AETI - PCP",
        "unit": "same as AETI (mm/day or mm)",
        "numerator_stem": "AETI",
        "denominator_stem": "PCP",
        "plain_definition": (
            "Difference between actual evapotranspiration (AETI) and precipitation (PCP). Positive values indicate "
            "net water consumption supplied by irrigation (blue water) or soil-moisture storage depletion."
        ),
        "how_to_read": (
            "AETI - PCP > 0 means actual ET exceeds local rainfall (irrigation-dependent). "
            "AETI - PCP <= 0 means rainfall exceeds or equals actual ET (rainfall surplus / green-water dominated)."
        ),
        "limits": (
            "PCP is a Global Level-1 (~5 km) CHIRPS/WaPOR precipitation grid (L1-PCP-*). Does not account for "
            "surface runoff, deep percolation, or capillary rise."
        ),
    },
}


# ---------------------------------------------------------------------------
# 2. Data-Driven Magic Selection (Connected Pixel Similarity Flood-Fill)
# ---------------------------------------------------------------------------


def magic_select_connected_area(
    client: WaPORClient,
    *,
    lon: float,
    lat: float,
    variable: str | None = None,
    start: str = "2024-03-01",
    end: str = "2024-04-30",
    relative_tolerance_pct: float | None = None,
    search_radius_m: float = 1500.0,
    config: WeakpointsConfig | None = None,
) -> dict[str, Any]:
    """Click a field or pixel at (lon, lat) and auto-select the connected similar area from WaPOR raster data.

    Workflow:
      1. Builds a local search window (`search_radius_m`) around `(lon, lat)`.
      2. Resolves the finest available WaPOR v3 variable covering `(lon, lat)` (defaulting to
         `L3-AETI-D` or `L3-NPP-D` if inside a 20 m L3 region, else `L2-AETI-D` or `L1-AETI-D`).
      3. Loads the raster (from local cache if available, or downloads a small clip via `client`),
         reads the temporal-mean physical value at the clicked seed pixel `(r_seed, c_seed)`,
         and performs an 8-connected flood-fill of neighboring pixels whose value is within
         `±max(min_abs_tolerance, |seed_val| * relative_tolerance_pct / 100)`.
      4. Vectorizes the connected pixel cluster into a clean WGS84 (`EPSG:4326`) Polygon using
         `rasterio.features.shapes` and reports exact area (`ha`, `km²`), pixel count, seed value,
         and cluster mean. Never invents data: if the seed pixel is nodata or no raster is available,
         returns a clear warning.
    """
    cfg = config if config is not None else load_config()
    if not (math.isfinite(float(lon)) and math.isfinite(float(lat))) or not (-180.0 <= float(lon) <= 180.0 and -90.0 <= float(lat) <= 90.0):
        raise WaPORValidationError(f"Coordinates ({lon}, {lat}) fall outside valid WGS84 bounds.")
    radius_m = float(search_radius_m)
    if not math.isfinite(radius_m) or radius_m <= 0.0 or radius_m > 25_000.0:
        raise WaPORValidationError("search_radius_m must be between 1 and 25,000 meters.")
    rel_tol = float(relative_tolerance_pct) if relative_tolerance_pct is not None else cfg.magic_relative_tolerance_pct

    # Build local search window in WGS84
    d_lat = radius_m / 111_320.0
    cos_lat = max(0.1, math.cos(math.radians(lat)))
    d_lon = radius_m / (111_320.0 * cos_lat)
    search_bbox = [round(lon - d_lon, 6), round(lat - d_lat, 6), round(lon + d_lon, 6), round(lat + d_lat, 6)]

    # Determine finest covering variable if not specified
    l3_res = client.list_l3_regions(bbox_or_point=[lon, lat])
    l3_matches = l3_res.get("regions") or []
    l3_code = l3_matches[0]["code"] if l3_matches else None

    if variable is None:
        if l3_code:
            chosen_var = "L3-AETI-D"
        else:
            rec = client.recommend_for_area(search_bbox)
            lvl = rec["recommendation"]["recommended_level"]
            chosen_var = f"{lvl}-AETI-D"
    else:
        chosen_var = variable.strip().upper()

    var_meta = parse_variable_code(chosen_var)
    eff_l3 = l3_code if var_meta["level"] == "L3" else None

    def _point_pixel_in_stack(stk: CachedRasterStack) -> tuple[int, int] | None:
        crs_s = CRS.from_user_input(stk.crs)
        if crs_s.to_epsg() != 4326:
            px_x, px_y = Transformer.from_crs("EPSG:4326", crs_s, always_xy=True).transform(lon, lat)
        else:
            px_x, px_y = lon, lat
        inv = ~stk.transform
        col_f = float(inv.a) * float(px_x) + float(inv.b) * float(px_y) + float(inv.c)
        row_f = float(inv.d) * float(px_x) + float(inv.e) * float(px_y) + float(inv.f)
        rr, cc = int(math.floor(row_f)), int(math.floor(col_f))
        sh, sw = stk.data.shape[1], stk.data.shape[2]
        return (rr, cc) if (0 <= rr < sh and 0 <= cc < sw) else None

    # First check if a cached GeoTIFF in client.cache_dir already contains (lon, lat)
    stack: CachedRasterStack | None = None
    try:
        cand_stack = load_cached_raster_stack(
            chosen_var,
            cache_dir=client.cache_dir,
            polygon_path=None,
            geometry=box(*search_bbox),
            start=None,
            end=None,
        )
        if _point_pixel_in_stack(cand_stack) is not None:
            stack = cand_stack
    except FileNotFoundError as exc:
        logger.debug("No cached raster covering (%s, %s) for %s: %s", lon, lat, chosen_var, exc)
        stack = None

    if stack is None:
        # Fetch small clip around (lon, lat) via WaPORClient
        ts_res = client.get_timeseries(
            region=search_bbox,
            variable=chosen_var,
            start=start,
            end=end,
            stat="mean",
            l3_region=eff_l3,
            include_validation=False,
        )
        stack = load_cached_raster_stack(
            chosen_var,
            cache_dir=client.cache_dir,
            polygon_path=None,
            geometry=box(*search_bbox),
            start=ts_res["actual_period"]["start"],
            end=ts_res["actual_period"]["end"],
        )

    # Compute temporal mean 2D physical grid across bands in stack
    valid_3d = np.isfinite(stack.data)
    cnt_2d = np.sum(valid_3d, axis=0)
    mean_2d = np.full(stack.data.shape[1:], np.nan, dtype=np.float64)
    has_obs = cnt_2d > 0
    if not np.any(has_obs):
        return {
            "status": "no_valid_pixels",
            "warning": f"No valid (non-nodata) pixels found in {chosen_var} around ({lon:.5f}°E, {lat:.5f}°N).",
            "polygon_geojson": None,
        }
    mean_2d[has_obs] = np.nansum(stack.data, axis=0)[has_obs] / cnt_2d[has_obs]

    # Transform (lon, lat) to raster CRS and locate seed pixel (r_seed, c_seed)
    crs_obj = CRS.from_user_input(stack.crs)
    if crs_obj.to_epsg() != 4326:
        to_raster = Transformer.from_crs("EPSG:4326", crs_obj, always_xy=True)
        rx, ry = to_raster.transform(lon, lat)
    else:
        rx, ry = lon, lat

    inv_tf = ~stack.transform
    c_float = float(inv_tf.a) * float(rx) + float(inv_tf.b) * float(ry) + float(inv_tf.c)
    r_float = float(inv_tf.d) * float(rx) + float(inv_tf.e) * float(ry) + float(inv_tf.f)
    r_seed, c_seed = int(math.floor(r_float)), int(math.floor(c_float))
    height, width = mean_2d.shape

    if not (0 <= r_seed < height and 0 <= c_seed < width):
        r_seed = max(0, min(height - 1, r_seed))
        c_seed = max(0, min(width - 1, c_seed))

    seed_val = float(mean_2d[r_seed, c_seed])
    if not np.isfinite(seed_val):
        # Search 3x3 neighborhood for nearest valid pixel
        found = False
        for dr in range(-2, 3):
            for dc in range(-2, 3):
                nr, nc = r_seed + dr, c_seed + dc
                if 0 <= nr < height and 0 <= nc < width and np.isfinite(mean_2d[nr, nc]):
                    r_seed, c_seed = nr, nc
                    seed_val = float(mean_2d[nr, nc])
                    found = True
                    break
            if found:
                break
        if not found:
            return {
                "status": "seed_pixel_nodata",
                "warning": (
                    f"Clicked location ({lon:.5f}°E, {lat:.5f}°N) falls on a nodata pixel in {chosen_var}. "
                    "Click an active vegetated/irrigated pixel or use the geometric Pin/Draw tool."
                ),
                "polygon_geojson": None,
            }

    tol_abs = max(cfg.magic_min_abs_tolerance, abs(seed_val) * (rel_tol / 100.0))
    similar_mask = np.isfinite(mean_2d) & (np.abs(mean_2d - seed_val) <= tol_abs)

    # 8-connected BFS flood-fill starting from (r_seed, c_seed) capped at magic_max_area_ha
    max_pixels = max(
        cfg.magic_min_pixels,
        int(math.ceil(cfg.magic_max_area_ha / max(1e-4, stack.nominal_pixel_area_ha))),
    )
    visited = np.zeros((height, width), dtype=bool)
    cluster_mask = np.zeros((height, width), dtype=np.uint8)
    queue: deque[tuple[int, int]] = deque([(r_seed, c_seed)])
    visited[r_seed, c_seed] = True
    cluster_rc: list[tuple[int, int]] = []

    neighbors_8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    while queue and len(cluster_rc) < max_pixels:
        r, c = queue.popleft()
        cluster_mask[r, c] = 1
        cluster_rc.append((r, c))
        for dr, dc in neighbors_8:
            nr, nc = r + dr, c + dc
            if 0 <= nr < height and 0 <= nc < width and not visited[nr, nc] and similar_mask[nr, nc]:
                visited[nr, nc] = True
                queue.append((nr, nc))

    # Vectorize connected cluster into a polygon
    polys = [
        shape(g_dict)
        for g_dict, val in rio_shapes(cluster_mask, mask=(cluster_mask == 1), transform=stack.transform)
        if val == 1
    ]
    if not polys:
        return {
            "status": "vectorization_empty",
            "warning": "Could not vectorize connected pixel cluster.",
            "polygon_geojson": None,
        }

    merged_raster_crs = unary_union(polys)
    if crs_obj.to_epsg() != 4326:
        geom_wgs84 = gpd.GeoSeries([merged_raster_crs], crs=crs_obj).to_crs(epsg=4326).iloc[0]
    else:
        geom_wgs84 = merged_raster_crs

    if not geom_wgs84.is_valid:
        geom_wgs84 = geom_wgs84.buffer(0)

    area_km2 = _geodesic_area_km2(geom_wgs84)
    rows_idx = np.array([rc[0] for rc in cluster_rc], dtype=np.int32)
    cols_idx = np.array([rc[1] for rc in cluster_rc], dtype=np.int32)
    cluster_vals = mean_2d[rows_idx, cols_idx]

    note_str = (
        f"Segmented {len(cluster_rc)} connected pixels ({area_km2 * 100.0:.2f} ha) around "
        f"({lon:.5f}°E, {lat:.5f}°N) with seed {chosen_var}={seed_val:.3f} {stack.unit} (±{rel_tol:.0f}%)."
    )
    geom_dict = mapping(geom_wgs84)
    return {
        "status": "ok",
        "is_derived": True,
        "data_source": "Derived polygon segmented strictly from raw FAO WaPOR v3 raster pixels",
        "source_variables": [chosen_var],
        "formula": f"8-connected pixels where |{chosen_var} - seed_value| <= {tol_abs:.4f} ({rel_tol:g}%)",
        "variable_used": chosen_var,
        "unit": stack.unit,
        "seed_lon": round(lon, 6),
        "seed_lat": round(lat, 6),
        "seed_value": round(seed_val, 4),
        "tolerance_applied": round(tol_abs, 4),
        "relative_tolerance_pct": rel_tol,
        "pixel_count": len(cluster_rc),
        "connected_pixel_count": len(cluster_rc),
        "cluster_mean_value": round(float(np.mean(cluster_vals)), 4),
        "cluster_min_value": round(float(np.min(cluster_vals)), 4),
        "cluster_max_value": round(float(np.max(cluster_vals)), 4),
        "area_km2": round(area_km2, 4),
        "area_ha": round(area_km2 * 100.0, 2),
        "bbox_wgs84": [round(float(x), 6) for x in geom_wgs84.bounds],
        "polygon_geojson": geom_dict,
        "geojson_geometry": geom_dict,
        "note": note_str,
        "warning": None,
    }


# ---------------------------------------------------------------------------
# 3. High-Level Polygon-Agnostic Workflows for MCP & FastAPI
# ---------------------------------------------------------------------------


def run_spatial_weakpoints_analysis(
    client: WaPORClient,
    *,
    region: list[float] | str | dict[str, Any],
    variable: str,
    start: str,
    end: str,
    l3_region: str | None = None,
    inward_buffer_m: float | None = None,
    include_t_fraction: bool = True,
    allow_file_paths: bool | None = None,
    step_logger: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Fetch/load rasters for ANY polygon and run weak-point, uniformity, and persistence analysis."""
    if step_logger:
        step_logger(f"Validating study area and fetching '{variable}' ({start} to {end})...")

    var_meta = parse_variable_code(variable)
    if inward_buffer_m is not None:
        if isinstance(inward_buffer_m, bool) or not isinstance(inward_buffer_m, (int, float)):
            raise WaPORValidationError(
                f"inward_buffer_m must be a finite non-negative distance in meters (>= 0.0), got {inward_buffer_m!r}."
            )
        buf_val = float(inward_buffer_m)
        if not math.isfinite(buf_val) or buf_val < 0.0:
            raise WaPORValidationError(
                f"inward_buffer_m must be a finite non-negative distance in meters (>= 0.0), got {inward_buffer_m!r}."
            )
    else:
        buf_val = None

    reg_info = client._resolve_region(
        region, var_meta["level"], l3_region=l3_region, allow_file_paths=allow_file_paths
    )
    geom_wgs84 = reg_info["geometry"]

    if buf_val is not None and buf_val > 0.0:
        gs_wgs84 = gpd.GeoSeries([geom_wgs84], crs="EPSG:4326")
        utm_crs = gs_wgs84.estimate_utm_crs()
        eroded = gs_wgs84.to_crs(utm_crs).iloc[0].buffer(-buf_val)
        if eroded.is_empty or eroded.area <= 0.0:
            raise WaPORValidationError(
                f"inward_buffer_m ({buf_val} m) completely erodes the study polygon "
                f"({reg_info['area_ha']} ha). Use a smaller inward buffer or omit inward_buffer_m."
            )

    ts_main = client.get_timeseries(
        region=region,
        variable=variable,
        start=start,
        end=end,
        stat="mean",
        l3_region=l3_region,
        include_validation=False,
        allow_file_paths=allow_file_paths,
    )

    variables_to_analyze = [var_meta["code"]]
    if include_t_fraction and var_meta["variable_stem"] == "AETI" and var_meta["frequency_code"] == "D":
        t_code = f"{var_meta['level']}-T-D"
        try:
            if step_logger:
                step_logger(f"Fetching companion transpiration dataset '{t_code}' for T/AETI partitioning...")
            client.get_timeseries(
                region=region,
                variable=t_code,
                start=start,
                end=end,
                stat="mean",
                l3_region=l3_region,
                include_validation=False,
                allow_file_paths=allow_file_paths,
            )
            variables_to_analyze.append(t_code)
        except (
            WaPORError,
            OSError,
            ValueError,
            KeyError,
            requests.RequestException,
            rasterio.errors.RasterioError,
        ) as exc:
            logger.warning(
                "Skipping optional companion transpiration dataset '%s' for T/AETI partitioning: %s",
                t_code,
                exc,
            )

    if step_logger:
        step_logger("Running inward-buffered spatial z-scores, uniformity (CU, DU_lq, CV), and persistence...")

    default_buf = (
        wp.load_config().default_inward_buffer_m
        if (buf_val is None and var_meta["level"] == "L3")
        else (0.0 if buf_val is None else buf_val)
    )

    report = analyze_polygon_weakpoints(
        cache_dir=client.cache_dir,
        polygon_path=None,
        geometry=geom_wgs84,
        inward_buffer_m=default_buf,
        variables=variables_to_analyze,
        include_t_fraction=(len(variables_to_analyze) >= 2),
        start=ts_main["actual_period"]["start"],
        end=ts_main["actual_period"]["end"],
    )
    report["study_area"] = {
        "area_km2": reg_info["area_km2"],
        "area_ha": reg_info["area_ha"],
        "centroid_lon": reg_info["centroid_lon"],
        "centroid_lat": reg_info["centroid_lat"],
        "bbox_wgs84": reg_info["bbox_wgs84"],
        "l3_region_used": reg_info["l3_region_used"],
    }
    return report


def run_growth_stage_analysis(
    client: WaPORClient,
    *,
    region: list[float] | str | dict[str, Any],
    level: str = "L3",
    start: str,
    end: str,
    l3_region: str | None = None,
    allow_file_paths: bool | None = None,
    step_logger: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Fetch dekadal AETI and T for any study area and compute 4-phase crop growth-stage analysis."""
    norm_lvl = level.strip().upper()
    if norm_lvl not in ("L1", "L2", "L3"):
        raise WaPORValidationError(f"Invalid level '{level}'. Choose 'L1', 'L2', or 'L3'.")

    aeti_code = f"{norm_lvl}-AETI-D"
    t_code = f"{norm_lvl}-T-D"

    if step_logger:
        step_logger(f"Retrieving dekadal '{aeti_code}' time series ({start} to {end})...")
    ts_aeti = client.get_timeseries(
        region=region,
        variable=aeti_code,
        start=start,
        end=end,
        stat="mean",
        l3_region=l3_region if norm_lvl == "L3" else None,
        convert_dekad_to_total=False,
        include_validation=False,
        allow_file_paths=allow_file_paths,
    )

    if step_logger:
        step_logger(f"Retrieving dekadal '{t_code}' time series ({start} to {end})...")
    ts_t: dict[str, Any] | None = None
    try:
        ts_t = client.get_timeseries(
            region=region,
            variable=t_code,
            start=start,
            end=end,
            stat="mean",
            l3_region=l3_region if norm_lvl == "L3" else None,
            convert_dekad_to_total=False,
            include_validation=False,
            allow_file_paths=allow_file_paths,
        )
    except (
        WaPORError,
        OSError,
        ValueError,
        KeyError,
        requests.RequestException,
        rasterio.errors.RasterioError,
    ) as exc:
        logger.warning(
            "Optional transpiration dataset '%s' unavailable for growth-stage analysis; continuing with AETI only: %s",
            t_code,
            exc,
        )
        ts_t = None

    if step_logger:
        step_logger("Partitioning season into establishment, development, peak, and senescence phases...")

    gs_report = compute_growth_stage_analysis(
        aeti_series=ts_aeti["data"],
        t_series=ts_t["data"] if ts_t is not None else None,
        aeti_is_daily_rate=True,
        t_is_daily_rate=True,
    )
    gs_report["study_area"] = ts_aeti["region"]
    gs_report["aeti_variable"] = aeti_code
    gs_report["t_variable"] = t_code if ts_t is not None else None
    gs_report["source_variables"] = [aeti_code] + ([t_code] if ts_t is not None else [])
    return gs_report


def run_derived_indicators_analysis(
    client: WaPORClient,
    *,
    region: list[float] | str | dict[str, Any],
    indicator_id: str,
    level: str = "L3",
    frequency: str = "D",
    start: str,
    end: str,
    l3_region: str | None = None,
    allow_file_paths: bool | None = None,
    step_logger: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Compute a derived indicator (T/AETI, AETI/RET, BIOMASS_WP, NET_BIOMASS_WP, WATER_BALANCE_AETI_MINUS_PCP) for any polygon."""
    ind_key = indicator_id.strip().upper()
    if ind_key not in DERIVED_INDICATOR_SPECS:
        raise WaPORValidationError(
            f"Unknown derived indicator '{indicator_id}'. Valid options: {', '.join(DERIVED_INDICATOR_SPECS.keys())}."
        )
    spec = DERIVED_INDICATOR_SPECS[ind_key]
    norm_lvl = level.strip().upper()
    if norm_lvl not in ("L1", "L2", "L3"):
        raise WaPORValidationError(f"Invalid level '{level}'. Choose 'L1', 'L2', or 'L3'.")
    norm_freq = frequency.strip().upper()
    if norm_freq not in ("D", "M", "A"):
        raise WaPORValidationError(f"Invalid frequency '{frequency}'. Choose 'D', 'M', or 'A'.")

    stem_a = spec["numerator_stem"]
    stem_b = spec["denominator_stem"]
    if (stem_a == "NPP" or stem_b == "NPP") and norm_freq == "A":
        norm_freq = "D"

    lvl_a = "L1" if stem_a in ("RET", "PCP") else norm_lvl
    lvl_b = "L1" if stem_b in ("RET", "PCP") else norm_lvl
    var_a = f"{lvl_a}-{stem_a}-{norm_freq}"
    var_b = f"{lvl_b}-{stem_b}-{norm_freq}"

    if step_logger:
        step_logger(f"Retrieving numerator/input A '{var_a}' ({start} to {end})...")
    ts_a = client.get_timeseries(
        region=region,
        variable=var_a,
        start=start,
        end=end,
        stat="mean",
        l3_region=l3_region if lvl_a == "L3" else None,
        include_validation=False,
        allow_file_paths=allow_file_paths,
    )

    if step_logger:
        step_logger(f"Retrieving denominator/input B '{var_b}' ({start} to {end})...")
    ts_b = client.get_timeseries(
        region=region,
        variable=var_b,
        start=start,
        end=end,
        stat="mean",
        l3_region=l3_region if lvl_b == "L3" else None,
        include_validation=False,
        allow_file_paths=allow_file_paths,
    )

    if step_logger:
        step_logger(f"Computing derived indicator '{spec['name']}' across overlapping timesteps...")

    b_by_date = {r["start_date"]: r for r in ts_b["data"]}
    cfg = load_config()
    series_out: list[dict[str, Any]] = []
    warnings: list[str] = []

    for row_a in ts_a["data"]:
        s_date = row_a["start_date"]
        row_b = b_by_date.get(s_date)
        if row_b is None:
            continue
        va = row_a.get("value")
        vb = row_b.get("value")
        days = int(row_a["number_of_days"])

        derived_val: float | None = None
        if va is not None and vb is not None:
            fa, fb = float(va), float(vb)
            if ind_key in ("T_OVER_AETI", "E_OVER_AETI"):
                if fb >= cfg.min_aeti_for_t_fraction_mm_day:
                    derived_val = round(float(np.clip(fa / fb, cfg.clip_t_fraction_min, cfg.clip_t_fraction_max)), 4)
            elif ind_key == "AETI_OVER_RET":
                if fb > 0.05:
                    derived_val = round(fa / fb, 4)
            elif ind_key == "WATER_DEFICIT_INDEX":
                if fb > 0.05:
                    derived_val = round(float(np.clip(1.0 - (fa / fb), 0.0, 1.0)), 4)
            elif ind_key in ("BIOMASS_WP", "NET_BIOMASS_WP"):
                if fb > 0.1:
                    derived_val = round((0.2222 * fa) / fb, 4)
            elif ind_key == "WATER_BALANCE_AETI_MINUS_PCP":
                derived_val = round(fa - fb, 4)

        series_out.append(
            {
                "start_date": s_date,
                "end_date": row_a["end_date"],
                "number_of_days": days,
                "input_a_value": va,
                "input_b_value": vb,
                "derived_value": derived_val,
            }
        )

    valid_d = [r["derived_value"] for r in series_out if r["derived_value"] is not None]
    if not valid_d:
        warnings.append(
            f"No valid timesteps met the physical floor threshold for '{spec['name']}' between {start} and {end}."
        )

    return {
        "is_derived": True,
        "data_source": "Derived agro-hydrological indicator computed strictly from raw FAO WaPOR v3 variables",
        "source_variables": [var_a, var_b],
        "indicator_id": ind_key,
        "name": spec["name"],
        "formula": spec["formula"],
        "unit": spec["unit"],
        "plain_definition": spec["plain_definition"],
        "how_to_read": spec["how_to_read"],
        "limits": spec["limits"],
        "input_a_variable": var_a,
        "input_a_unit": ts_a["unit"],
        "input_b_variable": var_b,
        "input_b_unit": ts_b["unit"],
        "study_area": ts_a["region"],
        "period": ts_a["actual_period"],
        "summary": {
            "mean": round(float(np.mean(valid_d)), 4) if valid_d else None,
            "min": round(float(np.min(valid_d)), 4) if valid_d else None,
            "max": round(float(np.max(valid_d)), 4) if valid_d else None,
            "std": round(float(np.std(valid_d)), 4) if valid_d else None,
            "valid_timesteps": len(valid_d),
        },
        "timeseries": series_out,
        "warnings": warnings,
    }


def generate_qgis_project_qgs(
    *,
    project_title: str,
    crs_epsg: str,
    bbox_wgs84: list[float],
    layer_Entries: list[dict[str, str]],
) -> str:
    """Generate a ready-to-open QGIS 3 XML project file (.qgs) referencing exported GeoTIFF layers."""
    xmin, ymin, xmax, ymax = bbox_wgs84
    safe_title = _xml_escape(str(project_title), {'"': "&quot;"})
    safe_crs = _xml_escape(str(crs_epsg), {'"': "&quot;"})
    layers_xml = []
    tree_xml = []
    for idx, lyr in enumerate(layer_Entries, start=1):
        lid = f"wapor_layer_{idx}"
        lname = _xml_escape(str(lyr["name"]), {'"': "&quot;"})
        lfile = _xml_escape(str(lyr["filename"]), {'"': "&quot;"})
        tree_xml.append(
            f'    <layer-tree-layer id="{lid}" name="{lname}" checked="Qt::Checked" expanded="1" source="./{lfile}" providerKey="gdal"/>'
        )
        layers_xml.append(
            f"""    <maplayer type="raster" autoRefreshEnabled="0" hasScaleBasedVisibilityFlag="0">
      <id>{lid}</id>
      <datasource>./{lfile}</datasource>
      <layername>{lname}</layername>
      <srs>
        <spatialrefsys>
          <authid>{safe_crs}</authid>
        </spatialrefsys>
      </srs>
      <provider>gdal</provider>
    </maplayer>"""
        )

    tree_block = "\n".join(tree_xml)
    layers_block = "\n".join(layers_xml)
    return f"""<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis projectname="{safe_title}" version="3.34.0-Prizren">
  <title>{safe_title}</title>
  <projectCrs>
    <spatialrefsys>
      <authid>{safe_crs}</authid>
    </spatialrefsys>
  </projectCrs>
  <layer-tree-group>
{tree_block}
  </layer-tree-group>
  <mapcanvas name="theMapCanvas">
    <extent>
      <xmin>{xmin}</xmin>
      <ymin>{ymin}</ymin>
      <xmax>{xmax}</xmax>
      <ymax>{ymax}</ymax>
    </extent>
  </mapcanvas>
  <projectlayers>
{layers_block}
  </projectlayers>
</qgis>
"""
