"""Synthetic ground-truth validation tests for `weakpoints.py`.

Validates all 5 required capabilities on a synthetic 20 m UTM center-pivot raster stack
with planted weak spots at exact known positions, dates, areas, and indicators BEFORE
touching any real Pivot 2 data:
  1. Per-pixel z-scores for one dekad.
  2. Edge exclusion by an inward buffer given as a parameter.
  3. Connected zones with exact area in hectares.
  4. Persistence across consecutive calendar dekads (including transient, intermittent,
     and calendar-gap counterexamples).
  5. Transpiration fraction (`T / AETI`) and spatial uniformity (`CU`, `DU_lq`, `CV`).

Also verifies that every threshold is read from `weakpoints_config.toml` and that anomaly
records strictly report ONLY where, when, how large, and which indicator (no causal names).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Import weakpoints first so Conda GDAL_DATA / PROJ_DATA paths are configured before geopandas/pyogrio
import weakpoints as wp  # noqa: E402

import geopandas as gpd  # noqa: E402
import numpy as np  # noqa: E402
import rasterio  # noqa: E402
from rasterio.transform import Affine  # noqa: E402
from shapely.geometry import Point, Polygon  # noqa: E402

try:
    import pytest
except ImportError:  # pragma: no cover - fallback when executed directly without pytest
    pytest = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Synthetic Center-Pivot Dataset Builder (20 m UTM Zone 36N, 0.04 ha / pixel)
# ---------------------------------------------------------------------------

GRID_ROWS = 40
GRID_COLS = 40
PIXEL_SIZE_M = 20.0
X_ORIGIN = 400_000.0
Y_ORIGIN = 3_390_800.0
PIVOT_CENTER_X = 400_400.0
PIVOT_CENTER_Y = 3_390_400.0
PIVOT_RADIUS_M = 340.0
SYNTHETIC_CRS = "EPSG:32636"
SYNTHETIC_TRANSFORM = Affine(PIXEL_SIZE_M, 0.0, X_ORIGIN, 0.0, -PIXEL_SIZE_M, Y_ORIGIN)

DEKADS = [
    {"start_date": "2025-03-01", "end_date": "2025-03-10", "number_of_days": 10},
    {"start_date": "2025-03-11", "end_date": "2025-03-20", "number_of_days": 10},
    {"start_date": "2025-03-21", "end_date": "2025-03-31", "number_of_days": 11},
    {"start_date": "2025-04-01", "end_date": "2025-04-10", "number_of_days": 10},
]

# Known planted weak-spot specifications (all safely inside r < 310 m interior):
# Spot A (NW): 3x3 = 9 px = 0.36 ha, rows 11..13, cols 11..13 -> persistent across all 4 dekads
SPOT_A_ROWS = slice(11, 14)
SPOT_A_COLS = slice(11, 14)
SPOT_A_CENTROID_XY = (400_250.0, 3_390_550.0)
SPOT_A_BBOX_PROJ = [400_220.0, 3_390_520.0, 400_280.0, 3_390_580.0]
SPOT_A_AREA_HA = 0.36
SPOT_A_PIXELS = 9

# Spot B (SE): 2x3 = 6 px = 0.24 ha, rows 25..26, cols 24..26 -> transient in Dekad 2 ONLY
SPOT_B_ROWS = slice(25, 27)
SPOT_B_COLS = slice(24, 27)
SPOT_B_CENTROID_XY = (400_510.0, 3_390_280.0)
SPOT_B_BBOX_PROJ = [400_480.0, 3_390_260.0, 400_540.0, 3_390_300.0]
SPOT_B_AREA_HA = 0.24
SPOT_B_PIXELS = 6

# Spot C (NE): 2x2 = 4 px = 0.16 ha, rows 12..13, cols 26..27 -> normal AETI (6.0), low T (2.4)
# in Dekads 1..3 (3 consecutive dekads -> persistent in L3-T-D and T_fraction, absent in L3-AETI-D)
SPOT_C_ROWS = slice(12, 14)
SPOT_C_COLS = slice(26, 28)
SPOT_C_CENTROID_XY = (400_540.0, 3_390_540.0)
SPOT_C_BBOX_PROJ = [400_520.0, 3_390_520.0, 400_560.0, 3_390_560.0]
SPOT_C_AREA_HA = 0.16
SPOT_C_PIXELS = 4

# Spot D (SW): 1x1 = 1 px = 0.04 ha, row 26, col 13 -> single-pixel speckle (< 0.08 ha min_zone_area_ha)
SPOT_D_RC = (26, 13)


def _build_synthetic_pivot_cache(base_dir: Path) -> tuple[Path, Path]:
    """Create synthetic cached GeoTIFFs + `.meta.json` + WGS84 `.geojson` with planted weak spots."""
    cache_dir = base_dir / "synthetic_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # 1. Create circular pivot polygon in UTM (R = 340 m) and export as WGS84 GeoJSON
    circle_utm = Point(PIVOT_CENTER_X, PIVOT_CENTER_Y).buffer(PIVOT_RADIUS_M, quad_segs=64)
    gdf_wgs84 = gpd.GeoDataFrame(
        {"name": ["Synthetic Pivot"]},
        geometry=[circle_utm],
        crs=SYNTHETIC_CRS,
    ).to_crs(epsg=4326)
    geojson_path = base_dir / "synthetic_pivot.geojson"
    gdf_wgs84.to_file(geojson_path, driver="GeoJSON")
    bbox_wgs84 = [round(float(v), 6) for v in gdf_wgs84.total_bounds]

    # 2. Compute pixel-center radial distances from pivot center
    rows_idx, cols_idx = np.indices((GRID_ROWS, GRID_COLS))
    xs = X_ORIGIN + (cols_idx + 0.5) * PIXEL_SIZE_M
    ys = Y_ORIGIN - (rows_idx + 0.5) * PIXEL_SIZE_M
    dist_m = np.hypot(xs - PIVOT_CENTER_X, ys - PIVOT_CENTER_Y)

    in_raster_footprint = dist_m <= (PIVOT_RADIUS_M + 15.0)
    in_mixed_perimeter_ring = (dist_m >= 315.0) & in_raster_footprint

    # Deterministic gentle background variation (+/- 0.1 mm/day) around healthy field means
    checker = ((rows_idx + cols_idx) % 2 == 0).astype(np.float64)
    aeti_healthy = 6.0 + np.where(checker > 0, 0.1, -0.1)  # 5.9 or 6.1 mm/day
    t_healthy = np.round(0.85 * aeti_healthy, 1)  # 5.0 or 5.2 mm/day (T/AETI ~ 0.85)
    npp_healthy = 8.0 + np.where(checker > 0, 0.15, -0.15)  # 7.85 or 8.15 gC/m²/day

    aeti_bands_raw: list[np.ndarray] = []
    t_bands_raw: list[np.ndarray] = []
    npp_bands_raw: list[np.ndarray] = []

    for d_idx in range(len(DEKADS)):
        aeti = aeti_healthy.copy()
        t_val = t_healthy.copy()
        npp = npp_healthy.copy()

        # Depressed outer mixed-pixel ring (within 25 m of circle boundary: 315..355 m)
        aeti[in_mixed_perimeter_ring] = 2.0
        t_val[in_mixed_perimeter_ring] = 0.8
        npp[in_mixed_perimeter_ring] = 2.0

        # Planted Spot A: Persistent across all 4 dekads (D1..D4)
        aeti[SPOT_A_ROWS, SPOT_A_COLS] = 2.5
        t_val[SPOT_A_ROWS, SPOT_A_COLS] = 1.0  # T_fraction = 1.0 / 2.5 = 0.40
        npp[SPOT_A_ROWS, SPOT_A_COLS] = 2.5

        # Planted Spot B: Transient ONLY in Dekad 2 (d_idx == 1)
        if d_idx == 1:
            aeti[SPOT_B_ROWS, SPOT_B_COLS] = 3.0
            t_val[SPOT_B_ROWS, SPOT_B_COLS] = 1.5  # T_fraction = 1.5 / 3.0 = 0.50
            npp[SPOT_B_ROWS, SPOT_B_COLS] = 3.2

        # Planted Spot C: Partitioning anomaly in Dekads 1..3 (d_idx in 0, 1, 2)
        # Normal AETI (6.0 mm/day), depressed T (2.4 mm/day -> T_fraction = 0.40), normal NPP
        if d_idx in (0, 1, 2):
            aeti[SPOT_C_ROWS, SPOT_C_COLS] = 6.0
            t_val[SPOT_C_ROWS, SPOT_C_COLS] = 2.4

        # Planted Spot D: Isolated single-pixel speckle (1 pixel = 0.04 ha < 0.08 ha)
        aeti[SPOT_D_RC] = 2.5
        t_val[SPOT_D_RC] = 1.0
        npp[SPOT_D_RC] = 2.5

        # Encode raw integer rasters matching exact WaPOR v3 types/scales/nodata:
        # L3-AETI-D: Int16, scale=0.1, nodata=-9999
        aeti_raw = np.where(in_raster_footprint, np.rint(aeti / 0.1), -9999).astype(np.int16)
        # L3-T-D: Byte (uint8), scale=0.1, nodata=255
        t_raw = np.where(in_raster_footprint, np.rint(t_val / 0.1), 255).astype(np.uint8)
        # L3-NPP-D: Int16, scale=0.001, nodata=-9999
        npp_raw = np.where(in_raster_footprint, np.rint(npp / 0.001), -9999).astype(np.int16)

        aeti_bands_raw.append(aeti_raw)
        t_bands_raw.append(t_raw)
        npp_bands_raw.append(npp_raw)

    _write_cached_entry(
        cache_dir=cache_dir,
        cache_key="L3-AETI-D_SYN_2025-03-01_2025-04-10_synth01",
        variable="L3-AETI-D",
        bands_raw=aeti_bands_raw,
        dtype="int16",
        nodata=-9999.0,
        band_scale=0.1,
        bbox_wgs84=bbox_wgs84,
    )
    _write_cached_entry(
        cache_dir=cache_dir,
        cache_key="L3-T-D_SYN_2025-03-01_2025-04-10_synth02",
        variable="L3-T-D",
        bands_raw=t_bands_raw,
        dtype="uint8",
        nodata=255.0,
        band_scale=0.1,
        bbox_wgs84=bbox_wgs84,
    )
    # Deliberately omit GDAL band scale on NPP (defaults to 1.0) to verify 0.001 catalog scale fallback
    _write_cached_entry(
        cache_dir=cache_dir,
        cache_key="L3-NPP-D_SYN_2025-03-01_2025-04-10_synth03",
        variable="L3-NPP-D",
        bands_raw=npp_bands_raw,
        dtype="int16",
        nodata=-9999.0,
        band_scale=None,
        bbox_wgs84=bbox_wgs84,
    )

    return cache_dir, geojson_path


def _write_cached_entry(
    *,
    cache_dir: Path,
    cache_key: str,
    variable: str,
    bands_raw: list[np.ndarray],
    dtype: str,
    nodata: float,
    band_scale: float | None,
    bbox_wgs84: list[float],
) -> None:
    tif_path = cache_dir / f"{cache_key}.tif"
    meta_path = cache_dir / f"{cache_key}.meta.json"

    with rasterio.open(
        tif_path,
        "w",
        driver="GTiff",
        height=GRID_ROWS,
        width=GRID_COLS,
        count=len(bands_raw),
        dtype=dtype,
        crs=SYNTHETIC_CRS,
        transform=SYNTHETIC_TRANSFORM,
        nodata=nodata,
    ) as dst:
        if band_scale is not None:
            dst.scales = tuple(band_scale for _ in bands_raw)
            dst.offsets = tuple(0.0 for _ in bands_raw)
        for idx, arr in enumerate(bands_raw, start=1):
            dst.write(arr, idx)

    meta_obj = {
        "cache_key": cache_key,
        "variable": variable,
        "l3_region_used": "SYN",
        "l3_region_caption": "Synthetic Test Region",
        "requested_period": {"start": DEKADS[0]["start_date"], "end": DEKADS[-1]["end_date"]},
        "bbox_wgs84": bbox_wgs84,
        "area_km2": 0.3632,
        "download_date": "2026-11-04T00:00:00Z",
        "bands": [
            {
                "start_date": d["start_date"],
                "end_date": d["end_date"],
                "number_of_days": d["number_of_days"],
                "source_filename": f"{variable}.{d['start_date']}.tif",
            }
            for d in DEKADS
        ],
    }
    meta_path.write_text(json.dumps(meta_obj, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. Config Loading & Edge Exclusion (Capability 2)
# ---------------------------------------------------------------------------


def test_config_loads_all_thresholds_from_single_file() -> None:
    cfg = wp.load_config()
    assert wp.DEFAULT_CONFIG_PATH.is_file()
    assert cfg.default_inward_buffer_m == 30.0
    assert cfg.weak_z_threshold == -1.5
    assert cfg.connectivity in (4, 8)
    assert cfg.min_zone_area_ha == 0.08
    assert cfg.min_consecutive_dekads == 3
    assert cfg.min_aeti_for_t_fraction_mm_day == 0.2


def test_inward_buffer_excludes_mixed_perimeter_ring(tmp_path: Path) -> None:
    cache_dir, geojson_path = _build_synthetic_pivot_cache(tmp_path)
    aeti_stack = wp.load_cached_raster_stack(
        "L3-AETI-D",
        cache_dir=cache_dir,
        polygon_path=geojson_path,
    )
    geom_wgs84 = wp.load_polygon_wgs84(polygon_path=geojson_path)

    # Without buffer (0.0 m): perimeter mixed pixels (dist 315..340 m) are included
    buf0 = wp.compute_inward_buffer_mask(
        geom_wgs84,
        transform=aeti_stack.transform,
        out_shape=aeti_stack.data.shape[1:],
        raster_crs=aeti_stack.crs,
        inward_buffer_m=0.0,
    )
    # With 30.0 m inward buffer: eroded radius is 310 m, excluding all mixed pixels >= 315 m
    buf30 = wp.compute_inward_buffer_mask(
        geom_wgs84,
        transform=aeti_stack.transform,
        out_shape=aeti_stack.data.shape[1:],
        raster_crs=aeti_stack.crs,
        inward_buffer_m=30.0,
    )

    assert buf30["buffered_pixel_count"] < buf0["buffered_pixel_count"]
    assert buf30["excluded_edge_pixel_count"] > 100
    assert abs(buf30["nominal_pixel_area_ha"] - 0.04) < 1e-9

    # Verify every pixel included in buf30 has its center strictly within 310 m of pivot center
    rows_idx, cols_idx = np.indices((GRID_ROWS, GRID_COLS))
    xs = X_ORIGIN + (cols_idx + 0.5) * PIXEL_SIZE_M
    ys = Y_ORIGIN - (rows_idx + 0.5) * PIXEL_SIZE_M
    dist_m = np.hypot(xs - PIVOT_CENTER_X, ys - PIVOT_CENTER_Y)
    assert float(np.max(dist_m[buf30["mask"]])) <= 310.0 + 1e-6


# ---------------------------------------------------------------------------
# 2. Per-Pixel Z-Scores for One Dekad (Capability 1)
# ---------------------------------------------------------------------------


def test_single_dekad_zscores_planted_spots_and_zero_variance(tmp_path: Path) -> None:
    cache_dir, geojson_path = _build_synthetic_pivot_cache(tmp_path)
    aeti_stack = wp.load_cached_raster_stack(
        "L3-AETI-D",
        cache_dir=cache_dir,
        polygon_path=geojson_path,
    )

    z_d2 = wp.get_dekad_zscores(
        aeti_stack,
        "2025-03-11",
        polygon_path=geojson_path,
        inward_buffer_m=30.0,
    )
    z_grid = z_d2["z_scores"]
    valid_mask = z_d2["valid_mask"]

    # Standardized interior z-scores have exact mean 0 and population std 1
    interior_z = z_grid[valid_mask]
    assert abs(float(np.mean(interior_z))) < 1e-12
    assert abs(float(np.std(interior_z, ddof=0)) - 1.0) < 1e-12
    assert np.all(np.isnan(z_grid[~valid_mask]))

    # Planted weak spots A, B, and speckle D in Dekad 2 all have z << -1.5
    assert np.all(z_grid[SPOT_A_ROWS, SPOT_A_COLS] < -5.0)
    assert np.all(z_grid[SPOT_B_ROWS, SPOT_B_COLS] < -4.0)
    assert float(z_grid[SPOT_D_RC]) < -5.0

    # Planted Spot C has normal AETI (6.0 mm/day) -> z > -0.5 (not weak in AETI)
    assert np.all(z_grid[SPOT_C_ROWS, SPOT_C_COLS] > -0.5)

    # Exact weak pixel count in Dekad 2 = 9 (Spot A) + 6 (Spot B) + 1 (Spot D) = 16 pixels
    assert z_d2["weak_pixel_count"] == SPOT_A_PIXELS + SPOT_B_PIXELS + 1

    # Zero-variance constant raster returns z = 0.0 without NaN/Inf division errors
    const_grid = np.full((10, 10), 5.0, dtype=np.float64)
    z_const = wp.compute_dekad_zscores(const_grid, indicator="L3-AETI-D", unit="mm/day")
    assert z_const["zero_variance"] is True
    assert z_const["weak_pixel_count"] == 0
    assert np.all(z_const["z_scores"] == 0.0)


# ---------------------------------------------------------------------------
# 3. Connected Zones with Area in Hectares (Capability 3)
# ---------------------------------------------------------------------------


def test_connected_zones_recover_exact_positions_and_hectares(tmp_path: Path) -> None:
    cache_dir, geojson_path = _build_synthetic_pivot_cache(tmp_path)
    aeti_stack = wp.load_cached_raster_stack(
        "L3-AETI-D",
        cache_dir=cache_dir,
        polygon_path=geojson_path,
    )
    z_d2 = wp.get_dekad_zscores(
        aeti_stack,
        "2025-03-11",
        polygon_path=geojson_path,
        inward_buffer_m=30.0,
    )

    zones_d2 = wp.extract_connected_zones(
        z_d2["z_scores"],
        values_2d=z_d2["values"],
        transform=aeti_stack.transform,
        crs=aeti_stack.crs,
        indicator="L3-AETI-D",
        unit="mm/day",
        start_date="2025-03-11",
        end_date="2025-03-20",
        number_of_days=10,
    )

    # Spot A (0.36 ha) and Spot B (0.24 ha) are reported; 1-pixel Spot D (0.04 ha < 0.08 ha) is filtered
    assert zones_d2["zone_count"] == 2
    assert zones_d2["filtered_subthreshold_component_count"] == 1
    assert abs(zones_d2["total_zone_area_ha"] - (SPOT_A_AREA_HA + SPOT_B_AREA_HA)) < 1e-9

    z1, z2 = zones_d2["zones"]
    # Zone 1 -> Planted Spot A (largest: 9 pixels = 0.36 ha)
    assert z1["indicator"] == "L3-AETI-D"
    assert z1["unit"] == "mm/day"
    assert z1["start_date"] == "2025-03-11"
    assert z1["end_date"] == "2025-03-20"
    assert z1["pixel_count"] == SPOT_A_PIXELS
    assert abs(z1["area_ha"] - SPOT_A_AREA_HA) < 1e-9
    assert (z1["centroid_x"], z1["centroid_y"]) == SPOT_A_CENTROID_XY
    assert z1["bbox_projected"] == SPOT_A_BBOX_PROJ
    assert abs(z1["mean_value"] - 2.5) < 1e-6

    # Zone 2 -> Planted Spot B (transient: 6 pixels = 0.24 ha)
    assert z2["pixel_count"] == SPOT_B_PIXELS
    assert abs(z2["area_ha"] - SPOT_B_AREA_HA) < 1e-9
    assert (z2["centroid_x"], z2["centroid_y"]) == SPOT_B_CENTROID_XY
    assert z2["bbox_projected"] == SPOT_B_BBOX_PROJ
    assert abs(z2["mean_value"] - 3.0) < 1e-6


# ---------------------------------------------------------------------------
# 4. Persistence Across Consecutive Dekads (Capability 4)
# ---------------------------------------------------------------------------


def test_persistence_distinguishes_persistent_transient_intermittent_and_gapped(tmp_path: Path) -> None:
    cache_dir, geojson_path = _build_synthetic_pivot_cache(tmp_path)

    # Full multi-indicator run on synthetic cache with 30 m inward buffer
    report = wp.analyze_polygon_weakpoints(
        cache_dir=cache_dir,
        polygon_path=geojson_path,
        inward_buffer_m=30.0,
    )

    # 1. L3-AETI-D: Only Spot A (4 consecutive dekads, 0.36 ha) is persistent; Spot B (1 dekad) is NOT
    aeti_rep = report["indicators"]["L3-AETI-D"]
    assert aeti_rep["persistent_zone_count"] == 1
    p_aeti = aeti_rep["persistent_zones"][0]
    assert p_aeti["indicator"] == "L3-AETI-D"
    assert p_aeti["start_date"] == "2025-03-01"
    assert p_aeti["end_date"] == "2025-04-10"
    assert p_aeti["consecutive_dekad_count"] == 4
    assert p_aeti["dekad_start_dates"] == [d["start_date"] for d in DEKADS]
    assert abs(p_aeti["area_ha"] - SPOT_A_AREA_HA) < 1e-9
    assert p_aeti["pixel_count"] == SPOT_A_PIXELS
    assert (p_aeti["centroid_x"], p_aeti["centroid_y"]) == SPOT_A_CENTROID_XY

    # 2. L3-NPP-D (also verifies 0.001 catalog scale fallback when GeoTIFF band scale was unset):
    npp_rep = report["indicators"]["L3-NPP-D"]
    assert npp_rep["unit"] == "gC/m²/day"
    assert npp_rep["persistent_zone_count"] == 1
    assert abs(npp_rep["persistent_zones"][0]["mean_value"] - 2.5) < 1e-6
    assert abs(npp_rep["persistent_zones"][0]["area_ha"] - SPOT_A_AREA_HA) < 1e-9

    # 3. L3-T-D (Byte nodata=255) & T_fraction: BOTH Spot A (4 dekads, 0.36 ha) AND Spot C
    #    (3 consecutive dekads 2025-03-01..2025-03-31, 0.16 ha) are persistent!
    for ind_name in ("L3-T-D", "T_fraction"):
        ind_rep = report["indicators"][ind_name]
        assert ind_rep["persistent_zone_count"] == 2
        pz_spot_a, pz_spot_c = ind_rep["persistent_zones"]

        assert pz_spot_a["consecutive_dekad_count"] == 4
        assert abs(pz_spot_a["area_ha"] - SPOT_A_AREA_HA) < 1e-9
        assert (pz_spot_a["centroid_x"], pz_spot_a["centroid_y"]) == SPOT_A_CENTROID_XY

        assert pz_spot_c["indicator"] == ind_name
        assert pz_spot_c["start_date"] == "2025-03-01"
        assert pz_spot_c["end_date"] == "2025-03-31"
        assert pz_spot_c["consecutive_dekad_count"] == 3
        assert pz_spot_c["dekad_start_dates"] == ["2025-03-01", "2025-03-11", "2025-03-21"]
        assert abs(pz_spot_c["area_ha"] - SPOT_C_AREA_HA) < 1e-9
        assert (pz_spot_c["centroid_x"], pz_spot_c["centroid_y"]) == SPOT_C_CENTROID_XY

    # 4. Counterexample check: intermittent (D1, D2, D4; healthy in D3) & calendar gap
    base_z = np.zeros((10, 10), dtype=np.float64)
    weak_z = base_z.copy()
    weak_z[2:5, 2:5] = -3.0  # 3x3 = 9 px = 0.36 ha

    # Intermittent: weak in D1, D2, healthy in D3, weak in D4 -> max consecutive = 2 < 3
    intermittent_records = [
        {"start_date": "2025-03-01", "end_date": "2025-03-10", "z_scores": weak_z},
        {"start_date": "2025-03-11", "end_date": "2025-03-20", "z_scores": weak_z},
        {"start_date": "2025-03-21", "end_date": "2025-03-31", "z_scores": base_z},
        {"start_date": "2025-04-01", "end_date": "2025-04-10", "z_scores": weak_z},
    ]
    pers_intermittent = wp.analyze_persistence(
        intermittent_records,
        transform=SYNTHETIC_TRANSFORM,
        crs=SYNTHETIC_CRS,
        indicator="L3-AETI-D",
        unit="mm/day",
    )
    assert pers_intermittent["persistent_zone_count"] == 0
    assert int(np.max(pers_intermittent["max_consecutive_dekads"])) == 2
    assert int(np.max(pers_intermittent["weak_dekad_count"])) == 3

    # Calendar gap: weak in D1, D2, and D4 (with D3 missing completely -> 12-day gap) -> max consecutive = 2 < 3
    gapped_records = [
        {"start_date": "2025-03-01", "end_date": "2025-03-10", "z_scores": weak_z},
        {"start_date": "2025-03-11", "end_date": "2025-03-20", "z_scores": weak_z},
        {"start_date": "2025-04-01", "end_date": "2025-04-10", "z_scores": weak_z},
    ]
    pers_gapped = wp.analyze_persistence(
        gapped_records,
        transform=SYNTHETIC_TRANSFORM,
        crs=SYNTHETIC_CRS,
        indicator="L3-AETI-D",
        unit="mm/day",
    )
    assert len(pers_gapped["calendar_gaps"]) == 1
    assert pers_gapped["persistent_zone_count"] == 0
    assert int(np.max(pers_gapped["max_consecutive_dekads"])) == 2


# ---------------------------------------------------------------------------
# 5. Transpiration Fraction & Spatial Uniformity (Capability 5)
# ---------------------------------------------------------------------------


def test_transpiration_fraction_and_uniformity_exact_math() -> None:
    # Transpiration fraction: test exact ratio, low-AETI (< 0.2 mm/day) masking, and [0, 1] clipping
    aeti = np.array(
        [
            [5.0, 4.0, 0.1, 2.0],
            [5.0, 4.0, 0.0, 2.0],
            [5.0, 4.0, 5.0, 5.0],
        ],
        dtype=np.float64,
    )
    t_val = np.array(
        [
            [4.0, 2.0, 0.1, 2.1],  # 2.1 / 2.0 = 1.05 -> clipped to 1.0
            [4.0, 2.0, 0.0, 1.0],
            [4.0, 2.0, 4.0, 4.0],
        ],
        dtype=np.float64,
    )
    tf = wp.compute_transpiration_fraction(t_val, aeti, start_date="2025-03-01", end_date="2025-03-10")
    assert tf["low_aeti_excluded_pixel_count"] == 2
    assert tf["valid_pixel_count"] == 10
    assert np.isnan(tf["t_fraction"][0, 2])
    assert np.isnan(tf["t_fraction"][1, 2])
    assert abs(float(tf["t_fraction"][0, 0]) - 0.8) < 1e-9
    assert abs(float(tf["t_fraction"][0, 1]) - 0.5) < 1e-9
    assert abs(float(tf["t_fraction"][0, 3]) - 1.0) < 1e-9

    # Spatial uniformity: closed-form hand calculation on 12 valid pixels:
    # Three pixels at 2.0 and nine pixels at 6.0 -> mean = (6 + 54) / 12 = 5.0
    # |x - 5.0|: three of 3.0 and nine of 1.0 -> MAD = (9 + 9) / 12 = 1.5 -> CU = 100 * (1 - 1.5 / 5.0) = 70.0%
    # Low quarter (n_lq = floor(12 * 0.25) = 3): [2.0, 2.0, 2.0] -> lq_mean = 2.0 -> DU_lq = 100 * (2.0 / 5.0) = 40.0%
    # Population variance = (3 * 9.0 + 9 * 1.0) / 12 = 3.0 -> std = sqrt(3.0) -> CV = sqrt(3.0) / 5.0
    vals_12 = np.array(
        [
            [2.0, 2.0, 2.0, 6.0],
            [6.0, 6.0, 6.0, 6.0],
            [6.0, 6.0, 6.0, 6.0],
        ],
        dtype=np.float64,
    )
    u = wp.compute_uniformity(vals_12, indicator="L3-AETI-D", unit="mm/day")
    assert u["valid_pixel_count"] == 12
    assert abs(u["mean"] - 5.0) < 1e-9
    assert abs(u["cu_pct"] - 70.0) < 1e-6
    assert abs(u["du_lq_pct"] - 40.0) < 1e-6
    assert abs(u["cv"] - (np.sqrt(3.0) / 5.0)) < 1e-6
    assert u["benchmark_flags"] == {
        "cu_below_min_benchmark": True,
        "du_lq_below_min_benchmark": True,
        "cv_above_max_benchmark": True,
    }

    # Perfectly uniform field -> CU = 100%, DU_lq = 100%, CV = 0.0
    u_flat = wp.compute_uniformity(np.full((4, 4), 5.5), indicator="L3-AETI-D", unit="mm/day")
    assert u_flat["cu_pct"] == 100.0
    assert u_flat["du_lq_pct"] == 100.0
    assert u_flat["cv"] == 0.0
    assert u_flat["benchmark_flags"] == {
        "cu_below_min_benchmark": False,
        "du_lq_below_min_benchmark": False,
        "cv_above_max_benchmark": False,
    }


# ---------------------------------------------------------------------------
# 6. Strict Reporting Contract: No Causal Attribution Labels Anywhere
# ---------------------------------------------------------------------------


def test_anomaly_reports_contain_only_where_when_how_large_and_indicator(tmp_path: Path) -> None:
    cache_dir, geojson_path = _build_synthetic_pivot_cache(tmp_path)
    report = wp.analyze_polygon_weakpoints(
        cache_dir=cache_dir,
        polygon_path=geojson_path,
        inward_buffer_m=30.0,
    )
    serialized = json.dumps(report, ensure_ascii=False).lower()

    forbidden_causal_terms = (
        "cause",
        "nozzle",
        "clog",
        "sprinkler",
        "salin",
        "waterlog",
        "pest",
        "disease",
        "fung",
        "nutrient",
        "nitrogen",
        "fertiliz",
        "compaction",
        "leak",
        "pressure",
        "malfunction",
        "drought",
        "deficit",
        "wind drift",
    )
    for term in forbidden_causal_terms:
        assert term not in serialized, f"Forbidden causal term '{term}' appeared in output JSON."

    # Verify exact allowed factual schema keys on both single-dekad zones and persistent zones
    expected_dekad_zone_keys = {
        "zone_id",
        "indicator",
        "unit",
        "start_date",
        "end_date",
        "number_of_days",
        "area_ha",
        "pixel_count",
        "mean_value",
        "min_value",
        "max_value",
        "mean_z_score",
        "min_z_score",
        "crs",
        "centroid_x",
        "centroid_y",
        "centroid_lon",
        "centroid_lat",
        "bbox_projected",
        "bbox_wgs84",
        "geometry_wgs84",
        "centroid_row",
        "centroid_col",
        "row_min",
        "row_max",
        "col_min",
        "col_max",
    }
    z_sample = report["indicators"]["L3-AETI-D"]["dekads"][1]["zones"][0]
    assert set(z_sample.keys()) == expected_dekad_zone_keys


# ---------------------------------------------------------------------------
# 7. Polygon-Agnostic Analysis on a New Non-Pivot Polygon (No Pivot 2 Default)
# ---------------------------------------------------------------------------


def test_polygon_weakpoints_on_new_non_pivot_polygon(tmp_path: Path) -> None:
    """Verify weakpoints analysis works on an unrelated concave L-shaped polygon and has no Pivot 2 fallback."""
    import wapor_core

    # Confirm Pivot 2 defaults/helpers are no longer exposed on default paths
    assert not hasattr(wp, "DEFAULT_PIVOT2_GEOJSON")
    assert not hasattr(wp, "analyze_pivot2_weakpoints")
    assert not hasattr(wapor_core, "analyze_pivot2_weakpoints")

    # Calling polygon loaders/analyzers without geometry or polygon_path must fail explicitly
    try:
        wp.load_polygon_wgs84()
        raise AssertionError("Expected ValueError when neither geometry nor polygon_path is given.")
    except ValueError:
        pass

    # Build a concave L-shaped farm block in Bekaa Valley (EPSG:32636, ~35.95 E, 33.80 N)
    crs = "EPSG:32636"
    x0, y0 = 770_000.0, 3_744_600.0
    rows, cols = 30, 30
    px = 20.0
    transform = Affine(px, 0.0, x0, 0.0, -px, y0)

    # 520 m x 520 m outer footprint minus 220 m x 220 m NE cutout -> concave L-shaped block
    l_shape_utm = Polygon(
        [
            (x0 + 40.0, y0 - 560.0),   # SW
            (x0 + 560.0, y0 - 560.0),  # SE
            (x0 + 560.0, y0 - 260.0),  # Mid-East
            (x0 + 340.0, y0 - 260.0),  # Inner corner
            (x0 + 340.0, y0 - 40.0),   # Mid-North
            (x0 + 40.0, y0 - 40.0),    # NW
            (x0 + 40.0, y0 - 560.0),
        ]
    )
    gdf_wgs84 = gpd.GeoDataFrame({"name": ["Bekaa L-Block"]}, geometry=[l_shape_utm], crs=crs).to_crs(epsg=4326)
    l_shape_wgs84 = gdf_wgs84.geometry.iloc[0]
    geojson_path = tmp_path / "bekaa_l_block.geojson"
    gdf_wgs84.to_file(geojson_path, driver="GeoJSON")
    bbox_wgs84 = [round(float(v), 6) for v in gdf_wgs84.total_bounds]

    cache_dir = tmp_path / "bekaa_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    rows_idx, cols_idx = np.indices((rows, cols))
    checker = ((rows_idx + cols_idx) % 2 == 0).astype(np.float64)
    aeti_base = 5.5 + np.where(checker > 0, 0.1, -0.1)
    t_base = 4.6 + np.where(checker > 0, 0.1, -0.1)

    # Plant a 3x3 persistent weak zone (0.36 ha) inside the southern wing (rows 20..22, cols 16..18)
    # and a 2x2 transient dip (0.16 ha) ONLY in Dekad 2 in the western wing (rows 7..8, cols 6..7)
    aeti_bands: list[np.ndarray] = []
    t_bands: list[np.ndarray] = []
    for d_idx in range(len(DEKADS)):
        aeti = aeti_base.copy()
        t_val = t_base.copy()
        if d_idx in (0, 1, 2):  # 3 consecutive dekads -> persistent
            aeti[20:23, 16:19] = 2.0
            t_val[20:23, 16:19] = 0.8
        if d_idx == 1:  # transient only in 1 dekad
            aeti[7:9, 6:8] = 2.1
            t_val[7:9, 6:8] = 0.9
        aeti_bands.append(np.rint(aeti / 0.1).astype(np.int16))
        t_bands.append(np.rint(t_val / 0.1).astype(np.uint8))

    for var_code, bands_raw, dtype, nodata in (
        ("L3-AETI-D", aeti_bands, "int16", -9999.0),
        ("L3-T-D", t_bands, "uint8", 255.0),
    ):
        ckey = f"{var_code}_BKA_2025-03-01_2025-04-10_lblock"
        with rasterio.open(
            cache_dir / f"{ckey}.tif",
            "w",
            driver="GTiff",
            height=rows,
            width=cols,
            count=len(bands_raw),
            dtype=dtype,
            crs=crs,
            transform=transform,
            nodata=nodata,
        ) as dst:
            dst.scales = tuple(0.1 for _ in bands_raw)
            dst.offsets = tuple(0.0 for _ in bands_raw)
            for idx, arr in enumerate(bands_raw, start=1):
                dst.write(arr, idx)
        (cache_dir / f"{ckey}.meta.json").write_text(
            json.dumps(
                {
                    "cache_key": ckey,
                    "variable": var_code,
                    "l3_region_used": "BKA",
                    "l3_region_caption": "Bekaa",
                    "requested_period": {"start": DEKADS[0]["start_date"], "end": DEKADS[-1]["end_date"]},
                    "bbox_wgs84": bbox_wgs84,
                    "area_km2": 0.222,
                    "download_date": "2026-12-01T00:00:00Z",
                    "bands": [
                        {
                            "start_date": d["start_date"],
                            "end_date": d["end_date"],
                            "number_of_days": d["number_of_days"],
                            "source_filename": f"{var_code}.{d['start_date']}.tif",
                        }
                        for d in DEKADS
                    ],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    # Calling analyze_polygon_weakpoints without geometry or polygon_path must raise ValueError
    try:
        wp.analyze_polygon_weakpoints(cache_dir=cache_dir, variables=("L3-AETI-D", "L3-T-D"))
        raise AssertionError("Expected ValueError when neither geometry nor polygon_path is given.")
    except ValueError:
        pass

    # Run directly from in-memory Shapely geometry (no file path needed)
    rep_geom = wp.analyze_polygon_weakpoints(
        cache_dir=cache_dir,
        geometry=l_shape_wgs84,
        variables=("L3-AETI-D", "L3-T-D"),
        inward_buffer_m=20.0,
    )
    # Also verify polygon_path produces identical results
    rep_path = wp.analyze_polygon_weakpoints(
        cache_dir=cache_dir,
        polygon_path=geojson_path,
        variables=("L3-AETI-D", "L3-T-D"),
        inward_buffer_m=20.0,
    )

    for rep in (rep_geom, rep_path):
        assert set(rep["indicators"].keys()) == {"L3-AETI-D", "L3-T-D", "T_fraction"}
        for ind in ("L3-AETI-D", "L3-T-D", "T_fraction"):
            ind_rep = rep["indicators"][ind]
            assert ind_rep["l3_region_used"] == "BKA"
            assert ind_rep["persistent_zone_count"] == 1
            pz = ind_rep["persistent_zones"][0]
            assert pz["consecutive_dekad_count"] == 3
            assert pz["pixel_count"] == 9
            assert abs(pz["area_ha"] - 0.36) < 1e-9
            # Southern wing planted block: rows 20..22, cols 16..18 -> centroid x = x0 + 17.5*20, y = y0 - 21.5*20
            assert abs(pz["centroid_x"] - (x0 + 350.0)) < 1e-6
            assert abs(pz["centroid_y"] - (y0 - 430.0)) < 1e-6
            # Uniformity metrics are computed and valid
            assert 0.0 < ind_rep["uniformity"][0]["cu_pct"] <= 100.0
            assert 0.0 < ind_rep["uniformity"][0]["du_lq_pct"] <= 100.0
            assert ind_rep["uniformity"][0]["cv"] >= 0.0


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as _tmp:
        _p = Path(_tmp)
        test_config_loads_all_thresholds_from_single_file()
        test_inward_buffer_excludes_mixed_perimeter_ring(_p / "t1")
        test_single_dekad_zscores_planted_spots_and_zero_variance(_p / "t2")
        test_connected_zones_recover_exact_positions_and_hectares(_p / "t3")
        test_persistence_distinguishes_persistent_transient_intermittent_and_gapped(_p / "t4")
        test_transpiration_fraction_and_uniformity_exact_math()
        test_anomaly_reports_contain_only_where_when_how_large_and_indicator(_p / "t5")
        test_polygon_weakpoints_on_new_non_pivot_polygon(_p / "t6")
        print("ALL SYNTHETIC WEAKPOINTS TESTS PASSED.")
