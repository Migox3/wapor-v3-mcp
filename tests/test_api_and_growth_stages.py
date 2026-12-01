"""Comprehensive synthetic & offline tests for growth stages, dekad length conversions (8/9/10/11 days),
nodata masking, cache TTL & security guards, polygon-agnostic weakpoints, magic selection, and FastAPI endpoints.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import io
import json
import os
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from wapor_client import (  # noqa: E402
    WaPORClient,
    WaPORValidationError,
    _acquire_cache_lock,
    _parse_raster_url_dates,
)
from weakpoints import (  # noqa: E402
    analyze_polygon_weakpoints,
    compute_growth_stage_analysis,
    load_config,
)
from wapor_core import (  # noqa: E402
    DERIVED_INDICATOR_SPECS,
    generate_qgis_project_qgs,
    magic_select_connected_area,
)
import api as wapor_api  # noqa: E402

from fastapi.testclient import TestClient  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import rasterio  # noqa: E402
from rasterio.transform import from_bounds  # noqa: E402
from shapely.geometry import box, mapping  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Synthetic Growth-Stage Analysis Tests
# ---------------------------------------------------------------------------


def test_growth_stage_analysis_four_phases_and_warnings() -> None:
    """Verify 4-phase crop growth-stage partitioning, water balance totals, and warnings when T is missing or window is short."""
    cfg = load_config()
    # Build a 12-dekad synthetic crop season (120 days total)
    dekad_dates = [
        ("2024-11-01", "2024-11-10", 10, 1.5, 0.35),  # Establishment (T/AETI ~ 23%)
        ("2024-11-11", "2024-11-20", 10, 1.8, 0.45),  # Establishment (T/AETI ~ 25%)
        ("2024-11-21", "2024-11-30", 10, 2.2, 0.70),  # Establishment/Development boundary
        ("2024-12-01", "2024-12-10", 10, 3.0, 1.50),  # Development (T/AETI = 50%)
        ("2024-12-11", "2024-12-20", 10, 3.8, 2.30),  # Development (T/AETI ~ 61%)
        ("2024-12-21", "2024-12-31", 11, 4.5, 3.20),  # Peak Canopy (T/AETI ~ 71%)
        ("2025-01-01", "2025-01-10", 10, 5.2, 4.10),  # Peak Canopy (T/AETI ~ 79%)
        ("2025-01-11", "2025-01-20", 10, 5.5, 4.40),  # Peak Canopy (T/AETI = 80%)
        ("2025-01-21", "2025-01-31", 11, 5.0, 3.95),  # Peak Canopy (T/AETI = 79%)
        ("2025-02-01", "2025-02-10", 10, 4.2, 3.15),  # Peak/Senescence
        ("2025-02-11", "2025-02-20", 10, 2.8, 1.60),  # Senescence (T/AETI ~ 57%)
        ("2025-02-21", "2025-02-28", 8, 1.6, 0.72),   # Senescence (8-day Feb D3, T/AETI = 45%)
    ]
    aeti_series = [
        {"start_date": s, "end_date": e, "number_of_days": d, "value": a_val}
        for s, e, d, a_val, _ in dekad_dates
    ]
    t_series = [
        {"start_date": s, "end_date": e, "number_of_days": d, "value": t_val}
        for s, e, d, _, t_val in dekad_dates
    ]

    report = compute_growth_stage_analysis(aeti_series, t_series, config=cfg)
    assert report["total_timesteps"] == 12
    assert report["total_days"] == 120
    assert report["warnings"] == []
    assert len(report["phases"]) == 4

    phase_by_id = {p["phase_id"]: p for p in report["phases"]}
    assert set(phase_by_id.keys()) == {"establishment", "development", "peak", "senescence"}

    # Peak phase must have higher T/AETI % than establishment phase
    assert phase_by_id["peak"]["t_over_aeti_pct"] > phase_by_id["establishment"]["t_over_aeti_pct"]
    assert phase_by_id["peak"]["t_over_aeti_pct"] > 70.0
    assert phase_by_id["establishment"]["t_over_aeti_pct"] < 35.0

    # Sum of phase AETI totals must equal whole-season AETI total
    sum_phase_aeti = sum(p["aeti_total_mm"] for p in report["phases"])
    expected_aeti = sum(d * a_val for _, _, d, a_val, _ in dekad_dates)
    assert report["season_totals"]["aeti_total_mm"] == pytest.approx(expected_aeti, abs=1e-3)
    assert sum_phase_aeti == pytest.approx(expected_aeti, abs=1e-3)

    # Test missing T series -> never invents T or T/AETI, emits explicit warning
    no_t_report = compute_growth_stage_analysis(aeti_series, None, config=cfg)
    assert any("Transpiration (T) series was not provided" in w for w in no_t_report["warnings"])
    assert no_t_report["season_totals"]["t_total_mm"] is None
    assert all(p["t_total_mm"] is None and p["t_over_aeti_pct"] is None for p in no_t_report["phases"])

    # Test short window (< 4 dekads) -> emits explicit short-window warning
    short_report = compute_growth_stage_analysis(aeti_series[:2], t_series[:2], config=cfg)
    assert any("shorter than the recommended minimum season length" in w for w in short_report["warnings"])


# ---------------------------------------------------------------------------
# 2. Dekad Length Conversion (8, 9, 10, 11 Days) Synthetic Tests
# ---------------------------------------------------------------------------


def test_dekad_length_conversion_8_9_10_11_days(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify exact calendar dekad lengths (8, 9, 10, 11 days) for rates vs. totals and time-weighted summary."""
    # Check URL date parser directly on 8, 9, 10, and 11 day dekads
    d8 = _parse_raster_url_dates("WAPOR-3.L3-AETI-D.ENO.2023-02-D3.tif", "D")
    assert (d8["start_date"], d8["end_date"], int(d8["number_of_days"])) == ("2023-02-21", "2023-02-28", 8)
    d9 = _parse_raster_url_dates("WAPOR-3.L3-AETI-D.ENO.2024-02-D3.tif", "D")
    assert (d9["start_date"], d9["end_date"], int(d9["number_of_days"])) == ("2024-02-21", "2024-02-29", 9)
    d10 = _parse_raster_url_dates("WAPOR-3.L3-AETI-D.ENO.2024-03-D1.tif", "D")
    assert (d10["start_date"], d10["end_date"], int(d10["number_of_days"])) == ("2024-03-01", "2024-03-10", 10)
    d11 = _parse_raster_url_dates("WAPOR-3.L3-AETI-D.ENO.2024-03-D3.tif", "D")
    assert (d11["start_date"], d11["end_date"], int(d11["number_of_days"])) == ("2024-03-21", "2024-03-31", 11)

    client = WaPORClient(cache_dir=tmp_path / "cache")
    bbox = [39.20, 8.35, 39.22, 8.37]
    tif_path = tmp_path / "cache" / "synthetic_dekads.tif"
    tif_path.parent.mkdir(parents=True, exist_ok=True)

    # 4 bands with constant rate 3.0 mm/day (raw=30 with scale_factor=0.1) across 8, 9, 10, and 11 day dekads
    bands_meta = [
        {"start_date": "2023-02-21", "end_date": "2023-02-28", "number_of_days": 8},
        {"start_date": "2024-02-21", "end_date": "2024-02-29", "number_of_days": 9},
        {"start_date": "2024-03-01", "end_date": "2024-03-10", "number_of_days": 10},
        {"start_date": "2024-03-21", "end_date": "2024-03-31", "number_of_days": 11},
    ]
    transform = from_bounds(*bbox, width=4, height=4)
    with rasterio.open(
        tif_path,
        "w",
        driver="GTiff",
        height=4,
        width=4,
        count=4,
        dtype="int16",
        crs="EPSG:4326",
        transform=transform,
        nodata=-9999.0,
    ) as dst:
        dst.scales = (0.1, 0.1, 0.1, 0.1)
        dst.offsets = (0.0, 0.0, 0.0, 0.0)
        for b_idx, b_info in enumerate(bands_meta, start=1):
            arr = np.full((4, 4), 30, dtype=np.int16)  # 3.0 mm/day
            dst.write(arr, b_idx)
            dst.update_tags(
                b_idx,
                start_date=b_info["start_date"],
                end_date=b_info["end_date"],
                number_of_days=str(b_info["number_of_days"]),
            )

    fake_meta = {
        "cache_key": "synthetic_dekads",
        "variable": "L3-AETI-D",
        "l3_region_used": "AWA",
        "download_date": "2026-11-29T12:00:00Z",
        "bands": bands_meta,
    }
    monkeypatch.setattr(
        client,
        "_fetch_or_load_raster",
        lambda **kwargs: {"tif_path": tif_path, "meta": fake_meta, "cache_hit": True},
    )

    ts_rate = client.get_timeseries(bbox, "L3-AETI-D", "2023-02-21", "2024-03-31", convert_dekad_to_total=False)
    assert ts_rate["unit"] == "mm/day"
    assert [r["value"] for r in ts_rate["data"]] == [3.0, 3.0, 3.0, 3.0]
    assert [r["number_of_days"] for r in ts_rate["data"]] == [8, 9, 10, 11]

    ts_total = client.get_timeseries(bbox, "L3-AETI-D", "2023-02-21", "2024-03-31", convert_dekad_to_total=True)
    assert ts_total["unit"] in ("mm", "mm/dekad")
    # 3.0 mm/day * [8, 9, 10, 11] days = [24.0, 27.0, 30.0, 33.0] mm
    assert [r["value"] for r in ts_total["data"]] == [24.0, 27.0, 30.0, 33.0]

    summary = client.get_area_summary(bbox, "L3-AETI-D", "2023-02-21", "2024-03-31")
    assert summary["period_cumulative_total"]["total_days_covered"] == 38
    assert summary["period_cumulative_total"]["value"] == pytest.approx(3.0 * 38.0, abs=1e-4)


# ---------------------------------------------------------------------------
# 3. Nodata Handling Synthetic Tests (All-Nodata & Mixed-Nodata)
# ---------------------------------------------------------------------------


def test_all_nodata_and_mixed_nodata_bands_never_crash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify all-nodata bands return value=None, valid_pixel_count=0 and emit a warning without NaN crash."""
    client = WaPORClient(cache_dir=tmp_path / "cache")
    bbox = [39.20, 8.35, 39.22, 8.37]
    tif_path = tmp_path / "cache" / "all_nodata.tif"
    tif_path.parent.mkdir(parents=True, exist_ok=True)

    transform = from_bounds(*bbox, width=3, height=3)
    with rasterio.open(
        tif_path,
        "w",
        driver="GTiff",
        height=3,
        width=3,
        count=2,
        dtype="int16",
        crs="EPSG:4326",
        transform=transform,
        nodata=-9999.0,
    ) as dst:
        dst.scales = (0.1, 0.1)
        dst.offsets = (0.0, 0.0)
        # Band 1: 100% nodata (-9999)
        dst.write(np.full((3, 3), -9999, dtype=np.int16), 1)
        # Band 2: 2 valid pixels (40 -> 4.0, 60 -> 6.0), rest nodata (-9999)
        b2 = np.full((3, 3), -9999, dtype=np.int16)
        b2[0, 0] = 40
        b2[1, 1] = 60
        dst.write(b2, 2)

    bands_meta = [
        {"start_date": "2024-01-01", "end_date": "2024-01-10", "number_of_days": 10},
        {"start_date": "2024-01-11", "end_date": "2024-01-20", "number_of_days": 10},
    ]
    fake_meta = {
        "cache_key": "all_nodata",
        "variable": "L3-AETI-D",
        "l3_region_used": "AWA",
        "download_date": "2026-11-29T12:00:00Z",
        "bands": bands_meta,
    }
    monkeypatch.setattr(
        client,
        "_fetch_or_load_raster",
        lambda **kwargs: {"tif_path": tif_path, "meta": fake_meta, "cache_hit": True},
    )

    ts = client.get_timeseries(bbox, "L3-AETI-D", "2024-01-01", "2024-01-20")
    assert ts["data"][0]["value"] is None
    assert ts["data"][0]["valid_pixel_count"] == 0
    assert ts["data"][1]["value"] == pytest.approx(5.0)
    assert ts["data"][1]["valid_pixel_count"] == 2


# ---------------------------------------------------------------------------
# 4. Cache TTL (~6-Dekad Reprocessing), File Locks, Guard & File-Path Rejection
# ---------------------------------------------------------------------------


def test_cache_ttl_reprocessing_window_locks_and_security_guards(tmp_path: Path) -> None:
    """Verify ~6-dekad reprocessing TTL, L3 catalog TTL, file lock context manager, and security guards."""
    # 1. File lock acquisition & release
    lock_file = tmp_path / "test_cache_item.lock"
    with _acquire_cache_lock(lock_file):
        assert lock_file.exists()

    # 2. Catalog file freshness check
    client_fresh = WaPORClient(cache_dir=tmp_path / "c1", l3_catalog_ttl_hours=24.0)
    client_zero = WaPORClient(cache_dir=tmp_path / "c2", l3_catalog_ttl_hours=0.0)
    cat_file = tmp_path / "l3_regions.json"
    cat_file.write_text("[]", encoding="utf-8")
    assert client_fresh._is_catalog_file_fresh(cat_file) is True
    assert client_zero._is_catalog_file_fresh(cat_file) is False

    # 3. ~6-dekad (65-day) FAO reprocessing window expiry check
    meta_file = tmp_path / "recent.meta.json"
    meta_file.write_text("{}", encoding="utf-8")
    old_mtime = (datetime.now(timezone.utc) - timedelta(hours=48)).timestamp()
    os.utime(meta_file, (old_mtime, old_mtime))

    recent_end = (datetime.now(timezone.utc).date() - timedelta(days=20)).isoformat()
    historical_end = "2022-05-31"
    today_iso = datetime.now(timezone.utc).isoformat()

    # Recent raster (within 65 days) older than 24h TTL -> expired (True)
    assert client_fresh._is_raster_cache_expired(
        {"download_date": today_iso, "bands": [{"end_date": recent_end}]},
        meta_file,
    ) is True

    # Historical raster (2022) older than 24h -> NOT expired (False)
    assert client_fresh._is_raster_cache_expired(
        {"download_date": today_iso, "bands": [{"end_date": historical_end}]},
        meta_file,
    ) is False

    # 4. manage_cache("clear", confirm=False) guard
    client = WaPORClient(cache_dir=tmp_path / "guarded_cache", allow_file_paths=False)
    with pytest.raises(WaPORValidationError, match="confirm=True"):
        client.manage_cache("clear", confirm=False)

    # 5. allow_file_paths=False rejects server filesystem paths
    with pytest.raises(WaPORValidationError, match="file paths are not accepted"):
        client._resolve_region("tests/Pivot_2_Satellite_Circle.geojson", "L3")


# ---------------------------------------------------------------------------
# 5. Polygon-Agnostic Weakpoints, Magic Selection & QGIS Project (.qgs) Tests
# ---------------------------------------------------------------------------


def test_polygon_agnostic_weakpoints_magic_selection_and_qgs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify analyze_polygon_weakpoints on a non-pivot polygon, magic_select_connected_area, and .qgs XML."""
    cache_dir = tmp_path / "wp_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    bbox = [32.05, 30.60, 32.06, 30.61]
    poly = box(*bbox)

    # Create synthetic L3-AETI-D and L3-T-D cached rasters
    for var_code, base_raw in [("L3-AETI-D", 50), ("L3-T-D", 38)]:
        tif_path = cache_dir / f"{var_code}_ENO_2024-01-01_2024-01-10_test.tif"
        meta_path = cache_dir / f"{var_code}_ENO_2024-01-01_2024-01-10_test.meta.json"
        transform = from_bounds(*bbox, width=20, height=20)
        with rasterio.open(
            tif_path,
            "w",
            driver="GTiff",
            height=20,
            width=20,
            count=1,
            dtype="int16",
            crs="EPSG:4326",
            transform=transform,
            nodata=-9999.0,
        ) as dst:
            dst.scales = (0.1,)
            dst.offsets = (0.0,)
            arr = np.full((20, 20), base_raw, dtype=np.int16)
            arr[8:13, 8:13] = 15  # homogeneous low patch in the center
            arr[0:6, 0:6] = -9999  # 6x6 nodata corner
            dst.write(arr, 1)
            dst.update_tags(1, start_date="2024-01-01", end_date="2024-01-10", number_of_days="10")
        meta_path.write_text(
            json.dumps(
                {
                    "cache_key": tif_path.stem,
                    "variable": var_code,
                    "l3_region_used": "ENO",
                    "bbox_wgs84": bbox,
                    "bands": [{"start_date": "2024-01-01", "end_date": "2024-01-10", "number_of_days": 10}],
                }
            ),
            encoding="utf-8",
        )

    wp_res = analyze_polygon_weakpoints(
        cache_dir=cache_dir,
        polygon_path=None,
        geometry=poly,
        variables=("L3-AETI-D", "L3-T-D"),
        include_t_fraction=True,
    )
    assert "L3-AETI-D" in wp_res["indicators"]
    assert "T_fraction" in wp_res["indicators"]

    # Test magic_select_connected_area on the cached raster
    client = WaPORClient(cache_dir=cache_dir)
    tif_aeti = next(cache_dir.glob("L3-AETI-D_*.tif"))
    meta_aeti = json.loads(next(cache_dir.glob("L3-AETI-D_*.meta.json")).read_text(encoding="utf-8"))
    monkeypatch.setattr(
        client,
        "_fetch_or_load_raster",
        lambda **kwargs: {"tif_path": tif_aeti, "meta": meta_aeti, "cache_hit": True},
    )

    # Seed click inside the center 5x5 patch (value = 1.5 mm/day) -> selects connected patch of 25 pixels
    ms_out = magic_select_connected_area(
        client,
        lon=32.055,
        lat=30.605,
        variable="L3-AETI-D",
        start="2024-01-01",
        end="2024-01-10",
        relative_tolerance_pct=15.0,
    )
    assert ms_out["status"] == "ok"
    assert ms_out["pixel_count"] == 25
    assert ms_out["connected_pixel_count"] == 25
    assert ms_out["seed_value"] == pytest.approx(1.5, abs=0.1)
    assert ms_out["polygon_geojson"]["type"] in ("Polygon", "MultiPolygon")

    # Seed click on the nodata corner [0, 0] -> returns nodata_at_seed warning and polygon_geojson=None (never invents data)
    ms_nodata = magic_select_connected_area(
        client,
        lon=32.0501,
        lat=30.6099,
        variable="L3-AETI-D",
        start="2024-01-01",
        end="2024-01-10",
    )
    assert ms_nodata["status"] == "seed_pixel_nodata"
    assert ms_nodata["polygon_geojson"] is None
    assert "nodata" in ms_nodata["warning"].lower()

    # Verify QGIS project XML generator
    qgs_xml = generate_qgis_project_qgs(
        project_title="Test_WaPOR_Project",
        crs_epsg="EPSG:4326",
        bbox_wgs84=bbox,
        layer_Entries=[{"name": "T / AETI", "filename": "t_over_aeti.tif"}],
    )
    assert "<!DOCTYPE qgis" in qgs_xml
    assert "t_over_aeti.tif" in qgs_xml


# ---------------------------------------------------------------------------
# 6. FastAPI Endpoints, Async Jobs (Polling + SSE + CSV/JSON) & Auth Token Tests
# ---------------------------------------------------------------------------


def test_fastapi_endpoints_jobs_sse_and_auth(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify FastAPI REST endpoints, file-path rejection, background job step logs, SSE, and token guard."""
    test_cache = tmp_path / "api_cache"
    test_cache.mkdir(parents=True, exist_ok=True)
    test_client_obj = WaPORClient(cache_dir=test_cache, allow_file_paths=False)
    wapor_api.set_api_client(test_client_obj)
    monkeypatch.delenv("WAPOR_API_TOKEN", raising=False)

    api_client = TestClient(wapor_api.app)

    # 1. Health & Catalog endpoints
    r_health = api_client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"
    assert r_health.json()["allow_file_paths"] is False

    r_vars = api_client.get("/variables", params={"level": "L3", "frequency": "D"})
    assert r_vars.status_code == 200
    assert r_vars.json()["count"] > 0

    r_ind = api_client.get("/derived-indicators")
    assert r_ind.status_code == 200
    assert r_ind.json()["count"] == len(DERIVED_INDICATOR_SPECS)

    # 2. Vector upload validation
    valid_geojson = json.dumps(
        {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {"name": "TestPlot"},
                    "geometry": mapping(box(32.05, 30.60, 32.06, 30.61)),
                }
            ],
        }
    ).encode("utf-8")
    r_up = api_client.post(
        "/upload-vector",
        files={"file": ("plot.geojson", io.BytesIO(valid_geojson), "application/geo+json")},
    )
    assert r_up.status_code == 200
    assert r_up.json()["area_km2"] > 0

    r_bad_up = api_client.post(
        "/upload-vector",
        files={"file": ("malicious.exe", io.BytesIO(b"binary"), "application/octet-stream")},
    )
    assert r_bad_up.status_code == 400
    assert "Unsupported file type" in str(r_bad_up.json())

    # 3. Client file path rejection on /timeseries
    r_path_reject = api_client.post(
        "/timeseries",
        json={
            "region": "D:/WaPOR/tests/Pivot_2_Satellite_Circle.geojson",
            "variable": "L3-AETI-D",
            "start": "2024-01-01",
            "end": "2024-01-20",
        },
    )
    assert r_path_reject.status_code == 400
    assert "paths are not accepted" in str(r_path_reject.json()).lower()

    # 4. Cache clear confirmation guard
    r_clear_deny = api_client.post("/cache/clear", json={"confirm": False})
    assert r_clear_deny.status_code == 400
    assert "confirm=True" in str(r_clear_deny.json())

    # 5. Mock get_timeseries for offline job & SSE verification
    fake_ts = {
        "variable": "L3-AETI-D",
        "unit": "mm/day",
        "n_timesteps": 4,
        "region": {
            "bbox_wgs84": [32.05, 30.60, 32.06, 30.61],
            "area_km2": 1.0,
            "area_ha": 100.0,
            "l3_region_used": "ENO",
        },
        "data": [
            {"start_date": "2024-01-01", "end_date": "2024-01-10", "number_of_days": 10, "value": 1.8, "valid_pixel_count": 100},
            {"start_date": "2024-01-11", "end_date": "2024-01-20", "number_of_days": 10, "value": 3.2, "valid_pixel_count": 100},
            {"start_date": "2024-01-21", "end_date": "2024-01-31", "number_of_days": 11, "value": 5.0, "valid_pixel_count": 100},
            {"start_date": "2024-02-01", "end_date": "2024-02-10", "number_of_days": 10, "value": 2.4, "valid_pixel_count": 100},
        ],
    }
    monkeypatch.setattr(test_client_obj, "get_timeseries", lambda **kwargs: fake_ts)

    r_job = api_client.post(
        "/jobs",
        json={
            "job_type": "growth_stages",
            "params": {
                "region": [32.05, 30.60, 32.06, 30.61],
                "level": "L3",
                "start": "2024-01-01",
                "end": "2024-02-10",
                "include_transpiration": True,
            },
        },
    )
    assert r_job.status_code in (200, 202)
    job_id = r_job.json()["job_id"]

    # Stream SSE events until job completes
    r_sse = api_client.get(f"/jobs/{job_id}/events")
    assert r_sse.status_code == 200
    assert '"type": "step"' in r_sse.text
    assert '"type": "done"' in r_sse.text

    # Poll job status
    r_status = api_client.get(f"/jobs/{job_id}")
    assert r_status.status_code == 200
    assert r_status.json()["status"] == "completed"
    assert len(r_status.json()["steps"]) >= 2

    # Retrieve result as JSON and as CSV
    r_res_json = api_client.get(f"/jobs/{job_id}/result", params={"format": "json"})
    assert r_res_json.status_code == 200
    assert len(r_res_json.json()["phases"]) == 4

    r_res_csv = api_client.get(f"/jobs/{job_id}/result", params={"format": "csv"})
    assert r_res_csv.status_code == 200
    assert "phase_id" in r_res_csv.text and "establishment" in r_res_csv.text

    # 6. Token Authentication Middleware (WAPOR_API_TOKEN)
    monkeypatch.setenv("WAPOR_API_TOKEN", "super-secret-wapor-token")
    r_unauth = api_client.get("/variables")
    assert r_unauth.status_code == 401

    r_auth = api_client.get("/variables", headers={"Authorization": "Bearer super-secret-wapor-token"})
    assert r_auth.status_code == 200


# ---------------------------------------------------------------------------
# 7. Raw WaPOR v3 Provenance, Derived Labeling & Zero Post-Processed Columns
# ---------------------------------------------------------------------------


def test_raw_wapor_only_policy_and_derived_formula_labeling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify raw WaPOR outputs carry provenance, derived indicators carry is_derived+formula, and no post-processed columns exist."""
    from wapor_core import run_derived_indicators_analysis

    # 1. Verify raw vs derived fields on get_timeseries & get_area_summary
    client = WaPORClient(cache_dir=tmp_path / "raw_cache")
    bbox = [39.20, 8.35, 39.22, 8.37]
    tif_path = tmp_path / "raw_cache" / "raw_aeti.tif"
    tif_path.parent.mkdir(parents=True, exist_ok=True)
    transform = from_bounds(*bbox, width=4, height=4)
    with rasterio.open(
        tif_path,
        "w",
        driver="GTiff",
        height=4,
        width=4,
        count=1,
        dtype="int16",
        crs="EPSG:4326",
        transform=transform,
        nodata=-9999.0,
    ) as dst:
        dst.scales = (0.1,)
        dst.offsets = (0.0,)
        dst.write(np.full((4, 4), 40, dtype=np.int16), 1)

    fake_meta = {
        "cache_key": "raw_aeti",
        "variable": "L3-AETI-D",
        "l3_region_used": "AWA",
        "download_date": "2026-12-01T12:00:00Z",
        "bands": [{"start_date": "2024-03-01", "end_date": "2024-03-10", "number_of_days": 10}],
    }
    monkeypatch.setattr(
        client,
        "_fetch_or_load_raster",
        lambda **kwargs: {"tif_path": tif_path, "meta": fake_meta, "cache_hit": True},
    )

    ts_raw = client.get_timeseries(bbox, "L3-AETI-D", "2024-03-01", "2024-03-10", convert_dekad_to_total=False)
    assert ts_raw["is_derived"] is False
    assert ts_raw["source_variables"] == ["L3-AETI-D"]
    assert "L3-AETI-D" in ts_raw["formula"]

    ts_tot = client.get_timeseries(bbox, "L3-AETI-D", "2024-03-01", "2024-03-10", convert_dekad_to_total=True)
    assert ts_tot["is_derived"] is True
    assert ts_tot["source_variables"] == ["L3-AETI-D"]
    assert "number_of_days" in ts_tot["formula"]

    summary = client.get_area_summary(bbox, "L3-AETI-D", "2024-03-01", "2024-03-10")
    assert summary["is_derived"] is False
    assert summary["source_variables"] == ["L3-AETI-D"]
    assert summary["period_cumulative_total"]["is_derived"] is True
    assert summary["period_cumulative_total"]["source_variables"] == ["L3-AETI-D"]
    assert "number_of_days" in summary["period_cumulative_total"]["formula"]

    # 2. Verify derived indicator returns is_derived=True, source_variables, and visible formula
    derived = run_derived_indicators_analysis(
        client,
        region=bbox,
        indicator_id="T_OVER_AETI",
        level="L3",
        frequency="D",
        start="2024-03-01",
        end="2024-03-10",
    )
    assert derived["is_derived"] is True
    assert derived["source_variables"] == ["L3-T-D", "L3-AETI-D"]
    assert "T / AETI" in derived["formula"]

    # 3. Verify zero post-processed columns appear anywhere in MCP code, evaluate_accuracy.py, or accuracy_summary_report.json
    forbidden_post_processed = (
        "EXCLUDED_NON_RAW",
        "excluded_non_raw",
        "aeti_tot_corr",
        "aeti_uncertainty",
        "aeti_min",
        "aeti_max",
        "t_tot_corr",
        "e_tot_corr",
        "t_frac_pct",
        "npp_tot_corr",
        "agbp_kg_ha",
    )
    files_to_audit = [
        REPO_ROOT / "server.py",
        REPO_ROOT / "wapor_client.py",
        REPO_ROOT / "weakpoints.py",
        REPO_ROOT / "wapor_core" / "__init__.py",
        REPO_ROOT / "api.py",
        REPO_ROOT / "docs" / "API_NOTES.md",
        REPO_ROOT / "docs" / "TOOL_SPEC.md",
        REPO_ROOT / "README.md",
        REPO_ROOT / "tests" / "evaluate_accuracy.py",
        REPO_ROOT / "tests" / "accuracy_summary_report.json",
    ]
    for path in files_to_audit:
        if path.is_file():
            content = path.read_text(encoding="utf-8", errors="ignore")
            for token in forbidden_post_processed:
                assert token not in content, f"Forbidden post-processed token '{token}' found in {path.name}"

