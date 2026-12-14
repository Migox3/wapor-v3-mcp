"""Automated unit, MCP protocol, and live smoke tests for the WaPOR v3 MCP server."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_bounds
from shapely.geometry import box

from mcp import Client, StdioServerParameters
from mcp.server.mcpserver.exceptions import ToolError
from wapordl import wapor_ts
from wapordl.toolbox import ogr_gdal
from wapordl.variable_descriptions import WAPOR3_VARS

import server as wapor_server
from wapor_client import (
    AREA_CAPS_KM2,
    MAX_TIMESTEPS,
    WaPORClient,
    WaPORDataError,
    WaPORValidationError,
    parse_variable_code,
    validate_period,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SERVER_SCRIPT = REPO_ROOT / "server.py"


# ---------------------------------------------------------------------------
# Fixtures & Synthetic Raster Builders
# ---------------------------------------------------------------------------


@pytest.fixture()
def isolated_env(tmp_path: Path):
    """Provide an isolated WaPORClient + JSONL log file wired into server.py."""
    cache_dir = tmp_path / "cache"
    log_file = tmp_path / "logs" / "tool_calls.jsonl"
    client = WaPORClient(cache_dir=cache_dir)
    # Seed a deterministic offline L3 catalog for fast offline unit tests
    client._l3_regions_mem = [
        {
            "code": "AWA",
            "caption": "Awash, Ethiopia",
            "epsg": "EPSG:32637",
            "pixel_size_m": 20.0,
            "bbox_wgs84": [39.15, 8.30, 39.45, 8.60],
        },
        {
            "code": "AW2",
            "caption": "Awash Overlap Test Region",
            "epsg": "EPSG:32637",
            "pixel_size_m": 20.0,
            "bbox_wgs84": [39.25, 8.40, 39.60, 8.70],
        },
        {
            "code": "ZAN",
            "caption": "Zankalon, Egypt",
            "epsg": "EPSG:32636",
            "pixel_size_m": 20.0,
            "bbox_wgs84": [31.40, 30.50, 31.65, 30.75],
        },
    ]
    wapor_server.set_client(client)
    wapor_server.set_log_file(log_file)
    try:
        yield client, cache_dir, log_file
    finally:
        wapor_server.set_client(None)
        wapor_server.set_log_file(None)


def _write_synthetic_multiband_tif(
    tif_path: Path,
    bands_raw: list[np.ndarray],
    bounds: tuple[float, float, float, float],
    *,
    nodata: float = -9999.0,
    scale: float | None = 0.1,
    crs: str = "EPSG:4326",
) -> None:
    """Create a synthetic Int16 GeoTIFF matching WaPOR v3 COG conventions."""
    height, width = bands_raw[0].shape
    transform = from_bounds(*bounds, width=width, height=height)
    with rasterio.open(
        tif_path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=len(bands_raw),
        dtype="int16",
        crs=crs,
        transform=transform,
        nodata=nodata,
    ) as dst:
        if scale is not None:
            dst.scales = tuple(scale for _ in bands_raw)
            dst.offsets = tuple(0.0 for _ in bands_raw)
        for idx, arr in enumerate(bands_raw, start=1):
            dst.write(arr.astype(np.int16), idx)


# ---------------------------------------------------------------------------
# 1. Environment & Variable Catalog Tests
# ---------------------------------------------------------------------------


def test_gdal_drivers_configured_without_conda_activate() -> None:
    """Verify _configure_conda_gdal_env enables both GeoTIFF and NetCDF4 plugins."""
    assert ogr_gdal.extension_in_gdal_drivers(".tif") is True
    assert ogr_gdal.extension_in_gdal_drivers(".nc") is True


def test_all_57_wapor3_variables_parse_including_4_part_quality_codes() -> None:
    """Verify all 57 WAPOR3_VARS parse cleanly, units are trimmed, and scale factors match."""
    assert len(WAPOR3_VARS) == 57
    for code in WAPOR3_VARS:
        meta = parse_variable_code(code)
        assert meta["code"] == code
        assert meta["unit"] == meta["unit"].strip()
        assert meta["level"] in ("L1", "L2", "L3")
        assert meta["frequency_code"] in ("E", "D", "M", "A")

    # 4-part codes that crash wapordl.wapor_dl's 3-token split
    qual_ndvi = parse_variable_code("L3-QUAL-NDVI-D")
    assert qual_ndvi["variable_stem"] == "QUAL-NDVI"
    assert qual_ndvi["scale_factor"] == 1.0
    assert qual_ndvi["is_dekadal_rate"] is False

    # Trimmed leading whitespace on L3-NBWP-A (' kg/m³' -> 'kg/m³')
    nbwp = parse_variable_code("L3-NBWP-A")
    assert nbwp["unit"] == "kg/m³"
    assert nbwp["scale_factor"] == 0.001

    # Distinct scale factors across families
    aeti_d = parse_variable_code("L3-AETI-D")
    assert aeti_d["scale_factor"] == 0.1
    assert aeti_d["is_dekadal_rate"] is True
    assert aeti_d["value_type"] == "daily_rate"
    assert "MEAN DAILY RATES" in aeti_d["unit_note"]

    npp_d = parse_variable_code("L2-NPP-D")
    assert npp_d["scale_factor"] == 0.001
    assert npp_d["is_dekadal_rate"] is True

    aeti_m = parse_variable_code("L2-AETI-M")
    assert aeti_m["is_dekadal_rate"] is False
    assert aeti_m["value_type"] == "monthly_total"


# ---------------------------------------------------------------------------
# 2. Exact Scaling, Nodata Masking & Dekadal Rate-vs-Total Math Tests
# ---------------------------------------------------------------------------


def test_scaling_nodata_masking_and_dekad_conversion_exact(
    isolated_env: tuple[WaPORClient, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify -9999 nodata masking BEFORE scaling, exact pixel counts, and dekad rate->total math."""
    client, cache_dir, _ = isolated_env
    bbox = [39.20, 8.35, 39.22, 8.37]

    # Band 1 (2023-02-D1, 10 days): raw [10, 20, 30, -9999] -> scaled [1.0, 2.0, 3.0], mean=2.0 mm/day
    # Band 2 (2023-02-D3, 8 days in non-leap Feb): raw [40, -9999, -9999, 60] -> scaled [4.0, 6.0], mean=5.0 mm/day
    b1 = np.array([[10, 20], [30, -9999]], dtype=np.int16)
    b2 = np.array([[40, -9999], [-9999, 60]], dtype=np.int16)
    tif_path = cache_dir / "synthetic_aeti.tif"
    _write_synthetic_multiband_tif(tif_path, [b1, b2], tuple(bbox), nodata=-9999.0, scale=0.1)

    fake_meta = {
        "cache_key": "synthetic_aeti",
        "variable": "L3-AETI-D",
        "l3_region_used": "AWA",
        "download_date": "2026-11-03T12:00:00Z",
        "bands": [
            {"start_date": "2023-02-01", "end_date": "2023-02-10", "number_of_days": 10},
            {"start_date": "2023-02-21", "end_date": "2023-02-28", "number_of_days": 8},
        ],
    }
    monkeypatch.setattr(
        client,
        "_fetch_or_load_raster",
        lambda **kwargs: {"tif_path": tif_path, "meta": fake_meta, "cache_hit": True},
    )

    # 1. Native dekadal daily rate (mm/day)
    ts_rate = client.get_timeseries(
        region=bbox,
        variable="L3-AETI-D",
        start="2023-02-01",
        end="2023-02-28",
        stat="mean",
        convert_dekad_to_total=False,
    )
    assert ts_rate["unit"] == "mm/day"
    assert ts_rate["value_type"] == "daily_rate"
    assert ts_rate["region"]["l3_region_used"] == "AWA"
    assert ts_rate["download_date"] == "2026-11-03T12:00:00Z"
    assert ts_rate["scaling_and_masking"]["scale_factor"] == 0.1
    assert ts_rate["scaling_and_masking"]["nodata_value_masked"] == -9999.0
    assert ts_rate["data"] == [
        {
            "date": "2023-02-01",
            "start_date": "2023-02-01",
            "end_date": "2023-02-10",
            "number_of_days": 10,
            "value": 2.0,
            "valid_pixel_count": 3,
        },
        {
            "date": "2023-02-21",
            "start_date": "2023-02-21",
            "end_date": "2023-02-28",
            "number_of_days": 8,
            "value": 5.0,
            "valid_pixel_count": 2,
        },
    ]

    # 2. Converted dekadal total (mm/dekad): 2.0 * 10 = 20.0 mm; 5.0 * 8 = 40.0 mm
    ts_total = client.get_timeseries(
        region=bbox,
        variable="L3-AETI-D",
        start="2023-02-01",
        end="2023-02-28",
        stat="mean",
        convert_dekad_to_total=True,
    )
    assert ts_total["unit"] == "mm/dekad"
    assert ts_total["value_type"] == "dekad_total"
    assert [row["value"] for row in ts_total["data"]] == [20.0, 40.0]

    # 3. Area summary over the period:
    # All 5 valid pixels: [1.0, 2.0, 3.0, 4.0, 6.0] -> mean=3.2, min=1.0, max=6.0, count=5
    # Time-weighted mean: (2.0*10 + 5.0*8) / 18 = 60 / 18 = 3.333333 mm/day
    # Cumulative total: 20.0 + 40.0 = 60.0 mm over 18 days
    summary = client.get_area_summary(
        region=bbox,
        variable="L3-AETI-D",
        start="2023-02-01",
        end="2023-02-28",
    )
    assert summary["unit"] == "mm/day"
    assert summary["summary"]["mean"] == pytest.approx(3.2)
    assert summary["summary"]["time_weighted_mean"] == pytest.approx(60.0 / 18.0, abs=1e-6)
    assert summary["summary"]["min"] == pytest.approx(1.0)
    assert summary["summary"]["max"] == pytest.approx(6.0)
    assert summary["summary"]["valid_pixel_count"] == 5
    assert summary["period_cumulative_total"]["value"] == pytest.approx(60.0)
    assert summary["period_cumulative_total"]["unit"] == "mm"
    assert summary["period_cumulative_total"]["total_days_covered"] == 18


def test_catalog_scale_fallback_for_0001_variables(
    isolated_env: tuple[WaPORClient, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ensure 0.001 scale factor (e.g. L3-NPP-D) is applied even if GeoTIFF band scale defaults to 1.0."""
    client, cache_dir, _ = isolated_env
    bbox = [39.20, 8.35, 39.22, 8.37]
    b1 = np.array([[1500, 2500], [-9999, 2000]], dtype=np.int16)
    tif_path = cache_dir / "synthetic_npp.tif"
    # Intentionally omit band scale (rasterio defaults scales to (1.0,))
    _write_synthetic_multiband_tif(tif_path, [b1], tuple(bbox), nodata=-9999.0, scale=None)

    fake_meta = {
        "cache_key": "synthetic_npp",
        "variable": "L3-NPP-D",
        "l3_region_used": "AWA",
        "download_date": "2026-11-03T12:00:00Z",
        "bands": [{"start_date": "2023-03-01", "end_date": "2023-03-10", "number_of_days": 10}],
    }
    monkeypatch.setattr(
        client,
        "_fetch_or_load_raster",
        lambda **kwargs: {"tif_path": tif_path, "meta": fake_meta, "cache_hit": True},
    )

    res = client.get_timeseries(region=bbox, variable="L3-NPP-D", start="2023-03-01", end="2023-03-10")
    assert res["unit"] == "gC/m²/day"
    assert res["scaling_and_masking"]["scale_factor"] == 0.001
    # [1500, 2500, 2000] * 0.001 = [1.5, 2.5, 2.0] -> mean = 2.0 gC/m²/day
    assert res["data"][0]["value"] == pytest.approx(2.0)
    assert res["data"][0]["valid_pixel_count"] == 3


# ---------------------------------------------------------------------------
# 3. Validation, Caps, and L3 Overlap Resolution Tests
# ---------------------------------------------------------------------------


def test_input_validation_plain_language_errors(
    isolated_env: tuple[WaPORClient, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify clear, plain-language error messages for dates, variables, regions, and caps."""
    client, _, _ = isolated_env

    # End date before start date
    with pytest.raises(WaPORValidationError, match="End date .* is before start date"):
        validate_period("2023-05-10", "2023-05-01")

    # Pre-2018 archive date
    with pytest.raises(WaPORValidationError, match="before WaPOR v3 archive start"):
        validate_period("2017-01-01", "2017-12-31")

    # Future start date
    with pytest.raises(WaPORValidationError, match="in the future"):
        validate_period("2099-01-01", "2099-01-10")

    # Helpful AGBP -> TBP hint and typo suggestions
    with pytest.raises(WaPORValidationError, match="TBP"):
        parse_variable_code("L3-AGBP-A")
    with pytest.raises(WaPORValidationError, match="L3-AETI-D"):
        parse_variable_code("L3-AEIT-D")

    # Inverted bounding box
    with pytest.raises(WaPORValidationError, match="xmin .* strictly less than xmax"):
        client.get_timeseries([39.3, 8.3, 39.2, 8.4], "L3-AETI-D", "2023-01-01", "2023-01-10")

    # Area cap exceeded for L3 (> 2,500 km²): 1° x 1° near equator is ~12,200 km²
    with pytest.raises(WaPORValidationError, match="exceeds the L3 per-call cap"):
        client.get_timeseries([39.0, 8.0, 40.0, 9.0], "L3-AETI-D", "2023-01-01", "2023-01-10")
    assert AREA_CAPS_KM2["L3"] == 2_500.0

    # L2 out of Africa / Near East coverage (e.g. Iowa, USA)
    with pytest.raises(WaPORValidationError, match="does not intersect WaPOR v3 Level-2 coverage"):
        client.get_timeseries([-93.7, 41.9, -93.6, 42.0], "L2-AETI-D", "2023-01-01", "2023-01-10")

    # L3 out of 37 irrigated areas (e.g. central Atlantic/Sahara)
    with pytest.raises(WaPORValidationError, match="does not intersect any of the 37 WaPOR v3 Level-3"):
        client.get_timeseries([0.1, 25.1, 0.2, 25.2], "L3-AETI-D", "2023-01-01", "2023-01-10")

    # convert_dekad_to_total rejected on monthly variable
    with pytest.raises(WaPORValidationError, match="convert_dekad_to_total=True is only valid"):
        client.get_timeseries(
            [39.20, 8.35, 39.22, 8.37],
            "L3-AETI-M",
            "2023-01-01",
            "2023-01-31",
            convert_dekad_to_total=True,
        )

    # Timestep cap (> 120 rasters) rejected BEFORE downloading any COG
    monkeypatch.setattr(
        "wapor_client.wapor3_product.generate_urls",
        lambda *args, **kwargs: tuple(f"https://example.org/r.{i:03d}.tif" for i in range(MAX_TIMESTEPS + 5)),
    )
    with pytest.raises(WaPORValidationError, match="exceeding the cap of 120 timesteps"):
        client.get_timeseries([39.20, 8.35, 39.22, 8.37], "L3-AETI-D", "2018-01-01", "2023-12-31")


def test_l3_region_overlap_selection_and_explicit_override(
    isolated_env: tuple[WaPORClient, Path, Path],
) -> None:
    """Verify deterministic L3 overlap selection, warning generation, and explicit l3_region override."""
    client, _, _ = isolated_env
    # Box [39.24, 8.42, 39.32, 8.48]:
    # Intersects AWA [39.15, 8.30, 39.45, 8.60] completely (width 0.08 x height 0.06)
    # Intersects AW2 [39.25, 8.40, 39.60, 8.70] partially (width 0.07 x height 0.06)
    overlap_bbox = [39.24, 8.42, 39.32, 8.48]

    auto_info = client._resolve_region(overlap_bbox, "L3", l3_region=None)
    assert auto_info["l3_region_used"] == "AWA"
    assert [r["code"] for r in auto_info["overlapping_l3_regions"]] == ["AWA", "AW2"]
    assert auto_info["l3_overlap_warning"] is not None
    assert "intersects 2 Level-3 regions" in auto_info["l3_overlap_warning"]

    explicit_info = client._resolve_region(overlap_bbox, "L3", l3_region="AW2")
    assert explicit_info["l3_region_used"] == "AW2"
    assert explicit_info["l3_overlap_warning"] is None


# ---------------------------------------------------------------------------
# 4. MCP Server Protocol, ToolError Preservation & JSONL Call Logging Tests
# ---------------------------------------------------------------------------


def test_mcp_inproc_tools_errors_and_jsonl_logging(
    isolated_env: tuple[WaPORClient, Path, Path],
) -> None:
    """Verify MCPServer exposes 6 core tools, preserves plain-language ToolError, and logs JSONL."""
    _, _, log_file = isolated_env

    async def _run() -> None:
        async with Client(wapor_server.mcp, mode="legacy") as client:
            tools_res = await client.list_tools()
            names = [t.name for t in tools_res.tools]
            assert names == [
                "list_variables",
                "list_l3_regions",
                "get_dataset_info",
                "get_timeseries",
                "get_area_summary",
                "manage_cache",
                "recommend_wapor_setup",
                "compute_derived_indicator",
                "compute_custom_formula",
                "analyze_spatial_weakpoints",
                "analyze_growth_stages",
                "get_nearby_validation",
                "list_references",
                "search_references",
            ]
            for tool in tools_res.tools:
                assert tool.description and len(tool.description) > 120
                assert tool.output_schema is None

            # Core MCP tools only: no resources or prompts required
            assert (await client.list_resources()).resources == []
            assert (await client.list_prompts()).prompts == []

            # Valid call: list_variables filtered to L3 dekadal
            ok_res = await client.call_tool("list_variables", {"level": "L3", "frequency": "D"})
            assert ok_res.is_error is False
            payload = json.loads(ok_res.content[0].text)
            assert payload["count"] > 0
            assert all(v["level"] == "L3" and v["frequency_code"] == "D" for v in payload["variables"])

            # Invalid call: end date before start date -> must return is_error=True WITH plain-language text!
            err_res = await client.call_tool(
                "get_timeseries",
                {
                    "region": [39.20, 8.35, 39.22, 8.37],
                    "variable": "L3-AETI-D",
                    "start": "2023-05-20",
                    "end": "2023-05-01",
                },
            )
            assert err_res.is_error is True
            err_text = err_res.content[0].text
            assert "End date (2023-05-01) is before start date (2023-05-20)" in err_text

    asyncio.run(_run())

    # Verify JSONL call/response log captured both calls
    assert log_file.is_file()
    records = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(records) == 2
    assert records[0]["tool"] == "list_variables"
    assert records[0]["status"] == "ok"
    assert records[0]["response"]["count"] > 0
    assert records[1]["tool"] == "get_timeseries"
    assert records[1]["status"] == "error"
    assert "before start date" in records[1]["error"]


def test_mcp_stdio_subprocess_roundtrip(tmp_path: Path) -> None:
    """Spawn server.py over real stdio transport and verify clean JSON-RPC framing (no stdout leaks)."""
    log_path = tmp_path / "stdio_calls.jsonl"
    cache_path = tmp_path / "stdio_cache"
    env = {
        **os.environ,
        "WAPOR_MCP_LOG_FILE": str(log_path),
        "WAPOR_MCP_CACHE_DIR": str(cache_path),
    }
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER_SCRIPT), "--transport", "stdio"],
        env=env,
        cwd=str(REPO_ROOT),
    )

    async def _run() -> None:
        async with Client(params) as client:
            tools_res = await client.list_tools()
            assert len(tools_res.tools) == 14
            cache_res = await client.call_tool("manage_cache", {"action": "status"})
            assert cache_res.is_error is False
            data = json.loads(cache_res.content[0].text)
            assert data["action"] == "status"
            assert data["cached_datasets"] == 0

    asyncio.run(_run())
    assert log_path.is_file()


# ---------------------------------------------------------------------------
# 5. Live FAO GISMGR 2.0 + COG Download, Cache Reuse & wapordl Cross-Check
# ---------------------------------------------------------------------------


def test_live_small_l3_download_cache_and_wapordl_crosscheck(tmp_path: Path) -> None:
    """Live end-to-end check on a ~1.2 km² box in Awash (AWA) across 2 dekads of L3-AETI-D."""
    client = WaPORClient(cache_dir=tmp_path / "live_cache")
    small_bbox = [39.26, 8.44, 39.27, 8.45]  # ~1.1 km x 1.1 km (~3,000 pixels at 20 m)
    period_start = "2023-01-01"
    period_end = "2023-01-20"  # 2 dekads: 2023-01-D1 and 2023-01-D2

    # 1. Live L3 region discovery
    l3_res = client.list_l3_regions(bbox_or_point=small_bbox)
    assert l3_res["total_l3_regions"] >= 37
    assert any(r["code"] == "AWA" for r in l3_res["regions"])

    # 2. Live dataset metadata
    ds_info = client.get_dataset_info("L3-AETI-D", l3_region="AWA")
    assert ds_info["variable"] == "L3-AETI-D"
    assert ds_info["unit"] == "mm/day"
    assert ds_info["scale_factor"] == 0.1
    assert ds_info["nodata_value"] == -9999.0
    assert ds_info["spatial_resolution"]["pixel_size_x"] == 20.0
    assert ds_info["spatial_resolution"]["pixel_size_y"] == 20.0
    assert ds_info["temporal_coverage"]["last_ingested_raster"] is not None

    # 3. Live get_timeseries (cache miss -> downloads clipped 2-band GeoTIFF)
    ts = client.get_timeseries(
        region=small_bbox,
        variable="L3-AETI-D",
        start=period_start,
        end=period_end,
        stat="mean",
    )
    assert ts["cache_hit"] is False
    assert ts["n_timesteps"] == 2
    assert ts["unit"] == "mm/day"
    assert ts["region"]["l3_region_used"] == "AWA"
    assert ts["download_date"].endswith("Z")
    assert all(row["valid_pixel_count"] > 0 for row in ts["data"])

    # 4. Subsequent get_area_summary on same query MUST hit local cache without re-downloading
    summary = client.get_area_summary(
        region=small_bbox,
        variable="L3-AETI-D",
        start=period_start,
        end=period_end,
    )
    assert summary["cache_hit"] is True
    assert summary["download_date"] == ts["download_date"]
    assert summary["summary"]["valid_pixel_count"] == sum(r["valid_pixel_count"] for r in ts["data"])

    # 5. Cross-check per-dekad mean against upstream wapordl.wapor_ts(method="local")
    ref_df = wapor_ts(
        region=small_bbox,
        variable="L3-AETI-D",
        period=[period_start, period_end],
        method="local",
        overview="NONE",
    )
    assert len(ref_df) == 2
    for row_mcp, (_, row_ref) in zip(ts["data"], ref_df.iterrows()):
        assert row_mcp["value"] == pytest.approx(float(row_ref["mean"]), abs=1e-4)

    # 6. Cache status & clear
    st = client.manage_cache("list")
    assert st["cached_datasets"] == 1
    assert len(st["entries"]) == 1
    cl = client.manage_cache("clear")
    assert cl["removed_files"] == 2
    assert client.manage_cache("status")["cached_datasets"] == 0


def test_reference_values_csv_and_byte_255_nodata_masking(
    isolated_env: tuple[WaPORClient, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify tests/reference_values.csv long-format schema and Byte nodata=255.0 masking (L3-T-D)."""
    import csv

    ref_csv = REPO_ROOT / "tests" / "reference_values.csv"
    assert ref_csv.is_file()
    with ref_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == [
            "area",
            "variable",
            "dekad_start_date",
            "days",
            "raw_value",
            "unit",
        ]
        rows = list(reader)

    # 3 areas * 19 dekads * 6 raw series (rate + total for AETI, T, NPP) = 342 rows
    assert len(rows) == 342
    assert {r["variable"] for r in rows} == {"L3-AETI-D", "L3-T-D", "L3-NPP-D"}
    assert {r["unit"] for r in rows} == {"mm/day", "mm", "gC/m²/day", "gC/m²"}

    # Verify Byte (uint8) GeoTIFF with nodata=255.0 (as used by L3-T-D in FAO GISMGR 2.0)
    client, cache_dir, _ = isolated_env
    bbox = [39.20, 8.35, 39.22, 8.37]
    tif_path = cache_dir / "synthetic_t_byte.tif"
    arr = np.array([[10, 20], [30, 255]], dtype=np.uint8)
    transform = from_bounds(*bbox, width=2, height=2)
    with rasterio.open(
        tif_path,
        "w",
        driver="GTiff",
        height=2,
        width=2,
        count=1,
        dtype="uint8",
        crs="EPSG:4326",
        transform=transform,
        nodata=255.0,
    ) as dst:
        dst.scales = (0.1,)
        dst.offsets = (0.0,)
        dst.write(arr, 1)

    fake_meta = {
        "cache_key": "synthetic_t_byte",
        "variable": "L3-T-D",
        "l3_region_used": "AWA",
        "download_date": "2026-11-03T12:00:00Z",
        "bands": [{"start_date": "2025-01-01", "end_date": "2025-01-10", "number_of_days": 10}],
    }
    monkeypatch.setattr(
        client,
        "_fetch_or_load_raster",
        lambda **kwargs: {"tif_path": tif_path, "meta": fake_meta, "cache_hit": True},
    )
    res = client.get_timeseries(region=bbox, variable="L3-T-D", start="2025-01-01", end="2025-01-10")
    assert res["scaling_and_masking"]["nodata_value_masked"] == 255.0
    assert res["data"][0]["valid_pixel_count"] == 3
    assert res["data"][0]["value"] == pytest.approx(2.0)

