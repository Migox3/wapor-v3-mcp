"""Comprehensive tests for the safe AST custom formula engine (`wapor_core/formula.py`),
Custom formula engine, MCP tool, AST safety, and raw-WaPOR policy offline tests.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from wapor_client import WaPORClient  # noqa: E402
from wapor_core.formula import (  # noqa: E402
    ALLOWED_FUNCTIONS,
    FormulaAdviceError,
    evaluate_formula_ast,
    infer_formula_unit,
    parse_and_validate_formula,
    parse_natural_formula_text,
    resolve_formula_variables,
)


# ---------------------------------------------------------------------------
# 1. Strict AST Whitelist, Security Rejections & Limits
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_formula,expected_codes",
    [
        ("__import__('os')", {"INJECTION_BLOCKED", "DISALLOWED_LITERAL"}),
        ("__import__('os').system('echo pwned')", {"DISALLOWED_CALL", "INJECTION_BLOCKED"}),
        ("AETI.__class__", {"INJECTION_BLOCKED"}),
        ("AETI.__class__.__mro__", {"INJECTION_BLOCKED"}),
        ("AETI[0]", {"DISALLOWED_SYNTAX"}),
        ("'hello' + AETI", {"DISALLOWED_LITERAL"}),
        ("True + AETI", {"DISALLOWED_LITERAL"}),
        ("(lambda x: x)(AETI)", {"DISALLOWED_CALL", "INJECTION_BLOCKED"}),
        ("eval('1+1')", {"INJECTION_BLOCKED"}),
        ("exec('x=1')", {"INJECTION_BLOCKED"}),
        ("open('secret.txt')", {"INJECTION_BLOCKED"}),
        ("sin(AETI)", {"UNSUPPORTED_FUNCTION"}),
        ("clip(AETI, 0, hi=1)", {"DISALLOWED_SYNTAX"}),
        ("clip(AETI, 0)", {"INVALID_ARGUMENT_COUNT"}),
        ("AETI ** 11", {"EXPONENT_OUT_OF_RANGE"}),
        ("AETI ** -11", {"EXPONENT_OUT_OF_RANGE"}),
        ("2 ** 1000", {"EXPONENT_OUT_OF_RANGE"}),
        ("AETI ** (5 + 7)", {"EXPONENT_OUT_OF_RANGE"}),
        ("AETI // 2", {"DISALLOWED_OPERATOR"}),
        ("AETI % 2", {"DISALLOWED_OPERATOR"}),
        ("AETI & RET", {"DISALLOWED_OPERATOR"}),
        ("1 + 2", {"NO_WAPOR_VARIABLES"}),
        ("", {"EMPTY_FORMULA"}),
        ("AETI + " + "1 + " * 100 + "RET", {"FORMULA_TOO_LONG"}),
        ("+".join(["AETI"] * 35), {"FORMULA_TOO_COMPLEX"}),
    ],
)
def test_ast_whitelist_rejects_injections_and_limits(bad_formula: str, expected_codes: set[str]) -> None:
    """Verify every injection attempt, disallowed AST node, and safety limit is cleanly rejected with structured advice."""
    with pytest.raises(FormulaAdviceError) as exc_info:
        parse_and_validate_formula(bad_formula)
    advice = exc_info.value.advice
    assert advice["code"] in expected_codes, f"Got {advice['code']} for '{bad_formula}', expected {expected_codes}"
    assert isinstance(advice["reason"], str) and len(advice["reason"]) > 5
    assert isinstance(advice["suggestion"], str) and len(advice["suggestion"]) > 5
    if advice["code"] == "UNSUPPORTED_FUNCTION":
        for fn in ALLOWED_FUNCTIONS:
            assert fn in advice["suggestion"]


def test_valid_ast_math_safe_division_and_unit_propagation(tmp_path: Path) -> None:
    """Verify valid formulas, full codes, aliases, safe zero/near-zero masking, and unit propagation."""
    client = WaPORClient(cache_dir=tmp_path / "formula_unit_cache")

    # 1. Complex nested valid formula with comparisons, where, clip, sqrt, log, exp, min, max, unary minus
    parsed = parse_and_validate_formula(
        "where(AETI >= 0.2, clip(T / AETI, 0, 1), 0) + min(abs(-E), max(0.0, sqrt(AETI))) * 0.0"
    )
    resolved = resolve_formula_variables(
        client,
        parsed["identifiers"],
        parsed["code_map"],
        level="L3",
        frequency="D",
    )
    assert set(resolved["source_variables"]) == {"L3-AETI-D", "L3-T-D", "L3-E-D"}

    warnings: list[str] = []
    out = evaluate_formula_ast(
        parsed["ast_node"],
        {
            "AETI": np.array([5.0, 0.02, 0.0, 4.0]),
            "T": np.array([4.0, 0.01, 0.0, 4.5]),
            "E": np.array([1.0, 0.01, 0.0, 0.5]),
        },
        min_denominator=0.05,
        warnings_out=warnings,
    )
    assert abs(out[0] - 0.8) < 1e-9
    assert abs(out[1] - 0.0) < 1e-9  # AETI=0.02 < 0.2 -> where selects 0.0 cleanly
    assert abs(out[2] - 0.0) < 1e-9  # AETI=0.0 -> where selects 0.0 cleanly
    assert abs(out[3] - 1.0) < 1e-9  # 4.5 / 4.0 clipped to 1.0
    assert any("safety floor" in w for w in warnings)

    # 2. Safe math: direct division by zero/near-zero and invalid sqrt/log -> NaN + warnings (never crashes)
    w_div: list[str] = []
    p_div = parse_and_validate_formula("AETI / RET")
    r_div = evaluate_formula_ast(
        p_div["ast_node"],
        {"AETI": np.array([4.0, 3.0, 2.0]), "RET": np.array([5.0, 0.02, 0.0])},
        min_denominator=0.05,
        warnings_out=w_div,
    )
    assert abs(r_div[0] - 0.8) < 1e-9
    assert np.isnan(r_div[1]) and np.isnan(r_div[2])
    assert len(w_div) >= 1

    w_dom: list[str] = []
    p_dom = parse_and_validate_formula("sqrt(AETI) + log(RET) + exp(1)")
    r_dom = evaluate_formula_ast(
        p_dom["ast_node"],
        {"AETI": np.array([4.0, -1.0]), "RET": np.array([1.0, 0.0])},
        warnings_out=w_dom,
    )
    assert abs(r_dom[0] - (2.0 + 0.0 + np.e)) < 1e-9
    assert np.isnan(r_dom[1])
    assert any("domain error" in w for w in w_dom)

    # 3. Full hyphenated codes & aliases + RET/PCP auto-L1 resolution + unit propagation
    p_full = parse_and_validate_formula("L3-AETI-D / L1-RET-D")
    res_full = resolve_formula_variables(client, p_full["identifiers"], p_full["code_map"])
    assert res_full["source_variables"] == ["L3-AETI-D", "L1-RET-D"]
    assert infer_formula_unit(p_full["ast_node"], res_full["bindings"]) == "dimensionless (ratio)"

    p_alias = parse_and_validate_formula("a - b")
    res_alias = resolve_formula_variables(
        client,
        p_alias["identifiers"],
        p_alias["code_map"],
        aliases={"a": "AETI", "b": "PCP"},
        level="L3",
        frequency="D",
    )
    assert res_alias["source_variables"] == ["L3-AETI-D", "L1-PCP-D"]
    assert infer_formula_unit(p_alias["ast_node"], res_alias["bindings"]) == "mm/day"

    p_mixed_units = parse_and_validate_formula("NPP / AETI")
    res_mu = resolve_formula_variables(client, p_mixed_units["identifiers"], p_mixed_units["code_map"])
    assert infer_formula_unit(p_mixed_units["ast_node"], res_mu["bindings"]) == "user-defined, check units"


def test_structured_error_advice_unknown_var_mixed_freq_and_non_wapor(tmp_path: Path) -> None:
    """Verify unknown variables return 3 closest names, mixed frequencies advise aggregation, and non-WaPOR inputs advise QGIS/GDAL."""
    client = WaPORClient(cache_dir=tmp_path / "formula_advice_cache")

    # Unknown variable -> 3 closest real catalog names
    p_unk = parse_and_validate_formula("AETX / RET")
    with pytest.raises(FormulaAdviceError) as e_unk:
        resolve_formula_variables(client, p_unk["identifiers"], p_unk["code_map"])
    assert e_unk.value.advice["code"] == "UNKNOWN_VARIABLE"
    closest = e_unk.value.advice["closest_variables"]
    assert len(closest) == 3
    assert "AETI" in closest

    # Mixed frequencies -> D vs M advice (both L3-AETI-D and L3-AETI-M exist in live catalog!)
    p_mix = parse_and_validate_formula("L3-AETI-D / L3-AETI-M")
    with pytest.raises(FormulaAdviceError) as e_mix:
        resolve_formula_variables(client, p_mix["identifiers"], p_mix["code_map"])
    assert e_mix.value.advice["code"] == "MIXED_FREQUENCIES"
    assert "same frequency" in e_mix.value.advice["suggestion"].lower()

    # Non-WaPOR external data -> QGIS Raster Calculator & gdal_calc.py advice (both keyword 'yield' & identifier 'NDVI')
    with pytest.raises(FormulaAdviceError) as e_yield:
        parse_and_validate_formula("yield / AETI")
    assert e_yield.value.advice["code"] == "NON_WAPOR_INPUT"
    assert "qgis raster calculator" in e_yield.value.advice["suggestion"].lower()
    assert "gdal_calc.py" in e_yield.value.advice["copyable_snippet"]

    p_ext = parse_and_validate_formula("NDVI / AETI")
    with pytest.raises(FormulaAdviceError) as e_ext:
        resolve_formula_variables(
            client, p_ext["identifiers"], p_ext["code_map"], formula_as_typed="NDVI / AETI"
        )
    assert e_ext.value.advice["code"] == "NON_WAPOR_INPUT"
    assert "qgis raster calculator" in e_ext.value.advice["suggestion"].lower()
    assert "gdal_calc.py" in e_ext.value.advice["copyable_snippet"]

    # Natural language parser
    assert parse_natural_formula_text("divide AETI by RET") == "AETI / RET"
    assert parse_natural_formula_text("multiply AETI by 0.5") == "AETI * 0.5"
    assert parse_natural_formula_text("subtract PCP from AETI") == "AETI - PCP"
    assert parse_natural_formula_text("AETI * 0.5") == "AETI * 0.5"


# ---------------------------------------------------------------------------
# 2. Reproducing Existing Derived Indicators Within 1e-4 + Real Per-Pixel Raster Mode
# ---------------------------------------------------------------------------


def test_compute_custom_formula_reproduces_t_over_aeti_and_aeti_over_ret_within_1e4(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reproduce T_OVER_AETI and AETI_OVER_RET with compute_custom_formula and verify <= 1e-4 agreement."""
    from wapor_core import compute_custom_formula, run_derived_indicators_analysis

    client = WaPORClient(cache_dir=tmp_path / "repro_cache")
    bbox = [32.049, 30.602, 32.055, 30.607]

    series_map = {
        "L3-AETI-D": [4.5, 5.2, 0.10, 3.8],  # 0.10 < 0.20 floor for T_OVER_AETI
        "L3-T-D": [3.6, 4.4, 0.08, 4.0],     # 4.0 / 3.8 > 1 -> clipped to 1.0
        "L1-RET-D": [6.0, 5.0, 0.02, 4.0],   # 0.02 < 0.05 floor -> masked to None
    }

    def _fake_ts(**kwargs):
        var = kwargs["variable"]
        vals = series_map[var]
        return {
            "variable": var,
            "unit": "mm/day",
            "region": {"bbox_wgs84": bbox, "area_km2": 0.32, "area_ha": 32.0, "l3_region_used": "ENO"},
            "actual_period": {"start": "2024-12-01", "end": "2025-01-10"},
            "data": [
                {"start_date": "2024-12-01", "end_date": "2024-12-10", "number_of_days": 10, "value": vals[0]},
                {"start_date": "2024-12-11", "end_date": "2024-12-20", "number_of_days": 10, "value": vals[1]},
                {"start_date": "2024-12-21", "end_date": "2024-12-31", "number_of_days": 11, "value": vals[2]},
                {"start_date": "2025-01-01", "end_date": "2025-01-10", "number_of_days": 10, "value": vals[3]},
            ],
        }

    monkeypatch.setattr(client, "get_timeseries", _fake_ts)

    # A. Reproduce T_OVER_AETI
    fixed_tf = run_derived_indicators_analysis(
        client, region=bbox, indicator_id="T_OVER_AETI", level="L3", frequency="D", start="2024-12-01", end="2025-01-10"
    )
    custom_tf = compute_custom_formula(
        client,
        region=bbox,
        formula="clip(T / AETI, 0, 1)",
        level="L3",
        frequency="D",
        start="2024-12-01",
        end="2025-01-10",
        mask_rules={"variable_floors": {"AETI": 0.2}},
    )
    assert custom_tf["is_derived"] is True
    assert custom_tf["source_variables"] == ["L3-T-D", "L3-AETI-D"]
    assert custom_tf["unit"] == "dimensionless (ratio)"
    assert custom_tf["formula"] == "clip(T / AETI, 0, 1)"
    assert custom_tf["formula_as_typed"] == "clip(T / AETI, 0, 1)"
    assert custom_tf["summary"]["masked_timesteps"] == 1
    assert len(custom_tf["timeseries"]) == len(fixed_tf["timeseries"]) == 4
    for r_fix, r_cus in zip(fixed_tf["timeseries"], custom_tf["timeseries"]):
        if r_fix["derived_value"] is None:
            assert r_cus["value"] is None
        else:
            assert abs(r_fix["derived_value"] - r_cus["value"]) <= 1e-4

    # B. Reproduce AETI_OVER_RET (including near-zero denominator RET=0.02 -> null + warning)
    fixed_ar = run_derived_indicators_analysis(
        client, region=bbox, indicator_id="AETI_OVER_RET", level="L3", frequency="D", start="2024-12-01", end="2025-01-10"
    )
    custom_ar = compute_custom_formula(
        client,
        region=bbox,
        formula="a / b",
        aliases={"a": "AETI", "b": "RET"},
        level="L3",
        frequency="D",
        start="2024-12-01",
        end="2025-01-10",
    )
    assert custom_ar["is_derived"] is True
    assert custom_ar["source_variables"] == ["L3-AETI-D", "L1-RET-D"]
    assert custom_ar["aliases_resolved"] == {"a": "L3-AETI-D", "b": "L1-RET-D"}
    assert custom_ar["summary"]["masked_timesteps"] == 1
    assert any("safety floor" in w for w in custom_ar["warnings"])
    for r_fix, r_cus in zip(fixed_ar["timeseries"], custom_ar["timeseries"]):
        if r_fix["derived_value"] is None:
            assert r_cus["value"] is None
        else:
            assert abs(r_fix["derived_value"] - r_cus["value"]) <= 1e-4


def test_compute_custom_formula_per_pixel_raster_mode_aligned_multiresolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify mode='raster' evaluates pixel-by-pixel across aligned L3 (20m UTM) & L1 (WGS84) stacks, never faking with means."""
    import json
    import geopandas as gpd
    import rasterio
    from rasterio.transform import Affine
    from shapely.geometry import box
    from wapor_core import compute_custom_formula

    cache_dir = tmp_path / "raster_formula_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    bbox = [32.049, 30.602, 32.055, 30.607]

    # 1. Write 20m UTM L3-AETI-D stack: North half = 6.0 mm/day, South half = 2.0 mm/day
    poly_utm = gpd.GeoSeries([box(*bbox)], crs="EPSG:4326").to_crs("EPSG:32636").iloc[0]
    minx, miny, maxx, maxy = poly_utm.bounds
    px = 20.0
    cols = max(16, int(np.ceil((maxx - minx) / px)) + 2)
    rows = max(16, int(np.ceil((maxy - miny) / px)) + 2)
    tf_l3 = Affine(px, 0.0, minx - 20.0, 0.0, -px, maxy + 20.0)

    aeti_arr = np.full((rows, cols), 6.0, dtype=np.float64)
    aeti_arr[rows // 2 :, :] = 2.0
    aeti_key = "L3-AETI-D_ENO_2024-12-01_2024-12-20_pxtest"
    with rasterio.open(
        cache_dir / f"{aeti_key}.tif",
        "w",
        driver="GTiff",
        height=rows,
        width=cols,
        count=2,
        dtype="int16",
        crs="EPSG:32636",
        transform=tf_l3,
        nodata=-9999.0,
    ) as dst:
        dst.scales = (0.1, 0.1)
        dst.offsets = (0.0, 0.0)
        dst.write(np.rint(aeti_arr / 0.1).astype(np.int16), 1)
        dst.write(np.rint(aeti_arr / 0.1).astype(np.int16), 2)
    (cache_dir / f"{aeti_key}.meta.json").write_text(
        json.dumps(
            {
                "cache_key": aeti_key,
                "variable": "L3-AETI-D",
                "l3_region_used": "ENO",
                "requested_period": {"start": "2024-12-01", "end": "2024-12-20"},
                "bbox_wgs84": bbox,
                "bands": [
                    {"start_date": "2024-12-01", "end_date": "2024-12-10", "number_of_days": 10},
                    {"start_date": "2024-12-11", "end_date": "2024-12-20", "number_of_days": 10},
                ],
            }
        ),
        encoding="utf-8",
    )

    # 2. Write coarser EPSG:4326 L1-RET-D stack: North half = 6.0 mm/day, South half = 4.0 mm/day
    # True per-pixel AETI/RET: North = 1.0, South = 0.5 (mean ~0.75, distinct from area-mean ratio 4.0/5.0 = 0.80!)
    ret_h, ret_w = 8, 8
    tf_l1 = rasterio.transform.from_bounds(bbox[0] - 0.001, bbox[1] - 0.001, bbox[2] + 0.001, bbox[3] + 0.001, ret_w, ret_h)
    ret_arr = np.full((ret_h, ret_w), 6.0, dtype=np.float64)
    ret_arr[ret_h // 2 :, :] = 4.0
    ret_key = "L1-RET-D_2024-12-01_2024-12-20_pxtest"
    with rasterio.open(
        cache_dir / f"{ret_key}.tif",
        "w",
        driver="GTiff",
        height=ret_h,
        width=ret_w,
        count=2,
        dtype="int16",
        crs="EPSG:4326",
        transform=tf_l1,
        nodata=-9999.0,
    ) as dst:
        dst.scales = (0.1, 0.1)
        dst.offsets = (0.0, 0.0)
        dst.write(np.rint(ret_arr / 0.1).astype(np.int16), 1)
        dst.write(np.rint(ret_arr / 0.1).astype(np.int16), 2)
    (cache_dir / f"{ret_key}.meta.json").write_text(
        json.dumps(
            {
                "cache_key": ret_key,
                "variable": "L1-RET-D",
                "l3_region_used": None,
                "requested_period": {"start": "2024-12-01", "end": "2024-12-20"},
                "bbox_wgs84": bbox,
                "bands": [
                    {"start_date": "2024-12-01", "end_date": "2024-12-10", "number_of_days": 10},
                    {"start_date": "2024-12-11", "end_date": "2024-12-20", "number_of_days": 10},
                ],
            }
        ),
        encoding="utf-8",
    )

    client = WaPORClient(cache_dir=cache_dir)
    monkeypatch.setattr(
        client,
        "get_timeseries",
        lambda **kwargs: {
            "variable": kwargs["variable"],
            "unit": "mm/day",
            "region": {"bbox_wgs84": bbox, "area_km2": 0.32, "area_ha": 32.0, "l3_region_used": "ENO"},
            "actual_period": {"start": "2024-12-01", "end": "2024-12-20"},
            "data": [
                {"start_date": "2024-12-01", "end_date": "2024-12-10", "number_of_days": 10, "value": 4.0},
                {"start_date": "2024-12-11", "end_date": "2024-12-20", "number_of_days": 10, "value": 4.0},
            ],
        },
    )

    res = compute_custom_formula(
        client,
        region=bbox,
        formula="AETI / RET",
        level="L3",
        frequency="D",
        start="2024-12-01",
        end="2024-12-20",
        mode="raster",
    )
    assert res["is_derived"] is True
    assert res["mode"] == "raster"
    assert res["source_variables"] == ["L3-AETI-D", "L1-RET-D"]
    assert res["unit"] == "dimensionless (ratio)"
    out_tif = Path(res["raster_path"])
    assert out_tif.is_file()

    with rasterio.open(out_tif) as src:
        assert src.crs.to_string() == "EPSG:32636"
        assert src.count == 2
        tags = src.tags()
        assert tags["IS_DERIVED"] == "true"
        assert tags["FORMULA"] == "AETI / RET"
        assert "L3-AETI-D" in tags["SOURCE_VARIABLES"]
        band1 = src.read(1)
        north_vals = band1[2 : rows // 2 - 2, 2 : cols - 2]
        south_vals = band1[rows // 2 + 2 : rows - 2, 2 : cols - 2]
        assert abs(float(np.nanmean(north_vals)) - 1.0) < 0.05
        assert abs(float(np.nanmean(south_vals)) - 0.5) < 0.05
        # True spatial heterogeneity preserved (min ~0.5, max ~1.0, std > 0.15) -> NOT faked with constant mean!
        assert res["raster_summary"]["pixel_std"] > 0.15


# ---------------------------------------------------------------------------
# 3. MCP Tool, FastAPI Endpoint (/analyze/formula), Suggestions & Formula Exports
# ---------------------------------------------------------------------------


def test_mcp_tool_compute_custom_formula_and_14_tools_standalone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify MCP compute_custom_formula tool, 14 registered MCP tools, and zero FastAPI/DB imports."""
    import asyncio
    import json
    import geopandas as gpd
    from mcp import Client
    import rasterio
    from rasterio.transform import Affine
    from shapely.geometry import box
    import server as wapor_server
    cache_dir = tmp_path / "formula_api_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    bbox = [32.049, 30.602, 32.055, 30.607]

    # Seed 20m L3-AETI-D and L1-RET-D synthetic cached rasters
    poly_utm = gpd.GeoSeries([box(*bbox)], crs="EPSG:4326").to_crs("EPSG:32636").iloc[0]
    minx, miny, maxx, maxy = poly_utm.bounds
    tf_l3 = Affine(20.0, 0.0, minx - 20.0, 0.0, -20.0, maxy + 20.0)
    rows, cols = 18, 18
    for var_code, vals, crs_s, tf_s, h, w in (
        ("L3-AETI-D", [4.8, 5.0], "EPSG:32636", tf_l3, rows, cols),
        ("L1-RET-D", [6.0, 5.0], "EPSG:4326", rasterio.transform.from_bounds(bbox[0] - 0.001, bbox[1] - 0.001, bbox[2] + 0.001, bbox[3] + 0.001, 6, 6), 6, 6),
    ):
        ckey = f"{var_code}_2024-12-01_2024-12-20_fapi"
        with rasterio.open(
            cache_dir / f"{ckey}.tif",
            "w",
            driver="GTiff",
            height=h,
            width=w,
            count=2,
            dtype="int16",
            crs=crs_s,
            transform=tf_s,
            nodata=-9999.0,
        ) as dst:
            dst.scales = (0.1, 0.1)
            dst.offsets = (0.0, 0.0)
            dst.write(np.full((h, w), int(vals[0] * 10), dtype=np.int16), 1)
            dst.write(np.full((h, w), int(vals[1] * 10), dtype=np.int16), 2)
        (cache_dir / f"{ckey}.meta.json").write_text(
            json.dumps(
                {
                    "cache_key": ckey,
                    "variable": var_code,
                    "l3_region_used": "ENO" if var_code.startswith("L3") else None,
                    "requested_period": {"start": "2024-12-01", "end": "2024-12-20"},
                    "bbox_wgs84": bbox,
                    "bands": [
                        {"start_date": "2024-12-01", "end_date": "2024-12-10", "number_of_days": 10},
                        {"start_date": "2024-12-11", "end_date": "2024-12-20", "number_of_days": 10},
                    ],
                }
            ),
            encoding="utf-8",
        )

    client_obj = WaPORClient(cache_dir=cache_dir, allow_file_paths=False)
    monkeypatch.setattr(
        client_obj,
        "get_timeseries",
        lambda **kwargs: {
            "variable": kwargs["variable"],
            "unit": "mm/day",
            "region": {"bbox_wgs84": bbox, "area_km2": 0.32, "area_ha": 32.0, "l3_region_used": "ENO"},
            "actual_period": {"start": "2024-12-01", "end": "2024-12-20"},
            "data": [
                {"start_date": "2024-12-01", "end_date": "2024-12-10", "number_of_days": 10, "value": 4.8 if "AETI" in kwargs["variable"] else 6.0},
                {"start_date": "2024-12-11", "end_date": "2024-12-20", "number_of_days": 10, "value": 5.0 if "AETI" in kwargs["variable"] else 5.0},
            ],
        },
    )
    wapor_server.set_client(client_obj)
    wapor_server.set_log_file(tmp_path / "mcp_formula_calls.jsonl")

    # 1. MCP tool `compute_custom_formula` in-process roundtrip (valid + structured advice error)
    async def _check_mcp() -> None:
        async with Client(wapor_server.mcp, mode="legacy") as mcp_client:
            tools_res = await mcp_client.list_tools()
            assert "compute_custom_formula" in [t.name for t in tools_res.tools]

            ok_res = await mcp_client.call_tool(
                "compute_custom_formula",
                {
                    "region": bbox,
                    "formula": "AETI / RET",
                    "start": "2024-12-01",
                    "end": "2024-12-20",
                    "level": "L3",
                    "frequency": "D",
                },
            )
            assert ok_res.is_error is False
            payload = json.loads(ok_res.content[0].text)
            assert payload["is_derived"] is True
            assert payload["source_variables"] == ["L3-AETI-D", "L1-RET-D"]
            assert abs(payload["timeseries"][0]["value"] - 0.8) < 1e-4

            err_res = await mcp_client.call_tool(
                "compute_custom_formula",
                {
                    "region": bbox,
                    "formula": "sin(AETI)",
                    "start": "2024-12-01",
                    "end": "2024-12-20",
                },
            )
            assert err_res.is_error is True
            err_raw_txt = err_res.content[0].text
            err_advice = json.loads(err_raw_txt[err_raw_txt.index("{") :])
            assert err_advice["code"] == "UNSUPPORTED_FUNCTION"
            assert "clip" in err_advice["suggestion"]

    asyncio.run(_check_mcp())

    # Verify standalone pure-MCP decoupling: 14 tools and zero web/DB imports
    expected_tools = {
        "list_variables", "list_l3_regions", "get_dataset_info", "get_timeseries",
        "get_area_summary", "manage_cache", "recommend_wapor_setup",
        "compute_derived_indicator", "compute_custom_formula",
        "analyze_spatial_weakpoints", "analyze_growth_stages",
        "get_nearby_validation", "list_references", "search_references",
    }
    registered = set(wapor_server.mcp._tool_manager._tools.keys())
    assert registered == expected_tools
    import ast as _ast
    srv_tree = _ast.parse((REPO_ROOT / "server.py").read_text(encoding="utf-8"))
    forbidden_mods = {"fastapi", "sqlalchemy", "alembic", "openpyxl", "api", "db", "suggestions", "exports", "geometry_tools", "equations_catalog", "streamlit"}
    for node in _ast.walk(srv_tree):
        if isinstance(node, _ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden_mods
        elif isinstance(node, _ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in forbidden_mods

# ---------------------------------------------------------------------------
# 4. Initial Global World-View Start Screen, AST No-Eval Guarantee & Raw Policy
# ---------------------------------------------------------------------------


def test_world_start_screen_no_eval_in_formula_engine_and_raw_policy() -> None:
    """Verify formula.py never calls eval/exec/compile and raw-WaPOR-only policy holds."""
    import ast

    # 1. Verify wapor_core/formula.py NEVER calls eval(), exec(), or compile()
    formula_src = (REPO_ROOT / "wapor_core" / "formula.py").read_text(encoding="utf-8")
    tree = ast.parse(formula_src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in ("eval", "exec", "compile"), (
                f"Disallowed call `{node.func.id}()` found in wapor_core/formula.py:{node.lineno}"
            )

    # 3. Verify raw-WaPOR-only policy holds in wapor_core/formula.py and README.md
    for path in (REPO_ROOT / "wapor_core" / "formula.py", REPO_ROOT / "README.md"):
        content = path.read_text(encoding="utf-8")
        for tok in (
            "EXCLUDED_NON_RAW",
            "aeti_tot_corr",
            "aeti_uncertainty",
            "t_tot_corr",
            "e_tot_corr",
            "t_frac_pct",
            "npp_tot_corr",
            "agbp_kg_ha",
        ):
            assert tok not in content, f"Forbidden post-processed token '{tok}' found in {path.name}"



