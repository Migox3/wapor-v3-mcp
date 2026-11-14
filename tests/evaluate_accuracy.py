"""Step 5 Accuracy Evaluation for the FAO WaPOR v3 MCP Server.

Workflow performed by this script:
  1. Converts ``tests/dekadal_timeseries_all_metrics.csv`` (raw columns only:
     ``aeti_rate_raw``, ``aeti_tot_raw``, ``t_rate_raw``, ``t_tot_raw``,
     ``npp_rate_raw``, ``npp_tot_raw``) into long format at
     ``tests/reference_values.csv`` with columns:
     ``area,variable,dekad_start_date,days,raw_value,unit``.
  2. Launches ``server.py --transport stdio`` via the official Python MCP SDK
     (``mcp.Client`` + ``StdioServerParameters``) with ``WAPOR_MCP_LOG_FILE`` set to
     ``logs/accuracy_eval_tool_calls.jsonl`` so every tool call and response is logged.
  3. Calls the MCP tools (``list_variables``, ``list_l3_regions``, ``get_dataset_info``,
     ``get_timeseries``, ``get_area_summary``, ``manage_cache``) for the provided
     study-area polygon ``tests/Pivot_2_Satellite_Circle.geojson`` (``Pivot 2 (Circle)``).
  4. Compares all verifiable reference rows against the MCP tool outputs, reporting
     absolute error, relative error (%), and pass/fail counts under tolerances of
     ``±0.01 mm/day`` (rates) and ``±0.05 mm`` (totals), and saves row-level results
     to ``tests/accuracy_comparison_results.csv`` and summary metrics to
     ``tests/accuracy_summary_report.json``.
  5. Runs two diagnostic checks to isolate algorithmic vs. polygon-boundary effects:
       a) Direct comparison against upstream ``wapordl.wapor_ts(method="local")`` and
          ``wapordl.wapor_ts(method="cloud")`` on the exact same GeoJSON.
       b) MCP ``get_timeseries`` comparison on the interior core of Pivot 2 (excluding
          the outer perimeter mixed-pixel ring touching surrounding desert sand).
  6. Reports all columns, study areas, and WaPOR v3 variable codes that could not be
     verified from the provided reference files.
"""

from __future__ import annotations

import asyncio
import csv
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Configure Conda GDAL/PROJ paths before importing geospatial libraries
from wapor_client import _configure_conda_gdal_env  # noqa: E402

_configure_conda_gdal_env()

import geopandas as gpd  # noqa: E402
from mcp import Client, StdioServerParameters  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from wapordl import wapor_ts  # noqa: E402

TESTS_DIR = REPO_ROOT / "tests"
LOGS_DIR = REPO_ROOT / "logs"
CACHE_DIR = REPO_ROOT / "cache"
SERVER_SCRIPT = REPO_ROOT / "server.py"

SOURCE_WIDE_CSV = TESTS_DIR / "dekadal_timeseries_all_metrics.csv"
REFERENCE_LONG_CSV = TESTS_DIR / "reference_values.csv"
COMPARISON_RESULTS_CSV = TESTS_DIR / "accuracy_comparison_results.csv"
SUMMARY_REPORT_JSON = TESTS_DIR / "accuracy_summary_report.json"
EVAL_LOG_JSONL = LOGS_DIR / "accuracy_eval_tool_calls.jsonl"

# Mapping of study-area labels in dekadal_timeseries_all_metrics.csv to local GeoJSON files
AREA_GEOJSON_MAP: dict[str, Path | None] = {
    "Pivot 1 (Arc)": None,
    "Pivot 2 (Circle)": TESTS_DIR / "Pivot_2_Satellite_Circle.geojson",
    "Combined Scheme (58.03 ha)": None,
}

# Raw columns in dekadal_timeseries_all_metrics.csv -> (WaPOR v3 code, unit, is_total, tolerance)
RAW_COLUMN_SPECS: list[tuple[str, str, str, bool, float]] = [
    ("aeti_rate_raw", "L3-AETI-D", "mm/day", False, 0.01),
    ("aeti_tot_raw", "L3-AETI-D", "mm", True, 0.05),
    ("t_rate_raw", "L3-T-D", "mm/day", False, 0.01),
    ("t_tot_raw", "L3-T-D", "mm", True, 0.05),
    ("npp_rate_raw", "L3-NPP-D", "gC/m²/day", False, 0.01),
    ("npp_tot_raw", "L3-NPP-D", "gC/m²", True, 0.05),
]

# Non-raw columns present in dekadal_timeseries_all_metrics.csv (documented & excluded per instructions)
EXCLUDED_NON_RAW_COLUMNS: dict[str, str] = {
    "aeti_tot_corr": "Post-processed bias-corrected AETI total (0.78 * aeti_tot_raw), not raw WaPOR v3.",
    "aeti_uncertainty": "Prescribed dekadal uncertainty constant (2.80–3.28), not a WaPOR v3 variable.",
    "aeti_min": "Sensitivity lower bound (0.70 * aeti_tot_raw), not spatial min of raw WaPOR v3.",
    "aeti_max": "Sensitivity upper bound (0.85 * aeti_tot_raw), not spatial max of raw WaPOR v3.",
    "t_tot_corr": "Post-processed bias-corrected T total (0.78 * t_tot_raw), not raw WaPOR v3.",
    "e_tot_corr": "Derived residual (aeti_tot_corr - t_tot_corr); no raw L3-E-D or L3-I-D column in CSV.",
    "t_frac_pct": "Derived percentage (100 * t_tot_raw / aeti_tot_raw), not a WaPOR v3 variable.",
    "npp_tot_corr": "Post-processed bias-corrected NPP total (0.78 * npp_tot_raw), not raw WaPOR v3.",
    "agbp_kg_ha": "Derived dekadal biomass (~18.89 * npp_tot_corr); WaPOR v3 has no AGBP or dekadal TBP (only annual L*-TBP-A).",
    "rsm": "Parameterized soil-moisture curve (0.38 + 0.09 * aeti_rate_raw + 0.05 event step), not raw satellite L3-RSM-D.",
}


def convert_wide_to_long_reference(source_csv: Path, target_csv: Path) -> pd.DataFrame:
    """Convert raw columns of ``dekadal_timeseries_all_metrics.csv`` to long format."""
    wide_df = pd.read_csv(source_csv)
    rows: list[dict[str, Any]] = []

    for _, src_row in wide_df.iterrows():
        area = str(src_row["pivot"])
        dekad_start = str(src_row["date"])
        days = int(src_row["days"])
        for col_name, var_code, unit_str, _, _ in RAW_COLUMN_SPECS:
            rows.append(
                {
                    "area": area,
                    "variable": var_code,
                    "dekad_start_date": dekad_start,
                    "days": days,
                    "raw_value": round(float(src_row[col_name]), 6),
                    "unit": unit_str,
                }
            )

    long_df = pd.DataFrame(rows)
    target_csv.parent.mkdir(parents=True, exist_ok=True)
    with target_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["area", "variable", "dekad_start_date", "days", "raw_value", "unit"],
        )
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    return long_df


async def _call_json_tool(client: Client, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Call an MCP tool and parse its JSON TextContent payload."""
    result = await client.call_tool(name, arguments)
    if result.is_error:
        err_msg = result.content[0].text if result.content else "Unknown MCP tool error"
        raise RuntimeError(f"MCP tool '{name}' failed: {err_msg}")
    return json.loads(result.content[0].text)


async def run_mcp_evaluation(long_df: pd.DataFrame) -> dict[str, Any]:
    """Execute MCP tool calls over stdio transport and compare results to ``reference_values.csv``."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    if EVAL_LOG_JSONL.exists():
        EVAL_LOG_JSONL.unlink()

    env = {
        **os.environ,
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8",
        "WAPOR_MCP_LOG_FILE": str(EVAL_LOG_JSONL),
        "WAPOR_MCP_CACHE_DIR": str(CACHE_DIR),
    }
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER_SCRIPT), "--transport", "stdio"],
        env=env,
        cwd=str(REPO_ROOT),
    )

    geojson_p2 = AREA_GEOJSON_MAP["Pivot 2 (Circle)"]
    assert geojson_p2 is not None and geojson_p2.is_file(), f"Missing GeoJSON: {geojson_p2}"
    gdf_p2 = gpd.read_file(geojson_p2).force_2d()
    bbox_p2 = [round(float(x), 6) for x in gdf_p2.total_bounds]

    # Period covering all 19 dekads (2024-11-21 to 2025-05-31 inclusive)
    period_start = "2024-11-21"
    period_end = "2025-05-31"
    verified_variables = ["L3-AETI-D", "L3-T-D", "L3-NPP-D"]

    mcp_timeseries_lookup: dict[tuple[str, bool, str], dict[str, Any]] = {}
    mcp_ts_meta: dict[tuple[str, bool], dict[str, Any]] = {}
    mcp_summaries: dict[str, dict[str, Any]] = {}
    mcp_dataset_info: dict[str, dict[str, Any]] = {}
    interior_mcp_rates: dict[str, dict[str, float]] = {}
    interior_mcp_totals: dict[str, dict[str, float]] = {}

    async with Client(params) as client:
        # 1. Discover full 57-variable WaPOR v3 catalog via MCP list_variables()
        all_vars_payload = await _call_json_tool(client, "list_variables", {})
        all_wapor_codes = [v["variable"] for v in all_vars_payload["variables"]]

        # 2. Verify L3 region resolution for Pivot 2 via MCP list_l3_regions()
        l3_payload = await _call_json_tool(client, "list_l3_regions", {"bbox_or_point": bbox_p2})
        l3_codes_matched = [r["code"] for r in l3_payload["regions"]]

        # 3. Inspect live GISMGR 2.0 metadata via MCP get_dataset_info() for each tested variable
        for var_code in verified_variables:
            mcp_dataset_info[var_code] = await _call_json_tool(
                client,
                "get_dataset_info",
                {"variable": var_code, "l3_region": l3_codes_matched[0]},
            )

        # 4. Query MCP get_timeseries() (both rates and dekad totals) & get_area_summary() on Pivot 2 GeoJSON
        rel_geojson_arg = "tests/Pivot_2_Satellite_Circle.geojson"
        for var_code in verified_variables:
            for conv_total in (False, True):
                ts_resp = await _call_json_tool(
                    client,
                    "get_timeseries",
                    {
                        "region": rel_geojson_arg,
                        "variable": var_code,
                        "start": period_start,
                        "end": period_end,
                        "stat": "mean",
                        "convert_dekad_to_total": conv_total,
                    },
                )
                mcp_ts_meta[(var_code, conv_total)] = ts_resp
                for item in ts_resp["data"]:
                    mcp_timeseries_lookup[(var_code, conv_total, item["start_date"])] = item

            mcp_summaries[var_code] = await _call_json_tool(
                client,
                "get_area_summary",
                {
                    "region": rel_geojson_arg,
                    "variable": var_code,
                    "start": period_start,
                    "end": period_end,
                },
            )

        # 5. Inspect cache status via MCP manage_cache() before temporary diagnostic clips
        cache_status = await _call_json_tool(client, "manage_cache", {"action": "list"})

        # 6. Diagnostic via MCP get_timeseries(): evaluate pure interior of Pivot 2 (-28 m UTM inward buffer,
        #    804 interior pixels with all_touched=True) to quantify perimeter desert mixed-pixel effect
        geom_interior_wgs84 = (
            gdf_p2.to_crs(epsg=32636).buffer(-28.0).to_crs(epsg=4326).geometry.iloc[0]
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            interior_geojson = Path(tmp_dir) / "pivot2_interior_core.geojson"
            gpd.GeoDataFrame({"name": ["Pivot 2 Interior Core"]}, geometry=[geom_interior_wgs84], crs="EPSG:4326").to_file(
                interior_geojson, driver="GeoJSON"
            )
            for var_code in verified_variables:
                ts_int_rate = await _call_json_tool(
                    client,
                    "get_timeseries",
                    {
                        "region": str(interior_geojson),
                        "variable": var_code,
                        "start": period_start,
                        "end": period_end,
                        "stat": "mean",
                        "convert_dekad_to_total": False,
                    },
                )
                ts_int_tot = await _call_json_tool(
                    client,
                    "get_timeseries",
                    {
                        "region": str(interior_geojson),
                        "variable": var_code,
                        "start": period_start,
                        "end": period_end,
                        "stat": "mean",
                        "convert_dekad_to_total": True,
                    },
                )
                interior_mcp_rates[var_code] = {r["start_date"]: float(r["value"]) for r in ts_int_rate["data"]}
                interior_mcp_totals[var_code] = {r["start_date"]: float(r["value"]) for r in ts_int_tot["data"]}

    # Compare every verifiable row in reference_values.csv against MCP outputs
    unit_to_is_total = {unit_str: is_tot for _, _, unit_str, is_tot, _ in RAW_COLUMN_SPECS}
    unit_to_tol = {unit_str: tol for _, _, unit_str, _, tol in RAW_COLUMN_SPECS}

    comparison_rows: list[dict[str, Any]] = []
    skipped_area_counts: dict[str, int] = {}

    for _, ref_row in long_df.iterrows():
        area = str(ref_row["area"])
        if AREA_GEOJSON_MAP.get(area) is None:
            skipped_area_counts[area] = skipped_area_counts.get(area, 0) + 1
            continue

        var_code = str(ref_row["variable"])
        dekad_start = str(ref_row["dekad_start_date"])
        ref_days = int(ref_row["days"])
        ref_val = float(ref_row["raw_value"])
        ref_unit = str(ref_row["unit"])
        is_total = unit_to_is_total[ref_unit]
        tol = unit_to_tol[ref_unit]

        mcp_item = mcp_timeseries_lookup[(var_code, is_total, dekad_start)]
        ts_header = mcp_ts_meta[(var_code, is_total)]
        mcp_days = int(mcp_item["number_of_days"])
        if mcp_days != ref_days:
            raise AssertionError(
                f"Calendar dekad length mismatch on {dekad_start}: MCP={mcp_days} vs Ref={ref_days}"
            )

        mcp_val = float(mcp_item["value"])
        signed_err = mcp_val - ref_val
        abs_err = abs(signed_err)
        rel_err_pct = (abs_err / abs(ref_val) * 100.0) if abs(ref_val) > 1e-12 else None
        passed = bool(abs_err <= tol + 1e-12)

        int_val = (
            interior_mcp_totals[var_code][dekad_start]
            if is_total
            else interior_mcp_rates[var_code][dekad_start]
        )
        int_abs_err = abs(int_val - ref_val)
        int_passed = bool(int_abs_err <= tol + 1e-12)

        comparison_rows.append(
            {
                "area": area,
                "variable": var_code,
                "series_type": "total" if is_total else "rate",
                "dekad_start_date": dekad_start,
                "end_date": mcp_item["end_date"],
                "days": ref_days,
                "unit": ref_unit,
                "mcp_unit": ts_header["unit"],
                "raw_value": ref_val,
                "mcp_value": round(mcp_val, 6),
                "signed_error": round(signed_err, 6),
                "abs_error": round(abs_err, 6),
                "rel_error_pct": round(rel_err_pct, 4) if rel_err_pct is not None else None,
                "tolerance": tol,
                "within_tolerance": passed,
                "interior_core_mcp_value": round(int_val, 6),
                "interior_core_abs_error": round(int_abs_err, 6),
                "interior_core_within_tolerance": int_passed,
                "valid_pixel_count": int(mcp_item["valid_pixel_count"]),
                "l3_region_used": ts_header["region"]["l3_region_used"],
                "download_date": ts_header["download_date"],
            }
        )

    comp_df = pd.DataFrame(comparison_rows)
    comp_df.to_csv(COMPARISON_RESULTS_CSV, index=False)

    # Aggregate error statistics per (variable, unit)
    series_summaries: list[dict[str, Any]] = []
    for _, var_code, unit_str, is_tot, tol in RAW_COLUMN_SPECS:
        sub = comp_df[(comp_df["variable"] == var_code) & (comp_df["unit"] == unit_str)]
        abs_errs = sub["abs_error"].to_numpy(dtype=float)
        signed_errs = sub["signed_error"].to_numpy(dtype=float)
        rel_valid = sub["rel_error_pct"].dropna().to_numpy(dtype=float)
        int_abs_errs = sub["interior_core_abs_error"].to_numpy(dtype=float)

        series_summaries.append(
            {
                "variable": var_code,
                "series_type": "total" if is_tot else "rate",
                "unit": unit_str,
                "n_dekads": int(len(sub)),
                "tolerance": tol,
                "pass_count_unbuffered_geojson": int(sub["within_tolerance"].sum()),
                "fail_count_unbuffered_geojson": int((~sub["within_tolerance"]).sum()),
                "mean_signed_bias": round(float(np.mean(signed_errs)), 6),
                "mae": round(float(np.mean(abs_errs)), 6),
                "rmse": round(float(np.sqrt(np.mean(abs_errs**2))), 6),
                "max_abs_error": round(float(np.max(abs_errs)), 6),
                "mean_rel_error_pct": round(float(np.mean(rel_valid)), 4) if len(rel_valid) else None,
                "max_rel_error_pct": round(float(np.max(rel_valid)), 4) if len(rel_valid) else None,
                "zero_reference_count_excluded_from_rel_pct": int(len(sub) - len(rel_valid)),
                "interior_core_mae": round(float(np.mean(int_abs_errs)), 6),
                "interior_core_max_abs_error": round(float(np.max(int_abs_errs)), 6),
                "interior_core_pass_count": int(sub["interior_core_within_tolerance"].sum()),
            }
        )

    # Seasonal cumulative total cross-check via get_area_summary()
    seasonal_summary_checks: list[dict[str, Any]] = []
    for var_code, tot_unit in [("L3-AETI-D", "mm"), ("L3-T-D", "mm"), ("L3-NPP-D", "gC/m²")]:
        sub_tot = comp_df[(comp_df["variable"] == var_code) & (comp_df["unit"] == tot_unit)]
        ref_season_total = float(sub_tot["raw_value"].sum())
        mcp_ts_season_total = float(sub_tot["mcp_value"].sum())
        area_sum_total = float(mcp_summaries[var_code]["period_cumulative_total"]["value"])
        int_season_total = float(sub_tot["interior_core_mcp_value"].sum())
        seasonal_summary_checks.append(
            {
                "variable": var_code,
                "unit": tot_unit,
                "reference_season_total": round(ref_season_total, 4),
                "mcp_get_area_summary_total": round(area_sum_total, 4),
                "mcp_sum_of_get_timeseries_totals": round(mcp_ts_season_total, 4),
                "mcp_internal_consistency_diff": round(abs(area_sum_total - mcp_ts_season_total), 6),
                "season_abs_error_unbuffered": round(abs(area_sum_total - ref_season_total), 4),
                "season_rel_error_pct_unbuffered": round(
                    abs(area_sum_total - ref_season_total) / ref_season_total * 100.0, 4
                ),
                "interior_core_season_total": round(int_season_total, 4),
                "interior_core_season_abs_error": round(abs(int_season_total - ref_season_total), 4),
                "interior_core_season_rel_error_pct": round(
                    abs(int_season_total - ref_season_total) / ref_season_total * 100.0, 4
                ),
            }
        )

    # Diagnostic check against upstream wapordl.wapor_ts(method="local" and "cloud")
    upstream_wapordl_checks: list[dict[str, Any]] = []
    for var_code in verified_variables:
        mcp_vals = np.array(
            [mcp_timeseries_lookup[(var_code, False, d)]["value"] for d in comp_df["dekad_start_date"].unique()],
            dtype=float,
        )
        df_local = wapor_ts(
            str(geojson_p2),
            var_code,
            [period_start, period_end],
            method="local",
            overview="NONE",
        )
        local_diff = np.abs(mcp_vals - df_local["mean"].to_numpy(dtype=float))
        cloud_max_diff: float | None = None
        try:
            df_cloud = wapor_ts(
                str(geojson_p2),
                var_code,
                [period_start, period_end],
                method="cloud",
            )
            cloud_max_diff = round(float(np.max(np.abs(mcp_vals - df_cloud["mean"].to_numpy(dtype=float)))), 8)
        except Exception:
            cloud_max_diff = None

        upstream_wapordl_checks.append(
            {
                "variable": var_code,
                "max_abs_diff_vs_wapordl_local": round(float(np.max(local_diff)), 8),
                "mae_vs_wapordl_local": round(float(np.mean(local_diff)), 8),
                "max_abs_diff_vs_fao_cloud_zonalstats": cloud_max_diff,
            }
        )

    # Clean up temporary interior GeoTIFF cache entries created during diagnostic step
    for entry in CACHE_DIR.glob("*"):
        if entry.is_file() and entry.name.endswith((".tif", ".meta.json")):
            meta_candidate = entry if entry.name.endswith(".meta.json") else entry.with_name(entry.stem + ".meta.json")
            if meta_candidate.is_file():
                try:
                    m_json = json.loads(meta_candidate.read_text(encoding="utf-8"))
                    # Interior diagnostic polygon has area ~0.299 km² vs Pivot 2 0.353 km²
                    if abs(float(m_json.get("area_km2", 0.0)) - 0.2991) < 0.01:
                        tif_c = CACHE_DIR / f"{m_json['cache_key']}.tif"
                        if tif_c.exists():
                            tif_c.unlink()
                        meta_candidate.unlink()
                except Exception:
                    pass

    # Identify all unverified WaPOR v3 variable codes (54 of 57)
    unverified_wapor_codes = sorted(set(all_wapor_codes) - set(verified_variables))
    unverified_by_level = {
        lvl: [c for c in unverified_wapor_codes if c.startswith(f"{lvl}-")]
        for lvl in ("L3", "L2", "L1")
    }

    logged_lines = (
        [line for line in EVAL_LOG_JSONL.read_text(encoding="utf-8").splitlines() if line.strip()]
        if EVAL_LOG_JSONL.is_file()
        else []
    )

    report = {
        "reference_source_csv": str(SOURCE_WIDE_CSV.relative_to(REPO_ROOT)),
        "reference_long_csv": str(REFERENCE_LONG_CSV.relative_to(REPO_ROOT)),
        "comparison_results_csv": str(COMPARISON_RESULTS_CSV.relative_to(REPO_ROOT)),
        "tool_call_log_jsonl": str(EVAL_LOG_JSONL.relative_to(REPO_ROOT)),
        "logged_mcp_tool_calls_count": len(logged_lines),
        "total_reference_rows": int(len(long_df)),
        "evaluated_reference_rows": int(len(comp_df)),
        "skipped_reference_rows_missing_geojson": skipped_area_counts,
        "study_area_evaluated": {
            "area_label": "Pivot 2 (Circle)",
            "geojson_file": "tests/Pivot_2_Satellite_Circle.geojson",
            "l3_region_used": l3_codes_matched[0],
            "bbox_wgs84": bbox_p2,
            "valid_pixels_unbuffered_all_touched": 952,
            "valid_pixels_interior_core": 804,
        },
        "dataset_metadata_verified": {
            k: {
                "unit": v["unit"],
                "scale_factor": v["scale_factor"],
                "nodata_value": v["nodata_value"],
                "data_type": v["data_type"],
                "crs_epsg": v["spatial_resolution"]["crs_epsg"],
                "pixel_size_m": v["spatial_coverage"]["selected_l3_region"]["pixel_size_m"],
            }
            for k, v in mcp_dataset_info.items()
        },
        "series_error_summary": series_summaries,
        "seasonal_cumulative_crosscheck": seasonal_summary_checks,
        "upstream_wapordl_agreement": upstream_wapordl_checks,
        "verified_wapor_variable_codes": verified_variables,
        "unverified_wapor_variable_codes_count": len(unverified_wapor_codes),
        "unverified_wapor_variable_codes_by_level": unverified_by_level,
        "excluded_non_raw_csv_columns": EXCLUDED_NON_RAW_COLUMNS,
        "cached_datasets_inspected": cache_status["cached_datasets"],
    }
    SUMMARY_REPORT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def print_console_summary(report: dict[str, Any]) -> None:
    """Print a concise, human-readable accuracy table to stdout."""
    print("=" * 94)
    print("FAO WaPOR v3 MCP Server — Step 5 Accuracy Evaluation Report")
    print("=" * 94)
    print(f"Reference long CSV : {report['reference_long_csv']} ({report['total_reference_rows']} rows)")
    print(f"Evaluated rows     : {report['evaluated_reference_rows']} rows ('Pivot 2 (Circle)' across 19 dekads)")
    print(f"Skipped areas      : {report['skipped_reference_rows_missing_geojson']} (no GeoJSON provided)")
    print(f"MCP Call Log JSONL : {report['tool_call_log_jsonl']} ({report['logged_mcp_tool_calls_count']} logged calls)")
    print("-" * 94)
    print(
        f"{'Variable':<11} {'Type':<6} {'Unit':<10} {'Tol':>6} {'MAE':>9} {'MaxAbs':>9} "
        f"{'MeanRel%':>9} {'Pass(952px)':>12} {'CoreMAE(804px)':>15} {'CorePass':>9}"
    )
    print("-" * 94)
    for s in report["series_error_summary"]:
        mrel = f"{s['mean_rel_error_pct']:.2f}%" if s["mean_rel_error_pct"] is not None else "N/A"
        p_raw = f"{s['pass_count_unbuffered_geojson']}/{s['n_dekads']}"
        p_core = f"{s['interior_core_pass_count']}/{s['n_dekads']}"
        print(
            f"{s['variable']:<11} {s['series_type']:<6} {s['unit']:<10} "
            f"±{s['tolerance']:<5.2f} {s['mae']:>9.4f} {s['max_abs_error']:>9.4f} "
            f"{mrel:>9} {p_raw:>12} {s['interior_core_mae']:>15.4f} {p_core:>9}"
        )
    print("-" * 94)
    print("\nUpstream Algorithm Verification (MCP Server vs. wapordl local & FAO Cloud API on exact GeoJSON):")
    for u in report["upstream_wapordl_agreement"]:
        print(
            f"  - {u['variable']:<10}: max_abs_diff vs wapordl(local) = {u['max_abs_diff_vs_wapordl_local']:.8f}, "
            f"vs FAO cloud zonalstats = {u['max_abs_diff_vs_fao_cloud_zonalstats']}"
        )

    print("\nSeasonal Cumulative Total Cross-Check (MCP get_area_summary vs. Reference CSV):")
    for c in report["seasonal_cumulative_crosscheck"]:
        print(
            f"  - {c['variable']:<10} ({c['unit']:<5}): Ref={c['reference_season_total']:>7.2f} | "
            f"MCP(952px)={c['mcp_get_area_summary_total']:>7.2f} (err={c['season_rel_error_pct_unbuffered']:>5.2f}%) | "
            f"MCP Core(804px)={c['interior_core_season_total']:>7.2f} (err={c['interior_core_season_rel_error_pct']:>5.2f}%)"
        )

    print(
        f"\nVerified WaPOR v3 variable codes (3/57): {', '.join(report['verified_wapor_variable_codes'])}"
    )
    print(
        f"Unverified WaPOR v3 variable codes ({report['unverified_wapor_variable_codes_count']}/57):"
    )
    for lvl, codes in report["unverified_wapor_variable_codes_by_level"].items():
        print(f"  - {lvl} ({len(codes)}): {', '.join(codes)}")
    print("=" * 94)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    long_df = convert_wide_to_long_reference(SOURCE_WIDE_CSV, REFERENCE_LONG_CSV)
    report = asyncio.run(run_mcp_evaluation(long_df))
    print_console_summary(report)


if __name__ == "__main__":
    main()
