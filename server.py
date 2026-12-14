"""Model Context Protocol (MCP) server for FAO WaPOR v3 spatial statistics and agro-hydrological analytics.

Exposes 14 MCP tools backed by ``WaPORClient`` (``wapor_client.py``) and ``wapor_core``:
  1. ``list_variables``           — Discover verified raw WaPOR v3 variable codes, units, scales, and levels.
  2. ``list_l3_regions``          — Discover the 37 Level-3 (20 m) irrigated regions and resolve overlaps.
  3. ``get_dataset_info``         — Inspect live FAO GISMGR 2.0 resolution, CRS, scale/nodata, and latest date.
  4. ``get_timeseries``           — Compute scaled, nodata-masked per-timestep spatial statistics from raw WaPOR v3.
  5. ``get_area_summary``         — Compute scaled, nodata-masked period summary & cumulative total from raw WaPOR v3.
  6. ``manage_cache``             — Inspect or clear local ``cache/`` GeoTIFF subsets and download dates.
  7. ``recommend_wapor_setup``    — Live WaPOR v2/v3 version and spatial level recommendation for any polygon.
  8. ``compute_derived_indicator``— Derived agro-hydrological ratios/balances computed strictly from raw WaPOR v3.
  9. ``compute_custom_formula``   — Safe AST-whitelisted custom math formulas strictly over raw WaPOR v3 variables.
 10. ``analyze_spatial_weakpoints``— Derived inward-buffered spatial z-scores, uniformity, and persistent weak zones.
 11. ``analyze_growth_stages``    — Derived 4-phase seasonal crop growth-stage aggregates from raw AETI & T.
 12. ``get_nearby_validation``    — Geodesic lookup of nearest published FAO WaPOR validation records.
 13. ``list_references``          — Official FAO reference manifest (``references/manifest.csv``).
 14. ``search_references``        — Keyword search across official FAO-56 and WaPOR documentation.

Raw-data policy:
  Every number returned traces to verified raw FAO WaPOR v3 catalog variable codes pulled directly
  from the FAO WaPOR API (GISMGR 2.0) with official GDAL/catalog scale factors and nodata masking only.
  No post-processed or bias-corrected series are used anywhere. Any derived indicator is computed strictly
  from raw WaPOR v3 values and explicitly labeled ``is_derived: true`` with ``source_variables`` and ``formula``.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hmac
import json
import logging
import os
from pathlib import Path
import sys
import threading
import time
from typing import Annotated, Any, Callable

from pydantic import WithJsonSchema

# Import wapor_client / wapor_core first so Conda GDAL/PROJ environment variables are set on Windows
# before GDAL/rasterio initialize.
from wapor_client import WaPORClient, WaPORError
from wapor_core import (
    FormulaAdviceError,
    compute_custom_formula as _compute_custom_formula,
    run_derived_indicators_analysis as _run_derived_indicators_analysis,
    run_growth_stage_analysis as _run_growth_stage_analysis,
    run_spatial_weakpoints_analysis as _run_spatial_weakpoints_analysis,
)
from validation_module import (
    get_nearby_validation as _get_nearby_validation,
    list_references as _list_references,
    search_references as _search_references,
)

def _configure_stdio_logging(force: bool = False) -> None:
    """Keep stdout strictly clean for MCP stdio JSON-RPC frames without clobbering host loggers on import."""
    if force or not logging.getLogger().handlers:
        logging.basicConfig(
            stream=sys.stderr,
            level=logging.WARNING,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            force=force,
        )


_configure_stdio_logging(force=False)
logger = logging.getLogger("wapor_mcp.server")

from mcp.server.mcpserver import MCPServer  # noqa: E402
from mcp.server.mcpserver.exceptions import ToolError  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_LOG_FILE = BASE_DIR / "logs" / "tool_calls.jsonl"
DEFAULT_CACHE_DIR = BASE_DIR / "cache"

_LOG_LOCK = threading.Lock()
_CLIENT_LOCK = threading.Lock()
_CLIENT_INSTANCE: WaPORClient | None = None
_LOG_FILE_OVERRIDE: Path | None = None


def get_client() -> WaPORClient:
    """Return the shared ``WaPORClient`` instance (lazily initialized)."""
    global _CLIENT_INSTANCE
    with _CLIENT_LOCK:
        if _CLIENT_INSTANCE is None:
            env_cache = os.environ.get("WAPOR_MCP_CACHE_DIR")
            cache_dir = Path(env_cache) if env_cache else DEFAULT_CACHE_DIR
            _CLIENT_INSTANCE = WaPORClient(cache_dir=cache_dir)
        return _CLIENT_INSTANCE


def set_client(client: WaPORClient | None) -> None:
    """Override or reset the active ``WaPORClient`` (used by automated tests)."""
    global _CLIENT_INSTANCE
    with _CLIENT_LOCK:
        _CLIENT_INSTANCE = client


def get_log_file() -> Path:
    """Return the active JSONL log file path for tool calls and responses."""
    if _LOG_FILE_OVERRIDE is not None:
        return _LOG_FILE_OVERRIDE
    env_log = os.environ.get("WAPOR_MCP_LOG_FILE")
    return Path(env_log) if env_log else DEFAULT_LOG_FILE


def set_log_file(log_path: str | Path | None) -> None:
    """Override or reset the JSONL tool-call log path (used by automated tests and evaluation)."""
    global _LOG_FILE_OVERRIDE
    _LOG_FILE_OVERRIDE = Path(log_path) if log_path is not None else None


def _append_call_log(entry: dict[str, Any]) -> None:
    """Thread-safe append of one JSONL tool call + response record."""
    log_path = get_log_file()
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(entry, ensure_ascii=False)
        with _LOG_LOCK:
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
    except OSError as exc:
        logger.warning("Could not write tool call log to %s: %s", log_path, exc)


def _execute_tool(
    tool_name: str,
    arguments: dict[str, Any],
    func: Callable[[], dict[str, Any]],
) -> dict[str, Any]:
    """Execute a tool function, log full call + response JSONL, and surface plain-language ToolErrors."""
    started_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    t0 = time.perf_counter()
    try:
        response = func()
    except FormulaAdviceError as exc:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        advice_json = json.dumps(exc.advice, ensure_ascii=False)
        _append_call_log(
            {
                "timestamp_utc": started_utc,
                "tool": tool_name,
                "arguments": arguments,
                "status": "error",
                "duration_ms": elapsed_ms,
                "error_type": type(exc).__name__,
                "error": advice_json,
                "response": None,
            }
        )
        raise ToolError(advice_json) from exc
    except WaPORError as exc:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        _append_call_log(
            {
                "timestamp_utc": started_utc,
                "tool": tool_name,
                "arguments": arguments,
                "status": "error",
                "duration_ms": elapsed_ms,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "response": None,
            }
        )
        raise ToolError(str(exc)) from exc
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        msg = f"Unexpected error in {tool_name}: {exc}"
        _append_call_log(
            {
                "timestamp_utc": started_utc,
                "tool": tool_name,
                "arguments": arguments,
                "status": "error",
                "duration_ms": elapsed_ms,
                "error_type": type(exc).__name__,
                "error": msg,
                "response": None,
            }
        )
        raise ToolError(msg) from exc

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    _append_call_log(
        {
            "timestamp_utc": started_utc,
            "tool": tool_name,
            "arguments": arguments,
            "status": "ok",
            "duration_ms": elapsed_ms,
            "error_type": None,
            "error": None,
            "response": response,
        }
    )
    return response


SERVER_INSTRUCTIONS = (
    "Provides verified spatial statistics (time series, area summaries, and derived agro-hydrological "
    "indicators) computed strictly from raw FAO WaPOR v3 catalog rasters pulled directly from the FAO WaPOR "
    "API (GISMGR 2.0, 2018-01-01 to present). No post-processed or bias-corrected series are used anywhere. "
    "Variable codes follow '<LEVEL>-<VARIABLE>-<FREQUENCY>' where LEVEL is L1 (~300 m Global), "
    "L2 (~100 m Africa & Near East), or L3 (20 m across 37 irrigated areas), and FREQUENCY is "
    "E (daily), D (dekadal ~10-day), M (monthly), or A (annual). "
    "IMPORTANT: Dekadal ('-D') water and carbon flux variables (AETI, E, T, I, PCP, RET, NPP) "
    "have native units of daily rates (mm/day or gC/m²/day) averaged over the 8–11 day dekad, "
    "NOT accumulated dekad totals. Every returned result includes source_variables, exact unit, "
    "date range, L3 region used (when applicable), UTC download_date, and explicit is_derived + formula "
    "fields whenever a value is derived from raw WaPOR v3 data."
)

CoordNumber = Annotated[Any, WithJsonSchema({"type": "number"})]
RegionInput = list[CoordNumber] | str | dict[str, Any]

mcp = MCPServer(
    name="wapor-v3",
    title="FAO WaPOR v3 Spatial Statistics Server",
    description=(
        "Retrieve raw FAO WaPOR v3 remote-sensing water & biomass datasets directly from FAO GISMGR 2.0 "
        "and compute verified, nodata-masked, scaled time series, area statistics, and clearly labeled derived indicators."
    ),
    instructions=SERVER_INSTRUCTIONS,
    website_url="https://data.apps.fao.org/wapor/",
    version="1.1.0",
    log_level="WARNING",
)


# ---------------------------------------------------------------------------
# Core MCP Tools (6 tools; structured_output=False for universal client support)
# ---------------------------------------------------------------------------


@mcp.tool(structured_output=False)
def list_variables(
    level: str | None = None,
    frequency: str | None = None,
    search: str | None = None,
) -> dict[str, Any]:
    """List valid FAO WaPOR v3 variable codes, descriptions, spatial levels, frequencies, and units.

    WHEN TO USE:
      Call this tool first whenever you need to find the exact WaPOR v3 variable code, check its
      physical unit and scale factor, or compare spatial levels and temporal frequencies.

    ABOUT WaPOR v3 VARIABLE CODES ('<LEVEL>-<VARIABLE>-<FREQUENCY>'):
      Spatial levels:
        - 'L1': ~300 m resolution, Global coverage (max 500,000 km² per query).
        - 'L2': ~100 m resolution, Africa & Near East coverage (max 50,000 km² per query).
        - 'L3': 20 m resolution (local UTM), 37 specific irrigated schemes only (max 2,500 km² per query).

      Variable families & native units:
        - 'AETI': Actual EvapoTranspiration and Interception (sum of E + T + I).
                  Units: 'mm/day' (dekadal -D), 'mm/month' (monthly -M), 'mm/year' (annual -A).
        - 'E'   : Evaporation. Units: 'mm/day' (-D), 'mm/month' (-M), 'mm/year' (-A).
        - 'T'   : Transpiration. Units: 'mm/day' (-D), 'mm/month' (-M), 'mm/year' (-A).
        - 'I'   : Interception. Units: 'mm/day' (-D), 'mm/month' (-M), 'mm/year' (-A).
        - 'PCP' : Precipitation (L1 only). Units: 'mm/day' (daily -E, dekadal -D), 'mm/month' (-M), 'mm/year' (-A).
        - 'RET' : Reference EvapoTranspiration (L1 only). Units: 'mm/day' (-E, -D), 'mm/month' (-M), 'mm/year' (-A).
        - 'NPP' : Net Primary Production. Units: 'gC/m²/day' (-D), 'gC/m²/month' (-M).
        - 'TBP' : Total Biomass Production (annual -A; replaces WaPOR v2 AGBP). Unit: 'kg/ha'.
        - 'GBWP': Gross Biomass Water Productivity (TBP / AETI, annual -A). Unit: 'kg/m³'.
        - 'NBWP': Net Biomass Water Productivity (TBP / T, annual -A). Unit: 'kg/m³'.
        - 'RSM' : Relative Soil Moisture (root-zone saturation, dekadal -D). Unit: '%'.
        - 'QUAL-NDVI', 'QUAL-LST': Quality layers (days since last valid observation, dekadal -D). Unit: 'd'.

      Temporal frequencies:
        - 'E': Daily (1 day).
        - 'D': Dekadal (~10-day periods: days 1–10, 11–20, and 21–end of month).
               NOTE: Dekadal flux values are MEAN DAILY RATES ('mm/day' or 'gC/m²/day'), not 10-day totals!
        - 'M': Monthly accumulated totals ('mm/month' or 'gC/m²/month').
        - 'A': Annual accumulated totals or ratios ('mm/year', 'kg/ha', 'kg/m³').

    Args:
        level: Optional filter: 'L1', 'L2', or 'L3'.
        frequency: Optional filter: 'E' (daily), 'D' (dekadal), 'M' (monthly), or 'A' (annual).
        search: Optional case-insensitive substring matching code or description (e.g. 'evapotranspiration', 'PCP', 'biomass').
    """
    return _execute_tool(
        "list_variables",
        {"level": level, "frequency": frequency, "search": search},
        lambda: get_client().list_variables(level=level, frequency=frequency, search=search),
    )


@mcp.tool(structured_output=False)
def list_l3_regions(
    bbox_or_point: list[CoordNumber] | None = None,
    search: str | None = None,
) -> dict[str, Any]:
    """List the 37 FAO WaPOR v3 Level-3 (20 m) irrigated regions with their 3-letter codes, names, UTM CRS, and WGS84 bounds.

    WHEN TO USE:
      Call this tool BEFORE using any 'L3-*' variable if you want to check whether a study area is covered
      by WaPOR Level-3 (20 m) data, find the 3-letter L3 region code (e.g. 'AWA' for Awash, Ethiopia;
      'ZAN' for Zankalon, Egypt; 'BKA' for Bekaa, Lebanon), or check whether overlapping L3 regions cover
      your study area.

    Args:
        bbox_or_point: Optional spatial filter in WGS84 (EPSG:4326) longitude/latitude order:
            either [lon, lat] (2 floats) or [xmin, ymin, xmax, ymax] (4 floats).
            Returns only L3 regions whose bounding box intersects this location.
        search: Optional case-insensitive text filter on the 3-letter code or region/country caption
            (e.g. 'Egypt', 'Awash', 'AWA', 'Kenya').
    """
    return _execute_tool(
        "list_l3_regions",
        {"bbox_or_point": bbox_or_point, "search": search},
        lambda: get_client().list_l3_regions(bbox_or_point=bbox_or_point, search=search),
    )


@mcp.tool(structured_output=False)
def get_dataset_info(
    variable: str,
    l3_region: str | None = None,
) -> dict[str, Any]:
    """Query live FAO GISMGR 2.0 metadata for a WaPOR v3 variable's resolution, CRS, units, scale/nodata, and archive date coverage.

    WHEN TO USE:
      Call this tool to inspect technical dataset metadata before analysis or to check the latest ingested
      raster date ('last_ingested_raster') in FAO's live WaPOR v3 catalog (data starts on 2018-01-01).
      Also returns exact pixel size, CRS, scale factor, nodata fill value, per-call area cap, and FAO citation.

    Args:
        variable: WaPOR v3 variable code such as 'L3-AETI-D', 'L2-T-M', or 'L1-PCP-A'.
            Call list_variables() if unsure of the exact code.
        l3_region: Optional 3-letter Level-3 region code (e.g. 'AWA') when querying an 'L3-*' variable,
            to inspect region-specific UTM CRS, pixel size (m), and raster count.
    """
    return _execute_tool(
        "get_dataset_info",
        {"variable": variable, "l3_region": l3_region},
        lambda: get_client().get_dataset_info(variable=variable, l3_region=l3_region),
    )


@mcp.tool(structured_output=False)
def get_timeseries(
    region: RegionInput,
    variable: str,
    start: str,
    end: str,
    stat: str = "mean",
    l3_region: str | None = None,
    convert_dekad_to_total: bool = False,
    include_validation: bool = True,
) -> dict[str, Any]:
    """Compute a spatial statistic time series from WaPOR v3 over a user-defined region and date range.
    Always show the returned validation_context (including its WaPOR version label and caveats) to the user alongside the data results.

    WHEN TO USE:
      Use this tool when you want a step-by-step time series ('[{date, start_date, end_date, number_of_days,
      value, valid_pixel_count}]') showing how a WaPOR v3 variable changes across days, dekads, months, or years
      within a bounding box or polygon. If you only need a single aggregated summary over the whole period,
      use get_area_summary() instead.

    ACCURACY, SCALING & UNITS:
      - Downloads native-resolution Cloud-Optimized GeoTIFF subsets into 'cache/' (reused on repeated calls),
        masks raw nodata pixels (e.g. -9999) BEFORE scaling, and applies the dataset's verified scale factor
        (0.1 for water fluxes, 0.001 for NPP/GBWP/NBWP/RSM, 1.0 for TBP/QUAL).
      - DEKADAL ('-D') RATE VS TOTAL: By default (convert_dekad_to_total=False), dekadal flux variables
        (e.g. 'L3-AETI-D') return WaPOR's native MEAN DAILY RATE ('mm/day' or 'gC/m²/day') for each dekad.
        Set convert_dekad_to_total=True to multiply each dekad's daily rate by its exact calendar length
        (10 days for D1/D2; 8–11 days for D3) and obtain dekadal totals ('mm/dekad' or 'gC/m²/dekad').

    CAPS PER CALL:
      - Area caps: L3 = 2,500 km², L2 = 50,000 km², L1 = 500,000 km².
      - Timestep cap: max 120 rasters per call.

    Args:
        region: Study area in WGS84 (EPSG:4326), given as:
            - Bounding box [xmin, ymin, xmax, ymax] in [lon_min, lat_min, lon_max, lat_max] order,
            - Inline GeoJSON Polygon, MultiPolygon, Feature, or FeatureCollection (dict or JSON string), or
            - Path to a local '.geojson', '.shp', or '.gpkg' file.
        variable: Verified WaPOR v3 variable code (e.g. 'L3-AETI-D', 'L2-AETI-M', 'L1-PCP-D', 'L3-NPP-D').
        start: Start date in 'YYYY-MM-DD' format (WaPOR v3 archive starts 2018-01-01; inclusive overlap).
        end: End date in 'YYYY-MM-DD' format (must be >= start; inclusive overlap).
        stat: Spatial aggregation statistic across valid pixels per timestep:
            'mean' (default), 'min', 'max', 'median', or 'std'.
        l3_region: Optional 3-letter Level-3 region code (e.g. 'AWA') for 'L3-*' variables when multiple
            L3 regions overlap the study area. If omitted, the L3 region with largest overlap is chosen
            and reported in 'region.l3_region_used'.
        convert_dekad_to_total: If True (valid only for '-D' daily-rate variables), converts each dekad value
            from daily rate ('mm/day' or 'gC/m²/day') to dekad total ('mm/dekad' or 'gC/m²/dekad').
        include_validation: If True (default), includes a compact 'validation_context' summary with the
            nearest published FAO validation record and a pointer to get_nearby_validation().
    """
    return _execute_tool(
        "get_timeseries",
        {
            "region": region,
            "variable": variable,
            "start": start,
            "end": end,
            "stat": stat,
            "l3_region": l3_region,
            "convert_dekad_to_total": convert_dekad_to_total,
            "include_validation": include_validation,
        },
        lambda: get_client().get_timeseries(
            region=region,
            variable=variable,
            start=start,
            end=end,
            stat=stat,
            l3_region=l3_region,
            convert_dekad_to_total=convert_dekad_to_total,
            include_validation=include_validation,
        ),
    )


@mcp.tool(structured_output=False)
def get_area_summary(
    region: RegionInput,
    variable: str,
    start: str,
    end: str,
    l3_region: str | None = None,
    include_validation: bool = True,
) -> dict[str, Any]:
    """Compute overall spatial-temporal summary statistics (mean, min, max, std, valid_pixel_count, and cumulative total) for a WaPOR v3 variable over an area and period.
    Always show the returned validation_context (including its WaPOR version label and caveats) to the user alongside the data results.

    WHEN TO USE:
      Use this tool when you want aggregate statistics over an entire window (for example, seasonal mean
      evapotranspiration rate, minimum/maximum pixel values, valid pixel counts, and total accumulated mm
      of water or gC/m² of carbon over a growing season). Use get_timeseries() instead if you need values
      for each individual timestep.

    OUTPUT HIGHLIGHTS:
      - 'summary': Contains overall 'mean', 'time_weighted_mean' (weighted by each timestep's number_of_days),
        'min', 'max', 'std', total 'valid_pixel_count' across all timesteps, and 'valid_pixels_per_timestep'.
      - 'period_cumulative_total': For water/carbon fluxes, reports the accumulated total (e.g. total 'mm'
        computed as sum(spatial_mean_rate * number_of_days) across timesteps) alongside native rate units
        so mm/day rates and mm seasonal totals are never confused.
      - Includes 'variable', 'unit', 'unit_note', 'requested_period', 'actual_period', 'region.l3_region_used',
        and 'download_date' (for thesis reproducibility after FAO catalog updates).

    CAPS PER CALL:
      - Area caps: L3 = 2,500 km², L2 = 50,000 km², L1 = 500,000 km².
      - Timestep cap: max 120 rasters per call.

    Args:
        region: Study area in WGS84 (EPSG:4326): [xmin, ymin, xmax, ymax] bounding box, inline GeoJSON
            Polygon/MultiPolygon/Feature/FeatureCollection, or path to a local '.geojson'/'.shp'/'.gpkg' file.
        variable: Verified WaPOR v3 variable code (e.g. 'L3-AETI-D', 'L2-T-M', 'L1-PCP-A', 'L3-TBP-A').
        start: Start date in 'YYYY-MM-DD' format (WaPOR v3 starts 2018-01-01; inclusive overlap).
        end: End date in 'YYYY-MM-DD' format (must be >= start; inclusive overlap).
        l3_region: Optional 3-letter Level-3 region code (e.g. 'AWA') for 'L3-*' variables when multiple
            L3 regions overlap the study area.
        include_validation: If True (default), includes a compact 'validation_context' summary with the
            nearest published FAO validation record and a pointer to get_nearby_validation().
    """
    return _execute_tool(
        "get_area_summary",
        {
            "region": region,
            "variable": variable,
            "start": start,
            "end": end,
            "l3_region": l3_region,
            "include_validation": include_validation,
        },
        lambda: get_client().get_area_summary(
            region=region,
            variable=variable,
            start=start,
            end=end,
            l3_region=l3_region,
            include_validation=include_validation,
        ),
    )


@mcp.tool(structured_output=False)
def manage_cache(action: str = "status", confirm: bool = False) -> dict[str, Any]:
    """Inspect or clear locally cached WaPOR v3 GeoTIFF downloads in the 'cache/' folder.

    WHEN TO USE:
      Use 'status' or 'list' to inspect cached raster subsets, disk usage (MB), and original UTC
      'download_date' timestamps (important because FAO periodically reprocesses L3 datasets such as
      March 2025 NPP/biomass updates). Use 'clear' (with confirm=True) only when you want to delete
      cached GeoTIFFs and force fresh downloads from FAO GISMGR 2.0.

    Args:
        action: One of:
            - 'status' (default): Return total file count, size in MB, and up to 10 recent entries.
            - 'list': Return metadata and download_date for all cached entries.
            - 'clear': Delete cached '.tif' and '.meta.json' files (requires confirm=True).
        confirm: Must be set to True when action='clear' to confirm deletion of cached GeoTIFFs.
    """
    return _execute_tool(
        "manage_cache",
        {"action": action, "confirm": confirm},
        lambda: get_client().manage_cache(action=action, confirm=confirm),
    )


@mcp.tool(structured_output=False)
def recommend_wapor_setup(
    region: RegionInput,
    start: str | None = None,
    end: str | None = None,
) -> dict[str, Any]:
    """Detect live WaPOR versions (v2, v3) and spatial levels (L1, L2, L3) covering a study area and period, and recommend the best setup.

    Returns study-area size (km², ha), centroid, location/scheme context, live WaPOR v2 & v3 catalog coverage,
    recommended version & resolution with rationale, known limits, and the list of directly available WaPOR variables.
    """
    return _execute_tool(
        "recommend_wapor_setup",
        {"region": region, "start": start, "end": end},
        lambda: get_client().recommend_for_area(region=region, start=start, end=end),
    )


@mcp.tool(structured_output=False)
def compute_derived_indicator(
    region: RegionInput,
    indicator_id: str,
    start: str,
    end: str,
    level: str = "L3",
    frequency: str = "D",
    l3_region: str | None = None,
) -> dict[str, Any]:
    """Compute a DERIVED agro-hydrological fraction or relation strictly from raw WaPOR v3 variables (T_OVER_AETI, E_OVER_AETI, AETI_OVER_RET, WATER_DEFICIT_INDEX, BIOMASS_WP, NET_BIOMASS_WP, WATER_BALANCE_AETI_MINUS_PCP) for any polygon.

    Every output is explicitly labeled is_derived=True with source_variables (exact raw WaPOR v3 codes),
    plain-language definition, visible formula, units, how to read the result, limits, summary statistics, and per-timestep values.
    """
    return _execute_tool(
        "compute_derived_indicator",
        {
            "region": region,
            "indicator_id": indicator_id,
            "start": start,
            "end": end,
            "level": level,
            "frequency": frequency,
            "l3_region": l3_region,
        },
        lambda: _run_derived_indicators_analysis(
            get_client(),
            region=region,
            indicator_id=indicator_id,
            level=level,
            frequency=frequency,
            start=start,
            end=end,
            l3_region=l3_region,
        ),
    )


@mcp.tool(structured_output=False)
def compute_custom_formula(
    region: RegionInput,
    formula: str,
    start: str,
    end: str,
    aliases: dict[str, str] | None = None,
    level: str = "L3",
    frequency: str = "D",
    l3_region: str | None = None,
    mask_rules: dict[str, Any] | None = None,
    mode: str = "timeseries",
) -> dict[str, Any]:
    """Safely evaluate a user-defined mathematical formula strictly over raw FAO WaPOR v3 variables using an AST whitelist (no eval/exec).

    Supports short catalog stems (AETI, T, E, I, RET, PCP, NPP, RSM, etc.), full codes (e.g. 'L3-AETI-D'),
    optional aliases (e.g. {'a': 'AETI', 'b': 'RET'}), arithmetic (+ - * / **, unary -), comparisons, and
    safe functions (abs, sqrt, log, exp, min, max, clip, where). Supports mode='timeseries' (area-mean)
    and mode='raster' (aligned per-pixel GeoTIFF). Always returns is_derived=True, source_variables,
    formula (as typed & normalized), units, dates, and structured {code, reason, suggestion} advice on errors.
    """
    return _execute_tool(
        "compute_custom_formula",
        {
            "region": region,
            "formula": formula,
            "aliases": aliases,
            "level": level,
            "frequency": frequency,
            "start": start,
            "end": end,
            "l3_region": l3_region,
            "mask_rules": mask_rules,
            "mode": mode,
        },
        lambda: _compute_custom_formula(
            get_client(),
            region=region,
            formula=formula,
            aliases=aliases,
            level=level,
            frequency=frequency,
            start=start,
            end=end,
            l3_region=l3_region,
            mask_rules=mask_rules,
            mode=mode,
        ),
    )


@mcp.tool(structured_output=False)
def analyze_spatial_weakpoints(
    region: RegionInput,
    variable: str,
    start: str,
    end: str,
    l3_region: str | None = None,
    inward_buffer_m: float | None = None,
    include_t_fraction: bool = True,
) -> dict[str, Any]:
    """Run DERIVED inward-buffered spatial z-scores, connected weak-point zones, temporal persistence, and field uniformity (CU, DU_lq, CV) strictly from raw WaPOR v3 GeoTIFFs for ANY polygon.

    Returns is_derived=True, source_variables (exact raw WaPOR v3 codes), and explicit formulas for all spatial diagnostics.
    """
    return _execute_tool(
        "analyze_spatial_weakpoints",
        {
            "region": region,
            "variable": variable,
            "start": start,
            "end": end,
            "l3_region": l3_region,
            "inward_buffer_m": inward_buffer_m,
            "include_t_fraction": include_t_fraction,
        },
        lambda: _run_spatial_weakpoints_analysis(
            get_client(),
            region=region,
            variable=variable,
            start=start,
            end=end,
            l3_region=l3_region,
            inward_buffer_m=inward_buffer_m,
            include_t_fraction=include_t_fraction,
        ),
    )


@mcp.tool(structured_output=False)
def analyze_growth_stages(
    region: RegionInput,
    start: str,
    end: str,
    level: str = "L3",
    l3_region: str | None = None,
) -> dict[str, Any]:
    """Compute DERIVED 4-phase crop growth-stage aggregates (establishment, development, peak, senescence) strictly from raw WaPOR v3 dekadal AETI and T series.

    Returns is_derived=True, source_variables (exact raw WaPOR v3 codes), visible formulas for all phase totals and T/AETI fractions, and documented thresholds from weakpoints_config.toml.
    """
    return _execute_tool(
        "analyze_growth_stages",
        {
            "region": region,
            "start": start,
            "end": end,
            "level": level,
            "l3_region": l3_region,
        },
        lambda: _run_growth_stage_analysis(
            get_client(),
            region=region,
            level=level,
            start=start,
            end=end,
            l3_region=l3_region,
        ),
    )


@mcp.tool(structured_output=False)
def get_nearby_validation(
    region: RegionInput,
    variable: str,
    max_distance_km: float = 500.0,
    top_k: int = 3,
) -> dict[str, Any]:
    """Find the nearest published FAO WaPOR validation records (from QA_V1 and QA_V2) for a study region and variable.

    Computes exact WGS84 geodesic distances in kilometers via pyproj.Geod and checks spatial intersection against official
    FAO area extents. Returns reported validation metrics, WaPOR version labels, caveats, and version/variable flags.
    """
    return _execute_tool(
        "get_nearby_validation",
        {
            "region": region,
            "variable": variable,
            "max_distance_km": max_distance_km,
            "top_k": top_k,
        },
        lambda: _get_nearby_validation(
            region=region,
            variable=variable,
            max_distance_km=max_distance_km,
            top_k=top_k,
            allow_file_paths=get_client().allow_file_paths,
        ),
    )


@mcp.tool(structured_output=False)
def list_references() -> dict[str, Any]:
    """Return the official FAO reference manifest (titles, WaPOR versions covered, URLs, access dates, SHA-256 hashes, and licences) from references/manifest.csv."""
    return _execute_tool(
        "list_references",
        {},
        _list_references,
    )


@mcp.tool(structured_output=False)
def search_references(
    query: str,
    top_k: int = 4,
) -> dict[str, Any]:
    """Keyword search over hand-checked FAO-56 / WaPOR parameter tables (references/tables/*.csv) and extracted text of FAO56, METH_V2, and METH_V3, returning verbatim excerpts with document, page, and URL."""
    return _execute_tool(
        "search_references",
        {"query": query, "top_k": top_k},
        lambda: _search_references(query=query, top_k=top_k),
    )


# ---------------------------------------------------------------------------
# CLI Entrypoint (stdio default; streamable-http behind --transport flag)
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the FAO WaPOR v3 MCP Server (stdio by default, or streamable-http)."
    )
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http"),
        default="stdio",
        help="MCP transport protocol (default: stdio).",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host when --transport=streamable-http (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Bind port when --transport=streamable-http (default: 8000).",
    )
    parser.add_argument(
        "--path",
        default="/mcp",
        help="HTTP endpoint path when --transport=streamable-http (default: /mcp).",
    )
    parser.add_argument(
        "--api-token",
        default=None,
        help="Bearer API token (required when --host is not 127.0.0.1/localhost; or set WAPOR_API_TOKEN).",
    )
    return parser


def _is_loopback_host(host: str) -> bool:
    return host.strip().lower() in ("127.0.0.1", "localhost", "::1")


def build_streamable_http_app(
    *,
    host: str = "127.0.0.1",
    path: str = "/mcp",
    api_token: str | None = None,
) -> Any:
    """Build the Streamable-HTTP ASGI app, wrapping with constant-time Bearer auth when `api_token` is set."""
    starlette_app = mcp.streamable_http_app(streamable_http_path=path, host=host)
    clean_token = (api_token or "").strip()
    if not clean_token:
        return starlette_app

    expected_bytes = clean_token.encode("utf-8")

    async def _bearer_auth_app(scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await starlette_app(scope, receive, send)
            return

        auth_val = ""
        for k, v in scope.get("headers") or ():
            if k.lower() == b"authorization":
                auth_val = v.decode("latin-1").strip()
                break

        authorized = False
        if auth_val.lower().startswith("bearer "):
            candidate = auth_val[7:].strip().encode("utf-8")
            authorized = hmac.compare_digest(candidate, expected_bytes)

        if not authorized:
            body = json.dumps({"detail": "Missing or invalid Bearer token."}).encode("utf-8")
            await send(
                {
                    "type": "http.response.start",
                    "status": 401,
                    "headers": [
                        (b"content-type", b"application/json"),
                        (b"content-length", str(len(body)).encode("ascii")),
                        (b"www-authenticate", b"Bearer"),
                    ],
                }
            )
            await send({"type": "http.response.body", "body": body})
            return

        await starlette_app(scope, receive, send)

    return _bearer_auth_app


def main(argv: list[str] | None = None) -> None:
    _configure_stdio_logging(force=True)
    args = build_arg_parser().parse_args(argv)
    if args.transport == "stdio":
        mcp.run(transport="stdio")
    else:
        import uvicorn

        token = (args.api_token or os.environ.get("WAPOR_API_TOKEN", "")).strip()
        if not _is_loopback_host(args.host) and not token:
            raise SystemExit(
                f"Security error: binding streamable-http to non-loopback host '{args.host}' requires "
                "an authentication token. Pass --api-token <TOKEN> or set WAPOR_API_TOKEN."
            )
        if not _is_loopback_host(args.host):
            get_client().allow_file_paths = False
        http_app = build_streamable_http_app(host=args.host, path=args.path, api_token=token or None)
        uvicorn.run(http_app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
