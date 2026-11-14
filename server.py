"""Model Context Protocol (MCP) server for FAO WaPOR v3 spatial statistics.

Exposes 6 core MCP tools backed by ``WaPORClient`` (``wapor_client.py``):
  1. ``list_variables``   — Discover verified WaPOR v3 variable codes, units, scales, and levels.
  2. ``list_l3_regions``  — Discover the 37 Level-3 (20 m) irrigated regions and resolve overlaps.
  3. ``get_dataset_info`` — Inspect live FAO GISMGR 2.0 resolution, CRS, scale/nodata, and latest date.
  4. ``get_timeseries``   — Compute scaled, nodata-masked per-timestep spatial statistics over an area.
  5. ``get_area_summary`` — Compute scaled, nodata-masked period summary & cumulative total over an area.
  6. ``manage_cache``     — Inspect or clear local ``cache/`` GeoTIFF subsets and download dates.

SDK note:
  In the official Python ``mcp`` SDK v2.x (``mcp 2.3.0`` installed in ``wapor2``), ``FastMCP`` was
  renamed to ``MCPServer`` (``from mcp.server.mcpserver import MCPServer``; see
  https://py.sdk.modelcontextprotocol.io/v2/migration/#fastmcp-renamed-to-mcpserver).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Callable

# Import wapor_client first so Conda GDAL/PROJ environment variables are set on Windows
# before GDAL/rasterio initialize.
from wapor_client import WaPORClient, WaPORError

# Keep stdout strictly clean for MCP stdio JSON-RPC frames; route logs to stderr at WARNING.
logging.basicConfig(
    stream=sys.stderr,
    level=logging.WARNING,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    force=True,
)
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
    "Provides verified spatial statistics (time series and area summaries) from FAO WaPOR v3 "
    "(Water Productivity through Open access of Remotely sensed derived data, 2018-01-01 to present). "
    "Variable codes follow '<LEVEL>-<VARIABLE>-<FREQUENCY>' where LEVEL is L1 (~300 m Global), "
    "L2 (~100 m Africa & Near East), or L3 (20 m across 37 irrigated areas), and FREQUENCY is "
    "E (daily), D (dekadal ~10-day), M (monthly), or A (annual). "
    "IMPORTANT: Dekadal ('-D') water and carbon flux variables (AETI, E, T, I, PCP, RET, NPP) "
    "have native units of daily rates (mm/day or gC/m²/day) averaged over the 8–11 day dekad, "
    "NOT accumulated dekad totals. Every returned result includes the variable code, exact unit, "
    "date range, L3 region used (when applicable), and UTC download_date."
)

mcp = MCPServer(
    name="wapor-v3",
    title="FAO WaPOR v3 Spatial Statistics Server",
    description=(
        "Retrieve FAO WaPOR v3 remote-sensing water & biomass datasets and compute "
        "verified, nodata-masked, scaled time series and area statistics."
    ),
    instructions=SERVER_INSTRUCTIONS,
    website_url="https://data.apps.fao.org/wapor/",
    version="0.1.0",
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
    bbox_or_point: list[float] | None = None,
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
    region: list[float] | str | dict[str, Any],
    variable: str,
    start: str,
    end: str,
    stat: str = "mean",
    l3_region: str | None = None,
    convert_dekad_to_total: bool = False,
) -> dict[str, Any]:
    """Compute a spatial statistic time series from WaPOR v3 over a user-defined region and date range.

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
        },
        lambda: get_client().get_timeseries(
            region=region,
            variable=variable,
            start=start,
            end=end,
            stat=stat,
            l3_region=l3_region,
            convert_dekad_to_total=convert_dekad_to_total,
        ),
    )


@mcp.tool(structured_output=False)
def get_area_summary(
    region: list[float] | str | dict[str, Any],
    variable: str,
    start: str,
    end: str,
    l3_region: str | None = None,
) -> dict[str, Any]:
    """Compute overall spatial-temporal summary statistics (mean, min, max, std, valid_pixel_count, and cumulative total) for a WaPOR v3 variable over an area and period.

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
    """
    return _execute_tool(
        "get_area_summary",
        {
            "region": region,
            "variable": variable,
            "start": start,
            "end": end,
            "l3_region": l3_region,
        },
        lambda: get_client().get_area_summary(
            region=region,
            variable=variable,
            start=start,
            end=end,
            l3_region=l3_region,
        ),
    )


@mcp.tool(structured_output=False)
def manage_cache(action: str = "status") -> dict[str, Any]:
    """Inspect or clear locally cached WaPOR v3 GeoTIFF downloads in the 'cache/' folder.

    WHEN TO USE:
      Use 'status' or 'list' to inspect cached raster subsets, disk usage (MB), and original UTC
      'download_date' timestamps (important because FAO periodically reprocesses L3 datasets such as
      March 2025 NPP/biomass updates). Use 'clear' only when you want to delete cached GeoTIFFs and
      force fresh downloads from FAO GISMGR 2.0.

    Args:
        action: One of:
            - 'status' (default): Return total file count, size in MB, and up to 10 recent entries.
            - 'list': Return metadata and download_date for all cached entries.
            - 'clear': Delete cached '.tif' and '.meta.json' files (keeps L3 region catalog cache).
    """
    return _execute_tool(
        "manage_cache",
        {"action": action},
        lambda: get_client().manage_cache(action=action),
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
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    if args.transport == "stdio":
        mcp.run(transport="stdio")
    else:
        mcp.run(
            transport="streamable-http",
            host=args.host,
            port=args.port,
            streamable_http_path=args.path,
        )


if __name__ == "__main__":
    main()
