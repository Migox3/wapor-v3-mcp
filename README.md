# FAO WaPOR v3 Spatial Statistics MCP Server (`wapor-v3`)

A Python [Model Context Protocol (MCP)](https://modelcontextprotocol.io/) server that retrieves [FAO WaPOR v3](https://data.apps.fao.org/wapor/) remote-sensing water and biomass rasters via [`wapordl`](https://bitbucket.org/cioapps/wapordl/) (`v1.2.1`) and computes checkable, nodata-masked, properly scaled spatial statistics (time series and area summaries) for MSc thesis workflows.

Every numerical result returned by the server carries its exact **WaPOR v3 variable code**, **physical unit** (explicitly distinguishing dekadal daily rates such as `mm/day` from accumulated totals such as `mm/dekad` or `mm`), **date range**, **Level-3 region code used** (when querying 20 m `L3-*` products), **valid pixel count**, and **UTC `download_date`**.

---

## Repository Layout

```text
d:\WaPOR\
├── server.py                              # MCP server (6 core tools; stdio + streamable-http; JSONL logging)
├── wapor_client.py                        # WaPOR v3 catalog, COG clipping, cache/, nodata masking & scaling
├── pytest.ini                             # Pytest configuration
├── WAPOR_MCP_BRIEF.md                     # Project specification and step-by-step brief
├── docs/
│   ├── API_NOTES.md                       # Verified vs. unverified findings on wapordl 1.2.1, GISMGR 2.0 & mcp 2.3.0
│   ├── TOOL_SPEC.md                       # Confirmed 6-tool contract, validation rules, and safety caps
│   ├── wapordl_help.txt                   # Captured help(wapordl) output
│   ├── wapor_map_help.txt                 # Captured help(wapor_map) output
│   └── wapordl_version.txt                # Captured pip show wapordl output
├── tests/
│   ├── test_wapor_mcp.py                  # Unit, MCP protocol (in-proc + stdio), and live smoke tests
│   ├── evaluate_accuracy.py               # Step 5 accuracy evaluation script over MCP stdio
│   ├── Pivot_2_Satellite_Circle.geojson   # Study-area polygon (Pivot 2, Northern Egypt, 35.27 ha)
│   ├── dekadal_timeseries_all_metrics.csv # Source wide-format thesis reference dataset
│   ├── reference_values.csv               # Long-format raw reference dataset (342 rows)
│   ├── accuracy_comparison_results.csv    # Row-level MCP vs. reference comparison output (114 rows)
│   └── accuracy_summary_report.json       # Machine-readable error metrics & unverified variable report
├── cache/                                 # Cached clipped GeoTIFF (.tif) subsets + provenance (.meta.json)
└── logs/                                  # JSONL logs of every MCP tool call and response
```

---

## Installation (`wapor2` Conda Environment on Windows)

> **Important (Windows GDAL rule):** Never run `pip install gdal` on Windows. Install all binary geospatial packages (`gdal`, `rasterio`, `geopandas`, `pyproj`, `shapely`, `xarray`, `netcdf4`) exclusively from `conda-forge`, then install pure-Python packages (`wapordl`, `mcp`) inside that environment.

```powershell
# 1. Create or update the conda-forge environment
conda create -n wapor2 -c conda-forge python=3.11 gdal rasterio geopandas shapely pyproj numpy pandas xarray netcdf4 requests pytest -y

# 2. Install wapordl and the official Python MCP SDK (v2.x) inside wapor2 without rebuilding GDAL
C:\Users\Win\.conda\envs\wapor2\python.exe -m pip install "mcp>=2.0"
C:\Users\Win\.conda\envs\wapor2\python.exe -m pip install --no-deps wapordl
```

`wapor_client.py` automatically configures `GDAL_DATA`, `GDAL_DRIVER_PATH` (enabling the NetCDF4 plugin), `PROJ_LIB`, and `PATH` when `C:\Users\Win\.conda\envs\wapor2\python.exe` is invoked directly by an MCP host without running `conda activate` first.

---

## Running the Server

### 1. Standard Input/Output (`stdio` — default for desktop MCP clients)

```powershell
C:\Users\Win\.conda\envs\wapor2\python.exe d:\WaPOR\server.py
```

### 2. Streamable HTTP (`--transport streamable-http`)

```powershell
C:\Users\Win\.conda\envs\wapor2\python.exe d:\WaPOR\server.py --transport streamable-http --host 127.0.0.1 --port 8000 --path /mcp
```

Optional environment variables:
- `WAPOR_MCP_CACHE_DIR`: Override default raster cache directory (`d:\WaPOR\cache`).
- `WAPOR_MCP_LOG_FILE`: Override default JSONL tool-call log path (`d:\WaPOR\logs\tool_calls.jsonl`).

---

## Antigravity MCP Configuration

Per the official [Google Antigravity MCP Documentation](https://antigravity.google/docs/mcp), global MCP servers are registered under `"mcpServers"` in `~/.gemini/config/mcp_config.json` (`C:\Users\Win\.gemini\config\mcp_config.json` on Windows).

### Local `stdio` Configuration (Recommended)

Add `"wapor-v3"` to `C:\Users\Win\.gemini\config\mcp_config.json`:

```json
{
  "mcpServers": {
    "wapor-v3": {
      "command": "C:/Users/Win/.conda/envs/wapor2/python.exe",
      "args": [
        "d:/WaPOR/server.py"
      ],
      "env": {
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8"
      }
    }
  }
}
```

### Remote / Local Streamable HTTP Alternative

If running `server.py --transport streamable-http --port 8000`, configure via `"url"`:

```json
{
  "mcpServers": {
    "wapor-v3": {
      "url": "http://127.0.0.1:8000/mcp"
    }
  }
}
```

> **Tip:** In Antigravity, open **Additional Options (`...`) > MCP Servers** to inspect active servers or reload `"wapor-v3"` after editing code in `server.py` or `wapor_client.py`.

---

## Tools & Example Prompts (One Prompt per Tool)

The server exposes **6 core MCP tools** (no reliance on MCP resources, prompts, sampling, or elicitation, ensuring compatibility with any MCP client):

### 1. `list_variables`
Lists verified WaPOR v3 variable codes (`L1-*`, `L2-*`, `L3-*`), descriptions, spatial resolutions, frequencies (`E`, `D`, `M`, `A`), trimmed physical units, scale factors, and rate-vs-total notes.

> **Example prompt:**
> *"Use `wapor-v3` `list_variables` to list all Level-3 (`L3`) dekadal (`D`) variables in WaPOR v3 along with their physical units and scale factors."*

### 2. `list_l3_regions`
Lists all 37 live FAO WaPOR v3 Level-3 (20 m) irrigated regions with 3-letter codes, country/scheme names, local UTM EPSG codes, and WGS84 bounding boxes, optionally filtered by coordinates or text.

> **Example prompt:**
> *"Use `wapor-v3` `list_l3_regions` to check which 20 m Level-3 irrigated region covers coordinates `[32.0538, 30.6032]` in Egypt and report its 3-letter code and UTM projection."*

### 3. `get_dataset_info`
Queries live FAO GISMGR 2.0 catalog metadata (`https://data.apps.fao.org/gismgr/api/v2/catalog/workspaces/WAPOR-3`) for pixel resolution, CRS, native unit, scale factor, nodata fill value, archive raster count, and latest ingested raster date.

> **Example prompt:**
> *"Use `wapor-v3` `get_dataset_info` for variable `L3-T-D` in Level-3 region `ENO` and tell me its pixel resolution, data type, nodata value, scale factor, and the most recently ingested raster."*

### 4. `get_timeseries`
Downloads (or loads from `cache/`) native-resolution Cloud-Optimized GeoTIFF subsets, masks nodata pixels before scaling, applies the verified scale factor, and returns a per-timestep spatial statistic (`mean`, `min`, `max`, `median`, `std`) in native daily rates (`convert_dekad_to_total=False`) or dekad totals (`convert_dekad_to_total=True`).

> **Example prompt:**
> *"Use `wapor-v3` `get_timeseries` to compute the dekadal mean `L3-AETI-D` time series for `d:/WaPOR/tests/Pivot_2_Satellite_Circle.geojson` from `2024-11-21` to `2025-05-31`, both as daily rates (`mm/day`) and as dekadal totals (`convert_dekad_to_total=True`)."*

### 5. `get_area_summary`
Computes overall period summary statistics (`mean`, `time_weighted_mean`, `min`, `max`, `std`, `valid_pixel_count`, and accumulated `period_cumulative_total`) over a study area and date window.

> **Example prompt:**
> *"Use `wapor-v3` `get_area_summary` on `d:/WaPOR/tests/Pivot_2_Satellite_Circle.geojson` for `L3-NPP-D` between `2024-11-21` and `2025-05-31`, and report the mean daily carbon flux (`gC/m²/day`), valid pixel count, and cumulative seasonal NPP (`gC/m²`)."*

### 6. `manage_cache`
Inspects (`status` or `list`) or clears (`clear`) cached GeoTIFF files in `cache/`, reporting disk usage and original UTC `download_date` timestamps for thesis reproducibility.

> **Example prompt:**
> *"Use `wapor-v3` `manage_cache` with `action='list'` to show all locally cached WaPOR v3 GeoTIFF subsets, their sizes, and their UTC download timestamps."*

---

## Scientific Safeguards & Guardrails

- **Dynamic Nodata Masking Before Scaling:** Raw bands are read via `rasterio` without auto-scaling; each band's exact `nodata` value (e.g., `-9999.0` for `Int16` `L3-AETI-D`/`L3-NPP-D`, `255.0` for `Byte` `L3-T-D`) is masked prior to computing `raw * scale + offset`.
- **Verified Variable-Specific Scale Factors:** Applies `0.1` (`AETI`, `E`, `T`, `I`, `PCP`, `RET`), `0.001` (`NPP`, `GBWP`, `NBWP`, `RSM`), and `1.0` (`TBP`, `QUAL-*`).
- **Rate vs. Total Disambiguation:** Dekadal (`-D`) flux products are native **mean daily rates** (`mm/day`, `gC/m²/day`). Setting `convert_dekad_to_total=True` multiplies each dekad by its exact calendar length (`10` days for D1/D2; `8–11` days for D3).
- **Per-Call Caps:** Enforces ellipsoidal WGS84 area caps (`2,500 km²` for `L3`, `50,000 km²` for `L2`, `500,000 km²` for `L1`) and a maximum of `120` timesteps per call before downloading raster data.
- **Full Audit Trail:** Every tool call and response is appended as JSON Lines to `logs/tool_calls.jsonl`.

---

## Verification, Testing & Accuracy Evaluation

### 1. MCP Inspector CLI Check

```powershell
npx -y @modelcontextprotocol/inspector --cli --config C:/Users/Win/.gemini/config/mcp_config.json --server wapor-v3 --method tools/list --strict
```

### 2. Automated Test Suite (`pytest`)

```powershell
C:\Users\Win\.conda\envs\wapor2\python.exe -m pytest -v
```

### 3. Thesis Reference Accuracy Evaluation (Step 5)

```powershell
C:\Users\Win\.conda\envs\wapor2\python.exe d:\WaPOR\tests\evaluate_accuracy.py
```

Generates:
- `tests/reference_values.csv`: Long-format reference dataset (`area,variable,dekad_start_date,days,raw_value,unit`).
- `logs/accuracy_eval_tool_calls.jsonl`: Complete MCP `stdio` request/response log for the evaluation run.
- `tests/accuracy_comparison_results.csv` & `tests/accuracy_summary_report.json`: Absolute/relative errors, tolerance pass/fail counts (`±0.01 mm/day` rates, `±0.05 mm` totals), upstream `wapordl` / FAO Cloud API verification (`<= 5 × 10⁻⁷` max difference), center-pivot perimeter mixed-pixel analysis, and the list of unverified WaPOR v3 variable codes.

---

## References

- FAO WaPOR v3 Portal & GISMGR 2.0 Catalog: https://data.apps.fao.org/wapor/
- FAO `wapordl` Library Repository: https://bitbucket.org/cioapps/wapordl/
- Model Context Protocol Specification & Python SDK v2: https://py.sdk.modelcontextprotocol.io/v2/
- Google Antigravity MCP Documentation: https://antigravity.google/docs/mcp
