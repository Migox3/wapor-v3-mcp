# FAO WaPOR v3 Spatial Statistics & Weak-Point Diagnostics MCP Server (`wapor-v3`)

A Python [Model Context Protocol (MCP)](https://modelcontextprotocol.io/) server and spatial diagnostic engine that retrieves [FAO WaPOR v3](https://data.apps.fao.org/wapor/) remote-sensing water and biomass rasters via [`wapordl`](https://bitbucket.org/cioapps/wapordl/) (`v1.2.1`) and computes checkable, nodata-masked, properly scaled spatial statistics, irrigation uniformity (`CU %`, `DU_lq %`, `CV %`), and connected weak-point zones.

Every numerical result returned by the server carries its exact **WaPOR v3 variable code**, **physical unit** (explicitly distinguishing dekadal daily rates such as `mm/day` from accumulated totals such as `mm/dekad` or `mm`), **date range**, **Level-3 region code used** (when querying 20 m `L3-*` products), **valid pixel count**, and **UTC `download_date`**.

---

## Repository Layout

```text
wapor-v3-mcp/
├── server.py                              # MCP server (6 core tools; stdio + streamable-http; JSONL logging)
├── wapor_client.py                        # WaPOR v3 catalog, COG clipping, cache/, nodata masking & scaling
├── weakpoints.py                          # Spatial weak-point diagnostics (30m inward buffer, z-scores, CU/DU_lq/CV, persistence)
├── weakpoints_config.toml                 # Configurable thresholds for weak-point detection & uniformity benchmarks
├── pytest.ini                             # Pytest configuration
├── WAPOR_MCP_BRIEF.md                     # Project specification and step-by-step brief
├── docs/
│   ├── API_NOTES.md                       # Verified findings on wapordl 1.2.1, FAO GISMGR 2.0 & MCP SDK
│   ├── TOOL_SPEC.md                       # Confirmed 6-tool contract, validation rules, and safety caps
│   ├── wapordl_help.txt                   # Captured help(wapordl) output
│   ├── wapor_map_help.txt                 # Captured help(wapor_map) output
│   └── wapordl_version.txt                # Captured pip show wapordl output
├── tests/
│   ├── test_wapor_mcp.py                  # Unit, MCP protocol (in-proc + stdio), and live smoke tests
│   ├── test_weakpoints_synthetic.py       # Synthetic validation suite for spatial z-scores, uniformity & persistence
│   ├── evaluate_accuracy.py               # Accuracy evaluation script over MCP stdio
│   ├── Pivot_2_Satellite_Circle.geojson   # Study-area polygon (Pivot 2, Northern Egypt, 35.27 ha)
│   ├── dekadal_timeseries_all_metrics.csv # Source wide-format reference dataset
│   ├── reference_values.csv               # Long-format raw reference dataset (342 rows)
│   ├── accuracy_comparison_results.csv    # Row-level MCP vs. reference comparison output (114 rows)
│   └── accuracy_summary_report.json       # Machine-readable error metrics & unverified variable report
├── cache/                                 # (Created at runtime) Cached clipped GeoTIFF (.tif) + provenance (.meta.json)
└── logs/                                  # (Created at runtime) JSONL logs of every MCP tool call and response
```

---

## Step 1: Installation & Environment Setup

> **Important (Windows GDAL Rule):** Never run `pip install gdal` or `pip install rasterio` on Windows. Always install binary geospatial libraries (`gdal`, `rasterio`, `geopandas`, `pyproj`, `shapely`, `xarray`, `netcdf4`, `scipy`) from `conda-forge`, then install `mcp` and `wapordl` inside that environment.

### 1. Clone the Repository

```bash
git clone https://github.com/Migox3/wapor-v3-mcp.git
cd wapor-v3-mcp
```

### 2. Create the `wapor2` Conda Environment

```bash
# 1. Create the conda-forge environment with compiled geospatial libraries
conda create -n wapor2 -c conda-forge python=3.11 gdal rasterio geopandas shapely pyproj scipy numpy pandas xarray netcdf4 requests pytest -y

# 2. Activate the environment
conda activate wapor2

# 3. Install the official Python MCP SDK and wapordl (without overwriting conda GDAL)
python -m pip install "mcp>=2.0"
python -m pip install --no-deps wapordl
```

### 3. Find Your Exact Python & `server.py` Paths

You will need two absolute paths to connect the server to any AI agent:
1. **`<PYTHON_PATH>`** — the full path to the `wapor2` Python executable:
   - **Windows:** `C:/Users/<YourUser>/.conda/envs/wapor2/python.exe` *(find via `where.exe python` after `conda activate wapor2`)*
   - **macOS / Linux:** `/Users/<YourUser>/miniconda3/envs/wapor2/bin/python` *(find via `which python` after `conda activate wapor2`)*
2. **`<SERVER_PATH>`** — the full path to `server.py` in your cloned repo:
   - **Windows:** `D:/WaPOR/server.py`
   - **macOS / Linux:** `/path/to/wapor-v3-mcp/server.py`

> **Note:** `wapor_client.py` automatically configures `GDAL_DATA`, `GDAL_DRIVER_PATH`, `PROJ_LIB`, and `PATH` at startup, so AI agents can invoke `<PYTHON_PATH> <SERVER_PATH>` directly without needing to run `conda activate` first.

---

## Step 2: How to Connect the MCP Server to Any AI Agent

The server supports both standard MCP transports:
- **`stdio` (Standard Input/Output):** Default mode for local desktop AI agents and IDEs.
- **`streamable-http` (HTTP Endpoint):** For cloud agents, web backends, multi-agent frameworks, or remote connections.

---

### A. Claude Desktop

1. Open Claude Desktop and go to **Settings (`Ctrl+,` or `Cmd+,`) → Developer → Edit Config**, or open the file directly:
   - **Windows:** `%APPDATA%\Claude\claude_desktop_config.json`
   - **macOS:** `~/Library/Application Support/Claude/claude_desktop_config.json`
2. Add `"wapor-v3"` under `"mcpServers"`:

```json
{
  "mcpServers": {
    "wapor-v3": {
      "command": "C:/Users/Win/.conda/envs/wapor2/python.exe",
      "args": [
        "D:/WaPOR/server.py"
      ],
      "env": {
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8"
      }
    }
  }
}
```
3. Restart Claude Desktop. Click the **Tools / Search & Tools** icon in the chat box to verify that the 6 `wapor-v3` tools appear.

---

### B. Claude Code (CLI)

Run a single command in your terminal to register `wapor-v3` globally or for your current project:

```bash
claude mcp add wapor-v3 -- "C:/Users/Win/.conda/envs/wapor2/python.exe" "D:/WaPOR/server.py"
```

Verify registration with:

```bash
claude mcp list
```

---

### C. Google Antigravity & Gemini CLI

Add `"wapor-v3"` to your MCP configuration file:
- **Google Antigravity:** `C:\Users\<YourUser>\.gemini\config\mcp_config.json` (or `~/.gemini/config/mcp_config.json`)
- **Gemini CLI:** `~/.gemini/settings.json`

```json
{
  "mcpServers": {
    "wapor-v3": {
      "command": "C:/Users/Win/.conda/envs/wapor2/python.exe",
      "args": [
        "D:/WaPOR/server.py"
      ],
      "env": {
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8"
      }
    }
  }
}
```

In Antigravity, open **Additional Options (`...`) → MCP Servers** to view or reload `"wapor-v3"`.

---

### D. Cursor IDE

1. Create `.cursor/mcp.json` in your workspace (or edit `~/.cursor/mcp.json` for global access), or go to **Cursor Settings → MCP → Add new global MCP server**:

```json
{
  "mcpServers": {
    "wapor-v3": {
      "command": "C:/Users/Win/.conda/envs/wapor2/python.exe",
      "args": [
        "D:/WaPOR/server.py"
      ],
      "env": {
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8"
      }
    }
  }
}
```

---

### E. Windsurf (Codeium)

Open `~/.codeium/windsurf/mcp_config.json` (or click the **Hammer / MCP icon → Configure** in Windsurf Cascade) and add:

```json
{
  "mcpServers": {
    "wapor-v3": {
      "command": "C:/Users/Win/.conda/envs/wapor2/python.exe",
      "args": [
        "D:/WaPOR/server.py"
      ],
      "env": {
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8"
      }
    }
  }
}
```

---

### F. VS Code (GitHub Copilot Agent Mode)

Create `.vscode/mcp.json` in your project folder (or add to your VS Code `settings.json`):

```json
{
  "servers": {
    "wapor-v3": {
      "type": "stdio",
      "command": "C:/Users/Win/.conda/envs/wapor2/python.exe",
      "args": [
        "D:/WaPOR/server.py"
      ],
      "env": {
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8"
      }
    }
  }
}
```

---

### G. Cline / Roo Code (VS Code Extensions)

Open the **MCP Servers** tab in Cline or Roo Code, click **Edit MCP Settings** (`cline_mcp_settings.json`), and add:

```json
{
  "mcpServers": {
    "wapor-v3": {
      "command": "C:/Users/Win/.conda/envs/wapor2/python.exe",
      "args": [
        "D:/WaPOR/server.py"
      ],
      "env": {
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8"
      },
      "disabled": false,
      "autoApprove": [
        "list_variables",
        "list_l3_regions",
        "get_dataset_info"
      ]
    }
  }
}
```

---

### H. Connecting via Streamable HTTP (OpenAI Agents SDK, LangChain, Web & Cloud Agents)

If your AI agent connects over HTTP rather than local `stdio`, start `server.py` with `--transport streamable-http`:

```bash
C:/Users/Win/.conda/envs/wapor2/python.exe D:/WaPOR/server.py --transport streamable-http --host 127.0.0.1 --port 8000 --path /mcp
```

Then point any HTTP-capable MCP client to `http://127.0.0.1:8000/mcp`:

```json
{
  "mcpServers": {
    "wapor-v3": {
      "url": "http://127.0.0.1:8000/mcp"
    }
  }
}
```

---

### I. Connecting from a Custom Python AI Agent (`mcp` SDK / LangChain / OpenAI Agents)

You can connect any custom Python agent directly to `server.py` using the official `mcp` client:

```python
import asyncio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

async def run_agent_query():
    server_params = StdioServerParameters(
        command="C:/Users/Win/.conda/envs/wapor2/python.exe",
        args=["D:/WaPOR/server.py"],
        env={"PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"},
    )
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            # 1. Discover all 6 tools
            tools = await session.list_tools()
            print("Connected tools:", [t.name for t in tools.tools])

            # 2. Call a tool (e.g., check which 20 m Level-3 region covers a point in Egypt)
            result = await session.call_tool(
                "list_l3_regions",
                arguments={"point": [32.0538, 30.6032]},
            )
            print(result.content[0].text)

asyncio.run(run_agent_query())
```

---

## Available MCP Tools & Example Prompts

The server exposes **6 core MCP tools** (no reliance on non-standard MCP extensions, ensuring 100% compatibility with every MCP client):

### 1. `list_variables`
Lists verified WaPOR v3 variable codes (`L1-*`, `L2-*`, `L3-*`), descriptions, spatial resolutions, frequencies (`E`, `D`, `M`, `A`), trimmed physical units, scale factors, and rate-vs-total notes.

> **Example prompt:**
> *"Use `wapor-v3` `list_variables` to list all Level-3 (`L3`) dekadal (`D`) variables in WaPOR v3 along with their physical units and scale factors."*

### 2. `list_l3_regions`
Lists all live FAO WaPOR v3 Level-3 (20 m) irrigated regions with 3-letter codes, country/scheme names, local UTM EPSG codes, and WGS84 bounding boxes, optionally filtered by coordinates or text.

> **Example prompt:**
> *"Use `wapor-v3` `list_l3_regions` to check which 20 m Level-3 irrigated region covers coordinates `[32.0538, 30.6032]` in Egypt and report its 3-letter code and UTM projection."*

### 3. `get_dataset_info`
Queries live FAO GISMGR 2.0 catalog metadata (`https://data.apps.fao.org/gismgr/api/v2/catalog/workspaces/WAPOR-3`) for pixel resolution, CRS, native unit, scale factor, nodata fill value, archive raster count, and latest ingested raster date.

> **Example prompt:**
> *"Use `wapor-v3` `get_dataset_info` for variable `L3-T-D` in Level-3 region `ENO` and tell me its pixel resolution, data type, nodata value, scale factor, and the most recently ingested raster."*

### 4. `get_timeseries`
Downloads (or loads from `cache/`) native-resolution Cloud-Optimized GeoTIFF subsets, masks nodata pixels before scaling, applies the verified scale factor, and returns a per-timestep spatial statistic (`mean`, `min`, `max`, `median`, `std`) in native daily rates (`convert_dekad_to_total=False`) or dekad totals (`convert_dekad_to_total=True`).

> **Example prompt:**
> *"Use `wapor-v3` `get_timeseries` to compute the dekadal mean `L3-AETI-D` time series for `tests/Pivot_2_Satellite_Circle.geojson` from `2024-11-21` to `2025-05-31`, both as daily rates (`mm/day`) and as dekadal totals (`convert_dekad_to_total=True`)."*

### 5. `get_area_summary`
Computes overall period summary statistics (`mean`, `time_weighted_mean`, `min`, `max`, `std`, `valid_pixel_count`, and accumulated `period_cumulative_total`) over a study area and date window.

> **Example prompt:**
> *"Use `wapor-v3` `get_area_summary` on `tests/Pivot_2_Satellite_Circle.geojson` for `L3-NPP-D` between `2024-11-21` and `2025-05-31`, and report the mean daily carbon flux (`gC/m²/day`), valid pixel count, and cumulative seasonal NPP (`gC/m²`)."*

### 6. `manage_cache`
Inspects (`status` or `list`) or clears (`clear`) cached GeoTIFF files in `cache/`, reporting disk usage and original UTC `download_date` timestamps for thesis reproducibility.

> **Example prompt:**
> *"Use `wapor-v3` `manage_cache` with `action='list'` to show all locally cached WaPOR v3 GeoTIFF subsets, their sizes, and their UTC download timestamps."*

---

## Spatial Weak-Point Diagnostics Engine (`weakpoints.py`)

Alongside the MCP server, `weakpoints.py` and `weakpoints_config.toml` provide pixel-level spatial diagnostics on cached WaPOR v3 GeoTIFF stacks:

- **Inward Boundary Buffer (`default_inward_buffer_m = 30.0`):** Erodes field polygons inward before computing spatial anomalies so mixed boundary pixels (roads, canals, bare soil borders) do not create false low-performing zones.
- **Per-Dekad Spatial Z-Scores (`weak_z_threshold = -1.5`):** Identifies statistically underperforming interior pixels relative to the field's own spatial mean and standard deviation on each timestep.
- **Connected Low-Performing Zones (`8-connectivity`, `min_zone_area_ha = 0.12`):** Clusters weak pixels into contiguous zones and strictly reports **`WHERE`** (`bbox_wgs84`, `centroid_lon`, `centroid_lat`), **`WHEN`** (`start_date`, `end_date`), **`HOW LARGE`** (`area_ha`, `pixel_count`), and **`WHICH INDICATOR`** (`variable`, `unit`, `mean_value`, `mean_z_score`).
- **Multi-Timestep Persistence (`min_consecutive_dekads = 2`):** Distinguishes chronic recurring weak zones from single-dekad operational anomalies.
- **Irrigation Uniformity Metrics:** Computes Christiansen Uniformity ($\text{CU \%}$), Low-Quarter Distribution Uniformity ($\text{DU}_{\text{lq}} \%$), and Spatial Coefficient of Variation ($\text{CV \%}$) with near-zero mean guards.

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

```bash
npx -y @modelcontextprotocol/inspector --cli --config C:/Users/Win/.gemini/config/mcp_config.json --server wapor-v3 --method tools/list --strict
```

### 2. Automated Test Suite (`pytest`)

```bash
python -m pytest -v
```

### 3. Thesis Reference Accuracy Evaluation

```bash
python tests/evaluate_accuracy.py
```

---

## References

- FAO WaPOR v3 Portal & GISMGR 2.0 Catalog: https://data.apps.fao.org/wapor/
- FAO `wapordl` Library Repository: https://bitbucket.org/cioapps/wapordl/
- Model Context Protocol Specification & Python SDK: https://modelcontextprotocol.io/
- Google Antigravity MCP Documentation: https://antigravity.google/docs/mcp
