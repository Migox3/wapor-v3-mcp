# WaPOR v3 MCP Server (`wapor-v3-mcp`)

> **Standalone Model Context Protocol (MCP) server for raw FAO WaPOR v3 remote sensing water productivity data.**
> Plug all **14 FAO WaPOR v3 spatial, time-series, weak-zone, crop growth-stage, custom formula, and FAO-56 reference tools** directly into Claude Desktop, Cursor, Google Antigravity, Gemini CLI, VS Code, Windsurf, or any MCP-compatible AI agent.
>
> Looking for the interactive web map, open AI chat assistant, analytics dashboard, Magic Wand field selector, and one-click GeoJSON/Shapefile/GeoTIFF/Excel export app?
> See the companion repository: **[`Migox3/wapor-v3-assistant`](https://github.com/Migox3/wapor-v3-assistant)**.

---

## Core Guarantees & Strict Raw-Data Policy

- **Raw FAO WaPOR v3 Only**: Every retrieval and derived computation pulls strictly from raw FAO WaPOR v3 GISMGR 2.0 Cloud-Optimized GeoTIFFs (COGs) with official catalog scale/offset factors and dynamic nodata masking. No post-processed or bias-corrected series are used anywhere.
- **Explicit Provenance**: Every response returns `source_variables` (exact catalog codes such as `L3-AETI-D`, `L1-RET-D`), `unit`, `value_type` (`daily_rate` vs `dekad_total` / `monthly_total` / `annual_total`), `valid_pixel_count`, and `download_date` (UTC).
- **Transparent Derived Calculations**: Any derived metric (`compute_derived_indicator`, `compute_custom_formula`, `analyze_spatial_weakpoints`, `analyze_growth_stages`, `period_cumulative_total`) is labeled `is_derived: true` with the exact `formula` / `formulas` and `source_variables`.
- **Safe Any-Polygon Analysis**: Supports WGS84 bounding boxes, GeoJSON geometry/Feature/FeatureCollection, or local vector files (over `stdio` when enabled; disabled automatically on non-loopback Streamable HTTP hosts), with automatic L3 region detection across all 37 FAO Level-3 zones, ellipsoidal area caps, and deterministic local raster caching (`cache/`).

---

## Available MCP Tools (14)

| # | Tool | Purpose |
|---|---|---|
| 1 | `list_variables` | Search/filter the 57 live raw WaPOR v3 variables (`L1` / `L2` / `L3`, `D` / `M` / `A`, explicit rate-vs-total classification). |
| 2 | `list_l3_regions` | List all 37 FAO WaPOR v3 Level-3 20 m / 10 m regions with UTM EPSG and bounding boxes. |
| 3 | `get_dataset_info` | Return live GISMGR 2.0 metadata, resolution, native scale/offset/nodata, date coverage, and raster count. |
| 4 | `get_timeseries` | Extract area-weighted zonal statistics time series from cached/live COGs (`convert_dekad_to_total` labeled derived). |
| 5 | `get_area_summary` | Compute period `mean`, `min`, `max`, `std`, `valid_pixel_count`, and derived `period_cumulative_total`. |
| 6 | `manage_cache` | Inspect (`status`, `list`) or clear local cached GeoTIFFs (`confirm=true`). |
| 7 | `recommend_wapor_setup` | Query live `WAPOR-3` and `WAPOR-2` catalogs to recommend level, pixel resolution, and available variables for a region. |
| 8 | `compute_derived_indicator` | Compute 7 derived agro-hydrological indicators (`T_OVER_AETI`, `E_OVER_AETI`, `AETI_OVER_RET`, `WATER_DEFICIT_INDEX`, `BIOMASS_WP`, `NET_BIOMASS_WP`, `WATER_BALANCE_AETI_MINUS_PCP`). |
| 9 | `compute_custom_formula` | Safely parse and evaluate AST-whitelisted user formulas over raw WaPOR v3 series or aligned per-pixel `mode="raster"` GeoTIFFs. |
| 10 | `analyze_spatial_weakpoints` | Compute inward-buffered pixel uniformity (`CU`, `DU_lq`, `CV`), weak-zone clustering, and persistence polygons. |
| 11 | `analyze_growth_stages` | Partition dekadal `AETI` and `T` into 4 seasonal crop phases (`establishment`, `development`, `peak`, `senescence`). |
| 12 | `get_nearby_validation` | Look up nearest FAO WaPOR validation benchmark records with WGS84 geodesic distances. |
| 13 | `list_references` | Return the official FAO reference manifest (`references/manifest.csv`). |
| 14 | `search_references` | Search indexed FAO-56 and WaPOR methodology documentation and parameter tables. |

See [docs/TOOL_SPEC.md](docs/TOOL_SPEC.md) and [docs/API_NOTES.md](docs/API_NOTES.md) for detailed schemas, caps, and API behavior.

---

## Installation

### Option A: Conda / Miniforge (Recommended — includes GDAL binary wheels)

```bash
git clone https://github.com/Migox3/wapor-v3-mcp.git
cd wapor-v3-mcp
conda env create -f environment.yml
conda activate wapor-mcp
```

### Option B: `pip` (Python >= 3.11)

```bash
git clone https://github.com/Migox3/wapor-v3-mcp.git
cd wapor-v3-mcp
pip install -r requirements.txt
# Optional editable install exposing the `wapor-v3-mcp` console script:
pip install --no-deps -e .
```

### Quick Smoke Check

```bash
python server.py --help
```

---

## Connecting to AI Agents (MCP Setup)

Replace `C:/path/to/wapor-v3-mcp` (or `/path/to/wapor-v3-mcp`) and the Python interpreter path with your `wapor-mcp` environment's `python` binary.

### Claude Desktop (`claude_desktop_config.json`)

- **Windows**: `%APPDATA%\Claude\claude_desktop_config.json`
- **macOS**: `~/Library/Application Support/Claude/claude_desktop_config.json`

```json
{
  "mcpServers": {
    "wapor-v3": {
      "command": "/path/to/conda/envs/wapor-mcp/bin/python",
      "args": ["/path/to/wapor-v3-mcp/server.py"]
    }
  }
}
```

### Cursor (`.cursor/mcp.json`) & Google Antigravity (`mcp_config.json`)

```json
{
  "mcpServers": {
    "wapor-v3": {
      "command": "C:\\Users\\<you>\\.conda\\envs\\wapor-mcp\\python.exe",
      "args": ["C:\\path\\to\\wapor-v3-mcp\\server.py"]
    }
  }
}
```

### Gemini CLI (`~/.gemini/settings.json`)

```json
{
  "mcpServers": {
    "wapor-v3": {
      "command": "/path/to/conda/envs/wapor-mcp/bin/python",
      "args": ["/path/to/wapor-v3-mcp/server.py"]
    }
  }
}
```

### VS Code (`.vscode/mcp.json`)

```json
{
  "servers": {
    "wapor-v3": {
      "type": "stdio",
      "command": "/path/to/conda/envs/wapor-mcp/bin/python",
      "args": ["/path/to/wapor-v3-mcp/server.py"]
    }
  }
}
```

### Remote / Network Streamable HTTP Transport

Non-loopback hosts enforce Bearer authentication via `WAPOR_MCP_TOKEN` (`hmac.compare_digest`) and automatically disable local filesystem path loading (`allow_file_paths=False`):

```bash
export WAPOR_MCP_TOKEN="your-secret-token"
python server.py --transport streamable-http --host 0.0.0.0 --port 8000
```

### Docker

```bash
docker build -t wapor-v3-mcp .

# Run as stdio MCP server:
docker run --rm -i wapor-v3-mcp

# Or expose Streamable HTTP on port 8000 (non-root user `wapor`):
docker run --rm -p 8000:8000 -e WAPOR_MCP_TOKEN="your-secret-token" \
  wapor-v3-mcp --transport streamable-http --host 0.0.0.0 --port 8000
```

---

## Custom Formulas (`compute_custom_formula`)

Users and AI agents can pass safe algebraic expressions over raw WaPOR v3 variables (`AETI`, `T`, `E`, `I`, `RET`, `PCP`, `NPP`, or explicit codes like `L3-AETI-D`) plus optional aliases (e.g. `{"a": "AETI", "b": "RET"}`).

- **No `eval` / `exec` / `compile`**: Parsed strictly via Python `ast` against an explicit node/function whitelist.
- **Allowed Operators & Functions**: `+`, `-`, `*`, `/`, `**` (exponent in `[-10, 10]`), unary `-`, comparisons (`<`, `<=`, `>`, `>=`, `==`, `!=`), and `abs`, `sqrt`, `log`, `exp`, `min`, `max`, `clip(x, lo, hi)`, `where(cond, a, b)`.
- **Safety Limits**: Max `300` characters, max `60` AST nodes, division by zero / near-zero (`< 0.05` default floor, overridable via `mask_rules`) returns `null` + warning for affected timesteps rather than failing.
- **Structured Advice Errors**: Unknown variables suggest the 3 closest live catalog names; mixed frequencies (`D`/`M`/`A`) and non-WaPOR terms return `{code, reason, suggestion}` guidance.
- **Per-Pixel Spatial Output**: Supports both zonal time-series evaluation (`mode="timeseries"`) and multi-resolution aligned pixel evaluation (`mode="raster"`).

### Note on the `0.2222` NPP-to-Biomass Factor

In `BIOMASS_WP` (`(0.2222 * NPP) / AETI`) and `NET_BIOMASS_WP` (`(0.2222 * NPP) / T`), WaPOR derives above-ground dry matter biomass productivity (`kgDM/m³`) from Net Primary Production (`NPP` in `gC/m²/day`) using FAO WaPOR's standard carbon-to-dry-matter conversion factor (fraction of carbon in dry biomass `0.45`, i.e., `1 gC/m² = 22.22 kgDM/ha`, combined with `1 mm = 10 m³/ha` and WaPOR biomass-efficiency scaling reflected in `DERIVED_INDICATOR_SPECS`). All derived biomass outputs explicitly carry `is_derived: true`, `source_variables`, and the `0.2222` formula.

---

## Verification Scope & Accuracy Disclosure

- **Offline Test Suite**: Run `pytest tests/test_wapor_mcp.py tests/test_weakpoints_synthetic.py tests/test_core_and_growth_stages.py tests/test_formula_mcp.py -m "not live" -v`.
- **Live Numerical Verification Scope**: Numerically cross-checked against live FAO WaPOR v3 outputs on **3 of the 57 catalog variables** (`L3-AETI-D`, `L3-T-D`, `L3-NPP-D` across 3 study polygons, `342/342` rows). The remaining **54 variable codes** are catalog-verified against live FAO GISMGR 2.0 metadata.

---

## Attribution & License

- **Data Source**: FAO WaPOR v3 portal (`https://data.apps.fao.org/wapor/`) — **CC BY-NC-SA 3.0 IGO**.
- **Software License**: [MIT License](LICENSE).
