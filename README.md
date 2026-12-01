# FAO WaPOR v3 MCP Server & Agro-Hydrological Analytics Backend (`wapor-v3-mcp`)

A production-grade **Model Context Protocol (MCP) Server**, **Shared Core Package (`wapor_core`)**, and **FastAPI Backend (`api.py`)** for querying, validating, caching, and analyzing **FAO WaPOR v3** (and legacy **WaPOR v2**) satellite water-productivity and evapotranspiration rasters across **any polygon on Earth**.

---

## 📜 License & FAO WaPOR Data Attribution

- **Source Code License:** Released under the **[MIT License](LICENSE)**.
- **FAO WaPOR Data Attribution (`CC-BY-NC-SA-3.0-IGO`):**  
  All WaPOR v2 and WaPOR v3 remote-sensing datasets retrieved by this software belong to the **Food and Agriculture Organization of the United Nations (FAO)** and are licensed under the **[Creative Commons Attribution-NonCommercial-ShareAlike 3.0 IGO (CC BY-NC-SA 3.0 IGO)](https://creativecommons.org/licenses/by-nc-sa/3.0/igo/)**.  
  Any publication, map, dashboard, or report using data retrieved through this server **must** include the attribution:
  > *Source: FAO Water Productivity Open-access portal (WaPOR v3), https://data.apps.fao.org/wapor/ (FAO GISMGR 2.0 Catalog API: https://data.apps.fao.org/gismgr/api/v2/catalog/workspaces/WAPOR-3; licensed under CC BY-NC-SA 3.0 IGO).*

---

## 🔬 Raw WaPOR v3 Data & Derived-Indicator Policy

- **Strictly Raw FAO WaPOR v3 Data Only:** Every dataset retrieved by the MCP server (`server.py`), FastAPI backend (`api.py`), and Explorer UI comes directly from official **FAO WaPOR v3** catalog rasters via FAO GISMGR 2.0 (`https://data.apps.fao.org/gismgr/api/v2/catalog/workspaces/WAPOR-3`), applying only each band's official GDAL/catalog `scale_factor`, `offset`, and `nodata` mask. No external bias-corrections or post-processed CSV columns are used anywhere.
- **Full Variable-Code Traceability:** Every numeric output traces directly to one or more of the **57 verified raw WaPOR v3 catalog variable codes** (`source_variables`), together with exact units, dates, L3 region used (when applicable), and UTC `download_date`.
- **Transparent Derived Indicators:** Whenever an indicator is derived (such as dekad totals `rate * days`, seasonal cumulative totals, agro-hydrological ratios/water productivity, spatial uniformity/z-scores/weak zones, or 4-phase crop growth-stage aggregates), it is computed **exclusively from raw WaPOR v3 values** and explicitly labeled **`is_derived: true`** with its **`source_variables`** and exact **`formula`** returned and displayed.

---

## ✨ Key Capabilities

1. **57 Verified FAO WaPOR v3 Variables Across 3 Spatial Levels (`L1`, `L2`, `L3`)**
   - **Level 1 (`L1-*`, `~300 m` / `~5 km` PCP / `~30 km` RET):** Global coverage (`2018–present`).
   - **Level 2 (`L2-*`, `~100 m`):** Africa & Near East continental coverage (`[-30.0, -40.0, 65.0, 40.0]`).
   - **Level 3 (`L3-*`, `20 m`, or `10 m` in `THR`):** 37 high-resolution irrigated agricultural areas in local UTM projection.
2. **Live WaPOR Version (`v2` vs. `v3`) & Resolution Recommendation Engine**
   - Queries the live FAO GISMGR 2.0 catalog (`WAPOR-3` and `WAPOR-2`) for any polygon, checks pixel density and area caps, explains why the recommended level fits best, and lists all directly downloadable indicators with units and dates.
3. **Derived Agro-Hydrological Indicators & Ready-to-Open QGIS `.qgs` Projects**
   - Computes **$T/\text{AETI}$** (transpiration fraction), **$E/\text{AETI}$** (evaporation loss fraction), **$\text{AETI}/\text{RET}$** (relative ET / crop water adequacy), **$1 - \text{AETI}/\text{RET}$** (ET deficit), **$\text{GBWP}$** ($0.2222 \times \text{NPP} / \text{AETI}$), **$\text{NBWP}$** ($0.2222 \times \text{NPP} / T$), and **$\text{AETI} - \text{PCP}$** (net irrigation water requirement).
   - Generates ready-to-open **QGIS 3 Project files (`.qgs`)**, copy-paste **QGIS Raster Calculator formulas**, and **PyQGIS scripts**.
4. **Polygon-Agnostic Spatial Weak-Zone, Uniformity & Seasonal Growth-Stage Analysis**
   - Inward edge-exclusion buffer (`30 m` default on `20 m` L3 rasters, with automatic `0 m` fallback on small polygons or coarse grids), spatial anomaly z-scores ($z \le -1.5$), Christiansen Uniformity ($\text{CU}$), Low-Quarter Distribution Uniformity ($\text{DU}_{lq}$), Spatial $\text{CV}$, multi-dekad persistence, and **4-phase seasonal crop growth-stage partitioning** (`Establishment`, `Development`, `Peak Canopy`, `Senescence`).
   - Data-driven **Magic Selection** (`magic_select_connected_area`) that auto-segments connected homogeneous field patches around any clicked `(lon, lat)` seed pixel from cached or live WaPOR rasters.
5. **Hardened Networking, Caching & Security**
   - Automatic HTTP & GDAL retry with exponential backoff (`429/5xx`), cross-platform file locks on cache writes, `24 h` TTL on the L3 region catalog, automatic cache refresh for rasters inside FAO's `~6-dekad` (`65-day`) reprocessing window, confirmation guard on cache clearing, and strict client file-path rejection (`allow_file_paths=False` in the FastAPI backend).
   - Loopback binding (`127.0.0.1`) by default; non-loopback network binding requires an explicit Bearer token (`WAPOR_API_TOKEN`).

---

## 🛠️ Cross-Platform Installation (Windows, macOS, Linux, Docker)

### Option 1: Conda / Mamba (Recommended on Windows, macOS & Linux)

```bash
git clone https://github.com/Migox3/wapor-v3-mcp.git
cd wapor-v3-mcp

# Create and activate the pinned conda-forge environment
conda env create -f environment.yml
conda activate wapor2
```

### Option 2: Docker

```bash
docker build -t wapor-v3-mcp .

# Run the FastAPI backend on port 8000 (with token protection if binding to 0.0.0.0)
docker run --rm -p 127.0.0.1:8000:8000 -e WAPOR_API_TOKEN="your-secret-token" \
  wapor-v3-mcp python api.py --host 0.0.0.0 --port 8000
```

---

## 🔌 Connecting the MCP Server to Any AI Agent

The MCP server (`server.py`) exposes **13 tools**:
- **Core Catalog & Retrieval Tools:** `list_variables`, `list_l3_regions`, `get_dataset_info`, `get_timeseries`, `get_area_summary`, `manage_cache`
- **Recommendation & Derived Analytics Tools:** `recommend_wapor_setup`, `compute_derived_indicator`, `analyze_spatial_weakpoints`, `analyze_growth_stages`
- **Reference & Validation Tools:** `get_nearby_validation`, `list_references`, `search_references`

### 1. Claude Desktop / Cursor / Windsurf / Antigravity (`mcp_config.json`)

#### Windows Example
```json
{
  "mcpServers": {
    "wapor-v3": {
      "command": "C:\\Users\\<YOUR_USER>\\.conda\\envs\\wapor2\\python.exe",
      "args": [
        "D:\\WaPOR\\server.py"
      ]
    }
  }
}
```

#### macOS / Linux Example
```json
{
  "mcpServers": {
    "wapor-v3": {
      "command": "/opt/conda/envs/wapor2/bin/python",
      "args": [
        "/path/to/wapor-v3-mcp/server.py"
      ]
    }
  }
}
```

### 2. Streamable HTTP MCP Transport
```bash
# Local loopback (127.0.0.1:8080)
python server.py --transport streamable-http --host 127.0.0.1 --port 8080

# Non-loopback host requires WAPOR_API_TOKEN or --api-token
WAPOR_API_TOKEN="secret-token" python server.py --transport streamable-http --host 0.0.0.0 --port 8080
```

---

## ⚡ Running the FastAPI Backend (`api.py`)

```bash
# Start on 127.0.0.1:8000 (default)
python api.py --host 127.0.0.1 --port 8000
```

Key REST & Async Job endpoints:
- `GET /health` — Server status & cache configuration
- `GET /variables` & `GET /l3-regions` — Catalog discovery
- `GET /derived-indicators` — Plain-language definitions, formulas, units, benchmarks, limits, and tooltips for all 7 derived relations
- `POST /upload-vector` — Validated upload of `.geojson`, `.zip` (Shapefile), or `.gpkg` polygons (rejects server-side file paths)
- `POST /recommend` — Live WaPOR v2/v3 version & resolution recommendation for any GeoJSON polygon or bbox
- `POST /timeseries` & `POST /area-summary` — Synchronous time-series & area summary
- `POST /analyze/derived`, `POST /analyze/weakpoints`, `POST /analyze/growth-stages` — Synchronous agro-hydrological analyses
- `POST /magic-select` — 8-connected pixel-similarity flood-fill polygon extraction around a clicked `(lon, lat)` point
- `POST /jobs` — Submit background analysis jobs (`timeseries`, `area_summary`, `recommend`, `derived_indicator`, `weakpoints`, `growth_stages`, `magic_select`)
- `GET /jobs/{job_id}` — Poll job status and step-by-step progress log
- `GET /jobs/{job_id}/events` — Real-time Server-Sent Events (SSE) stream of job step logs
- `GET /jobs/{job_id}/result?format=json|csv|geotiff` — Download completed job results as JSON, CSV, or clipped GeoTIFF (`.tif` / `.zip` bundle with `.qgs` QGIS project)

---

## 🧪 Running the Test Suite & Raw Accuracy Verification

```bash
# Run offline unit, synthetic, MCP, and FastAPI tests
pytest tests/ -v

# Run full 3-study-area raw WaPOR v3 accuracy verification
# (Compares live MCP outputs directly against live FAO WaPOR API and raw L3-AETI-D, L3-T-D, L3-NPP-D
# series across Pivot 1 (Arc), Pivot 2 (Circle), and Combined Scheme (58.03 ha) — 342/342 raw rows)
python tests/evaluate_accuracy.py
```

### Verification Scope
- **Numerically verified against live FAO WaPOR API (`wapordl` local & cloud) and raw reference series (`3/57` codes):** `L3-AETI-D`, `L3-T-D`, and `L3-NPP-D` across `Pivot 1 (Arc)`, `Pivot 2 (Circle)`, and `Combined Scheme (58.03 ha)` (`19` dekads, `2024-11-21` to `2025-05-31`).
- **Catalog-verified without external ground/CSV reference (`54/57` codes):** The remaining 54 raw WaPOR v3 codes (`13` `L3-*`, `16` `L2-*`, `25` `L1-*`) are verified against the live FAO GISMGR 2.0 catalog for code validity, native units, and scale factors; no external reference time series exists for those 54 codes in `tests/`.

