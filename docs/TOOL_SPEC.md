# Step 2: Confirmed MCP Tool Layer Specification

Grounded against Step 1 (`wapordl 1.2.1` source inspection) and live FAO GISMGR 2.0 API checks (`docs/API_NOTES.md`).

- **Protocol scope**: Core MCP tools only (no MCP resources, prompts, sampling, or elicitation).
- **Total tool count**: **6 tools** (within the brief's 5–10 tool target: the 4 proposed tools plus `list_l3_regions` and `manage_cache` required by Step 1 findings).
- **Variable scope**: The **57 verified WaPOR v3 variables** (`L1-*`, `L2-*`, `L3-*` in `WAPOR3_VARS`, all confirmed live in FAO GISMGR 2.0), plus explicit handling for the 4 four-part quality codes (`L1-QUAL-LST-D`, `L*-QUAL-NDVI-D`) where `wapordl.wapor_dl` has a `.split("-")` unpacking bug.

---

## 1. Tool Inventory

| # | Tool Signature | Purpose |
|---|---|---|
| 1 | `list_variables(level: str \| None = None, frequency: str \| None = None, search: str \| None = None)` | Return verified WaPOR v3 variable codes with description, trimmed unit, scale factor, frequency, and explicit rate-vs-total classification. |
| 2 | `list_l3_regions(bbox_or_point: list[float] \| None = None, search: str \| None = None)` | List all 37 live WaPOR v3 Level-3 regions (`code`, `caption`, UTM `epsg`, `pixel_size_m`, WGS84 `bbox`), optionally filtered by spatial intersection or text search so clients can discover L3 coverage and resolve overlaps. |
| 3 | `get_dataset_info(variable: str, l3_region: str \| None = None)` | Return verified dataset resolution, frequency, native unit (with rate-vs-total note), scale/offset/nodata, spatial extent, archive raster count, earliest date, and `last_ingested` date from live FAO GISMGR 2.0 (`/mapsets` or `/mosaicsets`, `/stats`, and sample raster item). |
| 4 | `get_timeseries(region: list[float] \| str \| dict, variable: str, start: str, end: str, stat: str = "mean", l3_region: str \| None = None, convert_dekad_to_total: bool = False)` | Download (or load from `cache/`), mask nodata, apply scale/offset, optionally convert dekadal daily rates (`mm/day`, `gC/m²/day`) to dekad totals (`* number_of_days`), compute spatial `stat` (`mean`, `min`, `max`, `median`, `std`) per timestep, and return compact JSON time series with full provenance. |
| 5 | `get_area_summary(region: list[float] \| str \| dict, variable: str, start: str, end: str, l3_region: str \| None = None)` | Download (or load from `cache/`), mask nodata, apply scale/offset, and return period `mean`, `min`, `max`, `std`, `valid_pixel_count` (per-step and total), `n_timesteps`, plus clearly labeled `period_cumulative_total` (for water/carbon fluxes) and full provenance. |
| 6 | `manage_cache(action: str = "status")` | Inspect (`"status"` / `"list"`) or clear (`"clear"`) local `cache/` entries, reporting file count, total MB, and per-entry `download_date` for thesis reproducibility (e.g. post-March 2025 FAO data updates). |

---

## 2. Input Validation & Safety Caps

1. **Plain-language input validation** (no raw tracebacks):
   - **Dates**: Validate strict `YYYY-MM-DD`; return `"End date (<end>) is before start date (<start>)."` if `end < start`; reject dates prior to WaPOR v3 start (`2018-01-01`) or in the future.
   - **Variable**: Normalize case/whitespace; if invalid, suggest closest valid WaPOR v3 variable codes.
   - **Region**: Accept `[xmin, ymin, xmax, ymax]` (`EPSG:4326`), a path to a local vector file (`.geojson`, `.shp`, `.gpkg`), or an inline GeoJSON `Polygon`/`MultiPolygon`/`Feature`/`FeatureCollection`. Validate coordinate bounds (`-180..180`, `-90..90`), `xmin < xmax`, `ymin < ymax`, non-empty geometry, and spatial overlap with the target level (`L2_BB` for L2; live 37 L3 regions for L3).
   - **L3 overlap handling**: Check intersection against all 37 live L3 regions. If multiple L3 regions intersect and `l3_region` is omitted, deterministically select the L3 region with the largest intersection area and populate both `l3_region_used` and `overlapping_l3_regions` (with a clear warning) in the JSON output.
2. **Area size caps** (ellipsoidal WGS84 area via `pyproj.Geod`, bounding each band to ~5–6M pixels max):
   - **`L3-*` (20 m / 10 m)**: max **`2,500 km²`** per call.
   - **`L2-*` (~100 m)**: max **`50,000 km²`** per call.
   - **`L1-*` (~300 m)**: max **`500,000 km²`** per call.
3. **Timestep count cap**:
   - Max **`120` timesteps (rasters)** per tool call (~4 months daily, 3.3 years dekadal, 10 years monthly, full archive annual), checked via GISMGR 2.0 URL list length **before** downloading any COG bytes.

---

## 3. Caching, Scaling, and Unit-Clarity Contract

1. **Deterministic local cache (`cache/`)**:
   - Keyed by SHA-256 hash of `(canonical_region_wkt_or_bbox, variable, l3_region_used, matched_raster_codes)`.
   - Stores compressed multiband GeoTIFF `cache/<key>.tif` plus `cache/<key>.meta.json` (`download_date` in ISO-8601 UTC, `variable`, `l3_region_used`, `overlapping_l3_regions`, `bands` metadata, `source_urls`, `wapordl_version`).
   - Repeated calls (e.g., `get_timeseries` then `get_area_summary` on the same query) reuse `cache/<key>.tif` without re-downloading and report `"cache_hit": true` plus the original `"download_date"`.
2. **Scaling & nodata masking**:
   - Read raw pixel values via `rasterio` (which never auto-scales), mask `raw == nodata` (read dynamically from band `nodata` / GISMGR `noDataValue`, e.g. `-9999`) and `NaN`, then apply `scaled = raw.astype(np.float64) * scale + offset` using verified band/catalog `scale` (`0.1` for water fluxes, `0.001` for `NPP`/`GBWP`/`NBWP`/`RSM`, `1.0` for `TBP`/`QUAL`) and `offset` (`0.0`).
3. **Explicit dekadal rate vs. total labeling**:
   - Every response from `list_variables`, `get_dataset_info`, `get_timeseries`, and `get_area_summary` includes:
     - `"unit"` (stripped, e.g. `"mm/day"` or `"mm/dekad"`),
     - `"value_type"` (`"daily_rate"`, `"dekad_total"`, `"monthly_total"`, `"annual_total"`, `"annual_ratio"`, or `"state_or_quality"`),
     - `"unit_note"` explicitly stating when dekadal values are **mean daily rates (`mm/day` or `gC/m²/day`) over the 8–11 day dekad** versus accumulated totals (`mm/dekad`, `mm/month`, `mm/year`).
