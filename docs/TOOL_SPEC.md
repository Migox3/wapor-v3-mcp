# MCP Tool Layer Specification

Grounded against `wapordl 1.2.1` source inspection and live FAO GISMGR 2.0 API checks (`docs/API_NOTES.md`).

- **Protocol scope**: Core MCP tools only (no MCP resources, prompts, sampling, or elicitation).
- **Total tool count**: **14 tools** (6 core catalog/retrieval/cache tools + 5 agro-hydrological recommendation, formula & derived analytics tools + 3 official FAO reference/validation tools).
- **Variable scope**: The **57 verified raw WaPOR v3 variables** (`L1-*`, `L2-*`, `L3-*` in `WAPOR3_VARS`, all confirmed live in FAO GISMGR 2.0), plus explicit handling for the 4 four-part quality codes (`L1-QUAL-LST-D`, `L*-QUAL-NDVI-D`) where `wapordl.wapor_dl` has a `.split("-")` unpacking bug.
- **Raw-Data & Derived-Indicator Contract**: All data comes strictly from raw FAO WaPOR v3 catalog rasters pulled directly from FAO GISMGR 2.0 with official GDAL/catalog scale factors and nodata masking only. No post-processed or bias-corrected series are used anywhere. Every returned value traces to verified raw WaPOR v3 variable code(s) via `source_variables`; any derived calculation is explicitly marked `is_derived: true` with its exact `formula` / `formulas` returned.

---

## 1. Tool Inventory

| # | Tool Signature | Purpose |
|---|---|---|
| 1 | `list_variables(level, frequency, search)` | Return verified raw WaPOR v3 variable codes with description, trimmed unit, scale factor, frequency, and explicit rate-vs-total classification. |
| 2 | `list_l3_regions(bbox_or_point, search)` | List all 37 live WaPOR v3 Level-3 regions (`code`, `caption`, UTM `epsg`, `pixel_size_m`, WGS84 `bbox`), optionally filtered by spatial intersection or text search. |
| 3 | `get_dataset_info(variable, l3_region)` | Return verified dataset resolution, frequency, native unit, scale/offset/nodata, spatial extent, archive raster count, earliest date, and `last_ingested` date from live FAO GISMGR 2.0. |
| 4 | `get_timeseries(region, variable, start, end, stat="mean", l3_region=None, convert_dekad_to_total=False, include_validation=True)` | Download (or load from `cache/`), mask nodata, apply official scale/offset, optionally derive dekad totals (`* number_of_days`), compute spatial `stat` per timestep, and return JSON time series with `source_variables`, `is_derived`, and `formula`. |
| 5 | `get_area_summary(region, variable, start, end, l3_region=None, include_validation=True)` | Compute raw period `mean`, `min`, `max`, `std`, `valid_pixel_count`, plus clearly labeled derived `period_cumulative_total` (`is_derived: true`, `formula`) and full provenance. |
| 6 | `manage_cache(action="status", confirm=False)` | Inspect (`"status"` / `"list"`) or clear (`"clear"`, requires `confirm=True`) local `cache/` entries with UTC `download_date`. |
| 7 | `recommend_wapor_setup(region, start=None, end=None)` | Query live FAO GISMGR 2.0 (`WAPOR-3` and `WAPOR-2`) to recommend version & resolution and list directly available raw WaPOR variables. |
| 8 | `compute_derived_indicator(region, indicator_id, start, end, level="L3", frequency="D", l3_region=None)` | Compute derived fractions/balances (`T_OVER_AETI`, `E_OVER_AETI`, `AETI_OVER_RET`, `WATER_DEFICIT_INDEX`, `BIOMASS_WP`, `NET_BIOMASS_WP`, `WATER_BALANCE_AETI_MINUS_PCP`) strictly from raw WaPOR v3 variables (`is_derived: true`, `source_variables`, visible `formula`). |
| 9 | `compute_custom_formula(region, formula, aliases=None, level="L3", frequency="D", start=None, end=None, l3_region=None, mask_rules=None, mode="timeseries", include_validation=True)` | Safely evaluate user-defined AST-whitelisted formulas (time-series mean or aligned per-pixel `mode="raster"` GeoTIFF) strictly over raw WaPOR v3 inputs, returning `is_derived: true`, `source_variables`, propagated/flagged units, and structured `{code, reason, suggestion}` errors. |
| 10 | `analyze_spatial_weakpoints(region, variable, start, end, l3_region=None, inward_buffer_m=None, include_t_fraction=True)` | Compute derived inward-buffered spatial z-scores, connected weak zones, persistence, and uniformity (`CU`, `DU_lq`, `CV`) strictly from raw WaPOR v3 GeoTIFFs (`is_derived: true`, `source_variables`, `formulas`). |
| 11 | `analyze_growth_stages(region, start, end, level="L3", l3_region=None)` | Compute derived 4-phase seasonal crop growth-stage aggregates (`establishment`, `development`, `peak`, `senescence`) strictly from raw dekadal `AETI` and `T` (`is_derived: true`, `source_variables`, `formulas`). |
| 12 | `get_nearby_validation(region, variable, max_distance_km=500.0, top_k=3)` | Return nearest published FAO WaPOR validation records with WGS84 geodesic distances. |
| 13 | `list_references()` | Return the official FAO reference manifest (`references/manifest.csv`). |
| 14 | `search_references(query, top_k=4)` | Keyword search across official FAO-56 and WaPOR documentation tables and text. |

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
