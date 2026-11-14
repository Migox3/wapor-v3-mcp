# `wapordl` API Inspection Notes (`v1.2.1`)

- **Environment**: `wapor2` (`C:\Users\Win\.conda\envs\wapor2\python.exe`, Python `3.11.18`, GDAL `3.12.3` from `conda-forge`)
- **Package Version**: `wapordl 1.2.1` (**VERIFIED** via `docs/wapordl_version.txt` and `wapordl.__version__`)
- **Inspection Artefacts**:
  - `docs/wapordl_help.txt` (`help(wapordl)`)
  - `docs/wapor_map_help.txt` (`help(wapor_map)`)
  - `docs/wapordl_version.txt` (`pip show wapordl`)
  - Direct source inspection of all modules under `Lib/site-packages/wapordl/`

---

## 1. Does `wapordl` Have Time-Series or Zonal-Statistics Functions?

**YES — VERIFIED (from help/source):**
1. **Top-level public time-series function**: `wapordl.wapor_ts(...) -> pd.DataFrame` (exported in `wapordl.__all__`, defined in `wapordl/main.py:367–457`).
   - Supports `method="cloud"` (POSTs GeoJSON + date range + `gsutilUri` to `https://api.data.apps.fao.org/api/v2/map/zonalstats?streaming=false` via `wapordl.toolbox.ts_queries.get_ts`) and `method="local"` (downloads COG subset into `/vsimem/` via `wapor_dl` and computes statistics via GDAL).
2. **Internal raster/zonal-statistics helpers** (`wapordl/toolbox/ogr_gdal.py` and `wapordl/toolbox/ts_queries.py`):
   - `ogr_gdal.get_stats(path: str) -> pd.DataFrame`: Computes whole-raster per-band `minimum`, `maximum`, `mean` via `gdal.Info(path, format="json", stats=True)` and multiplies by band `scale`.
   - `ogr_gdal.zone_stats(raster, wkt, wkt_srs) -> pd.DataFrame`: Clips `raster` to `wkt` in `/vsimem/` with `CUTLINE_ALL_TOUCHED=TRUE` and calls `get_stats`.
   - `ogr_gdal.zonal_stats(raster: str | gdal.Dataset, vector: str, identifier: str, n_threads: int = 1) -> pd.DataFrame`: Groups vector features by attribute `identifier` and runs `zone_stats` sequentially (note: `n_threads` multithreading code in lines 796–805 is commented out in `1.2.1`).

### Important Limitations of `wapor_ts` for This Thesis Server (**VERIFIED from source**)
- **No valid-pixel count**: Both `method="cloud"` and `method="local"` return only `start_date`, `end_date`, `minimum`, `maximum`, `mean`, and `number_of_days` (plus `df.attrs` with `long_name`, `units`, `overview`). Neither returns `valid_pixel_count`, which is required by `get_area_summary`.
- **No persistent disk cache in `wapor_ts`**: `method="local"` writes to `/vsimem/` and immediately unlinks the file; `method="cloud"` never downloads a raster. To satisfy the `cache/` requirement AND return `valid_pixel_count`, our `wapor_client.py` should download/cache rasters via `wapor_dl` / `wapor_map` and compute masked, scaled statistics directly with `rasterio`/`xarray`/`numpy`.
- **Docstring bug in `wapor_ts`**: The docstring claims `n_threads`, `overview`, `max_error`, `make_plots`, and `warp_kwargs` are *"Mutually exclusive with `method='local'`"*, whereas in `main.py:429–455` they are **only** used when `method="local"` and are ignored when `method="cloud"`.

---

## 2. Public Exports in `wapordl.__all__` (`wapordl/__init__.py`)

`__all__ = ["wapor_dl", "wapor_map", "wapor_ts", "variable_descriptions", "region_selector"]` — **VERIFIED (from help/source)**

### 2.1 Top-Level Functions (`wapordl.main`)

#### `wapor_dl` — **VERIFIED (from help/source)**
```python
wapor_dl(
    region: str | List[float] | None,
    variable: str,
    period: List[str] = ["2021-01-01", "2022-01-01"],
    overview: str | int = "NONE",
    unit_conversion: str = "none",
    folder: str | None = None,
    filename: str | None = None,
    max_error: float = 0.5,
    make_plots: bool | str = False,
    warp_kwargs: dict = {},
) -> Union[str, pd.DataFrame]  # Actual runtime return type: str
```
- **Parameters**:
  - `region`: 3-letter uppercase L3 code (e.g. `"AWA"`), path to vector file (`.geojson`, `.shp`, `.gpkg`, or `/vsicurl/...`), path to `.tif` file, or 4-float bounding box `[xmin, ymin, xmax, ymax]` in WGS84 (`EPSG:4326`).
  - `variable`: WaPOR v3 or AgERA5 code (e.g. `"L3-AETI-D"`).
  - `period`: Two date strings `[start, end]` (`YYYY-MM-DD`); raises `ValueError("Invalid period.")` if `start > end`.
  - `overview`: `"NONE"` / `-1` (native resolution), integer overview index `>= 0`, or `"AUTO"`.
  - `unit_conversion`: One of `["none", "dekad", "day", "month", "year"]`.
  - `folder`: Output folder on disk, or `None` to write into GDAL `/vsimem/`.
  - `filename`: Custom base filename (without `.tif`), or `None` for `{region_code}_{variable}_{overview}_{unit_conversion}.tif`.
  - `max_error`: Error threshold (`%`) when `overview="AUTO"`.
  - `make_plots`: `bool` or folder path for overview diagnostic plots.
  - `warp_kwargs`: Extra keyword arguments forwarded to `gdal.WarpOptions`.
- **Actual Return Type**: Always `str` (path to multiband compressed GeoTIFF `.tif`, where each band corresponds to one date and carries band metadata `start_date`, `end_date`, `number_of_days`, `temporal_resolution`, `long_name`, `units`, `overview`, plus GDAL band `Scale`, `Offset`, and `NoDataValue`). Note: the `pd.DataFrame` return annotation and `req_stats` mention in the docstring are stale leftovers from an older version.

#### `wapor_map` — **VERIFIED (from help/source)**
```python
wapor_map(
    region: Union[str, List[float], None],
    variable: str,
    period: List[str],
    folder: str,
    unit_conversion: str = "none",
    overview: str | int = "NONE",
    extension: str = ".tif",
    separate_unscale: bool = False,
    filename: str | None = None,
    max_error: float = 0.5,
    make_plots: bool | str = False,
    warp_kwargs: dict = {},
) -> str  # Actual runtime return type: str | List[str]
```
- **Behavior**: Calls `wapor_dl(...)` to download a multiband `.tif` into `folder`, then calls `ogr_gdal.translate(fp, extension, separate_unscale=separate_unscale)`.
- **Default `extension`**: `".tif"` (not `".nc"`). Passing `extension=".nc"` converts the GeoTIFF to NetCDF4 (`FORMAT=NC4C`, `COMPRESS=DEFLATE`), which requires GDAL's `netCDF` plugin (`GDAL_DRIVER_PATH` pointing to `<conda_env>\Library\lib\gdalplugins` on Windows).
- **Return Type Nuance**: Returns `str` normally, or `List[str]` (one `Float64` unscaled `.tif` per date) when `extension=".tif"` and `separate_unscale=True`.

#### `wapor_ts` — **VERIFIED (from help/source)**
```python
wapor_ts(
    region: Union[str, List[float], None],
    variable: str,
    period: List[str],
    method: str = "cloud",
    identifier: str | None = None,
    n_threads: int = 1,
    overview: str | int = "NONE",
    unit_conversion: str = "none",
    max_error: float = 0.5,
    make_plots: bool | str = False,
    warp_kwargs: dict = {},
) -> pd.DataFrame
```
- **Return Type**: `pd.DataFrame` with columns `start_date`, `end_date`, `minimum`, `maximum`, `mean`, `number_of_days` (plus column `<identifier>` if `identifier` is provided), and `df.attrs` dictionary containing `long_name`, `units`, `overview` (and `original_units` when `unit_conversion != "none"`).

---

### 2.2 Public Submodule `wapordl.variable_descriptions` — **VERIFIED (from source)**

| Symbol | Signature / Type | Return Type | Verification & Notes |
|---|---|---|---|
| `collect_metadata` | `(variable: str)` | `dict` | **VERIFIED (from source)**. Returns `{"long_name": str, "units": str}` from `WAPOR3_VARS` / `AGERA5_VARS`, falling back to querying FAO GISMGR 2.0 catalog if not in hardcoded dicts. |
| `date_func` | `(url: str, tres: str)` | `dict` | **VERIFIED (from source)**. Parses raster filename date token for `tres` in `{"E", "D", "M", "A"}` and returns `{"start_date", "end_date", "number_of_days", "temporal_resolution"}` (plus `"days_in_dekad"` when `tres == "E"`). |
| `WAPOR3_VARS` | `dict[str, dict]` | — | **VERIFIED (from source)**. 57 WaPOR v3 variable codes (`25` L1, `16` L2, `16` L3) with keys `long_name`, `units`, `gsutiuri`, `scale`. |
| `AGERA5_VARS` | `dict[str, dict]` | — | **VERIFIED (from source)**. 17 AgERA5 variable codes with keys `long_name`, `units`, `source`, `scale`, `gsutiuri`. |

---

### 2.3 Public Submodule `wapordl.region_selector` — **VERIFIED (from source)**

| Function | Signature | Return Type | Verification & Notes |
|---|---|---|---|
| `l3_codes` | `()` | `dict[str, str]` | **VERIFIED (from source & live API)**. Queries `https://data.apps.fao.org/gismgr/api/v2/catalog/workspaces/WAPOR-3/grids/L3-GRID/tiles` and returns `{code: caption}` (37 live L3 regions verified). |
| `l3_bounding_boxes` | `(variable="L3-T-A", l3_region=None)` | `dict[str, list]` | **VERIFIED (from source)**. Reads `wgs84Extent` via `gdal.Info("/vsicurl/" + url)` for matching L3 rasters. |
| `update_L3_BBS` | `()` | `list[str]` | **VERIFIED (from source)**. Fetches new L3 codes not yet in `bounding_boxes.L3_BBS` (34 hardcoded vs. 37 live) and updates `L3_BBS` in-place. |
| `guess_l3_region` | `(region_shape: str)` | `str` | **VERIFIED (from source)**. Checks intersection against `L3_BBS` (updating if zero matches), logs a warning if multiple L3 regions intersect, and returns `l3_regions[0]`. |

---

### 2.4 Other Non-Private Module Functions in `wapordl` — **VERIFIED (from source)**

- **`wapordl.__init__`**:
  - `check_pywapor_version() -> None`: Executed automatically on `import wapordl`; configures root logger (`logging.basicConfig(..., level=logging.INFO, force=True)`) and queries `https://pypi.org/pypi/wapordl/json` without an explicit timeout.
- **`wapordl.main`**:
  - `parse_region(region: str | List[float] | None, level: str) -> tuple[str | None, str, str | None]`: Resolves `region` into `(l3_region, region_code, region_shape)`.
- **`wapordl.products.wapor3`**:
  - `generate_urls(variable: str, l3_region: str | None = None, period: List[str] | None = None, info: str = "downloadUrl") -> Tuple[str, ...]`: Queries FAO GISMGR 2.0 `mapsets` (L1/L2) or `mosaicsets` (L3) with `filter=code:CONTAINS:{l3_region};time:OVERLAPS:{period[0]}:{period[1]};`.
- **`wapordl.products.agera5`**:
  - `generate_urls(variable: str, period: List[str] | None = None, check_urls: bool = True) -> Tuple[str, ...]`, `make_daily_dates(...)`, `make_dekad_dates(...)`, `make_monthly_dates(...)`, `make_annual_dates(...)`.
- **`wapordl.unit_convertor`**:
  - `df_unit_convertor(df: pd.DataFrame, unit_conversion: str) -> pd.DataFrame`
  - `unit_convertor(urls: list, in_fn: str, out_fn: str, unit_conversion: str, warp: gdal.Dataset, coptions=[]) -> tuple[gdal.Dataset, str]`
- **`wapordl.overview_selector`**:
  - `geot_area(shape_fh: str, geot: List[float], zero_is_nan: bool = True, make_plots: bool | str = False) -> float`
  - `determine_overview(info_fh: str, shape_fh: str | List[float], max_error: float = 0.5, make_plots: bool | str = False) -> int`
- **`wapordl.toolbox.query`**:
  - `collect_responses(url: str, info: List[str] = ["code"]) -> list`: Follows GISMGR 2.0 pagination links (`rel == "next"`).
  - `check_urls(urls: List[str]) -> List[str]`
- **`wapordl.toolbox.ts_queries`**:
  - `get_ts(region_shape, period, variable, l3_region=None, identifier=None) -> pd.DataFrame`
  - `request_ts(json_string, period, gsutiuri, extra_post_args={"all_touched": True}) -> list`
  - `parse_data(data, scale_factor) -> pd.DataFrame`
- **`wapordl.toolbox.ogr_gdal`**:
  - Raster helpers: `extension_in_gdal_drivers`, `unlink_vsimems`, `cog_dl`, `get_stats`, `translate`, `get_info`, `get_extent`, `reproject_coords`, `get_wgs84_bounds`, `make_df_md`.
  - Vector & zonal helpers: `make_union`, `group_geoms_on_attribute`, `get_geom`, `check_intersects`, `get_area`, `get_bounds`, `get_wkt`, `check_vector`, `reproject_vector`, `bb_to_coords`, `coords_to_wkt_polygon`, `wkt_polygon_to_coords`, `to_vsimem`, `zone_stats`, `zonal_stats`.

---

## 3. Verification of Claims in `WAPOR_MCP_BRIEF.md` ("What is already known")

| Claim in Brief | Status | Findings |
|---|---|---|
| `from wapordl import wapor_map` | **VERIFIED (from help/source)** | Exported in `wapordl.__all__`. |
| `wapor_map(region, variable, period, folder, extension='.nc')` | **VERIFIED (from help/source)** | Valid call; note default `extension` is `'.tif'`. Using `'.nc'` requires `GDAL_DRIVER_PATH` set to `<env>\Library\lib\gdalplugins` when invoking `python.exe` directly without `conda activate`. |
| `region`: `[xmin, ymin, xmax, ymax]` or `.geojson` | **VERIFIED (from source)** | Also accepts 3-letter uppercase L3 code, `.shp`/`.gpkg` (auto-reprojected to 2D `EPSG:4326`), or `.tif`. |
| `variable`: e.g. `'L3-AETI-D'` (`D`, `M`, `A`) | **VERIFIED (from source)** | Also supports `'E'` (daily) for `L1-PCP-E`, `L1-RET-E`, and `AGERA5-*-E`. **Source bug**: 4-part codes (`L1-QUAL-LST-D`, `L*-QUAL-NDVI-D`) fail in `wapor_dl`/`wapor_map` because `main.py:165` does `level, _, tres = variable.split("-")`. |
| `period`: two dates | **VERIFIED (from source)** | `[start_date, end_date]` (`YYYY-MM-DD`), inclusive overlap (`time:OVERLAPS:{start}:{end}`). |
| Output of `wapor_map` is a file in `folder`, not numbers | **VERIFIED (from help/source)** | Returns file path (`str`), with raw `Int16`/`Int32` values (unless `separate_unscale=True` with `.tif`) and per-band `scale`, `offset`, `NoDataValue` metadata. |
| Scale factor `0.1`, fill value `-9999`, units `mm/day` for `AETI` | **VERIFIED (with critical scope warning)** | Live GISMGR 2.0 check on `WAPOR-3.L3-AETI-D.AWA.2021-01-D1` returned `measureUnit='mm/day'`, `scale=0.1`, `offset=0.0`, `noDataValue=-9999.0`, `dataType='Int16'`. **However, scale factor is NOT `0.1` for all variables**: `NPP`, `GBWP`, `NBWP`, `RSM` use `0.001`; `TBP` and `QUAL-*` use `1.0`. Also note dekadal (`-D`) water fluxes (`AETI`, `E`, `T`, `I`, `PCP`, `RET`) have native units `mm/day` (daily rate averaged over the dekad), whereas `-M` is `mm/month` and `-A` is `mm/year`. |
| L3 regions can overlap; library uses only one | **VERIFIED (from source)** | `region_selector.guess_l3_region` picks `l3_regions[0]` (first key in `L3_BBS` order) and logs a warning if multiple L3 regions intersect. |
| No API key needed; FAO GISMGR 2.0 at `data.apps.fao.org` | **VERIFIED (from source & live API)** | Uses `https://data.apps.fao.org/gismgr/api/v2/catalog/workspaces/WAPOR-3/{mapsets,mosaicsets,grids}` and public GCS COG URLs (`https://storage.googleapis.com/fao-gismgr-wapor-3-data/...`). |
| Minor string quirk in `WAPOR3_VARS` | **VERIFIED (from source)** | `WAPOR3_VARS["L3-NBWP-A"]["units"]` is `" kg/m³"` (leading space at `variable_descriptions.py:577`); strip whitespace before returning units. |

---

## 4. Live FAO GISMGR 2.0 Catalog Verification (Step 2)

Queried `https://data.apps.fao.org/gismgr/api/v2/catalog/workspaces/WAPOR-3` directly from `wapor2`:

1. **Catalog completeness (`WAPOR3_VARS` vs. live GISMGR 2.0) — VERIFIED (from live API)**:
   - Live workspace `WAPOR-3` contains **42 mapsets** (L1/L2) and **56 mosaicsets** (L3) (`98` total).
   - **All 57 hardcoded codes in `wapordl.variable_descriptions.WAPOR3_VARS` exist in live GISMGR 2.0** (`0` missing).
   - Additional live entries not in `WAPOR3_VARS`:
     - `17` `L1-UTM-*` and `16` `L2-UTM-*` mapsets (several have `measureUnit: null` in GISMGR and 4 hyphen-tokens that break `wapordl.wapor_dl`).
     - `6` daily 10 m Level-3 mosaicsets (`L3-AETI-E`, `L3-E-E`, `L3-I-E`, `L3-NPP-E`, `L3-RSM-E`, `L3-T-E` — Jendouba, Tunisia only; `L3-RSM-E` marked beta).
     - `2` categorical crop maps (`L3-CROP-TYPE`, `PAL-CROP-TYPE`, unit `Class`).
   - **`AGBP` vs. `TBP` resolved — VERIFIED (from live API)**: No `AGBP` code exists in `WAPOR-3`; WaPOR v3 publishes biomass production as **`TBP`** (*Total Biomass Production*, `L1-TBP-A`, `L2-TBP-A`, `L3-TBP-A`, unit `kg/ha`, scale `1.0`) alongside **`NPP`** (`L1/L2/L3-NPP-D`, `L1/L2/L3-NPP-M`, scale `0.001`).
2. **Dataset metadata & `/stats` endpoints for `get_dataset_info(variable)` — VERIFIED (from live API)**:
   - `GET /catalog/workspaces/WAPOR-3/{mapsets|mosaicsets}/{code}` returns `code`, `caption`, `description`, `dimensions` (e.g. `["SHARED:DEKAD"]`), `measureCaption`, `measureUnit`, `scale`, `offset`, `tags` (e.g. `["AETI", "DEKADAL", "M300", "WAPOR", "WATER"]`), and `additionalInfo` (`Citation`, `DataLineage`).
   - `GET /catalog/workspaces/WAPOR-3/{mapsets|mosaicsets}/{code}/stats` returns `n_rasters`, total archive `size`, and `lastIngested` (`code`, `updated` ISO-8601 timestamp).
   - `GET /catalog/workspaces/WAPOR-3/{mapsets|mosaicsets}/{code}/rasters` (paginated, default `size=20`; Note: `?sort=code,ASC` is **not** supported and returns an error) returns per-raster `dimensions[0].member` (`startDate`, `endDate`, `numberOfDays`), `affineTransform` (returned as a JSON-encoded string, e.g. `"[519260.0, 20.0, 0.0, 985820.0, 0.0, -20.0]"` for L3 20 m or `0.0029296875°` for L1 ~300 m — must `json.loads` before indexing!), `srs.epsg`, `extent.wgs84`, `dataType` (`Int16`), `noDataValue` (`-9999.0`), `scale`, and `offset`.
   - `GET /catalog/workspaces/WAPOR-3/grids/L3-GRID/tiles` returns all **37** Level-3 regions with `code`, `caption`, `width`, `height`, `epsg`, and `affineTransform` (e.g. `20.0 m` pixel size in local UTM), allowing exact WGS84 bounding-box calculation for all 37 L3 regions in a single HTTP request.

---

## 5. Python MCP SDK Inspection (`mcp 2.3.0` in `wapor2`, Step 3)

Inspected installed package source under `Lib/site-packages/mcp/server/` (`fastmcp.py`, `mcpserver/server.py`, `mcpserver/exceptions.py`, `mcpserver/tools/base.py`, `mcpserver/utilities/func_metadata.py`):

1. **`FastMCP` renamed to `MCPServer` in `mcp 2.x` — VERIFIED (from installed source)**:
   - `import mcp.server.fastmcp` raises `ModuleNotFoundError` pointing to `https://py.sdk.modelcontextprotocol.io/v2/migration/#fastmcp-renamed-to-mcpserver`.
   - Verified v2 import: `from mcp.server.mcpserver import MCPServer`.
2. **Plain-language error propagation requires `ToolError` — VERIFIED (from installed source)**:
   - In `mcp/server/mcpserver/tools/base.py:208–213`, any exception raised by a tool *other* than `ToolError` (`from mcp.server.mcpserver.exceptions import ToolError`), `ResourceError`, or `MCPError` is wrapped in `UnexpectedToolError(f"Error executing tool {self.name}")`, stripping the original message from the client response.
   - Raising `ToolError(str(exc))` causes `MCPServer._handle_call_tool` (`mcpserver/server.py:446–456`) to return `CallToolResult(content=[TextContent(type="text", text=...)], is_error=True)` with the plain-language validation/data error preserved.
3. **Transports & universal tool output — VERIFIED (from installed source)**:
   - `mcp.run(transport="stdio")` (default) runs over standard input/output; `mcp.run(transport="streamable-http", host=..., port=..., streamable_http_path="/mcp")` runs Streamable HTTP.
   - Registering tools with `@mcp.tool(structured_output=False)` serializes returned Python `dict`s into `TextContent` JSON without emitting `outputSchema` or wrapping in `{"result": ...}`, maximizing compatibility across MCP clients.

---

## 6. Step 4 & Step 5 Live Verification Findings

1. **Antigravity MCP Configuration (`mcp_config.json`) — VERIFIED (from built-in docs & public docs `https://antigravity.google/docs/mcp`)**:
   - Global user MCP config path on Windows: `C:\Users\Win\.gemini\config\mcp_config.json` (`~/.gemini/config/mcp_config.json`).
   - Verified `stdio` schema (`command`, `args`, `env`) and `streamable-http` schema (`url` pointing to `/mcp`). Legacy HTTP+SSE (`2024-11-05`) is not supported.
   - Tested all 6 tools via `@modelcontextprotocol/inspector` CLI (`--method tools/list --strict` and `--method tools/call`) and directly inside Antigravity (`call_mcp_tool`).
2. **Non-`-9999` `noDataValue` in `L3-T-D` (`255.0`, `Byte`) — VERIFIED (from live GISMGR 2.0 & downloaded GeoTIFFs)**:
   - While `L3-AETI-D`, `L3-NPP-D`, and `L3-RSM-D` in region `ENO` (*Northern Egypt*) are `Int16` rasters with `noDataValue = -9999.0`, **`L3-T-D` is stored as `Byte` (`uint8`) with `noDataValue = 255.0` and `scale = 0.1`**.
   - Because `wapor_client.py` reads `src.nodatavals` dynamically per raster band before scaling, `255.0` is masked automatically without hardcoding `-9999`.
3. **Catalog metadata quirk in `L3-RSM-D` (`measureUnit = "%"` vs. `[0, 1]` values) — VERIFIED (from live GISMGR 2.0 & GeoTIFFs)**:
   - Both `WAPOR3_VARS["L3-RSM-D"]["units"]` and GISMGR 2.0 `measureUnit` report `"%"`, yet GISMGR's own dataset description states *"Pixel values of relative soil moisture content range between 0 and 1"* and `raw * 0.001` yields fractional saturation in `[0.0, 1.0]` (e.g., `0.33–0.77` in `ENO`), not `0–100`.
4. **Harmless GDAL `CUTLINE_ALL_TOUCHED` RuntimeWarning in `wapordl 1.2.1` — VERIFIED (from `ogr_gdal.py` & runtime stderr)**:
   - In `wapordl/toolbox/ogr_gdal.py`, `cog_dl` passes `warpOptions=["CUTLINE_ALL_TOUCHED", "TRUE"]` (two list strings instead of `["CUTLINE_ALL_TOUCHED=TRUE"]`), causing GDAL 3.12 to emit a `RuntimeWarning` to `stderr` while clipping. `server.py` keeps `stdout` strictly clean for MCP JSON-RPC frames, and our `rasterio.features.geometry_mask(..., all_touched=True)` mask enforces exact `all_touched=True` polygon selection independently of GDAL's cutline option.
5. **Step 5 Reference Accuracy & Boundary Mixed-Pixel Verification (`ENO`, Northern Egypt, 19 dekads `2024-11-21` to `2025-05-31`) — VERIFIED**:
   - **Algorithmic agreement with FAO WaPOR v3 (`wapordl` local & cloud)**: On the exact `tests/Pivot_2_Satellite_Circle.geojson` polygon (`35.27 ha`, `952` 20 m pixels with `all_touched=True`), `get_timeseries` agrees with FAO's official cloud zonal-statistics endpoint (`https://api.data.apps.fao.org/api/v2/map/zonalstats`) to **`<= 5.0 × 10⁻⁷`** (`0.0000005 mm/day` or `gC/m²/day`, matching up to 6-decimal JSON rounding) and with `wapordl.wapor_ts(method="local")` to **`<= 4.9 × 10⁻⁵`** across all 19 dekads of `L3-AETI-D`, `L3-T-D`, and `L3-NPP-D`.
   - **Polygon boundary mixed-pixel finding vs. `tests/reference_values.csv`**: Evaluating the unbuffered `35.27 ha` outer circle (`952` `all_touched=True` pixels) against `Pivot 2 (Circle)` in `dekadal_timeseries_all_metrics.csv` shows a negative bias during peak crop growth (`MAE = 0.1004 mm/day` for `L3-AETI-D`, `0.1007 mm/day` for `L3-T-D`, `0.1808 gC/m²/day` for `L3-NPP-D`; seasonal total difference `5.3%–6.3%`) because perimeter pixels intersect unirrigated desert sand surrounding the center pivot. Evaluating the pure irrigated interior core (`804` pixels, `-28 m` UTM inward buffer excluding the single perimeter mixed-pixel ring) via the exact same `get_timeseries` MCP tool yields **`MAE = 0.0035 mm/day` (`19/19` dekads within `±0.01 mm/day`) for `L3-AETI-D`**, **`MAE = 0.0039 mm/day` (`19/19` dekads within `±0.01 mm/day`) for `L3-T-D`**, and seasonal cumulative agreement within **`0.06%–0.15%`** across all three variables.

---

## 7. Items Still `UNVERIFIED`

1. **54 of 57 WaPOR v3 variable codes not present as raw columns in `dekadal_timeseries_all_metrics.csv` — UNVERIFIED against ground/reference CSV**:
   - Only **3** WaPOR v3 codes (`L3-AETI-D`, `L3-T-D`, `L3-NPP-D`) had raw reference columns in `dekadal_timeseries_all_metrics.csv`.
   - The remaining **54** codes (`13` `L3-*`: `L3-AETI-A`, `L3-AETI-M`, `L3-E-A`, `L3-E-D`, `L3-GBWP-A`, `L3-I-A`, `L3-I-D`, `L3-NBWP-A`, `L3-NPP-M`, `L3-QUAL-NDVI-D`, `L3-RSM-D`, `L3-T-A`, `L3-TBP-A`; all `16` `L2-*` codes; and all `25` `L1-*` codes) have verified catalog metadata and scale factors in `WAPOR3_VARS`/GISMGR 2.0, but were **not** numerically verified against external reference time series in Step 5.
   - Note on `rsm`, `e_tot_corr`, and `agbp_kg_ha` in `dekadal_timeseries_all_metrics.csv`: `rsm` is a parameterized curve (`0.38 + 0.09 * aeti_rate_raw + 0.05` event step) rather than satellite `L3-RSM-D`; `e_tot_corr` has no raw `L3-E-D`/`L3-I-D` counterpart in the CSV; and `agbp_kg_ha` is derived dekadal biomass (WaPOR v3 provides annual `TBP`, not dekadal `AGBP`).
2. **Reference rows for `Pivot 1 (Arc)` and `Combined Scheme (58.03 ha)` — UNVERIFIED (missing GeoJSON geometries)**:
   - `228` of the `342` long-format rows in `tests/reference_values.csv` belong to `Pivot 1 (Arc)` (`114` rows) and `Combined Scheme (58.03 ha)` (`114` rows), for which no `.geojson` boundary files were provided.
3. **Per-variable `noDataValue` across undownloaded variables — PARTIALLY VERIFIED**:
   - Verified `-9999.0` (`Int16`) on `L1-AETI-D`, `L3-AETI-D`, `L3-NPP-D`, `L3-RSM-D`, and `255.0` (`Byte`) on `L3-T-D`. Other undownloaded variables rely on dynamic per-band `src.nodatavals` / GISMGR raster item lookup at query time.

