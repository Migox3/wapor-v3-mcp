# Project brief: WaPOR v3 MCP server

Read this whole file before doing anything. Work step by step, and stop to report after each step.

## Goal
Build a Model Context Protocol (MCP) server in Python that lets any AI client retrieve WaPOR v3 data and compute simple statistics (time series, area means) for a user-defined area and period. This is for an MSc thesis, so the results must be **accurate and checkable against reference values**. Every number the server returns must carry its variable code, unit and date range.

## Environment
- Python comes from the conda environment `wapor2` (conda-forge). Use only that interpreter.
- Do NOT use pip to build GDAL (it fails on this Windows machine). Install geospatial packages with `conda install -c conda-forge ...`.
- Allowed to pip-install pure-Python packages inside `wapor2` (e.g. `mcp`).

## Rules (important)
1. **Never guess function signatures, endpoint paths, variable codes or units.** Inspect the installed package or the real documentation and write down what you find.
2. If something cannot be verified, say so and ask me. Do not invent it.
3. Any citation or source you give must be real and verifiable (give the URL).
4. Do not return rasters or huge payloads from tools; return compact JSON.
5. Keep the server to roughly 5 to 10 tools. It must work with any MCP client, so use only core MCP tools (no reliance on resources, prompts, sampling or elicitation).

## Step 1: Inspect the data library (do this first)
Run these in the `wapor2` terminal and save the output to `docs/`:

```
python -c "import wapordl; help(wapordl)" > docs/wapordl_help.txt
python -c "from wapordl import wapor_map; help(wapor_map)" > docs/wapor_map_help.txt
pip show wapordl > docs/wapordl_version.txt
```

Then list every public function in `wapordl`, with its parameters and return type, in `docs/API_NOTES.md`. Mark each item **VERIFIED (from help/source)** or **UNVERIFIED**. Tell me whether wapordl has any time-series or zonal-statistics function. Do not assume it does.

## What is already known (verify, do not trust blindly)
Source: Digital Earth Africa notebook "Inspecting WaPOR through time" (tested with wapordl 1.2.1):
- `from wapordl import wapor_map`
- `wapor_map(region, variable, period, folder, extension='.nc')`
- `region`: bounding box `[xmin, ymin, xmax, ymax]`, or a `.geojson` file
- `variable`: e.g. `'L3-AETI-D'` (pattern: level-variable-frequency; D = dekadal, M = monthly, A = annual)
- `period`: two dates
- Output is a file (NetCDF) in `folder`, not numbers.
- Raw values need a **scale factor of 0.1** and a **fill value of -9999**; units are **mm/day** for AETI. Always apply scaling and mask nodata before computing any statistic.
- Level 3 regions can overlap: the library may use only one L3 region. The server must report which one was used.
- WaPOR v3 needs no API key. The old `io.apps.fao.org` endpoints are retired; the current API is FAO GISMGR 2.0 at `data.apps.fao.org`.
- FAO corrected some L3 NPP and AGBP data in March 2025, so record the download date with every result.

## Step 2: Proposed tool layer (confirm against Step 1 before coding)
| Tool | Purpose |
|---|---|
| `list_variables()` | Valid variable codes with description and unit |
| `get_timeseries(region, variable, start, end, stat)` | Download, apply scale, mask nodata, average over the area, return `[{date, value}]` plus unit |
| `get_area_summary(region, variable, start, end)` | Mean, min, max and valid-pixel count for the period |
| `get_dataset_info(variable)` | Resolution, frequency, units, coverage |

Rules for all tools:
- Validate inputs and return plain-language error messages (e.g. "end date before start date").
- Cap the area size and number of dates per call.
- Cache downloads in a `cache/` folder so repeated queries do not re-download.
- Say clearly in the output when dekadal values are mm/day rates versus mm totals.

## Step 3: Build
- Package layout: `server.py`, `wapor_client.py` (wraps wapordl and scaling), `tests/`.
- Use the official Python MCP SDK (`mcp`, `FastMCP`). Support stdio first; add Streamable HTTP later behind a flag.
- Keep the tool descriptions clear enough for a model that knows nothing about WaPOR: explain each variable, its unit, and when to use each tool.

## Step 4: Register and test
- Test each tool with MCP Inspector: `npx @modelcontextprotocol/inspector`
- **Do not guess how Antigravity registers MCP servers.** Look up its current documentation, tell me the source, then configure it.
- Test with a small area and a short period first.

## Step 5: Accuracy evaluation (thesis requirement)
- Create `tests/reference_values.csv` (I will provide reference values: area, variable, period, expected value).
- Write a script that calls the tools and compares results to the references, reporting absolute and relative error.
- Log every tool call and response to a file.

## Definition of done
- All tools pass Inspector tests.
- The accuracy script runs and reports errors.
- `README.md` explains install, the Antigravity config, and one example prompt per tool.
- `API_NOTES.md` states what was verified and what was not.

## Report format after each step
1. What you did.
2. What you verified (with how).
3. What is still unknown.
4. What you need from me.
