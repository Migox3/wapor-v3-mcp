"""FastAPI backend for FAO WaPOR v3 Spatial Statistics, Recommendations, Derived Indicators,
Weak-Point Diagnostics, and Growth-Stage Analysis.

Shares the unified `wapor_core` package with `server.py` (MCP server).

Key security and reliability guarantees:
  1. Never accepts local filesystem paths from clients (`allow_file_paths=False` on all endpoints).
  2. Binds to `127.0.0.1` by default; requires `WAPOR_API_TOKEN` (Bearer token) when bound to a
     non-loopback address or whenever `WAPOR_API_TOKEN` is set.
  3. Provides async/background jobs (`/jobs`) with a step log accessible via both JSON polling
     (`GET /jobs/{job_id}`) and Server-Sent Events (`GET /jobs/{job_id}/events`), and exports
     results as JSON, CSV, or GeoTIFF (`GET /jobs/{job_id}/result?format=json|csv|geotiff`).
  4. Validates uploaded vector files (`.geojson`, `.zip` shapefile, `.gpkg`) for file size (<= 15 MB),
     file extension, CRS (auto-reprojected to `EPSG:4326`), and 2D polygonal validity.
  5. Guards `POST /cache/clear` with explicit `confirm=True`.
"""

from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import tempfile
import threading
import uuid
import zipfile
from typing import Any, Literal

from wapor_core import (
    DERIVED_INDICATOR_SPECS,
    WaPORClient,
    WaPORError,
    WaPORValidationError,
    _geodesic_area_km2,
    load_cached_raster_stack,
    magic_select_connected_area,
    parse_variable_code,
    run_derived_indicators_analysis,
    run_growth_stage_analysis,
    run_spatial_weakpoints_analysis,
)

from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse, Response, StreamingResponse
import geopandas as gpd
import pandas as pd
import pyogrio
from pydantic import BaseModel, Field
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon, box, mapping, shape
from shapely.ops import unary_union

MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB max vector upload size
ALLOWED_UPLOAD_EXTENSIONS = (".geojson", ".json", ".zip", ".gpkg")

_CLIENT_LOCK = threading.Lock()
_API_CLIENT: WaPORClient | None = None

_JOBS_LOCK = threading.Lock()
_JOBS_STORE: dict[str, dict[str, Any]] = {}
_JOB_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="wapor_job")


def get_api_client() -> WaPORClient:
    """Return the shared FastAPI WaPORClient instance with `allow_file_paths=False`."""
    global _API_CLIENT
    with _CLIENT_LOCK:
        if _API_CLIENT is None:
            env_cache = os.environ.get("WAPOR_MCP_CACHE_DIR")
            cache_dir = Path(env_cache) if env_cache else (Path(__file__).resolve().parent / "cache")
            _API_CLIENT = WaPORClient(cache_dir=cache_dir, allow_file_paths=False)
        return _API_CLIENT


def set_api_client(client: WaPORClient | None) -> None:
    """Override or reset the active WaPORClient (used by automated tests)."""
    global _API_CLIENT
    with _CLIENT_LOCK:
        if client is not None:
            client.allow_file_paths = False
        _API_CLIENT = client


def _verify_auth_token(request: Request) -> None:
    """Enforce Bearer token auth whenever WAPOR_API_TOKEN is configured."""
    expected_token = os.environ.get("WAPOR_API_TOKEN", "").strip()
    if not expected_token:
        return
    auth_header = request.headers.get("Authorization", "")
    x_token = request.headers.get("X-API-Token", "")
    provided = ""
    if auth_header.lower().startswith("bearer "):
        provided = auth_header[7:].strip()
    elif x_token:
        provided = x_token.strip()
    if provided != expected_token:
        raise HTTPException(
            status_code=401,
            detail="Unauthorized: valid Bearer token (Authorization: Bearer <WAPOR_API_TOKEN>) is required.",
        )


def _reject_file_path_region(region: Any) -> list[float] | dict[str, Any]:
    """Ensure `region` is an inline GeoJSON dict or 4-float bbox, never a local file path."""
    if isinstance(region, str):
        stripped = region.strip()
        if stripped.startswith("[") or stripped.startswith("{"):
            try:
                parsed = json.loads(stripped)
                return _reject_file_path_region(parsed)
            except json.JSONDecodeError as exc:
                raise WaPORValidationError(f"Invalid JSON in region parameter: {exc}") from exc
        raise WaPORValidationError(
            "Local filesystem paths are not accepted by the API. Provide an inline GeoJSON "
            "Polygon/MultiPolygon/Feature/FeatureCollection or a [xmin, ymin, xmax, ymax] bounding box."
        )
    if isinstance(region, (list, tuple)):
        return [float(x) for x in region]
    if isinstance(region, dict):
        return region
    raise WaPORValidationError(
        "Invalid region format: expected inline GeoJSON object or [xmin, ymin, xmax, ymax] bounding box."
    )


app = FastAPI(
    title="FAO WaPOR v3 Spatial Analytics & Diagnostics API",
    version="0.2.0",
    description=(
        "REST & SSE Job API backed by `wapor_core` (`WaPORClient` + `weakpoints.py`). "
        "Provides WaPOR v2/v3 catalog recommendations, time series, area summaries, derived fractions, "
        "spatial weak-point diagnostics, and growth-stage analysis."
    ),
    dependencies=[Depends(_verify_auth_token)],
)


@app.exception_handler(WaPORValidationError)
async def _handle_validation_error(_: Request, exc: WaPORValidationError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"error": "validation_error", "detail": str(exc)})


@app.exception_handler(WaPORError)
async def _handle_wapor_error(_: Request, exc: WaPORError) -> JSONResponse:
    return JSONResponse(status_code=422, content={"error": "wapor_data_error", "detail": str(exc)})


# ---------------------------------------------------------------------------
# Request Schemas
# ---------------------------------------------------------------------------


class RegionRecommendRequest(BaseModel):
    region: list[float] | dict[str, Any] | str = Field(..., description="Inline GeoJSON or [xmin, ymin, xmax, ymax] bbox")
    start: str | None = Field(None, description="Optional start date YYYY-MM-DD")
    end: str | None = Field(None, description="Optional end date YYYY-MM-DD")


class TimeseriesRequest(BaseModel):
    region: list[float] | dict[str, Any] | str
    variable: str = "L3-AETI-D"
    start: str = "2024-11-21"
    end: str = "2025-05-31"
    stat: str = "mean"
    l3_region: str | None = None
    convert_dekad_to_total: bool = False
    include_validation: bool = True
    force_refresh: bool = False


class AreaSummaryRequest(BaseModel):
    region: list[float] | dict[str, Any] | str
    variable: str = "L3-AETI-D"
    start: str = "2024-11-21"
    end: str = "2025-05-31"
    l3_region: str | None = None
    include_validation: bool = True
    force_refresh: bool = False


class DerivedIndicatorRequest(BaseModel):
    region: list[float] | dict[str, Any] | str
    indicator_id: str = "T_OVER_AETI"
    level: str = "L3"
    frequency: str = "D"
    start: str = "2024-11-21"
    end: str = "2025-05-31"
    l3_region: str | None = None


class WeakpointsRequest(BaseModel):
    region: list[float] | dict[str, Any] | str
    variable: str = "L3-AETI-D"
    start: str = "2024-11-21"
    end: str = "2025-05-31"
    l3_region: str | None = None
    inward_buffer_m: float | None = None
    include_t_fraction: bool = True


class GrowthStagesRequest(BaseModel):
    region: list[float] | dict[str, Any] | str
    level: str = "L3"
    start: str = "2024-11-21"
    end: str = "2025-05-31"
    l3_region: str | None = None


class MagicSelectRequest(BaseModel):
    lon: float
    lat: float
    variable: str | None = None
    start: str = "2024-03-01"
    end: str = "2024-04-30"
    relative_tolerance_pct: float | None = None
    search_radius_m: float = 1500.0


class CacheClearRequest(BaseModel):
    confirm: bool = False


class JobCreateRequest(BaseModel):
    job_type: Literal[
        "timeseries",
        "area_summary",
        "recommend",
        "derived",
        "weakpoints",
        "growth_stages",
        "magic_select",
    ]
    params: dict[str, Any]


# ---------------------------------------------------------------------------
# 1. Catalog & Upload Endpoints
# ---------------------------------------------------------------------------


@app.get("/health")
def health_check() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "wapor-v3-api",
        "allow_file_paths": False,
        "auth_required": bool(os.environ.get("WAPOR_API_TOKEN", "").strip()),
    }


@app.get("/variables")
def api_list_variables(
    level: str | None = None,
    frequency: str | None = None,
    search: str | None = None,
) -> dict[str, Any]:
    return get_api_client().list_variables(level=level, frequency=frequency, search=search)


@app.get("/l3-regions")
def api_list_l3_regions(
    lon: float | None = None,
    lat: float | None = None,
    search: str | None = None,
) -> dict[str, Any]:
    pt = [lon, lat] if (lon is not None and lat is not None) else None
    return get_api_client().list_l3_regions(bbox_or_point=pt, search=search)


@app.get("/dataset-info/{variable}")
def api_get_dataset_info(variable: str, l3_region: str | None = None) -> dict[str, Any]:
    return get_api_client().get_dataset_info(variable=variable, l3_region=l3_region)


@app.get("/derived-indicators")
def api_list_derived_indicators() -> dict[str, Any]:
    return {"count": len(DERIVED_INDICATOR_SPECS), "indicators": list(DERIVED_INDICATOR_SPECS.values())}


@app.post("/upload-vector")
async def api_upload_vector(file: UploadFile = File(...)) -> dict[str, Any]:
    """Validate an uploaded .geojson, .zip shapefile, or .gpkg, reproject to EPSG:4326, and return inline GeoJSON."""
    filename = file.filename or "uploaded_area"
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_UPLOAD_EXTENSIONS:
        raise WaPORValidationError(
            f"Unsupported file type '{suffix}'. Upload one of: {', '.join(ALLOWED_UPLOAD_EXTENSIONS)}."
        )

    raw_bytes = await file.read()
    if len(raw_bytes) == 0:
        raise WaPORValidationError(f"Uploaded file '{filename}' is empty (0 bytes).")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise WaPORValidationError(
            f"Uploaded file '{filename}' ({len(raw_bytes) / (1024 * 1024):.1f} MB) exceeds the 15 MB size limit."
        )

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        if suffix == ".zip":
            if not zipfile.is_zipfile(io.BytesIO(raw_bytes)):
                raise WaPORValidationError(f"'{filename}' is not a valid ZIP archive.")
            with zipfile.ZipFile(io.BytesIO(raw_bytes), "r") as zf:
                for member in zf.infolist():
                    if member.is_dir():
                        continue
                    target = tmp_path / Path(member.filename).name
                    target.write_bytes(zf.read(member))
            shps = list(tmp_path.glob("*.shp"))
            if not shps:
                raise WaPORValidationError(f"No '.shp' file found inside '{filename}'.")
            read_target = shps[0]
        else:
            read_target = tmp_path / f"upload{suffix}"
            read_target.write_bytes(raw_bytes)

        try:
            gdf = pyogrio.read_dataframe(read_target)
        except Exception as exc:
            raise WaPORValidationError(f"Could not parse vector file '{filename}': {exc}") from exc

    if gdf.empty:
        raise WaPORValidationError(f"Vector file '{filename}' contains 0 features.")
    source_crs = str(gdf.crs) if gdf.crs is not None else "EPSG:4326"
    if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(epsg=4326)
    gdf = gdf.force_2d()

    geom = unary_union([g.buffer(0) if not g.is_valid else g for g in gdf.geometry if g is not None and not g.is_empty])
    if isinstance(geom, GeometryCollection):
        polys = [g for g in geom.geoms if isinstance(g, (Polygon, MultiPolygon)) and not g.is_empty]
        geom = unary_union(polys) if polys else Polygon()
    if geom.is_empty or not isinstance(geom, (Polygon, MultiPolygon)):
        raise WaPORValidationError(f"Uploaded file '{filename}' must contain Polygon or MultiPolygon geometry.")

    xmin, ymin, xmax, ymax = geom.bounds
    if xmin < -180.0 or xmax > 180.0 or ymin < -90.0 or ymax > 90.0:
        raise WaPORValidationError(f"Coordinates {[xmin, ymin, xmax, ymax]} fall outside valid WGS84 bounds.")

    area_km2 = _geodesic_area_km2(geom)
    centroid = geom.centroid
    return {
        "filename": filename,
        "source_crs": source_crs,
        "feature_count": len(gdf),
        "area_km2": round(area_km2, 4),
        "area_ha": round(area_km2 * 100.0, 2),
        "centroid_lon": round(float(centroid.x), 6),
        "centroid_lat": round(float(centroid.y), 6),
        "bbox_wgs84": [round(float(b), 6) for b in geom.bounds],
        "geometry": mapping(geom),
    }


# ---------------------------------------------------------------------------
# 2. Direct Synchronous Analysis Endpoints
# ---------------------------------------------------------------------------


@app.post("/recommend")
def api_recommend(req: RegionRecommendRequest) -> dict[str, Any]:
    safe_reg = _reject_file_path_region(req.region)
    return get_api_client().recommend_for_area(region=safe_reg, start=req.start, end=req.end, allow_file_paths=False)


@app.post("/timeseries")
def api_timeseries(req: TimeseriesRequest) -> dict[str, Any]:
    safe_reg = _reject_file_path_region(req.region)
    return get_api_client().get_timeseries(
        region=safe_reg,
        variable=req.variable,
        start=req.start,
        end=req.end,
        stat=req.stat,
        l3_region=req.l3_region,
        convert_dekad_to_total=req.convert_dekad_to_total,
        include_validation=req.include_validation,
        force_refresh=req.force_refresh,
        allow_file_paths=False,
    )


@app.post("/area-summary")
def api_area_summary(req: AreaSummaryRequest) -> dict[str, Any]:
    safe_reg = _reject_file_path_region(req.region)
    return get_api_client().get_area_summary(
        region=safe_reg,
        variable=req.variable,
        start=req.start,
        end=req.end,
        l3_region=req.l3_region,
        include_validation=req.include_validation,
        force_refresh=req.force_refresh,
        allow_file_paths=False,
    )


@app.post("/analyze/derived")
def api_analyze_derived(req: DerivedIndicatorRequest) -> dict[str, Any]:
    safe_reg = _reject_file_path_region(req.region)
    return run_derived_indicators_analysis(
        get_api_client(),
        region=safe_reg,
        indicator_id=req.indicator_id,
        level=req.level,
        frequency=req.frequency,
        start=req.start,
        end=req.end,
        l3_region=req.l3_region,
        allow_file_paths=False,
    )


@app.post("/analyze/weakpoints")
def api_analyze_weakpoints(req: WeakpointsRequest) -> dict[str, Any]:
    safe_reg = _reject_file_path_region(req.region)
    return run_spatial_weakpoints_analysis(
        get_api_client(),
        region=safe_reg,
        variable=req.variable,
        start=req.start,
        end=req.end,
        l3_region=req.l3_region,
        inward_buffer_m=req.inward_buffer_m,
        include_t_fraction=req.include_t_fraction,
        allow_file_paths=False,
    )


@app.post("/analyze/growth-stages")
def api_analyze_growth_stages(req: GrowthStagesRequest) -> dict[str, Any]:
    safe_reg = _reject_file_path_region(req.region)
    return run_growth_stage_analysis(
        get_api_client(),
        region=safe_reg,
        level=req.level,
        start=req.start,
        end=req.end,
        l3_region=req.l3_region,
        allow_file_paths=False,
    )


@app.post("/magic-select")
def api_magic_select(req: MagicSelectRequest) -> dict[str, Any]:
    return magic_select_connected_area(
        get_api_client(),
        lon=req.lon,
        lat=req.lat,
        variable=req.variable,
        start=req.start,
        end=req.end,
        relative_tolerance_pct=req.relative_tolerance_pct,
        search_radius_m=req.search_radius_m,
    )


@app.get("/cache")
def api_cache_status(action: Literal["status", "list"] = "status") -> dict[str, Any]:
    return get_api_client().manage_cache(action=action, confirm=False)


@app.post("/cache/clear")
def api_cache_clear(req: CacheClearRequest) -> dict[str, Any]:
    return get_api_client().manage_cache(action="clear", confirm=req.confirm)


# ---------------------------------------------------------------------------
# 3. Background Jobs with Step Logs (Polling + SSE Streaming + JSON/CSV/GeoTIFF)
# ---------------------------------------------------------------------------


def _append_job_step(job_id: str, message: str) -> None:
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with _JOBS_LOCK:
        job = _JOBS_STORE.get(job_id)
        if job is not None:
            job["steps"].append({"step": len(job["steps"]) + 1, "timestamp_utc": now_utc, "message": message})


def _execute_job_worker(job_id: str, job_type: str, params: dict[str, Any]) -> None:
    with _JOBS_LOCK:
        _JOBS_STORE[job_id]["status"] = "running"
    _append_job_step(job_id, f"Started job '{job_type}'.")

    client = get_api_client()
    try:
        if "region" in params:
            params = {**params, "region": _reject_file_path_region(params["region"])}

        if job_type == "timeseries":
            _append_job_step(job_id, f"Computing time series for {params.get('variable')}...")
            res = client.get_timeseries(
                region=params["region"],
                variable=params["variable"],
                start=params["start"],
                end=params["end"],
                stat=params.get("stat", "mean"),
                l3_region=params.get("l3_region"),
                convert_dekad_to_total=bool(params.get("convert_dekad_to_total", False)),
                allow_file_paths=False,
            )
        elif job_type == "area_summary":
            _append_job_step(job_id, f"Computing area summary for {params.get('variable')}...")
            res = client.get_area_summary(
                region=params["region"],
                variable=params["variable"],
                start=params["start"],
                end=params["end"],
                l3_region=params.get("l3_region"),
                allow_file_paths=False,
            )
        elif job_type == "recommend":
            _append_job_step(job_id, "Querying live WaPOR v2/v3 catalogs and evaluating area coverage...")
            res = client.recommend_for_area(
                region=params["region"],
                start=params.get("start"),
                end=params.get("end"),
                allow_file_paths=False,
            )
        elif job_type == "derived":
            res = run_derived_indicators_analysis(
                client,
                region=params["region"],
                indicator_id=params.get("indicator_id", "T_OVER_AETI"),
                level=params.get("level", "L3"),
                frequency=params.get("frequency", "D"),
                start=params["start"],
                end=params["end"],
                l3_region=params.get("l3_region"),
                allow_file_paths=False,
                step_logger=lambda msg: _append_job_step(job_id, msg),
            )
        elif job_type == "weakpoints":
            res = run_spatial_weakpoints_analysis(
                client,
                region=params["region"],
                variable=params.get("variable", "L3-AETI-D"),
                start=params["start"],
                end=params["end"],
                l3_region=params.get("l3_region"),
                inward_buffer_m=params.get("inward_buffer_m"),
                include_t_fraction=bool(params.get("include_t_fraction", True)),
                allow_file_paths=False,
                step_logger=lambda msg: _append_job_step(job_id, msg),
            )
        elif job_type == "growth_stages":
            res = run_growth_stage_analysis(
                client,
                region=params["region"],
                level=params.get("level", "L3"),
                start=params["start"],
                end=params["end"],
                l3_region=params.get("l3_region"),
                allow_file_paths=False,
                step_logger=lambda msg: _append_job_step(job_id, msg),
            )
        elif job_type == "magic_select":
            _append_job_step(job_id, f"Running pixel-similarity magic selection around ({params.get('lon')}, {params.get('lat')})...")
            res = magic_select_connected_area(
                client,
                lon=float(params["lon"]),
                lat=float(params["lat"]),
                variable=params.get("variable"),
                start=params.get("start", "2024-03-01"),
                end=params.get("end", "2024-04-30"),
                relative_tolerance_pct=params.get("relative_tolerance_pct"),
            )
        else:
            raise WaPORValidationError(f"Unsupported job_type '{job_type}'.")

        _append_job_step(job_id, "Job completed successfully.")
        with _JOBS_LOCK:
            _JOBS_STORE[job_id]["status"] = "completed"
            _JOBS_STORE[job_id]["completed_at_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            _JOBS_STORE[job_id]["result"] = res
    except Exception as exc:
        _append_job_step(job_id, f"Job failed: {exc}")
        with _JOBS_LOCK:
            _JOBS_STORE[job_id]["status"] = "failed"
            _JOBS_STORE[job_id]["completed_at_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            _JOBS_STORE[job_id]["error"] = str(exc)


@app.post("/jobs")
def api_create_job(req: JobCreateRequest) -> dict[str, Any]:
    """Create a tracked analysis job with a real-time step log."""
    if "region" in req.params:
        _reject_file_path_region(req.params["region"])

    job_id = uuid.uuid4().hex[:16]
    created_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    record = {
        "job_id": job_id,
        "job_type": req.job_type,
        "status": "queued",
        "created_at_utc": created_utc,
        "completed_at_utc": None,
        "params": req.params,
        "steps": [{"step": 1, "timestamp_utc": created_utc, "message": "Job queued."}],
        "error": None,
        "result": None,
    }
    with _JOBS_LOCK:
        _JOBS_STORE[job_id] = record
    _JOB_EXECUTOR.submit(_execute_job_worker, job_id, req.job_type, req.params)
    return {
        "job_id": job_id,
        "job_type": req.job_type,
        "status": "queued",
        "poll_url": f"/jobs/{job_id}",
        "events_sse_url": f"/jobs/{job_id}/events",
        "result_url": f"/jobs/{job_id}/result",
    }


@app.get("/jobs/{job_id}")
def api_get_job_status(job_id: str) -> dict[str, Any]:
    with _JOBS_LOCK:
        job = _JOBS_STORE.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        return {
            "job_id": job["job_id"],
            "job_type": job["job_type"],
            "status": job["status"],
            "created_at_utc": job["created_at_utc"],
            "completed_at_utc": job["completed_at_utc"],
            "steps": list(job["steps"]),
            "error": job["error"],
            "has_result": job["result"] is not None,
        }


@app.get("/jobs/{job_id}/events")
async def api_stream_job_events(job_id: str) -> StreamingResponse:
    """Stream real-time job step logs via Server-Sent Events (SSE)."""
    with _JOBS_LOCK:
        if job_id not in _JOBS_STORE:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")

    async def _event_generator():
        sent_idx = 0
        while True:
            with _JOBS_LOCK:
                job = _JOBS_STORE.get(job_id)
                if job is None:
                    break
                steps = list(job["steps"])
                status = job["status"]
                error = job["error"]

            while sent_idx < len(steps):
                payload = json.dumps({"type": "step", "job_id": job_id, **steps[sent_idx]})
                yield f"data: {payload}\n\n"
                sent_idx += 1

            if status in ("completed", "failed"):
                final_payload = json.dumps({"type": "done", "job_id": job_id, "status": status, "error": error})
                yield f"data: {final_payload}\n\n"
                break
            await asyncio.sleep(0.1)

    return StreamingResponse(_event_generator(), media_type="text/event-stream")


@app.get("/jobs/{job_id}/result")
def api_get_job_result(
    job_id: str,
    format: Literal["json", "csv", "geotiff"] = Query("json"),
) -> Response:
    """Download completed job result as JSON, CSV, or clipped GeoTIFF."""
    with _JOBS_LOCK:
        job = _JOBS_STORE.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        status = job["status"]
        err = job["error"]
        res = job["result"]
        params = job["params"]

    if status == "failed":
        raise HTTPException(status_code=422, detail=f"Job '{job_id}' failed: {err}")
    if status != "completed" or res is None:
        raise HTTPException(status_code=409, detail=f"Job '{job_id}' is still '{status}'.")

    if format == "json":
        return JSONResponse(content=res)

    if format == "csv":
        if "data" in res and isinstance(res["data"], list):
            df = pd.DataFrame(res["data"])
        elif "timeseries" in res and isinstance(res["timeseries"], list):
            df = pd.DataFrame(res["timeseries"])
        elif "phases" in res and isinstance(res["phases"], list):
            df = pd.DataFrame(res["phases"])
        elif "direct_variables" in res and isinstance(res["direct_variables"], list):
            df = pd.DataFrame(res["direct_variables"])
        else:
            df = pd.DataFrame([res])
        csv_bytes = df.to_csv(index=False).encode("utf-8")
        return Response(
            content=csv_bytes,
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="job_{job_id}.csv"'},
        )

    # format == "geotiff"
    client = get_api_client()
    var_code = res.get("variable") or res.get("input_a_variable") or res.get("aeti_variable") or params.get("variable")
    if not var_code:
        raise HTTPException(status_code=400, detail="This job type does not have an associated GeoTIFF raster.")
    reg_raw = params.get("region")
    reg_info = client._resolve_region(_reject_file_path_region(reg_raw), parse_variable_code(var_code)["level"], allow_file_paths=False)
    try:
        stk = load_cached_raster_stack(
            var_code,
            cache_dir=client.cache_dir,
            polygon_path=None,
            geometry=reg_info["geometry"],
            start=params.get("start"),
            end=params.get("end"),
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    if stk.tif_path is None or not stk.tif_path.is_file():
        raise HTTPException(status_code=404, detail="Cached GeoTIFF file not found on disk.")
    return Response(
        content=stk.tif_path.read_bytes(),
        media_type="image/tiff",
        headers={"Content-Disposition": f'attachment; filename="{stk.tif_path.name}"'},
    )


# ---------------------------------------------------------------------------
# CLI Entrypoint (127.0.0.1 default; token required otherwise)
# ---------------------------------------------------------------------------


def _is_loopback(host: str) -> bool:
    return host.strip().lower() in ("127.0.0.1", "localhost", "::1")


def main(argv: list[str] | None = None) -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Run the FAO WaPOR v3 FastAPI Backend.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080).")
    parser.add_argument(
        "--api-token",
        default=None,
        help="Bearer API token (required when --host is not 127.0.0.1/localhost; or set WAPOR_API_TOKEN).",
    )
    args = parser.parse_args(argv)

    if args.api_token:
        os.environ["WAPOR_API_TOKEN"] = args.api_token.strip()

    token = os.environ.get("WAPOR_API_TOKEN", "").strip()
    if not _is_loopback(args.host) and not token:
        raise SystemExit(
            f"Security error: binding FastAPI server to non-loopback host '{args.host}' requires "
            "an API token. Pass --api-token <TOKEN> or set environment variable WAPOR_API_TOKEN."
        )

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
