"""FAO-sourced reference library and nearest-validation module for WaPOR v3 MCP.

All records, citations, and passages come exclusively from the five official FAO sources
listed in ``references/manifest.csv`` (``FAO56``, ``QA_V1``, ``QA_V2``, ``METH_V2``, ``METH_V3``)
and hand-checked tables in ``references/tables/*.csv``.
Distances are computed deterministically on the WGS84 ellipsoid via ``pyproj.Geod``.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import re
from typing import Any

from bs4 import BeautifulSoup
import geopandas as gpd
from pyproj import Geod
from pypdf import PdfReader
from shapely.errors import ShapelyError
from shapely.geometry import (
    GeometryCollection,
    MultiPolygon,
    Point,
    Polygon,
    box,
    shape,
)
from shapely.ops import nearest_points, unary_union
from wapordl.bounding_boxes import L2_BB, L3_BBS
from wapordl.variable_descriptions import WAPOR3_VARS

from wapor_client import WaPORValidationError

BASE_DIR = Path(__file__).resolve().parent
REFERENCES_DIR = BASE_DIR / "references"
MANIFEST_CSV = REFERENCES_DIR / "manifest.csv"
REGISTRY_CSV = REFERENCES_DIR / "validation_registry.csv"
NEEDS_COORDS_CSV = REFERENCES_DIR / "needs_coordinates.csv"
TABLES_DIR = REFERENCES_DIR / "tables"
PDFS_DIR = REFERENCES_DIR / "pdfs"

_WGS84_GEOD = Geod(ellps="WGS84")

FIXED_VALIDATION_NOTE = (
    "Fixed interpretation note: (1) A nearby validation record does not guarantee the same accuracy "
    "at the user's location or time period; (2) results come from an older WaPOR version (v1 or v2) "
    "whenever flagged with version_older_than_current=true and are indicative only for WaPOR v3; "
    "(3) published validations are concentrated at a limited number of instrumented sites and study basins; "
    "and (4) WaPOR Level 3 data was re-released in 2024."
)

SORT_RULE_DESCRIPTION = (
    "Records matching the requested variable are sorted by: "
    "(a) exact ~0 km point site match or intersecting local area (basin/irrigation scheme) records first "
    "(distance_km='inside area', ordered from most specific area to broadest basin), "
    "(b) then by WGS84 geodesic distance (distance_km) ascending."
)

# Related variable stems for reporting near-matches separately
_RELATED_VARIABLE_STEMS: dict[str, tuple[str, ...]] = {
    "AETI": ("T", "E", "I", "RET", "GBWP", "NBWP"),
    "T": ("AETI", "E", "I", "RET", "NBWP", "GBWP"),
    "E": ("AETI", "T", "I", "RET", "RSM"),
    "I": ("AETI", "T", "E", "PCP"),
    "RET": ("AETI", "T", "E"),
    "NPP": ("TBP", "AGBP", "GBWP", "NBWP", "PHE"),
    "TBP": ("AGBP", "NPP", "GBWP", "NBWP", "PHE"),
    "AGBP": ("TBP", "NPP", "GBWP", "NBWP", "PHE"),
    "GBWP": ("NBWP", "AETI", "T", "NPP", "TBP", "AGBP"),
    "NBWP": ("GBWP", "T", "AETI", "NPP", "TBP", "AGBP"),
    "PCP": ("AETI", "RSM", "I"),
    "RSM": ("AETI", "E", "PCP"),
    "LCC": ("PHE", "AETI", "NPP", "TBP", "AGBP"),
    "PHE": ("NPP", "TBP", "AGBP", "LCC"),
}

_STOPWORDS = frozenset(
    {
        "a",
        "about",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
    }
)


def _build_official_fao_area_geometries() -> dict[str, dict[str, Any]]:
    """Build authoritative area geometries strictly from official FAO WaPOR sources (`wapordl` L3_BBS).

    No coordinates are invented or self-geocoded:
    - Each L3 irrigation region polygon comes directly from ``wapordl.bounding_boxes.L3_BBS``.
    - River basins that contain one or more official FAO L3 polygons (or printed GRACE mascon #9492
      in QA_V1 Fig 15 p. 24) are represented by the union of those official FAO L3 polygons so
      that a polygon inside an official FAO basin/L3 region is deterministically detected as
      ``"inside area"``.
    """
    l3_polys: dict[str, Polygon] = {}
    for code, coords in L3_BBS.items():
        lons = [pt[0] for pt in coords]
        lats = [pt[1] for pt in coords]
        l3_polys[code] = box(min(lons), min(lats), max(lons), max(lats))

    # Official FAO L3 polygons and their basin memberships documented in QA_V1 / QA_V2 / METH_V2:
    # - AWA: Awash (Wonji and Metehara irrigation schemes, Upper Awash Basin, Ethiopia)
    # - BKA: Bekaa Valley / Upper Litani River Basin, Lebanon (+ printed GRACE mascon #9492 at 36.02E, 33.66N)
    # - GEZ: Gezira Irrigation Scheme (Blue Nile / Nile Basin, Sudan)
    # - KOG: Koga Irrigation Scheme (Upper Blue Nile / Blue Nile / Nile Basin, Ethiopia)
    # - ODN: Office du Niger (Niger River Basin, Mali)
    # - ZAN: Zankalon Irrigation Scheme (Nile Delta / Nile Basin, Egypt)
    # - ENO: Egypt Nile Valley & Fayoum region (Nile Basin / Fayoum Depression, Egypt)
    # - MBL: Lower Limpopo / Xinavane region (Mozambique)
    # - SED: Senegal River Delta / Basin (Senegal)
    # - LAM: Lamego (Buzi / Zambezi region, Mozambique)
    # - BUS, KMW, KTB, LAK, MUV, YAN: Lake Victoria / Rift Valley / East Africa L3 regions
    litani_geom = unary_union([l3_polys["BKA"], Point(36.02, 33.66).buffer(0.05)])
    upper_blue_nile_geom = l3_polys["KOG"]
    blue_nile_geom = unary_union([l3_polys["KOG"], l3_polys["GEZ"]])
    nile_geom = unary_union(
        [l3_polys["KOG"], l3_polys["GEZ"], l3_polys["ENO"], l3_polys["ZAN"], l3_polys["MUV"], l3_polys["YAN"], l3_polys["LAK"]]
    )
    lake_victoria_geom = unary_union([l3_polys["BUS"], l3_polys["MUV"], l3_polys["YAN"], l3_polys["LAK"]])

    return {
        # L3 irrigation schemes & estates
        "awash": {"geom": l3_polys["AWA"], "source": "FAO wapordl L3_BBS['AWA']", "is_macro": False},
        "wonji": {"geom": l3_polys["AWA"], "source": "FAO wapordl L3_BBS['AWA'] (QA_V2 p. 5)", "is_macro": False},
        "metehara": {"geom": l3_polys["AWA"], "source": "FAO wapordl L3_BBS['AWA'] (QA_V2 p. 5)", "is_macro": False},
        "bekaa": {"geom": l3_polys["BKA"], "source": "FAO wapordl L3_BBS['BKA']", "is_macro": False},
        "litani": {"geom": litani_geom, "source": "FAO wapordl L3_BBS['BKA'] + QA_V1 Fig 15 p. 24 (33.66N, 36.02E)", "is_macro": False},
        "gezira": {"geom": l3_polys["GEZ"], "source": "FAO wapordl L3_BBS['GEZ']", "is_macro": False},
        "koga": {"geom": l3_polys["KOG"], "source": "FAO wapordl L3_BBS['KOG']", "is_macro": False},
        "office du niger": {"geom": l3_polys["ODN"], "source": "FAO wapordl L3_BBS['ODN']", "is_macro": False},
        "odn": {"geom": l3_polys["ODN"], "source": "FAO wapordl L3_BBS['ODN']", "is_macro": False},
        "zankalon": {"geom": l3_polys["ZAN"], "source": "FAO wapordl L3_BBS['ZAN']", "is_macro": False},
        "zan (zankalon": {"geom": l3_polys["ZAN"], "source": "FAO wapordl L3_BBS['ZAN']", "is_macro": False},
        "fayoum": {"geom": l3_polys["ENO"], "source": "FAO wapordl L3_BBS['ENO']", "is_macro": False},
        "xinavane": {"geom": l3_polys["MBL"], "source": "FAO wapordl L3_BBS['MBL']", "is_macro": False},
        "braliwa": {"geom": unary_union([l3_polys["MUV"], l3_polys["YAN"], l3_polys["LAK"]]), "source": "FAO wapordl Rwanda L3_BBS", "is_macro": False},
        # River basins backed by official FAO L3_BBS polygons
        "upper blue nile": {"geom": upper_blue_nile_geom, "source": "FAO wapordl L3_BBS['KOG']", "is_macro": False},
        "blue nile": {"geom": blue_nile_geom, "source": "FAO wapordl L3_BBS['KOG', 'GEZ']", "is_macro": False},
        "nile basin": {"geom": nile_geom, "source": "FAO wapordl Nile L3_BBS['KOG','GEZ','ENO','ZAN','MUV','YAN','LAK']", "is_macro": False},
        "lake victoria": {"geom": lake_victoria_geom, "source": "FAO wapordl Lake Victoria L3_BBS['BUS','MUV','YAN','LAK']", "is_macro": False},
        "niger river basin": {"geom": l3_polys["ODN"], "source": "FAO wapordl L3_BBS['ODN']", "is_macro": False},
        "niger basin": {"geom": l3_polys["ODN"], "source": "FAO wapordl L3_BBS['ODN']", "is_macro": False},
        "senegal river basin": {"geom": l3_polys["SED"], "source": "FAO wapordl L3_BBS['SED']", "is_macro": False},
        "senegal basin": {"geom": l3_polys["SED"], "source": "FAO wapordl L3_BBS['SED']", "is_macro": False},
        "limpopo basin": {"geom": l3_polys["MBL"], "source": "FAO wapordl L3_BBS['MBL']", "is_macro": False},
        "rift valley": {"geom": unary_union([l3_polys["AWA"], l3_polys["KMW"]]), "source": "FAO wapordl L3_BBS['AWA','KMW']", "is_macro": False},
    }


_OFFICIAL_AREA_GEOMS = _build_official_fao_area_geometries()


def _parse_query_region(region: Any, *, allow_file_paths: bool = True) -> dict[str, Any]:
    """Parse a point, bounding box, GeoJSON dict/string, or vector file path into a Shapely geometry."""
    if isinstance(region, str):
        stripped = region.strip()
        if stripped.startswith("[") or stripped.startswith("{"):
            try:
                region = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise WaPORValidationError(f"Invalid JSON region string: {exc}") from exc
        else:
            if not allow_file_paths:
                raise WaPORValidationError(
                    "Local file paths are not accepted by this endpoint for security. "
                    "Provide [lon, lat], [xmin, ymin, xmax, ymax], or an inline GeoJSON object."
                )
            fpath = Path(stripped)
            if not fpath.is_file():
                raise WaPORValidationError(
                    f"Region string '{stripped}' is neither valid JSON nor an existing vector file path."
                )
            if fpath.suffix.lower() not in (".geojson", ".json", ".shp", ".gpkg", ".kml"):
                raise WaPORValidationError(
                    f"Unsupported vector file extension '{fpath.suffix}'. Accepted formats: .geojson, .shp, .gpkg, .kml."
                )
            gdf = gpd.read_file(fpath)
            if gdf.empty:
                raise WaPORValidationError(f"Vector file '{fpath.name}' contains no features.")
            if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
                gdf = gdf.to_crs(epsg=4326)
            geom = unary_union(gdf.geometry.values)
            c = geom.centroid
            return {
                "kind": f"file:{fpath.name}",
                "is_point": isinstance(geom, Point),
                "geometry": geom,
                "centroid_lon": float(c.x),
                "centroid_lat": float(c.y),
                "bounds": [round(float(v), 6) for v in geom.bounds],
            }

    if isinstance(region, (list, tuple)):
        if len(region) == 2:
            lon, lat = float(region[0]), float(region[1])
            if not (math.isfinite(lon) and math.isfinite(lat)):
                raise WaPORValidationError("Point coordinates must be finite numbers.")
            if not (-180.0 <= lon <= 180.0 and -90.0 <= lat <= 90.0):
                raise WaPORValidationError(
                    f"Point [{lon}, {lat}] is outside valid WGS84 bounds (lon -180..180, lat -90..90)."
                )
            pt = Point(lon, lat)
            return {
                "kind": "point",
                "is_point": True,
                "geometry": pt,
                "centroid_lon": lon,
                "centroid_lat": lat,
                "bounds": [lon, lat, lon, lat],
            }
        if len(region) == 4:
            xmin, ymin, xmax, ymax = [float(x) for x in region]
            if not all(math.isfinite(v) for v in (xmin, ymin, xmax, ymax)):
                raise WaPORValidationError("Bounding box coordinates must be finite numbers.")
            if xmin >= xmax or ymin >= ymax:
                raise WaPORValidationError(
                    f"Invalid bounding box [{xmin}, {ymin}, {xmax}, {ymax}]: expected xmin < xmax and ymin < ymax."
                )
            if xmin < -180.0 or xmax > 180.0 or ymin < -90.0 or ymax > 90.0:
                raise WaPORValidationError(
                    f"Bounding box [{xmin}, {ymin}, {xmax}, {ymax}] is outside valid WGS84 bounds."
                )
            bgeom = box(xmin, ymin, xmax, ymax)
            c = bgeom.centroid
            return {
                "kind": "bbox",
                "is_point": False,
                "geometry": bgeom,
                "centroid_lon": float(c.x),
                "centroid_lat": float(c.y),
                "bounds": [xmin, ymin, xmax, ymax],
            }
        raise WaPORValidationError(
            "List/tuple region must have either 2 numbers [lon, lat] or 4 numbers [xmin, ymin, xmax, ymax]."
        )

    if isinstance(region, dict):
        # Support {"lat": ..., "lon": ...} or {"latitude": ..., "longitude": ...}
        if ("lat" in region and "lon" in region) or ("latitude" in region and "longitude" in region):
            lat = float(region.get("lat", region.get("latitude")))
            lon = float(region.get("lon", region.get("longitude")))
            if not (math.isfinite(lon) and math.isfinite(lat)):
                raise WaPORValidationError("Point coordinates must be finite numbers.")
            if not (-180.0 <= lon <= 180.0 and -90.0 <= lat <= 90.0):
                raise WaPORValidationError(
                    f"Point (lon={lon}, lat={lat}) is outside valid WGS84 bounds."
                )
            pt = Point(lon, lat)
            return {
                "kind": "point_dict",
                "is_point": True,
                "geometry": pt,
                "centroid_lon": lon,
                "centroid_lat": lat,
                "bounds": [lon, lat, lon, lat],
            }

        gtype = region.get("type")
        try:
            if gtype == "FeatureCollection":
                feats = region.get("features") or []
                if not feats:
                    raise WaPORValidationError("GeoJSON FeatureCollection contains no features.")
                geom = unary_union([shape(f["geometry"]) for f in feats if f.get("geometry")])
            elif gtype == "Feature":
                if not region.get("geometry"):
                    raise WaPORValidationError("GeoJSON Feature has a null geometry.")
                geom = shape(region["geometry"])
            elif gtype in ("Point", "Polygon", "MultiPolygon", "MultiPoint"):
                geom = shape(region)
            else:
                raise WaPORValidationError(f"Unsupported region dict or GeoJSON type '{gtype}'.")
        except WaPORValidationError:
            raise
        except (ValueError, TypeError, KeyError, AttributeError, ShapelyError) as exc:
            raise WaPORValidationError(f"Invalid GeoJSON geometry: {exc}") from exc

        if geom.is_empty:
            raise WaPORValidationError("Region geometry is empty.")
        if not geom.is_valid:
            geom = geom.buffer(0)
        c = geom.centroid
        b_xmin, b_ymin, b_xmax, b_ymax = geom.bounds
        if b_xmin < -180.0 or b_xmax > 180.0 or b_ymin < -90.0 or b_ymax > 90.0:
            raise WaPORValidationError(f"GeoJSON geometry bounds {list(geom.bounds)} fall outside WGS84.")
        return {
            "kind": f"geojson:{geom.geom_type}",
            "is_point": isinstance(geom, Point),
            "geometry": geom,
            "centroid_lon": float(c.x),
            "centroid_lat": float(c.y),
            "bounds": [round(float(v), 6) for v in geom.bounds],
        }

    raise WaPORValidationError(
        "Unsupported region format. Provide [lon, lat], [xmin, ymin, xmax, ymax], "
        "{'lon': ..., 'lat': ...}, a GeoJSON dict/string, or a vector file path."
    )


def _normalize_variable_query(variable: str) -> dict[str, Any]:
    """Parse a WaPOR v3 variable code (e.g. 'L2-AETI-D') or stem (e.g. 'AETI', 'RET', 'TBP')."""
    if not isinstance(variable, str) or not variable.strip():
        raise WaPORValidationError("variable must be a non-empty string such as 'L1-AETI-D' or 'AETI'.")

    raw = variable.strip().upper()
    level: str | None = None
    freq: str | None = None
    stem = raw

    if raw in WAPOR3_VARS:
        parts = raw.split("-")
        level = parts[0]
        freq = parts[-1]
        stem = "-".join(parts[1:-1])
    else:
        parts = raw.split("-")
        if len(parts) >= 2 and parts[0] in ("L1", "L2", "L3"):
            level = parts[0]
            if len(parts) >= 3 and parts[-1] in ("E", "D", "M", "A"):
                freq = parts[-1]
                stem = "-".join(parts[1:-1])
            else:
                stem = "-".join(parts[1:])

    alias_map = {
        "ETIA": "AETI",
        "ETA": "AETI",
        "ET": "AETI",
        "ET0": "RET",
        "ETO": "RET",
        "SMC": "RSM",
        "WP": "GBWP",
    }
    stem = alias_map.get(stem, stem)
    return {
        "raw": variable.strip(),
        "normalized_code": raw if raw in WAPOR3_VARS else None,
        "level": level,
        "frequency_code": freq,
        "stem": stem,
    }


def _extract_record_stems(rec: dict[str, str]) -> set[str]:
    """Extract all WaPOR variable stems tested by a registry row."""
    stems: set[str] = set()
    v3_code = rec.get("v3_variable_code", "")
    if v3_code and not v3_code.lower().startswith("null"):
        parts = v3_code.strip().upper().split("-")
        if len(parts) >= 3:
            stems.add("-".join(parts[1:-1]))

    var_text = rec.get("variable", "").upper()
    for token in ("AETI", "RET", "PCP", "NPP", "TBP", "AGBP", "GBWP", "NBWP", "RSM", "LCC", "PHE"):
        if re.search(rf"\b{token}\b", var_text):
            stems.add(token)
    for short_tok in ("T", "E", "I"):
        if re.search(rf"(?:^|[\s,(/+-]){short_tok}(?:$|[\s,)/+-])", var_text):
            stems.add(short_tok)
    return stems


def _classify_variable_match(
    query_var: dict[str, Any],
    rec: dict[str, str],
) -> tuple[str | None, bool]:
    """Return ``(variable_match_flag, same_level_flag)`` or ``(None, False)`` if unrelated."""
    q_stem = query_var["stem"]
    q_level = query_var["level"]
    q_code = query_var["normalized_code"]

    rec_level_raw = rec.get("level", "").strip().upper()
    rec_level = rec_level_raw[:2] if rec_level_raw.startswith(("L1", "L2", "L3")) else None
    same_level = bool(q_level is not None and rec_level == q_level)

    rec_v3_code = rec.get("v3_variable_code", "").strip().upper()
    rec_stems = _extract_record_stems(rec)

    if q_code and rec_v3_code == q_code:
        if q_stem == "TBP" and "AGBP" in rec_stems and "TBP" not in rec.get("variable", "").upper().split("(V3:")[0]:
            return ("v3_substitute", same_level)
        return ("exact", True)

    if q_stem in rec_stems:
        if q_level is None or same_level:
            return ("exact", same_level if q_level is not None else True)
        return ("same_variable_different_level_or_frequency", False)

    # Direct v1/v2 AGBP <-> v3 TBP substitute
    if (q_stem == "TBP" and "AGBP" in rec_stems) or (q_stem == "AGBP" and "TBP" in rec_stems):
        return ("v3_substitute", same_level)

    related = _RELATED_VARIABLE_STEMS.get(q_stem, ())
    if any(r in rec_stems for r in related):
        return ("near_match", same_level)

    return (None, same_level)


def _parse_numeric_coord(val: str) -> float | None:
    """Return float if ``val`` is a numeric coordinate string, else ``None``."""
    if not val or val.strip().lower().startswith("null"):
        return None
    try:
        num = float(val.strip())
        return num if math.isfinite(num) else None
    except ValueError:
        return None


def _geodesic_distance_km(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    """Compute exact WGS84 geodesic distance in kilometers using ``pyproj.Geod.inv``."""
    _, _, dist_m = _WGS84_GEOD.inv(float(lon1), float(lat1), float(lon2), float(lat2))
    return round(abs(float(dist_m)) / 1000.0, 3)


def _match_official_area_geometry(rec: dict[str, str]) -> dict[str, Any] | None:
    """Resolve a registry ``area`` record to its official FAO geometry if one exists."""
    if rec.get("geometry_type", "").strip().lower() != "area":
        return None
    haystack = f"{rec.get('site_name', '')} | {rec.get('area_identifier', '')}".lower()

    # Skip continental / multi-basin / multi-country macro summaries so they do not claim
    # "inside area" for every local point or polygon in Africa.
    macro_markers = (
        "continental extent",
        "african continent",
        "28 selected river basins",
        "22 major hydrological river basins",
        "22 african river basins",
        "full l2 extent",
        "continent, selected countries",
        "koppen-geiger climate",
    )
    if any(m in haystack for m in macro_markers):
        return None

    for key, info in _OFFICIAL_AREA_GEOMS.items():
        if key in haystack:
            return info
    return None


def _load_manifest_dict() -> dict[str, dict[str, str]]:
    """Load ``references/manifest.csv`` keyed by ``id`` (``source_id``)."""
    out: dict[str, dict[str, str]] = {}
    if not MANIFEST_CSV.is_file():
        return out
    with open(MANIFEST_CSV, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            doc_id = row.get("id") or row.get("source_id") or ""
            out[doc_id] = dict(row)
    return out


def _load_registry_rows() -> list[dict[str, str]]:
    """Load all rows from ``references/validation_registry.csv``."""
    if not REGISTRY_CSV.is_file():
        return []
    with open(REGISTRY_CSV, "r", encoding="utf-8") as f:
        return [dict(row) for row in csv.DictReader(f)]


def _parse_end_year(period_end: str) -> int:
    """Extract 4-digit year from ``period_end`` for recency sorting."""
    m = re.findall(r"(20\d{2}|19\d{2})", str(period_end))
    return int(m[-1]) if m else 0


def _format_registry_record(
    rec: dict[str, str],
    *,
    distance_km: float | str,
    numeric_distance_km: float | None,
    variable_match: str,
    same_level: bool,
    manifest_map: dict[str, dict[str, str]],
    geometry_note: str | None = None,
) -> dict[str, Any]:
    """Format a single registry row with all required Stage 3 fields and version/variable flags."""
    ver = rec["wapor_version"].strip().lower()
    older = ver != "v3"
    src_meta = manifest_map.get(rec["source_id"], {})
    try:
        metrics_obj = json.loads(rec["metrics"])
    except Exception:
        metrics_obj = {"raw": rec["metrics"]}

    coord_prec = rec.get("coordinate_precision", "").strip()
    flags = {
        "version_older_than_current": older,
        "variable_match": variable_match,
        "same_level": same_level,
        "coordinate_precision": coord_prec,
    }
    return {
        "record_id": rec["record_id"],
        "distance_km": distance_km,
        "numeric_distance_km": numeric_distance_km,
        "wapor_version": ver,
        "version_label": (
            f"WaPOR {ver} (older than current WaPOR v3 — indicative only)"
            if older
            else "WaPOR v3 (current version)"
        ),
        "level": rec["level"],
        "variable": rec["variable"],
        "v3_variable_code": rec["v3_variable_code"],
        "reference_data_type": rec["reference_data_type"],
        "site": rec["site_name"],
        "site_name": rec["site_name"],
        "country": rec["country"],
        "geometry_type": rec["geometry_type"],
        "latitude": (
            lat_val
            if (lat_val := _parse_numeric_coord(rec.get("latitude", ""))) is not None
            else rec.get("latitude")
        ),
        "longitude": (
            lon_val
            if (lon_val := _parse_numeric_coord(rec.get("longitude", ""))) is not None
            else rec.get("longitude")
        ),
        "area_identifier": rec["area_identifier"],
        "coordinate_source": rec["coordinate_source"],
        "period": f"{rec['period_start']} to {rec['period_end']}",
        "period_start": rec["period_start"],
        "period_end": rec["period_end"],
        "metrics": metrics_obj,
        "source_document": {
            "source_id": rec["source_id"],
            "title": src_meta.get("title", ""),
            "publisher": src_meta.get("publisher", ""),
            "year": src_meta.get("year", ""),
            "edition_version": src_meta.get("edition_version", ""),
            "wapor_version_covered": src_meta.get("wapor_version_covered", ver),
            "url": src_meta.get("url", ""),
        },
        "page": rec["page"],
        "table_or_figure": rec["table_or_figure"],
        "caveat": rec["caveat"],
        "flags": flags,
        # Top-level flag mirrors for convenience
        "version_older_than_current": older,
        "variable_match": variable_match,
        "same_level": same_level,
        "coordinate_precision": coord_prec,
        "geometry_note": geometry_note,
    }


def get_nearby_validation(
    region: Any,
    variable: str,
    max_distance_km: float = 500.0,
    top_k: int = 3,
    *,
    allow_file_paths: bool = True,
) -> dict[str, Any]:
    """Find the nearest published FAO WaPOR validation records for a region and variable.

    Parameters
    ----------
    region:
        A point (``[lon, lat]`` or ``{"lon": ..., "lat": ...}``), bounding box
        (``[xmin, ymin, xmax, ymax]``), GeoJSON object/string (``Point``, ``Polygon``,
        ``MultiPolygon``, ``Feature``, ``FeatureCollection``), or vector file path.
    variable:
        WaPOR v3 variable code (e.g. ``"L2-AETI-D"``, ``"L1-NPP-D"``, ``"L1-TBP-A"``) or
        variable name/stem (e.g. ``"AETI"``, ``"T"``, ``"RET"``, ``"NPP"``, ``"TBP"``).
    max_distance_km:
        Search radius in kilometers (default ``500.0``). Computed via ``pyproj.Geod(ellps="WGS84")``.
    top_k:
        Maximum number of primary matching records to return (default ``3``).
    """
    if isinstance(max_distance_km, bool) or not isinstance(max_distance_km, (int, float)):
        raise WaPORValidationError("max_distance_km must be a finite number >= 0, not boolean.")
    max_dist = float(max_distance_km)
    if not math.isfinite(max_dist) or max_dist < 0:
        raise WaPORValidationError("max_distance_km must be a finite number >= 0.")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or int(top_k) < 1:
        raise WaPORValidationError("top_k must be an integer >= 1.")

    k = int(top_k)

    q_reg = _parse_query_region(region, allow_file_paths=allow_file_paths)
    q_var = _normalize_variable_query(variable)
    q_geom = q_reg["geometry"]
    q_lon = q_reg["centroid_lon"]
    q_lat = q_reg["centroid_lat"]

    manifest_map = _load_manifest_dict()
    rows = _load_registry_rows()

    located_primary: list[tuple[tuple[float, float, float, str], dict[str, Any]]] = []
    located_near_matches: list[tuple[tuple[float, float, float, str], dict[str, Any]]] = []
    unlocated_matches: list[dict[str, Any]] = []

    for rec in rows:
        var_match, same_lvl = _classify_variable_match(q_var, rec)
        if var_match is None:
            continue

        lat_num = _parse_numeric_coord(rec.get("latitude", ""))
        lon_num = _parse_numeric_coord(rec.get("longitude", ""))
        area_info = _match_official_area_geometry(rec)

        is_inside_area = False
        numeric_dist_km: float | None = None
        display_dist: float | str | None = None
        geom_note: str | None = None

        if rec.get("geometry_type") == "point" and lat_num is not None and lon_num is not None:
            numeric_dist_km = _geodesic_distance_km(q_lon, q_lat, lon_num, lat_num)
            display_dist = numeric_dist_km
            geom_note = "Exact coordinates printed in FAO validation report."
        elif area_info is not None:
            area_geom = area_info["geom"]
            area_c = area_geom.centroid
            centroid_dist = _geodesic_distance_km(q_lon, q_lat, float(area_c.x), float(area_c.y))
            if q_geom.intersects(area_geom):
                is_inside_area = True
                numeric_dist_km = centroid_dist
                display_dist = "inside area"
                geom_note = f"Query geometry intersects official area extent ({area_info['source']})."
            else:
                _, nearest_on_area = nearest_points(q_geom.centroid, area_geom)
                boundary_dist = _geodesic_distance_km(
                    q_lon, q_lat, float(nearest_on_area.x), float(nearest_on_area.y)
                )
                numeric_dist_km = centroid_dist
                display_dist = centroid_dist
                geom_note = (
                    f"Centroid geodesic distance to {area_info['source']} "
                    f"(nearest boundary distance: {boundary_dist} km)."
                )
        else:
            # Record has no printed point coordinates or local polygon (e.g. unlocated point site in
            # needs_coordinates.csv or continental/multi-basin summary).
            if var_match != "near_match":
                unlocated_matches.append(
                    _format_registry_record(
                        rec,
                        distance_km="null (coordinates not printed in document or continental macro-area)",
                        numeric_distance_km=None,
                        variable_match=var_match,
                        same_level=same_lvl,
                        manifest_map=manifest_map,
                        geometry_note=(
                            "Point coordinates not printed in document (see references/needs_coordinates.csv)."
                            if rec.get("geometry_type") == "point"
                            else "Macro/continental or unmapped basin record without local coordinates printed in document."
                        ),
                    )
                )
            continue

        formatted = _format_registry_record(
            rec,
            distance_km=display_dist,
            numeric_distance_km=numeric_dist_km,
            variable_match=var_match,
            same_level=same_lvl,
            manifest_map=manifest_map,
            geometry_note=geom_note,
        )

        # Sorting priority key:
        # 1. If query is a point right at a known point site (~0 km, <= 0.05 km), priority_group = 0
        # 2. If record is an intersecting local area record ("inside area"), priority_group = 1
        #    (sub-ordered by area extent so specific schemes/sub-basins sort ahead of larger basins,
        #     and exact level/variable matches sort ahead of different levels)
        # 3. Otherwise priority_group = 2, sorted by numeric_dist_km ascending.
        exact_var_rank = 0.0 if (var_match == "exact" and same_lvl) else (0.5 if var_match == "exact" else 1.0)
        if not is_inside_area and numeric_dist_km is not None and numeric_dist_km <= 0.05:
            sort_key = (0.0, numeric_dist_km, exact_var_rank, rec["record_id"])
        elif is_inside_area:
            area_deg2 = float(area_info["geom"].area) if area_info else 9999.0
            sort_key = (1.0, exact_var_rank, area_deg2, rec["record_id"])
        else:
            sort_key = (2.0, float(numeric_dist_km or 1e9), exact_var_rank, rec["record_id"])

        if var_match == "near_match":
            located_near_matches.append((sort_key, formatted))
        else:
            located_primary.append((sort_key, formatted))

    located_primary.sort(key=lambda item: item[0])
    located_near_matches.sort(key=lambda item: item[0])

    def _is_within_radius(rec_dict: dict[str, Any]) -> bool:
        if rec_dict["distance_km"] == "inside area":
            return True
        nd = rec_dict.get("numeric_distance_km")
        return nd is not None and float(nd) <= max_dist

    within_radius = [r for _, r in located_primary if _is_within_radius(r)]
    near_within_radius = [r for _, r in located_near_matches if _is_within_radius(r)]

    # Nearest record across all located primary matches (or located near-matches if no located primary exists)
    all_located_candidates = [r for _, r in located_primary] or [r for _, r in located_near_matches]
    nearest_overall = all_located_candidates[0] if all_located_candidates else None

    # Most recent record among primary matches (within radius if available, else all primary matches)
    recency_pool = within_radius if within_radius else ([r for _, r in located_primary] or unlocated_matches)
    most_recent_record: dict[str, Any] | None = None
    if recency_pool:
        most_recent_record = max(
            recency_pool,
            key=lambda r: (
                _parse_end_year(r.get("period_end", "")),
                r.get("wapor_version", ""),
                1 if r.get("distance_km") == "inside area" else 0,
            ),
        )

    if within_radius:
        status = "found_within_radius"
        status_message = (
            f"Found {len(within_radius)} validation record(s) matching '{variable}' within {max_dist} km "
            f"(returning top {min(k, len(within_radius))})."
        )
        nearest_outside = None
    else:
        status = "none_within_radius"
        nearest_outside = nearest_overall
        nearest_desc = (
            f"Nearest located validation record is {nearest_overall['record_id']} "
            f"('{nearest_overall['site_name']}', {nearest_overall['wapor_version']}) at "
            f"{nearest_overall['distance_km']} km."
            if nearest_overall is not None
            else "No located validation record with printed coordinates is available for this variable."
        )
        status_message = (
            f"No validation record found within the requested radius of {max_dist} km for '{variable}'. "
            f"{nearest_desc} "
            "Having no nearby validation record does not mean the WaPOR data at this location is poor; "
            "published validations are concentrated at a limited number of instrumented sites and study basins."
        )

    return {
        "query": {
            "region_kind": q_reg["kind"],
            "centroid_lon": round(q_lon, 6),
            "centroid_lat": round(q_lat, 6),
            "bounds_wgs84": q_reg["bounds"],
            "variable": variable,
            "normalized_variable_stem": q_var["stem"],
            "requested_level": q_var["level"],
            "max_distance_km": max_dist,
            "top_k": k,
        },
        "status": status,
        "status_message": status_message,
        "sort_rule": SORT_RULE_DESCRIPTION,
        "within_radius_count": len(within_radius),
        "records": within_radius[:k],
        "nearest_record": within_radius[0] if within_radius else nearest_outside,
        "nearest_record_outside_radius": nearest_outside,
        "most_recent_record": most_recent_record,
        "near_matches_different_variable": {
            "note": (
                "Related hydrological or biomass variables from the same physical family "
                "(reported separately from direct variable matches)."
            ),
            "count": len(near_within_radius),
            "records": near_within_radius[:k],
        },
        "unlocated_or_macro_records_for_variable": {
            "note": (
                "Validation records for this variable that either lack printed point coordinates in the "
                "FAO reports (listed in references/needs_coordinates.csv) or cover continental/macro extents."
            ),
            "count": len(unlocated_matches),
            "record_ids": [r["record_id"] for r in unlocated_matches],
        },
        "fixed_note": FIXED_VALIDATION_NOTE,
    }


def build_compact_validation_context(
    region: Any,
    variable: str,
    max_distance_km: float = 500.0,
) -> dict[str, Any]:
    """Return a compact ``validation_context`` summary suitable for embedding in data tool responses."""
    res = get_nearby_validation(region=region, variable=variable, max_distance_km=max_distance_km, top_k=1)
    nearest = res.get("nearest_record")
    nearest_summary = None
    if nearest is not None:
        nearest_summary = {
            "record_id": nearest["record_id"],
            "within_radius": res["status"] == "found_within_radius",
            "distance_km": nearest["distance_km"],
            "wapor_version": nearest["wapor_version"],
            "version_label": nearest["version_label"],
            "level": nearest["level"],
            "variable": nearest["variable"],
            "reference_data_type": nearest["reference_data_type"],
            "site": nearest["site"],
            "country": nearest["country"],
            "period": nearest["period"],
            "metrics": nearest["metrics"],
            "source_id": nearest["source_document"]["source_id"],
            "page": nearest["page"],
            "table_or_figure": nearest["table_or_figure"],
            "caveat": nearest["caveat"],
            "flags": nearest["flags"],
        }
    return {
        "status": res["status"],
        "status_message": res["status_message"],
        "search_radius_km": max_distance_km,
        "within_radius_count": res["within_radius_count"],
        "nearest_record_summary": nearest_summary,
        "pointer": (
            f"Call get_nearby_validation(region=..., variable='{variable}') for full top-k "
            "validation details, near-variable matches, and citations."
        ),
        "fixed_note": FIXED_VALIDATION_NOTE,
    }


def list_references() -> dict[str, Any]:
    """Return the FAO reference manifest (titles, versions, URLs, access dates, licences, and checksums)."""
    if not MANIFEST_CSV.is_file():
        return {"count": 0, "references": [], "manifest_path": str(MANIFEST_CSV)}

    with open(MANIFEST_CSV, "r", encoding="utf-8") as f:
        rows = [dict(r) for r in csv.DictReader(f)]

    return {
        "count": len(rows),
        "manifest_path": str(MANIFEST_CSV),
        "note": (
            "All reference material and validation records in this server are sourced exclusively "
            "from these five official FAO publications and methodology repositories."
        ),
        "references": rows,
    }


# ---------------------------------------------------------------------------
# Keyword Search over FAO56, Methodology Documents, and Hand-Checked Tables
# ---------------------------------------------------------------------------

_SEARCH_CHUNKS_CACHE: list[dict[str, Any]] | None = None


def _tokenize_search_terms(text: str) -> list[str]:
    """Extract lowercase alphanumeric tokens (>=2 chars) excluding common English stopwords."""
    raw_tokens = re.findall(r"[a-z0-9_+-]{2,}", text.lower())
    return [t for t in raw_tokens if t not in _STOPWORDS]


def _load_or_build_search_chunks() -> list[dict[str, Any]]:
    """Build or load cached short text chunks from hand-checked tables and downloaded FAO documents."""
    global _SEARCH_CHUNKS_CACHE
    if _SEARCH_CHUNKS_CACHE is not None:
        return _SEARCH_CHUNKS_CACHE

    manifest_map = _load_manifest_dict()
    chunks: list[dict[str, Any]] = []

    # 1. Hand-checked numeric tables in references/tables/*.csv (always available in git)
    if TABLES_DIR.is_dir():
        for csv_path in sorted(TABLES_DIR.glob("*.csv")):
            with open(csv_path, "r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    src_id = row.get("source_id", "FAO56")
                    src_meta = manifest_map.get(src_id, {})
                    page_sec = row.get("page_or_section", "")
                    table_name = row.get("table_name", csv_path.stem)
                    url = row.get("url") or src_meta.get("url", "")
                    kv_pairs = [
                        f"{k}={v}"
                        for k, v in row.items()
                        if k not in ("source_id", "page_or_section", "url") and v
                    ]
                    excerpt = f"[{table_name}, {page_sec}] " + "; ".join(kv_pairs)
                    chunks.append(
                        {
                            "source_id": src_id,
                            "document_title": src_meta.get("title", src_id),
                            "wapor_version": src_meta.get("wapor_version_covered", "N/A"),
                            "page_or_section": f"{table_name} ({page_sec}) [hand-checked table: {csv_path.name}]",
                            "url": url,
                            "kind": "hand_checked_table",
                            "excerpt": excerpt[:600],
                            "tokens": set(_tokenize_search_terms(excerpt)),
                        }
                    )

    # 2. Cached JSON index inside references/pdfs/_search_chunks.json (if already built)
    cache_json = PDFS_DIR / "_search_chunks.json"
    if cache_json.is_file():
        try:
            raw_cached = json.loads(cache_json.read_text(encoding="utf-8"))
            for item in raw_cached:
                item["tokens"] = set(item["tokens"])
                chunks.append(item)
            _SEARCH_CHUNKS_CACHE = chunks
            return chunks
        except Exception:
            pass

    doc_chunks: list[dict[str, Any]] = []

    # 2a. FAO56 HTML chapters
    fao56_dir = PDFS_DIR / "FAO56_html"
    if fao56_dir.is_dir():
        src_meta = manifest_map.get("FAO56", {})
        for htm in sorted(fao56_dir.glob("*.htm")):
            soup = BeautifulSoup(htm.read_text(encoding="utf-8", errors="ignore"), "html.parser")
            ch_title = soup.title.get_text(" ", strip=True) if soup.title else htm.name
            for p_tag in soup.find_all(["p", "blockquote"]):
                txt = re.sub(r"\s+", " ", p_tag.get_text(" ", strip=True)).strip()
                if len(txt) < 60:
                    continue
                excerpt = txt[:480]
                toks = set(_tokenize_search_terms(f"{ch_title} {excerpt}"))
                if toks:
                    doc_chunks.append(
                        {
                            "source_id": "FAO56",
                            "document_title": src_meta.get("title", "FAO Irrigation and Drainage Paper No. 56"),
                            "wapor_version": "N/A (foundational FAO-56 reference)",
                            "page_or_section": f"{ch_title} ({htm.name})",
                            "url": f"https://www.fao.org/4/x0490e/{htm.name}",
                            "kind": "document_passage",
                            "excerpt": excerpt,
                            "tokens": list(toks),
                        }
                    )

    # 2b. METH_V3 wiki pages
    meth3_dir = PDFS_DIR / "METH_V3_wiki"
    if meth3_dir.is_dir():
        src_meta = manifest_map.get("METH_V3", {})
        for htm in sorted(meth3_dir.glob("*.html")):
            soup = BeautifulSoup(htm.read_text(encoding="utf-8", errors="ignore"), "html.parser")
            body = soup.find("div", class_="markdown-body") or soup
            sec_name = htm.stem
            for p_tag in body.find_all(["p", "li"]):
                txt = re.sub(r"\s+", " ", p_tag.get_text(" ", strip=True)).strip()
                if len(txt) < 60:
                    continue
                excerpt = txt[:480]
                toks = set(_tokenize_search_terms(f"{sec_name} {excerpt}"))
                if toks:
                    doc_chunks.append(
                        {
                            "source_id": "METH_V3",
                            "document_title": src_meta.get("title", "WaPOR v3 ETLook Methodology Wiki"),
                            "wapor_version": "v3",
                            "page_or_section": f"Wiki page: {sec_name}",
                            "url": f"https://github.com/un-fao/wapor-et-look/wiki/{sec_name}",
                            "kind": "document_passage",
                            "excerpt": excerpt,
                            "tokens": list(toks),
                        }
                    )

    # 2c. METH_V2 PDF pages
    meth2_pdf = PDFS_DIR / "METH_V2_ca9894en.pdf"
    if meth2_pdf.is_file():
        src_meta = manifest_map.get("METH_V2", {})
        reader = PdfReader(str(meth2_pdf))
        for idx, page in enumerate(reader.pages, 1):
            raw_txt = page.extract_text() or ""
            paras = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", raw_txt) if len(p.strip()) >= 60]
            if not paras and len(raw_txt.strip()) >= 60:
                paras = [re.sub(r"\s+", " ", raw_txt).strip()]
            for para in paras:
                for start in range(0, min(len(para), 1500), 450):
                    excerpt = para[start : start + 480].strip()
                    if len(excerpt) < 60:
                        continue
                    toks = set(_tokenize_search_terms(excerpt))
                    if toks:
                        doc_chunks.append(
                            {
                                "source_id": "METH_V2",
                                "document_title": src_meta.get("title", "WaPOR database methodology: Version 2 release"),
                                "wapor_version": "v2",
                                "page_or_section": f"PDF p. {idx}",
                                "url": src_meta.get("url", "https://doi.org/10.4060/ca9894en"),
                                "kind": "document_passage",
                                "excerpt": excerpt,
                                "tokens": list(toks),
                            }
                        )

    if doc_chunks and PDFS_DIR.is_dir():
        try:
            cache_json.write_text(json.dumps(doc_chunks), encoding="utf-8")
        except Exception:
            pass

    for item in doc_chunks:
        item["tokens"] = set(item["tokens"])
        chunks.append(item)

    _SEARCH_CHUNKS_CACHE = chunks
    return chunks


def search_references(query: str, top_k: int = 4) -> dict[str, Any]:
    """Keyword search over hand-checked numeric tables and extracted text of FAO56, METH_V2, and METH_V3.

    Returns only verbatim retrieved excerpts with document title, WaPOR version, page/section,
    and URL. If no passage matches the query keywords, returns an empty result list.
    """
    if not isinstance(query, str) or not query.strip():
        raise WaPORValidationError("query must be a non-empty search string.")
    if isinstance(top_k, bool) or int(top_k) < 1:
        raise WaPORValidationError("top_k must be an integer >= 1.")

    k = int(top_k)
    q_tokens = _tokenize_search_terms(query)
    if not q_tokens:
        return {
            "query": query,
            "query_tokens": [],
            "match_count": 0,
            "status_message": "No searchable content keywords found in query.",
            "results": [],
        }

    chunks = _load_or_build_search_chunks()
    q_set = set(q_tokens)
    min_required = 1 if len(q_set) == 1 else max(2, math.ceil(len(q_set) * 0.6))

    scored: list[tuple[float, dict[str, Any]]] = []
    q_lower = query.strip().lower()

    for ch in chunks:
        ch_tokens: set[str] = ch["tokens"]
        matched_tokens = q_set.intersection(ch_tokens)
        if len(matched_tokens) < min_required:
            continue

        coverage = len(matched_tokens) / float(len(q_set))
        table_boost = 0.35 if ch["kind"] == "hand_checked_table" else 0.0
        phrase_boost = 0.25 if q_lower in ch["excerpt"].lower() else 0.0
        score = coverage + table_boost + phrase_boost
        scored.append((score, ch))

    scored.sort(key=lambda pair: (-pair[0], pair[1]["source_id"], pair[1]["page_or_section"]))

    results: list[dict[str, Any]] = []
    seen_excerpts: set[str] = set()
    for score, ch in scored:
        key = (ch["source_id"], ch["excerpt"][:120])
        if key in seen_excerpts:
            continue
        seen_excerpts.add(key)
        results.append(
            {
                "source_id": ch["source_id"],
                "document_title": ch["document_title"],
                "wapor_version": ch["wapor_version"],
                "page_or_section": ch["page_or_section"],
                "url": ch["url"],
                "kind": ch["kind"],
                "relevance_score": round(score, 3),
                "excerpt": ch["excerpt"],
            }
        )
        if len(results) >= k:
            break

    if not results:
        return {
            "query": query,
            "query_tokens": sorted(q_set),
            "match_count": 0,
            "status_message": (
                "No relevant passages found in the FAO reference library (FAO56, METH_V2, METH_V3, "
                "and hand-checked tables) for this query. No passage has been invented."
            ),
            "results": [],
        }

    return {
        "query": query,
        "query_tokens": sorted(q_set),
        "match_count": len(results),
        "status_message": f"Returning top {len(results)} retrieved passage(s) from the FAO reference library.",
        "results": results,
    }
