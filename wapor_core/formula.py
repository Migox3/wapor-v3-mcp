"""Safe, AST-whitelisted user-defined formula engine for raw FAO WaPOR v3 variables.

Strictly enforces the raw-WaPOR-only policy:
  - Formulas are parsed ONLY via `ast.parse(..., mode="eval")` and evaluated by walking
    whitelisted AST nodes directly with NumPy. Never calls `eval`, `exec`, or `compile`.
  - Allowed syntax: numeric literals, WaPOR variable names / full codes / aliases,
    arithmetic (`+`, `-`, `*`, `/`, `**`, unary `-`/`+`), parentheses, comparisons
    (`<`, `<=`, `>`, `>=`, `==`, `!=`), and functions (`abs`, `sqrt`, `log`, `exp`,
    `min`, `max`, `clip(x, lo, hi)`, `where(cond, a, b)`).
  - Hard safety limits: max 300 characters, max 60 AST nodes, exponents in `[-10, 10]`.
  - Safe math: division by zero or near-zero (`|denom| < floor`, default `0.05`) and
    domain errors (`sqrt(<0)`, `log(<=0)`, `NaN`/`inf`) yield `NaN` (`None` in JSON)
    plus a clear warning without crashing.
  - Structured advice errors (`FormulaAdviceError`) always return `{code, reason, suggestion}`
    (plus optional copyable QGIS Raster Calculator & `gdal_calc.py` snippets for non-WaPOR inputs).
"""

from __future__ import annotations

import ast
import difflib
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
from typing import Any, Callable, Sequence

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import geometry_mask
from rasterio.warp import Resampling, reproject
from shapely.geometry import mapping

from wapor_client import WaPORClient, WaPORValidationError, _acquire_cache_lock, parse_variable_code
from wapordl.variable_descriptions import WAPOR3_VARS
from weakpoints import load_cached_raster_stack

logger = logging.getLogger("wapor_mcp.formula")

MAX_FORMULA_LENGTH = 300
MAX_AST_NODES = 60
MIN_EXPONENT = -10.0
MAX_EXPONENT = 10.0
DEFAULT_MIN_DENOMINATOR = 0.05

ALLOWED_FUNCTIONS: dict[str, tuple[int, int | None]] = {
    "abs": (1, 1),
    "sqrt": (1, 1),
    "log": (1, 1),
    "exp": (1, 1),
    "min": (2, None),
    "max": (2, None),
    "clip": (3, 3),
    "where": (3, 3),
}

ALLOWED_FUNCTIONS_STR = ", ".join(ALLOWED_FUNCTIONS.keys())

# Known non-WaPOR / external / post-processed concepts that trigger explicit QGIS/GDAL guidance
_NON_WAPOR_TERMS: set[str] = {
    "ndvi",
    "evi",
    "savi",
    "lai",
    "kc",
    "crop_coef",
    "crop_coefficient",
    "yield",
    "grain_yield",
    "harvest_index",
    "hi",
    "dem",
    "elevation",
    "slope",
    "aspect",
    "salinity",
    "ec",
    "ph",
    "nitrogen",
    "fertilizer",
    "soil_type",
    "texture",
    "clay",
    "sand",
    "silt",
    "rainfall_station",
    "gauge",
    "temperature",
    "temp",
    "wind",
    "humidity",
    "radiation",
    "solar",
    "corrected",
    "bias",
    "calibrated",
    "sentinel",
    "landsat",
    "modis",
    "chirps",
    "era5",
}

_FULL_CODE_RE = re.compile(r"\b(L[123]-[A-Z]+(?:-[A-Z]+)?-[DMEA])\b", re.IGNORECASE)
_CLIMATE_L1_ONLY_STEMS = {"RET", "PCP"}


class FormulaAdviceError(WaPORValidationError):
    """Validation error carrying actionable `{code, reason, suggestion}` advice for the user."""

    def __init__(
        self,
        code: str,
        reason: str,
        suggestion: str,
        *,
        copyable_snippet: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        self.advice: dict[str, Any] = {
            "code": code,
            "reason": reason,
            "suggestion": suggestion,
        }
        if copyable_snippet:
            self.advice["copyable_snippet"] = copyable_snippet
        if extra:
            self.advice.update(extra)
        super().__init__(f"{reason} {suggestion}".strip())


# ---------------------------------------------------------------------------
# 1. Pre-tokenization (Hyphenated Full Codes) & Strict AST Whitelist Validation
# ---------------------------------------------------------------------------


def _tokenize_full_codes(formula_text: str) -> tuple[str, dict[str, str]]:
    """Replace hyphenated WaPOR full codes (e.g. `L3-AETI-D`) with safe identifiers prior to AST parse."""
    code_map: dict[str, str] = {}
    reverse_map: dict[str, str] = {}

    def _repl(match: re.Match[str]) -> str:
        raw_code = match.group(1).upper()
        if raw_code in reverse_map:
            return reverse_map[raw_code]
        placeholder = f"__WAPOR_CODE_{len(code_map)}__"
        code_map[placeholder] = raw_code
        reverse_map[raw_code] = placeholder
        return placeholder

    sanitized = _FULL_CODE_RE.sub(_repl, formula_text)
    return sanitized, code_map


def _build_external_gis_advice(formula: str, non_wapor_names: list[str]) -> tuple[str, str]:
    """Build copyable QGIS Raster Calculator and GDAL `gdal_calc.py` guidance for non-WaPOR terms."""
    clean_expr = formula.strip()
    # Build an illustrative gdal_calc command using A, B, ... letters
    tokens = sorted(set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", clean_expr)) - set(ALLOWED_FUNCTIONS.keys()))
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    calc_expr = clean_expr
    flags: list[str] = []
    for idx, tok in enumerate(tokens[:6]):
        letter = letters[idx]
        calc_expr = re.sub(rf"\b{re.escape(tok)}\b", letter, calc_expr)
        flags.append(f"-{letter} {tok}.tif")
    gdal_cmd = f'gdal_calc.py {" ".join(flags)} --outfile=custom_result.tif --calc="{calc_expr}" --NoDataValue=-9999'
    qgis_expr = clean_expr
    for tok in tokens:
        qgis_expr = re.sub(rf"\b{re.escape(tok)}\b", f'"{tok}@1"', qgis_expr)
    snippet = f"QGIS Raster Calculator:\n{qgis_expr}\n\nGDAL CLI:\n{gdal_cmd}"
    suggestion = (
        f"This app uses raw WaPOR v3 only; external or non-WaPOR input(s) ({', '.join(non_wapor_names)}) "
        "cannot be evaluated here. Export the raw WaPOR GeoTIFFs and run this step in QGIS Raster Calculator "
        f"or GDAL (gdal_calc.py) using: {qgis_expr}"
    )
    return suggestion, snippet


def parse_and_validate_formula(formula: str) -> dict[str, Any]:
    """Parse `formula` with Python's `ast` module under a strict whitelist.

    Returns `{ast_node, formula_as_typed, formula_normalized, code_map, identifiers, node_count}`.
    Raises `FormulaAdviceError` on any violation.
    """
    if not isinstance(formula, str) or not formula.strip():
        raise FormulaAdviceError(
            "EMPTY_FORMULA",
            "Formula cannot be empty.",
            "Enter a mathematical formula using raw WaPOR v3 variables, for example: `AETI / RET` or `clip(T / AETI, 0, 1)`.",
        )

    raw_text = formula.strip()
    if len(raw_text) > MAX_FORMULA_LENGTH:
        raise FormulaAdviceError(
            "FORMULA_TOO_LONG",
            f"Formula is {len(raw_text)} characters long, exceeding the maximum of {MAX_FORMULA_LENGTH} characters.",
            f"Shorten your formula to {MAX_FORMULA_LENGTH} characters or fewer, or use short variable aliases (e.g. `a / b`).",
        )

    tokenized, code_map = _tokenize_full_codes(raw_text)

    try:
        tree = ast.parse(tokenized, mode="eval")
    except SyntaxError as exc:
        # Check if a real-world agronomy word that happens to be a Python keyword (e.g. 'yield') caused SyntaxError
        raw_words = re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", raw_text)
        kw_non_wapor = [w for w in raw_words if w.lower() in _NON_WAPOR_TERMS]
        if kw_non_wapor:
            suggestion, snippet = _build_external_gis_advice(raw_text, kw_non_wapor)
            raise FormulaAdviceError(
                "NON_WAPOR_INPUT",
                f"Non-WaPOR input(s) detected: {', '.join(kw_non_wapor)}.",
                suggestion,
                copyable_snippet=snippet,
                extra={"non_wapor_inputs": kw_non_wapor},
            ) from exc
        raise FormulaAdviceError(
            "SYNTAX_ERROR",
            f"Formula could not be parsed as a valid math expression: {exc.msg}.",
            "Use standard math syntax such as `AETI / RET`, `(AETI - PCP) * 10`, or `where(AETI > 0.2, T / AETI, 0)`.",
        ) from exc

    all_nodes = list(ast.walk(tree))
    # Subtract 1 for outer Expression wrapper when reporting node count
    node_count = max(0, len(all_nodes) - 1)
    if node_count > MAX_AST_NODES:
        raise FormulaAdviceError(
            "FORMULA_TOO_COMPLEX",
            f"Formula contains {node_count} AST nodes, exceeding the safety limit of {MAX_AST_NODES} nodes.",
            f"Simplify the expression so it uses at most {MAX_AST_NODES} operations/values, or split it into smaller steps.",
        )

    identifiers: list[str] = []
    seen_ids: set[str] = set()

    def _validate_node(node: ast.AST) -> None:
        if isinstance(node, ast.Expression):
            _validate_node(node.body)
            return

        if isinstance(node, ast.Constant):
            # Reject bool (subclass of int in Python!), strings, bytes, None, complex
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise FormulaAdviceError(
                    "DISALLOWED_LITERAL",
                    f"Literal value of type '{type(node.value).__name__}' is not allowed in formulas.",
                    "Use only numeric constants (integers or decimals) and raw WaPOR v3 variable names.",
                )
            if not math.isfinite(float(node.value)):
                raise FormulaAdviceError(
                    "INVALID_NUMBER",
                    "Non-finite numeric literals (NaN/Inf) are not allowed.",
                    "Use finite numbers in your formula.",
                )
            return

        if isinstance(node, ast.Name):
            if not isinstance(node.ctx, ast.Load):
                raise FormulaAdviceError(
                    "DISALLOWED_SYNTAX",
                    "Assignments and variable mutations are not allowed in formulas.",
                    "Write a pure math expression such as `AETI / RET`.",
                )
            if node.id.startswith("__") and node.id not in code_map:
                raise FormulaAdviceError(
                    "INJECTION_BLOCKED",
                    f"Dunder identifier '{node.id}' is blocked for security.",
                    "Refer only to raw WaPOR v3 variables (e.g. AETI, T, E, NPP, RET, PCP) or simple aliases.",
                )
            if node.id not in seen_ids:
                seen_ids.add(node.id)
                identifiers.append(node.id)
            return

        if isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, (ast.USub, ast.UAdd)):
                raise FormulaAdviceError(
                    "DISALLOWED_OPERATOR",
                    f"Unary operator '{type(node.op).__name__}' is not allowed.",
                    "Only unary minus (`-x`) and unary plus (`+x`) are supported.",
                )
            _validate_node(node.operand)
            return

        if isinstance(node, ast.BinOp):
            allowed_bin = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)
            if not isinstance(node.op, allowed_bin):
                raise FormulaAdviceError(
                    "DISALLOWED_OPERATOR",
                    f"Operator '{type(node.op).__name__}' is not allowed in formulas.",
                    "Allowed arithmetic operators are `+`, `-`, `*`, `/`, and `**` (exponent between -10 and 10).",
                )
            _validate_node(node.left)
            _validate_node(node.right)
            if isinstance(node.op, ast.Pow):
                # Enforce static exponent bounds whenever right side is constant/unary constant
                const_exp = _try_extract_constant_number(node.right)
                if const_exp is not None and not (MIN_EXPONENT <= const_exp <= MAX_EXPONENT):
                    raise FormulaAdviceError(
                        "EXPONENT_OUT_OF_RANGE",
                        f"Exponent {const_exp:g} is outside the allowed range [{MIN_EXPONENT:g}, {MAX_EXPONENT:g}].",
                        f"Use an exponent between {MIN_EXPONENT:g} and {MAX_EXPONENT:g} (for example `AETI ** 2` or `AETI ** 0.5`).",
                    )
            return

        if isinstance(node, ast.Compare):
            allowed_cmp = (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)
            for op in node.ops:
                if not isinstance(op, allowed_cmp):
                    raise FormulaAdviceError(
                        "DISALLOWED_OPERATOR",
                        f"Comparison operator '{type(op).__name__}' is not allowed.",
                        "Allowed comparisons are `<`, `<=`, `>`, `>=`, `==`, and `!=`.",
                    )
            _validate_node(node.left)
            for comp in node.comparators:
                _validate_node(comp)
            return

        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise FormulaAdviceError(
                    "DISALLOWED_CALL",
                    "Method calls, attribute calls, and dynamic callables are blocked for security.",
                    f"Call only whitelisted math functions: {ALLOWED_FUNCTIONS_STR}.",
                )
            fname = node.func.id
            if fname.startswith("__") or fname in ("eval", "exec", "compile", "open", "getattr", "setattr", "globals", "locals", "vars", "dir", "type"):
                raise FormulaAdviceError(
                    "INJECTION_BLOCKED",
                    f"Function '{fname}' is blocked for security.",
                    f"Only these safe math functions are allowed: {ALLOWED_FUNCTIONS_STR}.",
                )
            if fname not in ALLOWED_FUNCTIONS:
                raise FormulaAdviceError(
                    "UNSUPPORTED_FUNCTION",
                    f"Function '{fname}' is not supported.",
                    f"Allowed functions are: {ALLOWED_FUNCTIONS_STR}.",
                    extra={"allowed_functions": list(ALLOWED_FUNCTIONS.keys())},
                )
            if node.keywords:
                raise FormulaAdviceError(
                    "DISALLOWED_SYNTAX",
                    f"Keyword arguments are not supported in `{fname}(...)`.",
                    f"Pass positional arguments only (for example `clip(x, 0, 1)` or `where(AETI > 0.2, T / AETI, 0)`).",
                )
            min_args, max_args = ALLOWED_FUNCTIONS[fname]
            n_args = len(node.args)
            if n_args < min_args or (max_args is not None and n_args > max_args):
                expected = f"{min_args}" if min_args == max_args else f"at least {min_args}"
                raise FormulaAdviceError(
                    "INVALID_ARGUMENT_COUNT",
                    f"Function `{fname}` expects {expected} argument(s), got {n_args}.",
                    f"Check the signature for `{fname}` (allowed functions: {ALLOWED_FUNCTIONS_STR}).",
                )
            for arg in node.args:
                _validate_node(arg)
            return

        if isinstance(node, ast.Attribute):
            raise FormulaAdviceError(
                "INJECTION_BLOCKED",
                "Attribute access (`.` syntax) is blocked for security.",
                "Use only raw WaPOR variable names, arithmetic operators, comparisons, and allowed functions.",
            )

        if isinstance(node, ast.Subscript):
            raise FormulaAdviceError(
                "DISALLOWED_SYNTAX",
                "Subscript/indexing (`[...]`) is not allowed in formulas.",
                "Refer directly to variable names such as `AETI`, `T`, `RET`, or `L3-AETI-D`.",
            )

        if isinstance(node, ast.Lambda):
            raise FormulaAdviceError(
                "INJECTION_BLOCKED",
                "Lambda expressions are not allowed in formulas.",
                "Write a direct arithmetic expression using raw WaPOR v3 variables.",
            )

        raise FormulaAdviceError(
            "DISALLOWED_SYNTAX",
            f"Unsupported syntax element '{type(node).__name__}' in formula.",
            f"Allowed syntax: numbers, raw WaPOR variables, + - * / **, unary -, (), comparisons, and functions ({ALLOWED_FUNCTIONS_STR}).",
        )

    _validate_node(tree)

    if not identifiers:
        raise FormulaAdviceError(
            "NO_WAPOR_VARIABLES",
            "Formula does not reference any WaPOR v3 variables.",
            "Include at least one raw WaPOR v3 variable such as `AETI`, `T`, `E`, `NPP`, `RET`, or `PCP`.",
        )

    normalized = _render_normalized_formula(tree.body, code_map)
    return {
        "ast_node": tree.body,
        "formula_as_typed": raw_text,
        "formula_normalized": normalized,
        "code_map": code_map,
        "identifiers": identifiers,
        "node_count": node_count,
    }


def _try_extract_constant_number(node: ast.AST) -> float | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        inner = _try_extract_constant_number(node.operand)
        if inner is not None:
            return -inner if isinstance(node.op, ast.USub) else inner
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
        lv = _try_extract_constant_number(node.left)
        rv = _try_extract_constant_number(node.right)
        if lv is not None and rv is not None:
            if isinstance(node.op, ast.Add):
                return lv + rv
            if isinstance(node.op, ast.Sub):
                return lv - rv
            if isinstance(node.op, ast.Mult):
                return lv * rv
            if isinstance(node.op, ast.Div) and rv != 0.0:
                return lv / rv
    return None


def _render_normalized_formula(node: ast.AST, code_map: dict[str, str]) -> str:
    """Produce a canonical human-readable string from the validated AST."""
    text = ast.unparse(node)
    for placeholder, real_code in code_map.items():
        text = text.replace(placeholder, real_code)
    return text


# ---------------------------------------------------------------------------
# 2. Live Catalog Variable Resolution & Frequency Consistency Checks
# ---------------------------------------------------------------------------


def resolve_formula_variables(
    client: WaPORClient,
    identifiers: Sequence[str],
    code_map: dict[str, str],
    *,
    aliases: dict[str, str] | None = None,
    level: str = "L3",
    frequency: str = "D",
    formula_as_typed: str = "",
) -> dict[str, Any]:
    """Resolve all AST variable names against the live WaPOR v3 catalog (`client.list_variables()`).

    Returns `{bindings, source_variables, input_units, effective_frequency}`.
    """
    norm_level = level.strip().upper()
    norm_freq = frequency.strip().upper()
    if norm_level not in ("L1", "L2", "L3"):
        raise FormulaAdviceError(
            "INVALID_LEVEL",
            f"Spatial level '{level}' is invalid.",
            "Choose one of 'L1' (300 m global), 'L2' (100 m Africa/Near East), or 'L3' (20 m irrigated areas).",
        )
    if norm_freq not in ("D", "M", "A", "E"):
        raise FormulaAdviceError(
            "INVALID_FREQUENCY",
            f"Temporal frequency '{frequency}' is invalid.",
            "Use 'D' (dekadal), 'M' (monthly), or 'A' (annual).",
        )

    # Pull live catalog metadata from `client.list_variables()` (no hard-coded variable list!)
    catalog_resp = client.list_variables()
    catalog_items = catalog_resp.get("variables") or []
    codes_by_name: dict[str, dict[str, Any]] = {}
    stems_map: dict[str, list[dict[str, Any]]] = {}
    for item in catalog_items:
        code = str(item.get("variable") or item.get("code") or "").upper()
        if not code:
            continue
        codes_by_name[code] = item
        stem = str(item.get("variable_stem") or parse_variable_code(code)["variable_stem"]).upper()
        stems_map.setdefault(stem, []).append(item)

    all_stems = sorted(stems_map.keys())
    all_codes = sorted(codes_by_name.keys())
    alias_lookup = {k.strip(): str(v).strip() for k, v in (aliases or {}).items()}
    alias_lower_lookup = {k.strip().lower(): str(v).strip() for k, v in (aliases or {}).items()}

    bindings: dict[str, dict[str, Any]] = {}
    non_wapor_hits: list[str] = []
    freqs_seen: dict[str, str] = {}

    for ident in identifiers:
        if ident in code_map:
            target_raw = code_map[ident]
            display_name = target_raw
        elif ident in alias_lookup:
            target_raw = alias_lookup[ident]
            display_name = ident
        elif ident.lower() in alias_lower_lookup:
            target_raw = alias_lower_lookup[ident.lower()]
            display_name = ident
        else:
            target_raw = ident
            display_name = ident

        target_up = target_raw.strip().upper()

        # Case A: Explicit full code (e.g. L3-AETI-D, L1-RET-D, L2-NPP-M)
        if target_up in codes_by_name:
            item = codes_by_name[target_up]
            meta = parse_variable_code(target_up)
            bindings[ident] = {
                "identifier": ident,
                "display_name": display_name,
                "code": target_up,
                "stem": meta["variable_stem"],
                "level": meta["level"],
                "frequency_code": meta["frequency_code"],
                "unit": item.get("unit") or meta["unit"],
                "long_name": item.get("long_name") or meta["long_name"],
            }
            freqs_seen[target_up] = meta["frequency_code"]
            continue

        # Case B: Short stem name (e.g. AETI, T, E, I, RET, PCP, NPP, RSM, TBP, GBWP, NBWP)
        if target_up in stems_map:
            eff_lvl = "L1" if target_up in _CLIMATE_L1_ONLY_STEMS else norm_level
            candidate = f"{eff_lvl}-{target_up}-{norm_freq}"
            if candidate not in codes_by_name:
                # Check if stem exists at another frequency (e.g. TBP/GBWP/NBWP are annual-only)
                avail_for_stem = sorted(str(c.get("variable") or c.get("code") or "") for c in stems_map[target_up])
                avail_freqs = sorted({parse_variable_code(c)["frequency_code"] for c in avail_for_stem})
                if len(avail_freqs) == 1 and avail_freqs[0] != norm_freq:
                    # Only auto-bind if every variable in the formula shares this frequency; check later
                    alt_cand = f"{eff_lvl}-{target_up}-{avail_freqs[0]}"
                    if alt_cand in codes_by_name:
                        candidate = alt_cand
                if candidate not in codes_by_name:
                    # Try L1 fallback only if stem is exclusively L1 in the catalog
                    avail_levels = sorted({parse_variable_code(c)["level"] for c in avail_for_stem})
                    if avail_levels == ["L1"] and f"L1-{target_up}-{norm_freq}" in codes_by_name:
                        candidate = f"L1-{target_up}-{norm_freq}"
                    else:
                        raise FormulaAdviceError(
                            "VARIABLE_UNAVAILABLE_AT_LEVEL_OR_FREQ",
                            f"Raw WaPOR v3 variable '{target_up}' is not available as '{eff_lvl}-{target_up}-{norm_freq}'.",
                            f"Available catalog codes for '{target_up}': {', '.join(avail_for_stem[:6])}. "
                            "Match your spatial level and frequency (D/M/A) to an available catalog code.",
                            extra={"available_codes": avail_for_stem},
                        )

            item = codes_by_name[candidate]
            meta = parse_variable_code(candidate)
            bindings[ident] = {
                "identifier": ident,
                "display_name": display_name,
                "code": candidate,
                "stem": meta["variable_stem"],
                "level": meta["level"],
                "frequency_code": meta["frequency_code"],
                "unit": item.get("unit") or meta["unit"],
                "long_name": item.get("long_name") or meta["long_name"],
            }
            freqs_seen[candidate] = meta["frequency_code"]
            continue

        # Case C: Non-WaPOR / external term -> advise QGIS / gdal_calc.py
        if target_raw.strip().lower() in _NON_WAPOR_TERMS:
            non_wapor_hits.append(display_name)
            continue

        # Case D: Unknown variable name -> return the 3 closest catalog names!
        pool = all_stems + all_codes
        closest = difflib.get_close_matches(target_up, pool, n=3, cutoff=0.35)
        if len(closest) < 3:
            # Fill remaining slots using broader similarity so user always gets up to 3 helpful hints
            scored = sorted(
                ((difflib.SequenceMatcher(None, target_up, cand).ratio(), cand) for cand in all_stems if cand not in closest),
                reverse=True,
            )
            for _, cand in scored:
                if len(closest) >= 3:
                    break
                closest.append(cand)
        closest = closest[:3]
        raise FormulaAdviceError(
            "UNKNOWN_VARIABLE",
            f"Unknown WaPOR v3 variable '{display_name}'.",
            f"Did you mean one of these raw WaPOR v3 variables: {', '.join(closest)}? "
            "Only verified raw WaPOR v3 variables from list_variables() are allowed.",
            extra={"closest_variables": closest},
        )

    if non_wapor_hits:
        suggestion, snippet = _build_external_gis_advice(formula_as_typed or " ".join(non_wapor_hits), non_wapor_hits)
        raise FormulaAdviceError(
            "NON_WAPOR_INPUT",
            f"Non-WaPOR input(s) detected: {', '.join(non_wapor_hits)}.",
            suggestion,
            copyable_snippet=snippet,
            extra={"non_wapor_inputs": non_wapor_hits},
        )

    # Reject mixed frequencies (e.g. combining dekadal D with monthly M or annual A)
    distinct_freqs = sorted(set(freqs_seen.values()))
    if len(distinct_freqs) > 1:
        pairs = ", ".join(f"{c} ({f})" for c, f in freqs_seen.items())
        raise FormulaAdviceError(
            "MIXED_FREQUENCIES",
            f"Formula mixes incompatible temporal frequencies ({pairs}).",
            "Use the same frequency (D, M, or A) for all variables in a formula, or aggregate/export to QGIS first.",
            extra={"frequencies_detected": freqs_seen},
        )

    source_variables: list[str] = []
    input_units: dict[str, str] = {}
    for b in bindings.values():
        if b["code"] not in source_variables:
            source_variables.append(b["code"])
        input_units[b["code"]] = b["unit"]

    return {
        "bindings": bindings,
        "source_variables": source_variables,
        "input_units": input_units,
        "effective_frequency": distinct_freqs[0] if distinct_freqs else norm_freq,
    }


# ---------------------------------------------------------------------------
# 3. Simple Unit Propagation
# ---------------------------------------------------------------------------


def infer_formula_unit(node: ast.AST, bindings: dict[str, dict[str, Any]]) -> str:
    """Propagate simple physical units through the AST; fall back to 'user-defined, check units'."""
    UNKNOWN = "user-defined, check units"
    SCALAR = "__SCALAR__"
    DIM = "dimensionless (ratio)"

    def _infer(n: ast.AST) -> str:
        if isinstance(n, ast.Constant):
            return SCALAR
        if isinstance(n, ast.Name):
            b = bindings.get(n.id)
            return str(b["unit"]).strip() if b and b.get("unit") else UNKNOWN
        if isinstance(n, ast.UnaryOp):
            return _infer(n.operand)
        if isinstance(n, ast.Compare):
            return "boolean (0/1)"
        if isinstance(n, ast.BinOp):
            lu = _infer(n.left)
            ru = _infer(n.right)
            if isinstance(n.op, (ast.Add, ast.Sub)):
                if lu == ru:
                    return lu
                if lu == SCALAR and ru in (DIM, SCALAR):
                    return ru
                if ru == SCALAR and lu in (DIM, SCALAR):
                    return lu
                return UNKNOWN
            if isinstance(n.op, ast.Mult):
                if lu == SCALAR:
                    return ru
                if ru == SCALAR:
                    return lu
                if lu == DIM:
                    return ru
                if ru == DIM:
                    return lu
                return UNKNOWN
            if isinstance(n.op, ast.Div):
                if ru == SCALAR or ru == DIM:
                    return lu
                if lu == ru and lu not in (UNKNOWN, SCALAR):
                    return DIM
                return UNKNOWN
            if isinstance(n.op, ast.Pow):
                exp_val = _try_extract_constant_number(n.right)
                if exp_val == 1.0:
                    return lu
                if exp_val == 0.0:
                    return DIM
                if lu in (SCALAR, DIM):
                    return DIM
                return UNKNOWN
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
            fn = n.func.id
            if fn == "abs":
                return _infer(n.args[0])
            if fn == "clip":
                return _infer(n.args[0])
            if fn in ("min", "max"):
                arg_units = [_infer(a) for a in n.args]
                non_scalar = {u for u in arg_units if u != SCALAR}
                return next(iter(non_scalar)) if len(non_scalar) == 1 else (SCALAR if not non_scalar else UNKNOWN)
            if fn == "where":
                u_a = _infer(n.args[1])
                u_b = _infer(n.args[2])
                if u_a == u_b:
                    return u_a
                if u_a == SCALAR:
                    return u_b
                if u_b == SCALAR:
                    return u_a
                return UNKNOWN
            if fn in ("log", "exp"):
                return DIM if _infer(n.args[0]) in (SCALAR, DIM) else UNKNOWN
            if fn == "sqrt":
                return DIM if _infer(n.args[0]) in (SCALAR, DIM) else UNKNOWN
        return UNKNOWN

    res = _infer(node)
    if res == SCALAR:
        return "dimensionless"
    return res or UNKNOWN


# ---------------------------------------------------------------------------
# 4. Safe NumPy AST Evaluator (Works on 1D Series AND 2D/3D Raster Arrays)
# ---------------------------------------------------------------------------


def evaluate_formula_ast(
    node: ast.AST,
    env: dict[str, np.ndarray],
    *,
    min_denominator: float = DEFAULT_MIN_DENOMINATOR,
    warnings_out: list[str] | None = None,
) -> np.ndarray:
    """Safely evaluate a validated AST node over NumPy arrays (scalar, 1D, 2D, or 3D).

    Never uses `eval`/`exec`. Masks near-zero divisions (`|denom| < min_denominator`),
    invalid `sqrt`/`log` domains, out-of-range exponents, and `NaN`/`inf` to `np.nan`.
    """
    warn_list = warnings_out if warnings_out is not None else []
    div_floor = max(0.0, float(min_denominator))
    div_masked_count = 0
    domain_masked_count = 0

    def _eval(n: ast.AST) -> np.ndarray:
        nonlocal div_masked_count, domain_masked_count

        if isinstance(n, ast.Constant):
            return np.asarray(float(n.value), dtype=np.float64)

        if isinstance(n, ast.Name):
            return np.asarray(env[n.id], dtype=np.float64)

        if isinstance(n, ast.UnaryOp):
            val = _eval(n.operand)
            return -val if isinstance(n.op, ast.USub) else +val

        if isinstance(n, ast.BinOp):
            left = _eval(n.left)
            right = _eval(n.right)
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                if isinstance(n.op, ast.Add):
                    out = left + right
                elif isinstance(n.op, ast.Sub):
                    out = left - right
                elif isinstance(n.op, ast.Mult):
                    out = left * right
                elif isinstance(n.op, ast.Div):
                    denom = right
                    valid_denom = np.isfinite(denom) & (np.abs(denom) >= div_floor) & (denom != 0.0)
                    bad = np.isfinite(denom) & (~valid_denom)
                    bad_cnt = int(np.sum(bad))
                    if bad_cnt > 0:
                        div_masked_count += bad_cnt
                    safe_denom = np.where(valid_denom, denom, np.nan)
                    out = np.where(valid_denom, left / safe_denom, np.nan)
                elif isinstance(n.op, ast.Pow):
                    finite_exp = right[np.isfinite(right)]
                    if finite_exp.size > 0:
                        e_min = float(np.min(finite_exp))
                        e_max = float(np.max(finite_exp))
                        if e_min < MIN_EXPONENT or e_max > MAX_EXPONENT:
                            raise FormulaAdviceError(
                                "EXPONENT_OUT_OF_RANGE",
                                f"Evaluated exponent ({e_min:g}..{e_max:g}) exceeds allowed range [{MIN_EXPONENT:g}, {MAX_EXPONENT:g}].",
                                f"Keep exponents within [{MIN_EXPONENT:g}, {MAX_EXPONENT:g}].",
                            )
                    # Guard negative base with fractional exponent
                    is_int_exp = np.equal(np.mod(right, 1.0), 0.0)
                    bad_pow = np.isfinite(left) & np.isfinite(right) & (left < 0.0) & (~is_int_exp)
                    if int(np.sum(bad_pow)) > 0:
                        domain_masked_count += int(np.sum(bad_pow))
                    out = np.where(bad_pow, np.nan, np.power(left, right))
                else:
                    raise FormulaAdviceError("DISALLOWED_OPERATOR", "Disallowed binary operator.", "Use + - * / **.")
            return np.where(np.isfinite(out), out, np.nan)

        if isinstance(n, ast.Compare):
            cur_left = _eval(n.left)
            acc: np.ndarray | None = None
            for op, comp_node in zip(n.ops, n.comparators):
                cur_right = _eval(comp_node)
                with np.errstate(invalid="ignore"):
                    if isinstance(op, ast.Lt):
                        res = cur_left < cur_right
                    elif isinstance(op, ast.LtE):
                        res = cur_left <= cur_right
                    elif isinstance(op, ast.Gt):
                        res = cur_left > cur_right
                    elif isinstance(op, ast.GtE):
                        res = cur_left >= cur_right
                    elif isinstance(op, ast.Eq):
                        res = cur_left == cur_right
                    elif isinstance(op, ast.NotEq):
                        res = cur_left != cur_right
                    else:
                        raise FormulaAdviceError("DISALLOWED_OPERATOR", "Disallowed comparison.", "Use < <= > >= == !=.")
                both_finite = np.isfinite(cur_left) & np.isfinite(cur_right)
                step_val = np.where(both_finite, res.astype(np.float64), np.nan)
                if acc is None:
                    acc = step_val
                else:
                    acc = np.where(np.isnan(acc) | np.isnan(step_val), np.nan, np.minimum(acc, step_val))
                cur_left = cur_right
            assert acc is not None
            return acc

        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
            fname = n.func.id
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                if fname == "abs":
                    out = np.abs(_eval(n.args[0]))
                elif fname == "sqrt":
                    x = _eval(n.args[0])
                    bad = np.isfinite(x) & (x < 0.0)
                    if int(np.sum(bad)) > 0:
                        domain_masked_count += int(np.sum(bad))
                    out = np.where(x >= 0.0, np.sqrt(np.where(x >= 0.0, x, 0.0)), np.nan)
                elif fname == "log":
                    x = _eval(n.args[0])
                    bad = np.isfinite(x) & (x <= 0.0)
                    if int(np.sum(bad)) > 0:
                        domain_masked_count += int(np.sum(bad))
                    out = np.where(x > 0.0, np.log(np.where(x > 0.0, x, 1.0)), np.nan)
                elif fname == "exp":
                    x = _eval(n.args[0])
                    # Prevent overflow above exp(700)
                    bad = np.isfinite(x) & (x > 700.0)
                    if int(np.sum(bad)) > 0:
                        domain_masked_count += int(np.sum(bad))
                    out = np.where(x <= 700.0, np.exp(np.where(x <= 700.0, x, 0.0)), np.nan)
                elif fname == "min":
                    args_eval = [_eval(a) for a in n.args]
                    out = args_eval[0]
                    for nxt in args_eval[1:]:
                        out = np.minimum(out, nxt)
                elif fname == "max":
                    args_eval = [_eval(a) for a in n.args]
                    out = args_eval[0]
                    for nxt in args_eval[1:]:
                        out = np.maximum(out, nxt)
                elif fname == "clip":
                    x = _eval(n.args[0])
                    lo = _eval(n.args[1])
                    hi = _eval(n.args[2])
                    out = np.clip(x, lo, hi)
                elif fname == "where":
                    cond_raw = _eval(n.args[0])
                    a_val = _eval(n.args[1])
                    b_val = _eval(n.args[2])
                    cond_fin = np.isfinite(cond_raw)
                    cond_true = cond_fin & (cond_raw != 0.0)
                    out = np.where(~cond_fin, np.nan, np.where(cond_true, a_val, b_val))
                else:
                    raise FormulaAdviceError("UNSUPPORTED_FUNCTION", f"Unsupported function '{fname}'.", f"Allowed: {ALLOWED_FUNCTIONS_STR}.")
            return np.where(np.isfinite(out), out, np.nan)

        raise FormulaAdviceError("DISALLOWED_SYNTAX", "Unsupported AST node.", "Use allowed math syntax only.")

    result = _eval(node)
    if result.dtype == np.bool_:
        result = result.astype(np.float64)
    result = np.where(np.isfinite(result), result, np.nan)

    if div_masked_count > 0:
        warn_list.append(
            f"Masked {div_masked_count} value(s) where denominator was zero or below the safety floor ({div_floor:g}) to null."
        )
    if domain_masked_count > 0:
        warn_list.append(
            f"Masked {domain_masked_count} math domain error(s) (e.g. sqrt of negative, log of <= 0, or overflow) to null."
        )
    return result


# ---------------------------------------------------------------------------
# 5. Natural-Language Formula Normalizer (for Chat Confirmation UX)
# ---------------------------------------------------------------------------

_NL_PATTERNS: list[tuple[re.Pattern[str], Callable[[re.Match[str]], str]]] = [
    # "divide AETI by RET"
    (re.compile(r"^\s*(?:please\s+)?(?:calculate\s+|compute\s+)?divide\s+([A-Za-z0-9_-]+)\s+by\s+([A-Za-z0-9_.-]+)\s*$", re.I), lambda m: f"{m.group(1)} / {m.group(2)}"),
    # "ratio of T to AETI" / "ratio between T and AETI"
    (re.compile(r"^\s*(?:please\s+)?(?:calculate\s+|compute\s+)?(?:the\s+)?ratio\s+(?:of|between)\s+([A-Za-z0-9_-]+)\s+(?:to|and|over|by)\s+([A-Za-z0-9_.-]+)\s*$", re.I), lambda m: f"{m.group(1)} / {m.group(2)}"),
    # "multiply AETI by 0.5"
    (re.compile(r"^\s*(?:please\s+)?(?:calculate\s+|compute\s+)?multiply\s+([A-Za-z0-9_-]+)\s+by\s+([A-Za-z0-9_.-]+)\s*$", re.I), lambda m: f"{m.group(1)} * {m.group(2)}"),
    # "subtract PCP from AETI"
    (re.compile(r"^\s*(?:please\s+)?(?:calculate\s+|compute\s+)?subtract\s+([A-Za-z0-9_-]+)\s+from\s+([A-Za-z0-9_-]+)\s*$", re.I), lambda m: f"{m.group(2)} - {m.group(1)}"),
    # "add E and T"
    (re.compile(r"^\s*(?:please\s+)?(?:calculate\s+|compute\s+)?add\s+([A-Za-z0-9_-]+)\s+(?:and|to)\s+([A-Za-z0-9_.-]+)\s*$", re.I), lambda m: f"{m.group(1)} + {m.group(2)}"),
    # "formula: AETI * 0.5" / "calculate formula AETI / RET"
    (re.compile(r"^\s*(?:please\s+)?(?:calculate\s+|compute\s+|run\s+|evaluate\s+)?(?:custom\s+)?formula\s*[:=]?\s*(.+)$", re.I), lambda m: m.group(1).strip()),
]


def parse_natural_formula_text(text: str) -> str | None:
    """Convert natural-language math phrasing (e.g. 'divide AETI by RET') or raw math expression to formula text."""
    s = (text or "").strip()
    if not s:
        return None
    for pat, builder in _NL_PATTERNS:
        m = pat.match(s)
        if m:
            candidate = builder(m).strip()
            return candidate.rstrip("?.")
    # Strip ISO dates (e.g. 2024-12-01) so date hyphens are never mistaken for subtraction
    without_dates = re.sub(r"\b(?:from\s+)?20\d{2}-\d{2}-\d{2}(?:\s+to\s+20\d{2}-\d{2}-\d{2})?\b", "", s, flags=re.I).strip()
    has_op = bool(re.search(r"[+\-*/()]|\*\*|\b(?:clip|where|sqrt|log|exp|abs|min|max)\s*\(", without_dates))
    if has_op:
        cleaned = re.sub(r"^\s*(?:please\s+)?(?:calculate|compute|evaluate)\s+", "", without_dates, flags=re.I).strip().rstrip("?.")
        tokenized, code_map = _tokenize_full_codes(cleaned)
        try:
            parsed_tree = ast.parse(tokenized, mode="eval")
            known_stems = {"-".join(c.split("-")[1:-1]).upper() for c in WAPOR3_VARS}
            call_names: set[str] = set()
            var_names: set[str] = set()
            valid_nodes = True
            for nd in ast.walk(parsed_tree):
                if isinstance(nd, ast.Call):
                    if not isinstance(nd.func, ast.Name):
                        valid_nodes = False
                        break
                    call_names.add(nd.func.id)
                elif isinstance(nd, ast.Name):
                    var_names.add(nd.id)
            var_names -= call_names
            if (
                valid_nodes
                and var_names
                and all(fn in ALLOWED_FUNCTIONS for fn in call_names)
                and all(
                    (vn in code_map)
                    or (vn.upper() in WAPOR3_VARS)
                    or (vn.upper() in known_stems)
                    or (vn.lower() in _NON_WAPOR_TERMS)
                    for vn in var_names
                )
            ):
                return cleaned
        except SyntaxError:
            # Allow non-WaPOR keywords like 'yield / AETI' to pass through so helpful GIS advice fires
            words = re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", cleaned)
            if any(w.lower() in _NON_WAPOR_TERMS for w in words):
                return cleaned
    return None


# ---------------------------------------------------------------------------
# 6. Formula Preview & Full Execution (`mode="timeseries"` and `mode="raster"`)
# ---------------------------------------------------------------------------


def preview_custom_formula(
    client: WaPORClient,
    *,
    formula: str,
    aliases: dict[str, str] | None = None,
    level: str = "L3",
    frequency: str = "D",
) -> dict[str, Any]:
    """Parse, validate, and resolve a custom formula (or natural-language math text) without fetching rasters."""
    candidate = parse_natural_formula_text(formula) or formula
    parsed = parse_and_validate_formula(candidate)
    resolved = resolve_formula_variables(
        client,
        parsed["identifiers"],
        parsed["code_map"],
        aliases=aliases,
        level=level,
        frequency=frequency,
        formula_as_typed=formula,
    )
    unit = infer_formula_unit(parsed["ast_node"], resolved["bindings"])
    aliases_resolved = {
        b["display_name"]: b["code"] for b in resolved["bindings"].values()
    }
    return {
        "is_derived": True,
        "formula_as_typed": formula.strip(),
        "formula_normalized": parsed["formula_normalized"],
        "source_variables": resolved["source_variables"],
        "aliases_resolved": aliases_resolved,
        "unit": unit,
        "input_units": resolved["input_units"],
        "effective_frequency": resolved["effective_frequency"],
        "node_count": parsed["node_count"],
    }


def _parse_mask_rules(mask_rules: dict[str, Any] | None) -> tuple[float, dict[str, float], tuple[float, float] | None]:
    rules = mask_rules or {}
    min_denom = float(rules.get("min_denominator", DEFAULT_MIN_DENOMINATOR))
    if min_denom < 0.0:
        raise FormulaAdviceError(
            "INVALID_MASK_RULE",
            f"min_denominator ({min_denom}) cannot be negative.",
            "Set mask_rules.min_denominator to 0 or a positive floor (default: 0.05).",
        )
    raw_floors = rules.get("variable_floors") or {}
    var_floors = {str(k).strip().upper(): float(v) for k, v in raw_floors.items()}
    clip_raw = rules.get("clip_bounds")
    clip_bounds: tuple[float, float] | None = None
    if clip_raw is not None:
        if not isinstance(clip_raw, (list, tuple)) or len(clip_raw) != 2:
            raise FormulaAdviceError(
                "INVALID_MASK_RULE",
                "mask_rules.clip_bounds must be a 2-element [lo, hi] list.",
                "Provide clip_bounds such as [0.0, 1.0].",
            )
        lo, hi = float(clip_raw[0]), float(clip_raw[1])
        if lo > hi:
            raise FormulaAdviceError(
                "INVALID_MASK_RULE",
                f"mask_rules.clip_bounds lower bound ({lo}) exceeds upper bound ({hi}).",
                "Ensure clip_bounds is ordered as [low, high].",
            )
        clip_bounds = (lo, hi)
    return min_denom, var_floors, clip_bounds


def compute_custom_formula(
    client: WaPORClient,
    *,
    region: list[float] | str | dict[str, Any],
    formula: str,
    aliases: dict[str, str] | None = None,
    level: str = "L3",
    frequency: str = "D",
    start: str,
    end: str,
    l3_region: str | None = None,
    mask_rules: dict[str, Any] | None = None,
    mode: str = "timeseries",
    allow_file_paths: bool | None = None,
    step_logger: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Safely evaluate a user-defined formula over raw FAO WaPOR v3 data (`timeseries` or per-pixel `raster`).

    Every output is explicitly labeled `is_derived=True` with `source_variables`,
    both `formula_as_typed` and normalized `formula`, `unit`, `input_units`, `dataset`,
    and date bounds.
    """
    norm_mode = (mode or "timeseries").strip().lower()
    if norm_mode not in ("timeseries", "raster"):
        raise FormulaAdviceError(
            "INVALID_MODE",
            f"Unsupported evaluation mode '{mode}'.",
            "Choose mode='timeseries' (area-mean series) or mode='raster' (per-pixel map evaluation).",
        )

    min_denom, var_floors, clip_bounds = _parse_mask_rules(mask_rules)

    candidate = parse_natural_formula_text(formula) or formula
    parsed = parse_and_validate_formula(candidate)
    resolved = resolve_formula_variables(
        client,
        parsed["identifiers"],
        parsed["code_map"],
        aliases=aliases,
        level=level,
        frequency=frequency,
        formula_as_typed=formula,
    )

    bindings = resolved["bindings"]
    source_variables = resolved["source_variables"]
    input_units = resolved["input_units"]
    unit = infer_formula_unit(parsed["ast_node"], bindings)
    aliases_resolved = {b["display_name"]: b["code"] for b in bindings.values()}

    # 1. Fetch each distinct raw WaPOR v3 series (also downloads & caches clipped COGs for raster mode!)
    ts_by_code: dict[str, dict[str, Any]] = {}
    for code in source_variables:
        var_lvl = parse_variable_code(code)["level"]
        if step_logger:
            step_logger(f"Fetching raw WaPOR v3 variable '{code}' ({start} to {end})...")
        ts_by_code[code] = client.get_timeseries(
            region=region,
            variable=code,
            start=start,
            end=end,
            stat="mean",
            l3_region=l3_region if var_lvl == "L3" else None,
            include_validation=False,
            allow_file_paths=allow_file_paths,
        )

    first_ts = ts_by_code[source_variables[0]]
    study_area = first_ts.get("region") or {}
    warnings: list[str] = []

    if unit == "user-defined, check units":
        units_desc = ", ".join(f"{c}: {u}" for c, u in input_units.items())
        warnings.append(
            f"Output unit could not be simplified automatically ('user-defined, check units'). Input units: {units_desc}."
        )

    # 2A. Per-pixel RASTER mode (aligned clipped COGs -> real pixel-by-pixel AST evaluation -> GeoTIFF)
    if norm_mode == "raster":
        if step_logger:
            step_logger("Aligning clipped raw WaPOR v3 rasters onto finest common grid for per-pixel evaluation...")
        # Resolve geometry using coarsest level cap present (or L3 if L3 variable is used)
        ref_level = "L3" if any(parse_variable_code(c)["level"] == "L3" for c in source_variables) else (
            "L2" if any(parse_variable_code(c)["level"] == "L2" for c in source_variables) else "L1"
        )
        reg_info = client._resolve_region(
            region, ref_level, l3_region=l3_region if ref_level == "L3" else None, allow_file_paths=allow_file_paths
        )
        geom_wgs84 = reg_info["geometry"]

        actual_starts = [
            (ts_by_code[c].get("actual_period") or {}).get("start") or start for c in source_variables
        ]
        actual_ends = [
            (ts_by_code[c].get("actual_period") or {}).get("end") or end for c in source_variables
        ]

        stacks_by_code: dict[str, Any] = {}
        for code in source_variables:
            try:
                stacks_by_code[code] = load_cached_raster_stack(
                    code,
                    cache_dir=client.cache_dir,
                    polygon_path=None,
                    geometry=geom_wgs84,
                    start=min(actual_starts),
                    end=max(actual_ends),
                )
            except FileNotFoundError as exc:
                raise FormulaAdviceError(
                    "RASTER_CACHE_UNAVAILABLE",
                    f"Per-pixel raster mode requires cached clipped GeoTIFFs for '{code}', which were not found.",
                    "Re-run with mode='timeseries' for area-mean evaluation, or ensure raw COG rasters are cached.",
                ) from exc

        # Choose finest spatial resolution stack as reference grid (smallest pixel area / L3 > L2 > L1)
        level_rank = {"L3": 0, "L2": 1, "L1": 2}
        ref_code = min(
            source_variables,
            key=lambda c: (
                level_rank.get(parse_variable_code(c)["level"], 9),
                abs(float(stacks_by_code[c].transform.a) * float(stacks_by_code[c].transform.e)),
            ),
        )
        ref_stk = stacks_by_code[ref_code]
        ref_crs = ref_stk.crs
        ref_tf = ref_stk.transform
        ref_h, ref_w = ref_stk.data.shape[1], ref_stk.data.shape[2]

        # Intersect common band start_dates across all stacks
        date_sets = [{b["start_date"] for b in stacks_by_code[c].bands} for c in source_variables]
        common_dates = sorted(set.intersection(*date_sets))
        if not common_dates:
            raise FormulaAdviceError(
                "NO_OVERLAPPING_DATES",
                f"No overlapping raster dates found across {', '.join(source_variables)} between {start} and {end}.",
                "Verify that all selected raw variables cover the requested period using get_dataset_info().",
            )
        max_dates = max(len(ds) for ds in date_sets)
        if len(common_dates) < max_dates:
            warnings.append(
                f"Aligned {len(common_dates)} overlapping timestep(s) across inputs (dropped {max_dates - len(common_dates)} non-overlapping timestep(s))."
            )

        # Polygon mask in reference CRS so pixels outside the study polygon remain NaN
        geom_in_ref = gpd.GeoSeries([geom_wgs84], crs="EPSG:4326").to_crs(ref_crs).iloc[0]
        outside_mask = geometry_mask([mapping(geom_in_ref)], out_shape=(ref_h, ref_w), transform=ref_tf, all_touched=True)

        aligned_by_code: dict[str, np.ndarray] = {}
        ref_band_meta_by_date = {b["start_date"]: b for b in ref_stk.bands}
        for code in source_variables:
            stk = stacks_by_code[code]
            b_idx_by_date = {b["start_date"]: i for i, b in enumerate(stk.bands)}
            cube = np.full((len(common_dates), ref_h, ref_w), np.nan, dtype=np.float64)
            same_grid = (
                stk.data.shape[1:] == (ref_h, ref_w)
                and str(stk.crs) == str(ref_crs)
                and stk.transform == ref_tf
            )
            for t_i, sd in enumerate(common_dates):
                src_arr = stk.data[b_idx_by_date[sd]].astype(np.float64)
                if same_grid:
                    dst_arr = src_arr.copy()
                else:
                    dst_arr = np.full((ref_h, ref_w), np.nan, dtype=np.float64)
                    reproject(
                        source=src_arr,
                        destination=dst_arr,
                        src_transform=stk.transform,
                        src_crs=stk.crs,
                        dst_transform=ref_tf,
                        dst_crs=ref_crs,
                        src_nodata=np.nan,
                        dst_nodata=np.nan,
                        resampling=Resampling.bilinear,
                    )
                dst_arr[outside_mask] = np.nan
                # Apply optional per-variable floor mask rules
                stem_up = parse_variable_code(code)["variable_stem"].upper()
                floor_val = var_floors.get(code.upper(), var_floors.get(stem_up))
                if floor_val is not None:
                    dst_arr = np.where(np.isfinite(dst_arr) & (dst_arr >= floor_val), dst_arr, np.nan)
                cube[t_i] = dst_arr
            aligned_by_code[code] = cube

        if step_logger:
            step_logger(f"Evaluating `{parsed['formula_normalized']}` per pixel across {len(common_dates)} timestep(s) ({ref_h}x{ref_w})...")

        env_3d = {ident: aligned_by_code[b["code"]] for ident, b in bindings.items()}
        out_cube = evaluate_formula_ast(
            parsed["ast_node"], env_3d, min_denominator=min_denom, warnings_out=warnings
        )
        if clip_bounds is not None:
            out_cube = np.clip(out_cube, clip_bounds[0], clip_bounds[1])
        out_cube[:, outside_mask] = np.nan

        # Save real georeferenced per-pixel result GeoTIFF into client.cache_dir (keyed by exact polygon WKB)
        digest_payload = json.dumps(
            {
                "formula": parsed["formula_normalized"],
                "vars": source_variables,
                "dates": common_dates,
                "bbox": study_area.get("bbox_wgs84") or list(geom_wgs84.bounds),
                "geom_wkb": hashlib.sha256(geom_wgs84.wkb).hexdigest()[:16],
                "mask_rules": mask_rules or {},
            },
            sort_keys=True,
        )
        digest = hashlib.sha256(digest_payload.encode("utf-8")).hexdigest()[:14]
        out_tif = Path(client.cache_dir) / f"CUSTOM_{digest}.tif"
        lock_tif = Path(client.cache_dir) / f"CUSTOM_{digest}.lock"
        out_tif.parent.mkdir(parents=True, exist_ok=True)
        with _acquire_cache_lock(lock_tif):
            tmp_tif = Path(client.cache_dir) / f"CUSTOM_{digest}.{os.getpid()}.tmp.tif"
            with rasterio.open(
                tmp_tif,
                "w",
                driver="GTiff",
                height=ref_h,
                width=ref_w,
                count=len(common_dates),
                dtype="float32",
                crs=ref_crs,
                transform=ref_tf,
                nodata=float("nan"),
                compress="deflate",
            ) as dst:
                for t_i, sd in enumerate(common_dates, start=1):
                    dst.write(out_cube[t_i - 1].astype(np.float32), t_i)
                    dst.set_band_description(t_i, sd)
                dst.update_tags(
                    SOURCE_VARIABLES=",".join(source_variables),
                    FORMULA=parsed["formula_normalized"],
                    FORMULA_AS_TYPED=parsed["formula_as_typed"],
                    IS_DERIVED="true",
                    UNIT=unit,
                    MODE="raster",
                )
            tmp_tif.replace(out_tif)

        # Build per-timestep area-mean summary directly from the evaluated pixel grid
        series_out: list[dict[str, Any]] = []
        valid_ts_vals: list[float] = []
        masked_ts_count = 0
        for t_i, sd in enumerate(common_dates):
            band_vals = out_cube[t_i]
            fin = band_vals[np.isfinite(band_vals)]
            bm = ref_band_meta_by_date[sd]
            inputs_row: dict[str, float | None] = {}
            for code in source_variables:
                inp_fin = aligned_by_code[code][t_i][np.isfinite(aligned_by_code[code][t_i])]
                inputs_row[code] = round(float(np.mean(inp_fin)), 4) if inp_fin.size > 0 else None
            if fin.size > 0:
                val_mean = round(float(np.mean(fin)), 4)
                valid_ts_vals.append(val_mean)
            else:
                val_mean = None
                masked_ts_count += 1
            series_out.append(
                {
                    "start_date": sd,
                    "end_date": bm["end_date"],
                    "number_of_days": int(bm["number_of_days"]),
                    "inputs": inputs_row,
                    "value": val_mean,
                    "valid_pixel_count": int(fin.size),
                }
            )

        all_fin = out_cube[np.isfinite(out_cube)]
        raster_summary = {
            "pixel_mean": round(float(np.mean(all_fin)), 4) if all_fin.size > 0 else None,
            "pixel_min": round(float(np.min(all_fin)), 4) if all_fin.size > 0 else None,
            "pixel_max": round(float(np.max(all_fin)), 4) if all_fin.size > 0 else None,
            "pixel_std": round(float(np.std(all_fin)), 4) if all_fin.size > 0 else None,
            "valid_pixel_count": int(all_fin.size),
            "grid_shape": [int(ref_h), int(ref_w)],
            "crs": str(ref_crs),
            "reference_variable": ref_code,
        }
        return {
            "is_derived": True,
            "mode": "raster",
            "data_source": "Derived per-pixel custom formula computed strictly from aligned raw FAO WaPOR v3 GeoTIFFs",
            "dataset": f"Custom Formula ({', '.join(source_variables)})",
            "indicator_id": "CUSTOM_FORMULA",
            "indicator_name": f"Custom Formula: {parsed['formula_normalized']}",
            "formula": parsed["formula_normalized"],
            "formula_as_typed": parsed["formula_as_typed"],
            "source_variables": source_variables,
            "aliases_resolved": aliases_resolved,
            "unit": unit,
            "input_units": input_units,
            "period_start": common_dates[0],
            "period_end": ref_band_meta_by_date[common_dates[-1]]["end_date"],
            "actual_period": {
                "start": common_dates[0],
                "end": ref_band_meta_by_date[common_dates[-1]]["end_date"],
            },
            "study_area": study_area,
            "raster_path": str(out_tif),
            "raster_summary": raster_summary,
            "summary": {
                "mean": round(float(np.mean(valid_ts_vals)), 4) if valid_ts_vals else None,
                "min": round(float(np.min(valid_ts_vals)), 4) if valid_ts_vals else None,
                "max": round(float(np.max(valid_ts_vals)), 4) if valid_ts_vals else None,
                "std": round(float(np.std(valid_ts_vals)), 4) if valid_ts_vals else None,
                "valid_timesteps": len(valid_ts_vals),
                "masked_timesteps": masked_ts_count,
            },
            "timeseries": series_out,
            "warnings": warnings,
        }

    # 2B. Area-mean TIMESERIES mode (default)
    rows_by_code_date: dict[str, dict[str, dict[str, Any]]] = {
        code: {str(r["start_date"]): r for r in (ts_by_code[code].get("data") or []) if r.get("start_date")}
        for code in source_variables
    }
    date_sets = [set(m.keys()) for m in rows_by_code_date.values()]
    common_dates = sorted(set.intersection(*date_sets)) if date_sets else []
    if not common_dates:
        raise FormulaAdviceError(
            "NO_OVERLAPPING_DATES",
            f"No overlapping dates found across {', '.join(source_variables)} between {start} and {end}.",
            "Check each variable's available date range using get_dataset_info() and use an overlapping period.",
        )
    max_dates = max(len(ds) for ds in date_sets)
    if len(common_dates) < max_dates:
        warnings.append(
            f"Aligned {len(common_dates)} overlapping timestep(s) across inputs (dropped {max_dates - len(common_dates)} non-overlapping timestep(s))."
        )

    arrays_by_code: dict[str, np.ndarray] = {}
    for code in source_variables:
        arr = np.array(
            [
                float(rows_by_code_date[code][sd]["value"])
                if rows_by_code_date[code][sd].get("value") is not None
                else np.nan
                for sd in common_dates
            ],
            dtype=np.float64,
        )
        stem_up = parse_variable_code(code)["variable_stem"].upper()
        floor_val = var_floors.get(code.upper(), var_floors.get(stem_up))
        if floor_val is not None:
            below = np.isfinite(arr) & (arr < floor_val)
            if int(np.sum(below)) > 0:
                warnings.append(
                    f"Masked {int(np.sum(below))} timestep(s) where {code} < {floor_val:g} (mask_rules)."
                )
            arr = np.where(below, np.nan, arr)
        arrays_by_code[code] = arr

    if step_logger:
        step_logger(f"Evaluating `{parsed['formula_normalized']}` across {len(common_dates)} aligned timestep(s)...")

    env_1d = {ident: arrays_by_code[b["code"]] for ident, b in bindings.items()}
    eval_arr = evaluate_formula_ast(
        parsed["ast_node"], env_1d, min_denominator=min_denom, warnings_out=warnings
    )
    if clip_bounds is not None:
        eval_arr = np.clip(eval_arr, clip_bounds[0], clip_bounds[1])

    series_out = []
    valid_vals: list[float] = []
    masked_count = 0
    first_map = rows_by_code_date[source_variables[0]]
    for idx, sd in enumerate(common_dates):
        meta_row = first_map[sd]
        val_raw = eval_arr[idx]
        if np.isfinite(val_raw):
            val_clean: float | None = round(float(val_raw), 4)
            valid_vals.append(val_clean)
        else:
            val_clean = None
            masked_count += 1
        inputs_row = {
            code: (round(float(arrays_by_code[code][idx]), 4) if np.isfinite(arrays_by_code[code][idx]) else None)
            for code in source_variables
        }
        series_out.append(
            {
                "start_date": sd,
                "end_date": meta_row.get("end_date") or sd,
                "number_of_days": int(meta_row.get("number_of_days") or 10),
                "inputs": inputs_row,
                "value": val_clean,
            }
        )

    last_row = first_map[common_dates[-1]]
    return {
        "is_derived": True,
        "mode": "timeseries",
        "data_source": "Derived custom formula computed strictly from raw FAO WaPOR v3 area-mean time series",
        "dataset": f"Custom Formula ({', '.join(source_variables)})",
        "indicator_id": "CUSTOM_FORMULA",
        "indicator_name": f"Custom Formula: {parsed['formula_normalized']}",
        "formula": parsed["formula_normalized"],
        "formula_as_typed": parsed["formula_as_typed"],
        "source_variables": source_variables,
        "aliases_resolved": aliases_resolved,
        "unit": unit,
        "input_units": input_units,
        "period_start": common_dates[0],
        "period_end": last_row.get("end_date") or common_dates[-1],
        "actual_period": {
            "start": common_dates[0],
            "end": last_row.get("end_date") or common_dates[-1],
        },
        "study_area": study_area,
        "summary": {
            "mean": round(float(np.mean(valid_vals)), 4) if valid_vals else None,
            "min": round(float(np.min(valid_vals)), 4) if valid_vals else None,
            "max": round(float(np.max(valid_vals)), 4) if valid_vals else None,
            "std": round(float(np.std(valid_vals)), 4) if valid_vals else None,
            "valid_timesteps": len(valid_vals),
            "masked_timesteps": masked_count,
        },
        "timeseries": series_out,
        "warnings": warnings,
    }

