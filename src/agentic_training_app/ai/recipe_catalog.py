"""Loads and queries the curated recipe catalog
(`config/catalogo_recetas_base.yaml`) directly - as of SPEC.md Draft v8 R3
step 3a, this is the EXCLUSIVE source of *which* recipe gets served for a
given meal slot. Mirrors `catalog.py`'s direct-YAML-load pattern for the
exercise catalog (ARCHITECTURE.md Section 4.1's precedent); this catalog does
not need Pinecone indexing given its small size (~48 entries) - direct
filtering is sufficient (SPEC.md Section 5).

The Pinecone recipe-corpus namespace (R5) is a completely separate,
optional, style/flavor-only retrieval path - see `meal_planner.py`'s
`_retrieve_style_passage`. Nothing in this module ever touches Pinecone/
Bedrock.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel

MEAL_TYPES = ("desayuno", "comida", "cena", "colacion")
CUISINES = ("mexicana", "japonesa_fusion", "general_simple", "mediterranea")

DEFAULT_CATALOG_PATH = Path(__file__).resolve().parents[1] / "config" / "catalogo_recetas_base.yaml"

# Goal.cuisine_preferences (contracts.py) is a free-text list of strings with
# no enum constraint (SPEC.md R1 deliberately leaves the exact vocabulary
# open, only requiring it "overlap with the cuisines actually covered by
# catalogo_recetas_base.yaml"). This alias table is the ai-engineer
# implementation detail that maps common English/casual synonyms onto the
# catalog's 4 canonical Spanish `cuisine` values, so a Goal expressed either
# in the catalog's own vocabulary (e.g. "mediterranea") or in plain English
# (e.g. "mediterranean") biases selection correctly without a
# backend-developer-side translation layer.
_CUISINE_ALIASES: dict[str, str] = {
    "mexican": "mexicana",
    "mexico": "mexicana",
    "mx": "mexicana",
    "japanese": "japonesa_fusion",
    "japan": "japonesa_fusion",
    "jp": "japonesa_fusion",
    "asian": "japonesa_fusion",
    "fusion": "japonesa_fusion",
    "mediterranean": "mediterranea",
    "mediterraneo": "mediterranea",
    "italian": "mediterranea",
    "greek": "mediterranea",
    "general": "general_simple",
    "simple": "general_simple",
    "basic": "general_simple",
    "american": "general_simple",
}


def normalize_cuisine_preference(preference: str) -> str | None:
    """Maps a free-text `Goal.cuisine_preferences` entry onto one of the
    catalog's 4 canonical `cuisine` values, or `None` if no reasonable match
    exists. Returning `None` for an unmatched preference is deliberate, not
    an error: R3 step 3a's "biased but not restricted" selection must never
    fail just because one of several requested cuisines isn't covered - it
    simply contributes no bias for that entry."""

    normalized = preference.strip().lower()
    if normalized in CUISINES:
        return normalized
    if normalized in _CUISINE_ALIASES:
        return _CUISINE_ALIASES[normalized]
    for cuisine in CUISINES:
        stem = cuisine.split("_")[0]
        if normalized in cuisine or stem in normalized:
            return cuisine
    return None


class MacrosReferencia(BaseModel):
    """Per-serving reference macro estimate for a catalog entry - the sole
    remaining nutrition-estimation surface in the whole pipeline as of
    SPEC.md Draft v8 (see AI_NOTES.md for the documented estimation method).
    These are reference values only; R3 step 3c produces the final,
    per-Goal-adjusted figures actually returned on `MealResult`."""

    calories: float
    protein_g: float
    carbs_g: float
    fat_g: float


class CatalogRecipe(BaseModel):
    nombre: str
    meal_type: str
    cuisine: str
    ingredientes_base: list[str]
    prep_basica: str
    macros_referencia: MacrosReferencia


@lru_cache(maxsize=4)
def _load_catalog_cached(path_str: str) -> tuple[CatalogRecipe, ...]:
    path = Path(path_str)
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    entries = raw.get("recetas", []) if raw else []
    return tuple(CatalogRecipe(**entry) for entry in entries)


def load_catalog(path: Path | None = None) -> list[CatalogRecipe]:
    """Loads the full recipe catalog (~48 entries). Cached by path so
    repeated per-slot calls within a single request don't re-parse the YAML."""

    resolved = path or DEFAULT_CATALOG_PATH
    return list(_load_catalog_cached(str(resolved)))


def _format_recipe_block(entry: CatalogRecipe) -> str:
    """Renders a single `CatalogRecipe` as a `- nombre: ...` YAML list-item
    block, one entry per `yaml.safe_dump` call so the result can be appended
    as plain text to the end of the file rather than round-tripped through a
    full parse+re-dump of the whole document - a full round-trip would strip
    every `##` documentation comment already in the file (the header block
    and the per-meal-type section markers), which is unacceptable for a file
    that's meant to stay hand-curated/readable."""

    dumped = yaml.safe_dump(entry.model_dump(), allow_unicode=True, sort_keys=False)
    lines = dumped.rstrip("\n").split("\n")
    # `safe_dump` renders top-level mapping keys unindented and list items
    # (e.g. under `ingredientes_base`) unindented too (PyYAML's default
    # block style doesn't indent sequences under their parent key) - so a
    # flat "+4 spaces" wouldn't line list items up under their key the way
    # the rest of the file does. Mapping keys get 4 spaces (matching every
    # other top-level `- nombre: ...` entry); list-item lines get 6 (4 base
    # + 2, matching `ingredientes_base`'s existing 6-space indent).
    indented = ["  - " + lines[0]]
    for line in lines[1:]:
        indented.append(("      " if line.startswith("- ") else "    ") + line)
    return "\n".join(indented)


def append_recipes(entries: list[CatalogRecipe], path: Path | None = None) -> None:
    """Appends `entries` to the on-disk YAML catalog as plain text (see
    `_format_recipe_block` for why this avoids a full parse+re-dump), then
    invalidates `load_catalog`'s cache so the next call sees the new entries.
    Used by `recipe_catalog_expander.py` (the LLM-assisted catalog-growth
    mechanism) - never called mid-request by `meal_planner.py` itself, only
    by the dedicated "add recipes" flow."""

    resolved = path or DEFAULT_CATALOG_PATH
    blocks = "\n".join(f"\n{_format_recipe_block(entry)}" for entry in entries)
    with resolved.open("a", encoding="utf-8") as f:
        f.write(blocks + "\n")
    _load_catalog_cached.cache_clear()


class RecipeNotFoundError(ValueError):
    """Raised by `replace_recipe_block` when `nombre` doesn't match any
    existing entry - callers (`recipe_catalog_expander.py`'s tuning flow)
    should treat this as a per-recipe failure, not abort a whole batch."""


def _find_recipe_block_bounds(lines: list[str], nombre: str) -> tuple[int, int] | None:
    """Locates the `[start, end)` line range of the `- nombre: ...` block for
    `nombre` inside `lines` (the whole file, split on "\\n"). `end` is the
    index of whatever comes right after this entry - the next `- nombre:`
    entry, the next `##`-commented section header, or `len(lines)` at EOF -
    so a comment block marking the *next* meal_type section (see the file's
    `## DESAYUNO`/`## COMIDA`/... markers) is never swallowed into the
    replaced range along with the entry that happens to precede it. Returns
    `None` if `nombre` isn't found."""

    start_pattern = re.compile(r'^ {2}- nombre:\s*"?' + re.escape(nombre) + r'"?\s*$')
    boundary_pattern = re.compile(r"^ {2}(- nombre:|#)")

    start_idx = next((i for i, line in enumerate(lines) if start_pattern.match(line)), None)
    if start_idx is None:
        return None
    end_idx = next(
        (i for i in range(start_idx + 1, len(lines)) if boundary_pattern.match(lines[i])),
        len(lines),
    )
    return start_idx, end_idx


def replace_recipe_block(nombre: str, new_entry: CatalogRecipe, path: Path | None = None) -> None:
    """Surgically replaces the on-disk YAML block for the existing entry
    named `nombre` with `new_entry`, in place - unlike `append_recipes`, this
    edits an existing entry rather than adding a new one (used by the
    catalog-tuning flow in `recipe_catalog_expander.py`, e.g. "make this
    recipe's prep boiled instead of fried"). Uses the same text-surgery
    approach as `append_recipes` (never a full parse+re-dump) so every other
    entry and every `##` documentation comment in the file is left untouched.
    Raises `RecipeNotFoundError` if `nombre` doesn't match any existing entry.
    """

    resolved = path or DEFAULT_CATALOG_PATH
    text = resolved.read_text(encoding="utf-8")
    lines = text.split("\n")

    bounds = _find_recipe_block_bounds(lines, nombre)
    if bounds is None:
        raise RecipeNotFoundError(f"no catalog entry named {nombre!r} found in {resolved}")
    start_idx, end_idx = bounds

    new_block_lines = _format_recipe_block(new_entry).split("\n")
    if end_idx < len(lines):
        # Not the last entry in the file - preserve the single blank-line
        # separator before whatever follows (next entry or section comment).
        new_block_lines.append("")
    lines[start_idx:end_idx] = new_block_lines

    resolved.write_text("\n".join(lines), encoding="utf-8")
    _load_catalog_cached.cache_clear()


def filter_catalog(
    catalog: list[CatalogRecipe],
    meal_type: str,
    cuisine: str | None = None,
) -> list[CatalogRecipe]:
    return [r for r in catalog if r.meal_type == meal_type and (cuisine is None or r.cuisine == cuisine)]


class RecipeCatalogExhaustedError(ValueError):
    """Raised only if the catalog has zero entries at all for a required
    `meal_type` (across every cuisine) - should not happen given the
    documented ~48-entry / 3-per-combination minimum (SPEC.md Section 2 /
    AC22). This is the one case R3 must still fail loudly for (SPEC.md R3
    step 3b explicitly says catalog exhaustion should not be papered over by
    falling back to Pinecone/R5, which never supplies recipe identity)."""


def select_recipe(
    catalog: list[CatalogRecipe],
    meal_type: str,
    preferred_cuisine: str | None,
    pick_index: int,
) -> CatalogRecipe:
    """R3 step 3a: the exclusive recipe-selection mechanism - no Pinecone/RAG
    involved. Biases toward `preferred_cuisine` (already normalized via
    `normalize_cuisine_preference`) without restricting to it exclusively: if
    the preferred-cuisine pool is empty for this `meal_type` (should not
    happen given the catalog's coverage guarantee), falls back to the full
    meal_type pool across all cuisines rather than raising - only a
    completely empty `meal_type` pool (zero entries in any cuisine) is a hard
    failure (`RecipeCatalogExhaustedError`). `pick_index` (derived from day
    index by the caller) round-robins across the chosen pool so a multi-day
    plan draws from more than one entry when several exist, while explicitly
    still allowing repeats (SPEC.md R3 step 5 / AC10.5) when the pool is
    small or `pick_index` wraps around."""

    pool = filter_catalog(catalog, meal_type, cuisine=preferred_cuisine) if preferred_cuisine else []
    if not pool:
        pool = filter_catalog(catalog, meal_type)
    if not pool:
        raise RecipeCatalogExhaustedError(
            f"catalogo_recetas_base.yaml has zero entries for meal_type={meal_type!r} - "
            "this should not happen given the documented ~48-entry minimum (SPEC.md Section 2)."
        )
    return pool[pick_index % len(pool)]
