# AI_NOTES — ai-engineer's implementation notes (R2, R3, R5)

This documents the decisions the task asked to be recorded so they don't need
to be re-derived later. Written against SPEC.md v6 / ARCHITECTURE.md.

## Ownership / files

- `src/agentic_training_app/ai/settings.py` — ai-engineer's own
  pydantic-settings class (`AISettings`, env prefix `AI_`), separate from
  backend-developer's `config/settings.py`.
- `src/agentic_training_app/ai/catalog.py` — loads/queries
  `catalogo_ejercicios.yaml` directly (ARCHITECTURE.md Section 4.1 explicitly
  allows this); owns the ordinal `EQUIPMENT_ORDER`/`LEVEL_ORDER` comparison
  logic used by both R2's validation step and its tests.
- `src/agentic_training_app/ai/nutrition.py` — pure-Python Mifflin-St Jeor +
  protein formula (R3 steps 1-2). No network calls; the module the "pure
  formula" unit tests target.
- `src/agentic_training_app/ai/llm.py` — thin `ChatBedrock` wrapper +
  `call_llm_json` (invokes, strips markdown fences, `json.loads`s, raises
  `LLMOutputParseError` on failure — never silently returns malformed data).
- `src/agentic_training_app/ai/embeddings.py` — `BedrockEmbeddings` wrapper
  (Titan v2, 1024-dim), shared by R3 (query embedding) and R5 (document
  embedding) so both sides always use the same model/dimension.
- `src/agentic_training_app/ai/pinecone_store.py` — Pinecone client/index
  helpers: recipe-flavored (`upsert_recipe_vector`, `query_recipes`) plus
  namespace-agnostic (`upsert_vector`, `query_vectors`), shared by R3, R5 and
  the training-science pipeline.
- `src/agentic_training_app/ai/workout_agent.py` — R2's LangGraph agent.
  `run_workout_agent(goal) -> WorkoutPlanResult`. Reads the evidence corpus
  (below) to back reps/rest.
- `src/agentic_training_app/ai/training_evidence.py` — loads/queries the
  curated training-science evidence corpus (`config/evidencia_entrenamiento.
  yaml`) by direct YAML filter (same precedent as `catalog.py`/
  `recipe_catalog.py`); consumed by R2's `assign_sets_reps`.
- `src/agentic_training_app/ai/evidence_builder.py` — mines the ingested
  `training-science` Pinecone corpus to generate candidate evidence cards
  (`evidencia_entrenamiento.candidato.yaml`), attaching citations from
  document metadata in code. Run via
  `uv run python -m agentic_training_app.ai.evidence_builder`.
- `src/agentic_training_app/ai/recipe_catalog.py` — loads/queries
  `catalogo_recetas_base.yaml` directly (same precedent as `catalog.py` for
  the exercise catalog); owns the cuisine-alias normalization and the
  exclusive recipe-selection logic (R3 step 3a).
- `src/agentic_training_app/ai/meal_planner.py` — R3's catalog-driven
  generation flow (Draft v8 - see the rewritten "R3" section below; this
  superseded a pure-RAG design documented against Draft v6).
  `generate_meal_plan(goal) -> MealPlanResult`.
- `src/agentic_training_app/ingestion/ingest_cookbooks.py` — R5's standalone
  ingestion pipeline. Run via
  `uv run python -m agentic_training_app.ingestion.ingest_cookbooks`.
- `src/agentic_training_app/ingestion/ingest_training_science.py` — standalone
  pipeline ingesting training-science PDFs (`data/training_science/`) into the
  Pinecone `training-science` namespace; feeds `evidence_builder.py`. Run via
  `uv run python -m agentic_training_app.ingestion.ingest_training_science`.
- `data/cookbooks/` — input PDFs for R5 (see R5 section below).
- `data/training_science/` — input PDFs (+ optional `<paper>.pdf.meta.yaml`
  citation sidecars) for the R2 evidence corpus.

## R2 — WorkoutPlan (agentic, LangGraph)

**Why agentic, not RAG/direct-context:** decided in SPEC.md, not
reconsidered — chosen for future week-over-week progression extensibility,
even though that's out of scope for this MVP.

**Graph structure** (`workout_agent.py`, `build_graph`):

```
propose_split -> assign_exercises -> assign_sets_reps -> validate_and_finalize -> END
```

Each of the first three nodes makes exactly one Bedrock call (`ChatBedrock`,
via `call_llm_json`) and is followed **inline, in the same node**, by a
deterministic code-level repair pass — not another LLM retry loop. This
guarantees termination: even a completely garbage/unparseable LLM response at
every step still produces a fully valid plan (see
`test_fully_garbage_llm_still_produces_valid_plan`). `validate_and_finalize`
is the required R2-step-4 code-level validation: it re-checks catalog
membership + the equipment/experience ordinal constraint + non-empty days +
non-null sets/reps/rest across the *entire* final plan, and raises
`WorkoutGenerationError` (never returns invalid data) if — despite the
per-node repairs — something still doesn't hold. In practice this should never
fire; it's the explicit "fail loudly, don't fabricate" backstop.

1. **`propose_split`** — LLM proposes a muscle-group split across
   `days_per_week_available` days, constrained to only the muscle groups that
   have *at least one* catalog exercise satisfying the Goal's
   equipment/experience level (`_available_muscle_groups`). **Important
   catalog characteristic discovered while building this**: both
   `pantorrillas` (calves) exercises require `gym_basico`+ — a `casa`-equipment
   Goal has **zero** valid calf exercises, and `hombros` (shoulders) has zero
   valid exercises for `casa`+`principiante` specifically. These groups are
   excluded from the split entirely for such Goals (not a bug — a real
   catalog data characteristic, covered by
   `test_casa_equipment_has_no_pantorrillas_exercises`). If the LLM output is
   unparseable or invents a muscle group, `_default_split` (deterministic
   round-robin over available groups) is used instead: full-body every day if
   `days <= 2` (spec explicitly permits identical days at 1-2 days/week),
   otherwise a rotating subset per day.

2. **`assign_exercises`** — LLM picks specific exercises per day, but is only
   ever shown the *pre-filtered, per-muscle-group candidate list* (already
   equipment/level-restricted) so any exercise it invents or picks outside
   that list is detectable. Repair: any invalid pick (hallucinated name, wrong
   group) is replaced with a real candidate for that slot's muscle group,
   preferring one not already used that day; the day's exercise count is
   always padded/truncated to exactly `exercises_per_day` (see mapping below).

3. **`assign_sets_reps`** — LLM assigns sets/reps/rest/notes per exercise,
   given a `goal_type`-specific baseline scheme (below) as instruction.
   Repair: any missing/invalid sets/reps/rest field falls back to that
   goal_type's baseline scheme value.

4. **`validate_and_finalize`** — pure code, no LLM. Checks: `days_count`
   equals `Goal.days_per_week_available`; every day 1..N is non-empty; every
   `exercise_nombre` exists in the full (unfiltered) catalog; every exercise
   satisfies `equipo_minimo <= equipment_available` AND
   `nivel_minimo <= experience_level`; every entry has sets>0, non-empty reps,
   rest_seconds>0. Raises `WorkoutGenerationError` on any failure.

### Session-duration -> exercise-count mapping (SPEC.md R2/AC7, locked here)

```python
EXERCISES_PER_DAY_BY_DURATION = {30: 4, 60: 6, 90: 8, 120: 10}
```

Rationale: roughly 10-15 minutes per exercise once warm-up set(s), working
sets at typical rep ranges, and inter-set rest are accounted for; each
additional 30 minutes of session time buys ~2 more exercise slots. Verified
monotonic and non-trivial via `test_session_duration_changes_exercise_count`
(30 min -> 4 exercises, 120 min -> 10 exercises, same Goal otherwise).

### Sets/reps/rest scheme per `goal_type` (SPEC.md R2 step 3)

```python
GOAL_TYPE_SCHEME = {
    "lose_weight":    {"sets": 3, "reps": "12-15", "rest_seconds": 45},  # higher-rep, shorter rest
    "gain_muscle":    {"sets": 4, "reps": "6-10",  "rest_seconds": 90},  # progressive-overload framing
    "recomposition":  {"sets": 3, "reps": "8-12",  "rest_seconds": 60},  # hybrid
}
```
This is the **prior and the deterministic repair fallback**. As of the
evidence-integration work (below) it is no longer the sole source of
reps/rest: a matching evidence card may override reps/rest within
physiological bounds. When no card matches (or the corpus is absent) this
scheme is used verbatim, exactly as before. `sets` is never evidence-driven
(the corpus carries rep-range/rest recommendations, not per-exercise set
counts).

### Evidence-backed programming (reps/rest + weekly split) — curated corpus + KB-first pipeline

**Goal:** back R2's rep ranges, rest (and, in a later phase, the weekly split)
with up-to-date scientific evidence and visible citations, WITHOUT changing
which exercises are used (those stay bound to `catalogo_ejercicios.yaml`). User
decisions that shaped this: knowledge comes from **curated evidence cards**
(not live web / raw-paper RAG at request time); evidence **adjusts within
bounds** rather than fully replacing the locked scheme; the corpus is built
**KB-first** (ingest real documents, then generate the cards from them).

**What R2 consumes at generation time** (`training_evidence.py`,
`config/evidencia_entrenamiento.yaml`): a small curated YAML of cards, each
with a `dimension` (`reps_rest` | `split`), applicability (`goal_types`,
`niveles`), a plain-language `afirmacion`, structured `parametros`
(`reps_min`/`reps_max`/`rest_seconds`), and a `cita`. Loaded + filtered by
**direct YAML filter** (no Pinecone) — same reasoning as the recipe/exercise
catalogs (small, curated). `select_evidence(dimension, goal_type, nivel)`
returns matches in corpus order; the **first match is the primary** (its params
override the scheme), the rest are additional backing.

`assign_sets_reps` (`workout_agent.py`): builds an *effective scheme* =
`GOAL_TYPE_SCHEME` with reps/rest overridden by the primary card (rest clamped
to `[REST_MIN_SECONDS, REST_MAX_SECONDS]`); passes both the effective scheme
AND the primary card's `afirmacion` to the LLM; then clamps every field to
physiological bounds (`REST_MIN/MAX`, `SETS_MIN/MAX`) and falls back to the
effective scheme for anything missing. This is the "adjust within bounds"
guarantee: neither a mis-authored card nor a wild LLM value can reach the user.
Matched cards surface as `WorkoutPlanResult.evidence_sources`
(`EvidenceCitation`, persisted as a JSON column on `WorkoutPlan`, exposed on
`WorkoutPlanRead`), plus a compact `[Ref: Author Year]` tag appended to each
exercise's `notes`. Best-effort: empty corpus / no match → pre-evidence
behavior, `evidence_sources=[]`.

**KB-first corpus generation** (the pipeline that PRODUCES the cards, so their
citations are grounded in real ingested documents, never LLM memory):

1. `ingestion/ingest_training_science.py` (mirrors R5's `ingest_cookbooks`):
   PDFs in `data/training_science/` → text → chunks → per-document **citation**
   (from a `<paper>.pdf.meta.yaml` sidecar verbatim, `citation_verified=True`;
   else best-effort LLM extraction flagged `citation_verified=False`) → per
   chunk the LLM extracts `reps_rest`/`split` statements → embed → upsert into
   the Pinecone **`training-science`** namespace (same index as the recipe
   corpus, isolated by namespace), idempotent by statement identity.
2. `ai/evidence_builder.py`: per (dimension, goal_type) retrieves statements
   from the KB and the LLM synthesizes candidate cards. **Citation integrity is
   enforced in code, not by prompt:** the LLM only returns which retrieved
   statement (`source_index`) each card is based on plus the claim/params; the
   `cita` is attached from that statement's Pinecone metadata, and a card
   referencing a non-existent statement is dropped. Writes
   `evidencia_entrenamiento.candidato.yaml` for human review (esp.
   `citation_verified: false` cards); a human promotes it to the live file.

**Interim state:** the current `evidencia_entrenamiento.yaml` is a PROVISIONAL,
LLM-drafted-from-memory placeholder (its header says so) that keeps R2
functional until the pipeline is run against real PDFs. Its citations are NOT
yet grounded in ingested documents and must be treated as unverified.

**Phase 2 (`split` dimension) — done.** `split` cards (chiefly the ~2x/week
per-muscle frequency finding) were generated from the KB and promoted to
`evidencia_entrenamiento.yaml`. `propose_split` now retrieves them
(`select_evidence("split", goal_type, nivel)`), injects their `afirmacion`s
into the LLM prompt as distribution guidance, and accumulates their citations.
`split` cards carry no reps/rest params (empty `parametros`) - they inform the
day→group mapping qualitatively; `_default_split` remains the deterministic
fallback, so an empty corpus / failed LLM behaves exactly as before.

Citation accumulation across nodes: `propose_split` (split) then
`assign_sets_reps` (reps_rest) both call `_add_citations`, which dedupes by
card id onto `state["evidence_citations"]`; `validate_and_finalize` surfaces
the accumulated list as `WorkoutPlanResult.evidence_sources`. A plan therefore
cites both its split and its rep/rest evidence. A possible future refinement is
a structured `frecuencia_semanal` param on split cards to bias `_default_split`
directly (today the frequency guidance is prompt-only).

## R3 — Meal/diet plan (catalog-driven generation, Draft v8 — supersedes the
## earlier pure-RAG design)

**This section was rewritten for SPEC.md Draft v8.** The original
implementation (documented against Draft v6) treated the Pinecone
recipe-corpus namespace (R5) as the sole recipe source: retrieve a recipe by
embedding similarity, then deterministically scale its macros. As of Draft
v7/v8, that role flipped: `catalogo_recetas_base.yaml` (a new hand-curated
catalog, analogous to `catalogo_ejercicios.yaml`) is now the **exclusive**
source of which dish is served, and R5's ingested PDF corpus is demoted to
optional, style/flavor-only inspiration for how the LLM writes the
adaptation — never for selection, never for nutrition (AC19/AC23). Below is
the current design.

**Why still not an agent:** step 3a (catalog filtering) and steps 1-2
(Mifflin-St Jeor math) remain deterministic/direct-lookup, not multi-step
reasoning. Step 3c does add one Bedrock chat call *per meal slot* (a new
generative step Draft v6 didn't have), but it's a single, independent
call per slot with a deterministic repair fallback — not branching/looping
logic that would justify LangGraph. Still the simplest approach that fits.

**Formula** (`nutrition.py`, steps 1-2 — unchanged, fully locked per spec):
- BMR: Mifflin-St Jeor (`10*w + 6.25*h - 5*age +5` male / `-161` female).
- TDEE: BMR × activity multiplier (`sedentary`=1.2, `light`=1.375,
  `moderate`=1.55, `active`=1.725, `very_active`=1.9).
- `computed_target_kcal`: TDEE × `{lose_weight: 0.80, gain_muscle: 1.10,
  recomposition: 0.90}[goal_type]`.
- `computed_protein_target_g` / `target_protein_g_per_day`: `2.0 *
  current_weight_kg`, identical across all three `goal_type` values.

### Step 3a — catalog-driven recipe *selection* (`recipe_catalog.py`)

`catalogo_recetas_base.yaml` has exactly 48 entries: 3 per `meal_type`
(desayuno/comida/cena/colacion) × `cuisine` (mexicana/japonesa_fusion/
general_simple/mediterranea) combination — the documented SPEC.md Section 2
minimum, verified by `test_recipe_catalog_has_minimum_coverage_per_combination`.
Loaded directly from YAML (`load_catalog`, `lru_cache`d by path), same
precedent as the exercise catalog — no Pinecone indexing, the catalog is too
small to need it (SPEC.md Section 5).

**`macros_referencia` estimation method** (documented per SPEC.md Section 5's
explicit requirement — this is now the *only* nutrition-estimation surface in
the entire pipeline, since R5's own estimation step was removed in Draft v8):
manual estimation (LLM-assisted for the initial draft, reviewed/finalized by
ai-engineer — same curation process as the exercise catalog), reasoning over
each dish's dominant protein/carb/fat ingredients using standard kcal/g
equivalences (~4 kcal/g protein and carbohydrate, ~9 kcal/g fat) and
cross-checked against typical reference ranges for similar dishes (e.g. a
protein+starch+vegetable "comida" plate: ~450-600 kcal/serving; a light
"colacion": ~120-220 kcal/serving), rounded to the nearest 5. This is a
documented heuristic, not a lab measurement, DB lookup, or LLM-at-runtime
call — it lives statically in the YAML file, reviewed once at catalog
authoring time, not re-estimated per request.

**Cuisine bias, not restriction** (`normalize_cuisine_preference`,
`_day_cuisine_assignment`, `select_recipe`): `Goal.cuisine_preferences` is a
free-text list with no enum constraint in `contracts.py` (e.g. `"mexican"`),
while the catalog's own `cuisine` vocabulary is Spanish
(`mexicana`/`japonesa_fusion`/`general_simple`/`mediterranea`).
`normalize_cuisine_preference` maps common English/casual synonyms (and the
catalog's own values, verbatim) onto that vocabulary via a small alias
table + a substring-stem fallback; an unmatched preference returns `None`
(contributes no bias) rather than erroring. Per-day cuisine bias is still a
structural round-robin over the Goal's *normalized* preferences
(`day_cuisine[d] = prefs[(d-1) % len(prefs)]`), guaranteeing AC10's
cross-cuisine diversity when `meal_days > 1` and multiple cuisines are
requested. Within a slot, `select_recipe(catalog, meal_type, biased_cuisine,
pick_index=day-1)` filters to `(meal_type, biased_cuisine)` first; if that
pool is empty (should not happen given the ~48-entry minimum) it falls back
to the full `meal_type` pool across all cuisines — this is the "biased but
not restricted" behavior SPEC.md R3 step 3a calls for. Only a `meal_type`
with literally zero entries in *any* cuisine raises
(`RecipeCatalogExhaustedError`, surfaced as `MealPlanGenerationError`) — not
expected to ever fire against the real catalog.

### Step 3b — optional style/flavor retrieval from R5's Pinecone corpus (`_retrieve_style_passage`)

Separate, purely additive step: for the cuisine of the catalog entry already
selected in 3a, optionally query the Pinecone `recipe-corpus` namespace
(`top_k=2`) for a stylistic passage, and pass only its `name`/
`ingredients_summary` into the generation prompt (3c) as flavor/seasoning
inspiration. **Deliberately never reads any nutrition-looking metadata off
the match** — even if a stale `base_kcal`/`base_protein_g` field is present
on an old ingested vector, it is never touched (AC23,
`test_style_retrieval_populates_optional_pinecone_reference_but_never_overrides_selection_or_macros`
asserts this explicitly with deliberately-bogus `9999` values on the fake
match). Any failure (unreachable Pinecone, missing API key, zero hits) is
caught and logged, returning `None` — style retrieval is optional enrichment,
never a hard dependency (`_resolve_style_clients`,
`test_style_retrieval_failure_does_not_break_generation`). This is the
functional replacement for the old `RecipeCorpusEmptyError`-raising
behavior: as of Draft v8, an empty/unreachable recipe corpus no longer fails
meal plan generation at all. Per the diagnostic-first convention, pre-any-
processing hit ids are still logged at INFO before any further handling.

### Step 3c — LLM generation/adaptation per meal slot (`_generate_meal`)

One Bedrock chat call per slot (`bedrock_chat_model_id`, shared with R2/R5):
given the catalog entry's `ingredientes_base`/`prep_basica`/
`macros_referencia` and, optionally, the style passage's name/ingredients
text, the LLM is asked to return a JSON object with concrete `ingredients`
(quantities added), `prep_text`, and `calories`/`protein_g`/`carbs_g`/`fat_g`
scaled toward that slot's caloric/protein target. **Followed inline by a
deterministic repair pass, never another LLM retry loop** — same
"guarantee termination" pattern `workout_agent.py` uses for R2:
- `_validate_llm_adaptation` requires a non-empty `ingredients` list, a
  non-empty `prep_text`, and four parseable, positive-calorie macro floats;
  anything else (unparseable JSON, missing fields, garbage strings) is
  treated as invalid.
- On invalid/missing output, `_deterministic_adaptation` scales the
  catalog's own `macros_referencia` by `slot_target_kcal / base_kcal` — the
  exact same "scale a reference recipe's macros by a ratio, don't
  hallucinate" arithmetic the old pure-RAG design used, now applied as a
  *fallback* rather than the primary path
  (`test_garbage_llm_output_falls_back_to_deterministic_scaling_toward_target`).

Every `MealResult` sets `recipe_catalog_nombre` to the step-3a catalog
entry's `nombre` and `is_generated=True` unconditionally (AC19); `pinecone_id`/
`source_cookbook` are populated only when a style passage was actually used
(`None` otherwise —
`test_meals_without_style_retrieval_have_no_pinecone_reference`).
`nutrition_source` is always `"catalog_reference_estimate"` (never
`"llm_estimated"` from R5 — that value belonged to the now-removed R5
nutrition step).

### Step 3d — slots per day, `wants_snack` (AC21)

`MEAL_SLOTS_NO_SNACK` (desayuno 25% / comida 35% / cena 40% of
`computed_target_kcal`) vs. `MEAL_SLOTS_WITH_SNACK` (desayuno 22.5% / comida
31.5% / cena 36% / colacion 10%) — the snack variant is each non-snack weight
scaled by 0.9 with the freed 10% given to `colacion`, so the four weights
still sum to exactly 1.0. `Goal.wants_snack` selects between them for
*every* day of the plan (never inferred from `cuisine_preferences` or
anything else, per SPEC.md's explicit warning). The same per-slot weight is
applied to both the caloric and protein target (`slot_target_kcal`/
`slot_target_protein_g`), so the colación slot's macros genuinely count
toward the day's AC8/AC9 tolerance checks rather than being treated as free.

**Repeats are never suppressed** — `select_recipe`'s `pick_index=day-1`
round-robins across a cuisine/meal_type pool but wraps around (modulo) when
`meal_days` exceeds the pool size, so a single-cuisine multi-day request
legitimately reuses catalog entries; this is explicitly acceptable, not a
defect (SPEC.md R3 step 5 / AC10.5,
`test_repeats_within_plan_are_not_suppressed`).

### Step 6 (Draft v9, RETIRED — historical record only) — day-aware sequential generation + aggregate portion-balance guardrail

**This mechanism was implemented, tested against real Bedrock output, and
retired as of SPEC.md Draft v10** after a concrete, reproducible failure mode
(see SPEC.md R3 step 6a): a well-quantified, legitimately lighter "tacos de
pescado" meal was rejected three times in a row purely because its aggregate
grams-per-caloric-weight ratio didn't match that day's running average
(itself skewed by an earlier, denser meal), and after three rejections fell
through to the deterministic, quantity-less fallback — recreating, via the
very mechanism meant to fix portion imbalance, the "meal with no quantities"
defect that had already been fixed separately. Sequential, day-aware
generation (`day_context`, reset per day) plus the ±35%
(`PORTION_BALANCE_TOLERANCE`) aggregate-ratio guardrail (`_slot_portion_ratio`,
`_portion_ratio_out_of_band`) are **removed from `meal_planner.py` entirely**
— not tuned, not widened. Independent/parallel per-slot generation (Draft
v8's model) is restored; see the Draft v10 section directly below for what
replaced it.

### Step 6b (Draft v10, CURRENT) — independent per-slot generation + post-hoc, per-day LLM-judge

**Generation is independent per slot again**, exactly as under Draft v8:
`_generate_meal` no longer takes `day_context`/`slot_weight`, and
`_build_generation_prompt` no longer renders any same-day context — no
slot's generation call sees any other same-day slot's output. `generate_meal_plan`'s
per-day loop simply collects that day's `MealResult`s into `day_meals` as
they're generated (still a sequential Python `for`-loop, since real
parallelization via threads/async was explicitly not required by SPEC.md —
only the *data dependency* between same-day slots needed to disappear).

**The per-slot corrective-retry loop (`MAX_CORRECTIVE_RETRIES = 2`,
`_detect_adaptation_problems`/`_build_retry_feedback`/`_has_adaptation_problem`)
is unchanged in substance** — it still catches invalid/unparseable JSON,
English/imperial-unit language violations, and missing per-ingredient
quantities (`_ingredients_missing_quantities`), exactly as before. Only the
retired `portion_bad` check/parameter was removed from these three helpers;
the other three checks were a separate, correct fix from an earlier session
and are untouched.

**New: `_judge_and_balance_day(llm, day_meals, slot_weights=None)`.** Called
once per day, after all of that day's slots have been independently
generated (AC26'/AC30' — strictly per-day, never cross-day):

- Runs exactly `MAX_JUDGE_ROUNDS = 2` review-and-correct rounds (AC28' — a
  hard cap, not a "stop early if nothing to fix" heuristic, so behavior is
  simple and predictable to test). Each round calls `_build_judge_prompt`
  (describes every meal's slot/name/caloric weight/ingredients-with-
  quantities/calories/protein, in Spanish) and parses an `{"edits": [...]}`
  response via the same `call_llm_json`/`LLMOutputParseError` pattern used
  elsewhere; a malformed/non-JSON response or a missing/non-list `edits` key
  is simply treated as "no edits this round" (never raises).
- **AC27' (light edits only, never a recipe rewrite):** the judge's edit
  schema only has `slot`/`ingredients`/`calories`/`protein_g`/`carbs_g`/
  `fat_g` — there is no `name`/`prep_text`/`recipe_catalog_nombre` field for
  the judge to even attempt to change; `_apply_judge_edit` only ever
  overwrites `ingredients_summary`/`adapted_kcal`/`adapted_protein_g`/
  `adapted_carbs_g`/`adapted_fat_g` on a `model_copy` of the existing
  `MealResult`, leaving every identity/traceability field (AC19) untouched.
- **AC29' critical safety net, the load-bearing piece of this task:**
  `_validate_judge_edit` is the single gate a proposed edit must pass to be
  applied at all — structurally well-formed AND (reusing
  `_ingredients_missing_quantities`, unchanged) its ingredients carry valid,
  parseable quantities. An edit failing either check is discarded outright;
  the meal simply keeps whatever its last known-valid version was (the
  original R3 step 3c output, or an earlier round's already-accepted valid
  edit) — there is no path in this code by which an edit lacking quantities
  can ever replace a quantified meal, because such an edit is never even
  constructed as a candidate for `_apply_judge_edit` in the first place. The
  existing `_deterministic_adaptation` quantity-less fallback is untouched
  and still only ever produced by `_generate_meal` itself, never introduced
  by the judge pass.
- **Traceability (AC31'):** no schema change to `contracts.py` — same
  convention as before, `adaptation_notes` (free text) gets a suffix per meal
  recording that the judge pass ran, `MAX_JUDGE_ROUNDS`, how many edits were
  actually accepted for that specific meal (0/1/2), and, if it ever happened,
  that the AC29' safety net discarded an invalid edit for that meal.

**Latency, accepted tradeoff (SPEC.md Section 5):** this reopens same-day
slot parallelization as a future mitigation for R3's per-slot latency risk
(no longer foreclosed by Draft v9's sequential requirement), at the cost of
one bounded, 2-round judge pass per day — a materially smaller, per-day (not
per-slot) latency addition than Draft v9's per-slot corrective-retry
mechanism.

New/updated tests in `tests/test_meal_planner.py`: the retired Draft v9
day-aware/portion-ratio tests (first-slot exemption, out-of-band-triggers-
retry, still-out-of-band-falls-back, no-cross-day-leakage) were removed
along with the mechanism they tested. New white-box tests call
`_judge_and_balance_day` directly with a mocked `llm`, covering: no edits
proposed (meals unchanged), a valid edit accepted in round 1, an invalid/
quantity-less edit discarded with the safety net reflected in
`adaptation_notes`, both rounds producing accepted edits applied in order,
and never more than `MAX_JUDGE_ROUNDS` (2) LLM calls per day for the judge.

### Portion-realism fix — single-sitting portion ceiling + protein distribution

**Problem observed in real Bedrock runs:** some slots prescribed an
unrealistic single-sitting portion — the reported case was ~400g of chicken
breast in one meal. Root cause is a *chain*, not a single bug:

1. Daily protein is a locked 2.0 g/kg (R3 step 2 / AC9) — 184g/day for a 92kg
   person; this target is **not** changed by this fix.
2. With `wants_snack=false` there are only 3 slots and `cena` carries 40% of
   the day (`MEAL_SLOTS_NO_SNACK`), so `cena` alone must supply ~74g protein.
3. Many catalog entries are mono-protein ("Pechuga de pollo con…"), so the
   per-slot generation LLM, told to hit that protein figure, scaled the *one*
   protein ingredient to ~240–320g cooked (≈400g raw). The grams were
   arithmetically "correct" for the target — the defect is concentrating too
   much protein into one mono-ingredient portion, not the math.

**Fix — two coordinated halves (a deterministic safety net + LLM judgment),
deliberately *not* touching the locked daily targets or the slot weights:**

- **B (generation, proactive):** `_build_generation_prompt` now instructs the
  model to keep any single solid ingredient at or below
  `MAX_REALISTIC_SINGLE_INGREDIENT_G` (350g) per portion and, when a slot's
  protein target is high, to **distribute protein across ≥2 realistic sources**
  (e.g. main protein + legume + low-fat dairy/egg) rather than balloon one
  ingredient — explicitly allowing a slot to land slightly under its protein
  target rather than prescribe an uneatable portion.
- **B (generation, deterministic net):** `_ingredients_have_unrealistic_portion`
  (grams-only via `_INGREDIENT_GRAMS_RE`; `ml` liquids exempt) is a new problem
  in `_detect_adaptation_problems` (`portion_unrealistic`), reusing the existing
  bounded corrective-retry loop and `_build_retry_feedback`. If the model still
  emits a >350g solid after `MAX_CORRECTIVE_RETRIES`, the existing
  `_deterministic_adaptation` fallback takes over — and that fallback carries
  **no gram quantities at all**, so an egregious >350g single portion can never
  reach the user. 350 is a tunable ceiling chosen to sit just under the reported
  400g complaint while staying above any realistic single solid portion; it only
  catches the *egregious* cases.
- **A (per-day judge):** `_build_judge_prompt` gains a second mandate alongside
  its existing cross-meal proportion balancing — flag a single ingredient with
  an unrealistic single-sitting portion and reduce it to a realistic size
  (accepting slightly-under-target protein for that meal). This handles the
  fuzzy 250–350g gray zone the code net deliberately leaves alone, since only
  the LLM has the context to tell 350g of chicken (absurd) from 350g of mixed
  vegetables (fine). The judge stays quantity-only (AC27'); it trims the
  offending portion rather than adding a new source (that composition decision
  lives in generation).

**Division of labor:** generation *composes* realistically (can add a second
protein source); the judge *trims* (quantity-only). The deterministic net is
the hard guarantee against the egregious class; the judge is best-effort polish
for the gray zone. Verified against real Bedrock with the exact 92kg / 3-slot /
no-snack case: the worst single portion across a 2-day plan dropped to 200g (a
vegetable), no protein source exceeded 150g, and the 74g-protein `cena`
distributed across fish + Greek yogurt instead of ~320g of one chicken breast.

New tests in `tests/test_meal_planner.py`: `_ingredients_have_unrealistic_portion`
(large solid flagged, sub-ceiling ok, large `ml` liquid ignored, strict
boundary), `_detect_adaptation_problems` flags `portion_unrealistic`, a giant
single portion triggers exactly one corrective retry that then accepts a
distributed-protein response, and a persistently-giant portion falls back to
the (quantity-less, therefore never-unrealistic) deterministic adaptation.

## R5 — Cookbook ingestion pipeline

Standalone script, never imported by the FastAPI app (AC20). Run with:

```
uv run python -m agentic_training_app.ingestion.ingest_cookbooks
```

**Current state:** `data/cookbooks/` exists but is empty (no PDFs have been
sourced yet at the time of this work) — running the command above logs
`"... contains no .pdf files - nothing to ingest."` and exits 0, cleanly, per
the task's explicit instruction to handle this gracefully. **This means R3
(`generate_meal_plan`) will raise `RecipeCorpusEmptyError` against a real
Pinecone index until real cookbook PDFs are dropped in and this pipeline is
run at least once** — this is expected, not a bug, and is worth
backend-developer/QA knowing about before end-to-end testing against real
AWS/Pinecone credentials.

**Steps:**
1. `extract_text_from_pdf` — pypdf, page-by-page, text-selectable only (no
   OCR, per SPEC.md's explicit out-of-scope note; an image-only PDF logs a
   warning and is skipped rather than crashing).
2. Raw text is split into ~6000-char chunks with 300-char overlap
   (`_chunk_text`) before segmentation, since a whole cookbook is far larger
   than one reasonable LLM context turn; the overlap exists so a recipe that
   would otherwise be cut exactly at a chunk boundary is likely to appear
   whole in the *next* chunk instead. `segment_recipes` asks the LLM to
   extract only recipes it can see *complete* in the current chunk (name,
   cuisine guess, ingredients list, preparation) as a JSON array; recipes are
   deduped by normalized name within a cookbook as chunks are processed.
3. **Nutrition estimation method (SPEC.md R5 step 3, as required to be
   documented before implementation):** a dedicated LLM call
   (`estimate_nutrition`) reasoning directly over the recipe's ingredient
   list and preparation text, asked to assume a reasonable serving count if
   not stated and return `{calories, protein_g, carbs_g, fat_g}` per serving.
   No nutrition DB/API lookup is used for MVP (would be a plausible v2
   upgrade — the `nutrition_source="llm_estimated"` metadata field makes this
   swappable later without a schema change, per ARCHITECTURE.md Section 4.3).
   If the LLM's output isn't parseable JSON, nutrition falls back to zeroed
   values with a logged warning rather than fabricating plausible-looking
   numbers silently.
4. **Chunking/embedding strategy:** one embedding per whole recipe record
   (name + cuisine + full ingredients + full preparation + the estimated
   nutrition summary), **not** split further into paragraph-level chunks.
   Rationale: an individual recipe is already the natural retrieval unit for
   R3 (a meal slot needs a whole recipe, not just its ingredient list or just
   its prep steps), and a single recipe's text is small enough (typically a
   few hundred tokens) to embed whole without truncation — splitting it
   further would fragment retrieval for no benefit at this corpus size.
   Embedding model: Bedrock `amazon.titan-embed-text-v2:0` (1024-dim),
   configured in `AISettings`.
5. **Idempotency key (SPEC.md R5 / AC20, ai-engineer's choice as required):**
   `recipe_identity(source_cookbook, name) = sha256(f"{source_cookbook}::{normalized_name}")`,
   where `normalized_name` is the recipe name lowercased and
   whitespace-collapsed. This hash is used as the Pinecone vector id, so
   re-running the pipeline (e.g. after adding a 4th cookbook) **upserts**
   existing recipes' vectors in place rather than duplicating them — verified
   by `test_ingest_cookbook_pdf_rerun_upserts_same_id_not_a_duplicate` (two
   ingestion runs on the same cookbook produce two `upsert` calls but with
   the identical vector id both times, which Pinecone will overwrite, not
   duplicate). Writes go **only** to Pinecone (recipe-corpus namespace) —
   never to SQLite (backend-developer's `Recipe`/`Meal` rows are created
   later, at R3 retrieval time, per ARCHITECTURE.md Section 4.2/4.3).

## Testing approach (per task instructions — no real cloud calls in tests)

- `tests/test_nutrition.py`, `tests/test_catalog.py` — pure-Python, no
  mocking needed (no network calls in these modules at all).
- `tests/test_workout_agent.py` — `run_workout_agent(goal, llm=FakeModel(...))`
  with a fake chat model (`.invoke()` returning canned/garbage content),
  proving both the "well-formed LLM output is used as-is" path and the
  "garbage/hallucinated LLM output still yields a fully valid plan" path via
  the deterministic repair logic.
- `tests/test_meal_planner.py` (rewritten for Draft v8's catalog-driven
  design) — recipe *selection* (`select_recipe`/`normalize_cuisine_preference`)
  is tested directly against the real `catalogo_recetas_base.yaml` (no fake
  needed, it's a small YAML file); `generate_meal_plan(goal, llm=FakeModel(...),
  embedder=FakeEmbedder(), index=FakeIndex(...))` uses the same
  well-formed/garbage-response `FakeModel` pattern as `test_workout_agent.py`
  for the per-slot generation step (3c), plus a dedicated `ExplodingIndex`
  fake proving style-retrieval failure (3b) never breaks generation. No real
  Pinecone/Bedrock calls anywhere in this file.
- `tests/test_ingestion.py` — `extract_text_from_pdf` monkeypatched (avoids
  needing a real PDF fixture), fake chat model + fake embedder + fake index
  for the LLM segmentation/estimation and Pinecone upsert steps. Unchanged by
  this revision (R5's mechanics didn't change, only how R3 consumes its
  output).
- Run ai-engineer's own suite: `uv run pytest tests/test_nutrition.py
  tests/test_catalog.py tests/test_workout_agent.py tests/test_meal_planner.py
  tests/test_ingestion.py` (57 tests pass as of this Draft v8 update).

## Known limitations / things backend-developer and QA should know

- **`RecipeCorpusEmptyError` is deprecated as of Draft v8** (kept only as an
  importable subclass of `MealPlanGenerationError` for backward
  compatibility) — `generate_meal_plan` no longer raises it. R5/Pinecone
  style-inspiration retrieval (R3 step 3b) is optional enrichment now, so an
  empty/unreachable recipe corpus (e.g. before any cookbook PDFs have been
  ingested) no longer fails meal plan generation at all — it just means every
  meal's `pinecone_id`/`source_cookbook` come back `None`. The only remaining
  R3 hard-failure mode is `MealPlanGenerationError` wrapping
  `RecipeCatalogExhaustedError` (`recipe_catalog.py`) — a `meal_type` with
  zero catalog entries in *any* cuisine, which should not occur against the
  real ~48-entry catalog. Recommend backend-developer surface
  `MealPlanGenerationError` as a 5xx with a clear message.
- **`WorkoutGenerationError`** (`agentic_training_app.ai.workout_agent`) is
  raised by `run_workout_agent` only if, despite deterministic repair, a
  structural invariant still can't be satisfied (e.g., via dependency
  injection in a test, an empty catalog) — in real operation with the real
  63-exercise catalog this should not occur for any valid `GoalData` (every
  equipment/experience level combination has at least one valid muscle
  group/exercise), but it's a real exception type worth a 5xx handler.
- **As of Draft v8, `generate_meal_plan` no longer has a hard Pinecone
  dependency.** `pinecone_store.get_pinecone_client` still raises
  `RuntimeError` if `AI_PINECONE_API_KEY` isn't configured, but
  `_resolve_style_clients` catches that (and any other client-construction
  failure) and proceeds catalog-only rather than propagating it — R3 step 3b
  (style retrieval) is optional enrichment now, not a hard dependency. R5's
  ingestion pipeline (`ingest_cookbooks.py`) still requires a working
  Pinecone connection to do its job (it writes to it), and `generate_meal_plan`
  still requires Bedrock (`AI_BEDROCK_CHAT_MODEL_ID`) for the per-slot
  generation call (3c) — that one *is* a hard dependency, since there's no
  meal plan without it. R2 (`run_workout_agent`) never touches Pinecone at
  all (per SPEC.md's explicit clarification that R2 is agentic, not RAG).
- `run_workout_agent`/`generate_meal_plan` accept optional keyword-only
  injection points (`llm=`, `embedder=`, `index=`) beyond the fixed
  `contracts.py` signature, purely for testability — calling them with just
  the `GoalData` argument (as backend-developer will) uses real
  Bedrock/Pinecone clients built from `AISettings`.
- Environment variables needed at runtime (none required to import the
  modules, only to actually call Bedrock/Pinecone): `AI_AWS_REGION`,
  `AI_BEDROCK_CHAT_MODEL_ID`, `AI_BEDROCK_EMBEDDING_MODEL_ID`,
  `AI_PINECONE_API_KEY`, `AI_PINECONE_INDEX_NAME`, `AI_PINECONE_RECIPE_NAMESPACE`
  (the last three now only matter for R3's optional style retrieval and for
  R5's ingestion pipeline, not for `generate_meal_plan`'s core correctness).
  Standard AWS credential resolution (env vars/`~/.aws/credentials`/instance
  role) is used for Bedrock via boto3/langchain-aws - no separate Bedrock API
  key setting.
