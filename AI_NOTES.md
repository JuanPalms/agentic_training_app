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
  helpers (`ensure_index`, `upsert_recipe_vector`, `query_recipes`), shared by
  R3 and R5.
- `src/agentic_training_app/ai/workout_agent.py` — R2's LangGraph agent.
  `run_workout_agent(goal) -> WorkoutPlanResult`.
- `src/agentic_training_app/ai/meal_planner.py` — R3's RAG flow.
  `generate_meal_plan(goal) -> MealPlanResult`.
- `src/agentic_training_app/ingestion/ingest_cookbooks.py` — R5's standalone
  ingestion pipeline. Run via
  `uv run python -m agentic_training_app.ingestion.ingest_cookbooks`.
- `data/cookbooks/` — new directory for input PDFs (currently empty; see R5
  section below).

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
This is both the instruction given to the LLM in `assign_sets_reps` and the
deterministic repair fallback for any missing/invalid field.

## R3 — Meal/diet plan (RAG, not an agent)

**Why RAG, not agent/direct-context:** SPEC.md R3 is a locked retrieval flow —
Mifflin-St Jeor math (pure Python, no LLM needed for correctness) + Pinecone
retrieval + deterministic portion-scaling composition. No multi-step
reasoning/branching is needed, so no LangGraph here — reaching for an agent
framework for arithmetic + retrieval would be the "most expensive option"
warned against in this role's own conventions.

**Formula** (`nutrition.py`, steps 1-2, fully locked per spec, not
reconsidered):
- BMR: Mifflin-St Jeor (`10*w + 6.25*h - 5*age +5` male / `-161` female).
- TDEE: BMR × activity multiplier (`sedentary`=1.2, `light`=1.375,
  `moderate`=1.55, `active`=1.725, `very_active`=1.9).
- `computed_target_kcal`: TDEE × `{lose_weight: 0.80, gain_muscle: 1.10,
  recomposition: 0.90}[goal_type]`.
- `computed_protein_target_g` / `target_protein_g_per_day`: `2.0 *
  current_weight_kg`, identical across all three `goal_type` values.

**Retrieval** (`meal_planner.py`):
- Embeds a synthetic query per cuisine (`"A satisfying, high-protein {cuisine}
  recipe suitable for a structured meal plan"`) via Bedrock Titan embeddings,
  queries the Pinecone `recipe-corpus` namespace with a `cuisine` metadata
  filter, `top_k=6`.
- **Diagnostic-first**: every retrieval call logs the pre-any-rerank top-k
  hit ids at INFO level (`meal_planner retrieval (pre-rerank): ...`) before
  any further processing, per this role's own convention — no reranking is
  implemented for MVP (single-pass cosine similarity via Pinecone is enough
  for the corpus size expected here), but if retrieval quality issues come up
  later, these logs are the first thing to inspect, and a paraphrase/loose
  query test should be added before touching a rerank step.
- If a cuisine-filtered query returns zero hits, falls back to an unfiltered
  query (also logged). If literally nothing is retrievable at all (e.g. R5
  hasn't been run yet), raises `RecipeCorpusEmptyError` — a clear, specific
  exception rather than fabricating a recipe or crashing with an unrelated
  traceback.
- **Cross-cuisine diversity (AC10)** is guaranteed *structurally*, not left to
  retrieval balance: days are round-robined across
  `Goal.cuisine_preferences` (`day_cuisine[d] = prefs[(d-1) % len(prefs)]`), so
  a multi-cuisine request always visibly spans more than one cuisine across
  the week whenever `meal_days > 1`.
- **Meal slots**: 3/day — `breakfast` (25%), `lunch` (35%), `dinner` (40%) of
  `computed_target_kcal`. This 3-slot structure is an ai-engineer choice (spec
  leaves it open), simple and predictable for hitting the daily caloric
  target.
- **Composition/adaptation** is deterministic arithmetic, not another LLM
  call: `scale = slot_target_kcal / base_kcal`; `adapted_kcal = scale *
  base_kcal` (exactly the slot target), and the same `scale` is applied to
  `base_protein_g/carbs_g/fat_g`. This avoids introducing a second source of
  hallucination risk into the numbers AC8/AC9's tolerance checks depend on —
  scaling a retrieved recipe's own macros by a ratio is arithmetic the LLM
  wouldn't do more reliably than code. `adaptation_notes` is a deterministic,
  human-readable string describing the scale factor.
- **Repeats are never suppressed** — if a cuisine's pool has only 1 recipe,
  every slot for every day assigned that cuisine reuses it
  (`test_repeats_within_plan_are_not_suppressed`), per SPEC.md R3 step 5.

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
- `tests/test_meal_planner.py` — `generate_meal_plan(goal, embedder=FakeEmbedder(),
  index=FakeIndex(...))`, no real Pinecone/Bedrock.
- `tests/test_ingestion.py` — `extract_text_from_pdf` monkeypatched (avoids
  needing a real PDF fixture), fake chat model + fake embedder + fake index
  for the LLM segmentation/estimation and Pinecone upsert steps.
- Run everything: `uv run pytest` (78 tests total across both sides pass as
  of this work; ai-engineer's own: `tests/test_nutrition.py`,
  `tests/test_catalog.py`, `tests/test_workout_agent.py`,
  `tests/test_meal_planner.py`, `tests/test_ingestion.py`).

## Known limitations / things backend-developer and QA should know

- **`RecipeCorpusEmptyError`** (`agentic_training_app.ai.meal_planner`) is
  raised by `generate_meal_plan` if the Pinecone recipe-corpus namespace has
  nothing retrievable at all (expected until R5 has been run against real
  cookbook PDFs). Recommend surfacing this as a 5xx with a clear message, not
  a generic 500.
- **`WorkoutGenerationError`** (`agentic_training_app.ai.workout_agent`) is
  raised by `run_workout_agent` only if, despite deterministic repair, a
  structural invariant still can't be satisfied (e.g., via dependency
  injection in a test, an empty catalog) — in real operation with the real
  63-exercise catalog this should not occur for any valid `GoalData` (every
  equipment/experience level combination has at least one valid muscle
  group/exercise), but it's a real exception type worth a 5xx handler.
- `RuntimeError` (from `pinecone_store.get_pinecone_client`) if
  `AI_PINECONE_API_KEY` isn't configured. Only `generate_meal_plan` and the
  R5 ingestion pipeline touch Pinecone — R2 (`run_workout_agent`) never does
  and has no Pinecone dependency at all (per SPEC.md's explicit clarification
  that R2 is agentic, not RAG).
- Both `run_workout_agent` and `generate_meal_plan` accept optional
  keyword-only injection points (`llm=`, `embedder=`, `index=`) beyond the
  fixed `contracts.py` signature, purely for testability — calling them with
  just the `GoalData` argument (as backend-developer will) uses real
  Bedrock/Pinecone clients built from `AISettings`.
- Environment variables needed at runtime (none required to import the
  modules, only to actually call Bedrock/Pinecone): `AI_AWS_REGION`,
  `AI_BEDROCK_CHAT_MODEL_ID`, `AI_BEDROCK_EMBEDDING_MODEL_ID`,
  `AI_PINECONE_API_KEY`, `AI_PINECONE_INDEX_NAME`, `AI_PINECONE_RECIPE_NAMESPACE`.
  Standard AWS credential resolution (env vars/`~/.aws/credentials`/instance
  role) is used for Bedrock via boto3/langchain-aws - no separate Bedrock API
  key setting.
