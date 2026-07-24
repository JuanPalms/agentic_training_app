# fit_coach MVP

Goal-driven workout + diet generation. A single `POST /goals` takes a structured
Goal (fitness objective, schedule, equipment, cuisine preferences, biometrics) and
synchronously returns both a generated WorkoutPlan (agentic, LangGraph) and a
Meal/diet plan (catalog-driven recipe selection + LLM adaptation, with an
ingested cookbook corpus used only for optional style/flavor inspiration). See
`SPEC.md` and `ARCHITECTURE.md` for the full requirements and domain model.

No web UI in this phase - validated via FastAPI's `/docs` or Postman.

## Setup

Requires Python 3.11+ and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env   # then fill in real values, see below
```

### Required configuration (`.env`)

Two independent settings groups (see `.env.example` for the full list):

- `FIT_COACH_*` - backend/API config (DB path, host/port, log level). Safe
  defaults are provided; usually nothing to change for local dev.
- `AI_*` - Bedrock/Pinecone config. **Required before `POST /goals` will work**:
  - `AI_PINECONE_API_KEY` - a real Pinecone API key.
  - AWS credentials for Bedrock, resolved the standard way (env vars,
    `~/.aws/credentials`, or an instance role) - no separate setting for this.
  - `AI_BEDROCK_CHAT_MODEL_ID` defaults to `meta.llama3-70b-instruct-v1:0`.
    Verify whatever chat model you configure is actually enabled and
    `ON_DEMAND` in your AWS account/region (`aws bedrock list-foundation-models`)
    before relying on it - some model versions get deprecated over time.

## Running

```bash
uv run agentic-training-app
```

Starts the API on `http://0.0.0.0:8000` (configurable via `FIT_COACH_API_HOST`/
`FIT_COACH_API_PORT`). On startup it initializes the SQLite DB and syncs the
exercise catalog (`src/agentic_training_app/config/catalogo_ejercicios.yaml`)
into it.

Interactive docs: `http://localhost:8000/docs`.

### Schema changes / DB migrations (MVP caveat)

`init_db()` uses SQLModel's `create_all`, which only **creates missing
tables** - it never `ALTER`s an existing one. So if a model gains or changes a
column (e.g. `Meal.ingredients_summary`/`Meal.prep_text` were added), an
existing `fit_coach.db` keeps its **old** schema and the next `POST /goals`
fails with `no such column: ...`.

For local MVP dev the fix is simply to delete and recreate the DB (the file is
gitignored, holds only local data, and is rebuilt fresh on the next startup):

```bash
rm -f fit_coach.db   # path per FIT_COACH_DB_PATH; recreated on next run
```

Before shipping to a hosted DB with data worth keeping, adopt a real migration
tool (e.g. Alembic) - `create_all` alone is not a migration strategy.

`POST /goals` blocks synchronously for the full workout + meal generation run
(plausibly tens of seconds) - this is a deliberate MVP tradeoff, see SPEC.md
Section 5. Set a generous client-side timeout (Postman, curl `--max-time`, etc.)
rather than treating a slow response as a hang.

## Generating a WorkoutPlan + Meal plan

`POST /goals` is the only endpoint you need to generate both plans - it's a
single structured Goal, no free text. All fields below are required (missing
or invalid values return a `422`); see `src/agentic_training_app/api/schemas.py`
(`GoalCreate`) for the exact enums.

```bash
curl -X POST http://localhost:8000/goals \
  -H "Content-Type: application/json" \
  -d '{
    "goal_type": "gain_muscle",
    "days_per_week_available": 5,
    "session_duration_minutes": 90,
    "equipment_available": "gym_completo",
    "experience_level": "avanzado",
    "meal_days": 3,
    "wants_snack": false,
    "cuisine_preferences": ["mexicana", "japonesa_fusion"],
    "current_weight_kg": 80,
    "height_cm": 178,
    "age": 30,
    "sex": "male",
    "activity_level": "moderate"
  }' \
  --max-time 600
```

Or with Python (`httpx`/`requests`) if you'd rather not deal with curl timeouts:

```python
import httpx

payload = {
    "goal_type": "recomposition",              # lose_weight | gain_muscle | recomposition
    "days_per_week_available": 5,
    "session_duration_minutes": 90,          # 30 | 60 | 90 | 120
    "equipment_available": "gym_completo",   # casa | gym_basico | gym_completo
    "experience_level": "avanzado",          # principiante | intermedio | avanzado
    "meal_days": 3,                          # 1-7, independent of days_per_week_available
    "wants_snack": False,                    # true adds a 4th daily "colacion" slot
    "cuisine_preferences": ["mexicana", "japonesa_fusion"],
    "current_weight_kg": 92,
    "height_cm": 168,
    "age": 30,
    "sex": "male",                           # male | female
    "activity_level": "moderate",            # sedentary | light | moderate | active | very_active
}

response = httpx.post("http://localhost:8000/goals", json=payload, timeout=600)
response.raise_for_status()
goal = response.json()
print(goal["workout_plan"], goal["meal_plan"])
```

The response (`201`) includes the full `workout_plan` (one entry per exercise,
with `day_index`/sets/reps/rest) and `meal_plan` (one entry per meal slot, with
`day_index`/`slot`/macros/`recipe_catalog_nombre`) inline - no polling needed.
`meal_days=3, wants_snack=false` yields exactly 3 days x 3 slots
(desayuno/comida/cena) = 9 meals; `wants_snack=true` adds a `colacion` slot to
every day instead.

Expect the call to take from tens of seconds up to a few minutes (one LLM call
per workout-agent step plus one LLM call per meal slot) - use a generous
client-side timeout (`--max-time`, `timeout=`) rather than treating a slow
response as a hang.

To re-fetch a previously generated Goal instead of regenerating it:

```bash
curl http://localhost:8000/goals/1
# or just the workout/meal plan individually:
curl http://localhost:8000/goals/1/workout-plan
curl http://localhost:8000/goals/1/meal-plan
```

## Recipe catalog and cookbook corpus (R3/R5)

Meal plan generation (R3) selects _which_ recipe to serve exclusively from the
curated catalog at `src/agentic_training_app/config/catalogo_recetas_base.yaml`
(loaded directly, no Pinecone involved in selection or macros) and only then
asks the LLM to adapt/generate the concrete recipe for that slot's
calorie/protein target. A separately ingested cookbook PDF corpus (R5, in
Pinecone) may optionally be consulted purely for style/flavor inspiration on
_how_ the LLM writes that adaptation - it never determines which dish is
served and never supplies a calorie/macro figure. If Pinecone isn't configured
or has nothing indexed yet, meal plan generation still works from the catalog
alone.

To (re-)populate the style-inspiration corpus:

1. Drop 1-3 text-selectable PDF cookbooks into `data/cookbooks/` (see
   `data/cookbooks/README.md`).
2. Run:

   ```bash
   uv run python -m agentic_training_app.ingestion.ingest_cookbooks
   ```

This is a separate, one-time pipeline - it is **not** run automatically and
**not** part of the `POST /goals` request path. It's idempotent (upsert by
recipe identity) - safe to re-run after adding more cookbooks.

## Training-science knowledge base (R2 evidence)

R2's rep ranges, rest intervals and (later) weekly split are backed by a
curated evidence corpus, `config/evidencia_entrenamiento.yaml`, whose cards R2
reads at generation time (best-effort: if no card matches a Goal, R2 falls back
to its locked `GOAL_TYPE_SCHEME`). Exercise *selection* is unaffected - it
stays bound to `catalogo_ejercicios.yaml`.

Rather than hand-writing those cards (risking stale or invented citations), the
intended flow is **"knowledge base first, cards second"**:

1. Drop trusted, up-to-date PDFs (reviews, meta-analyses, position stands) into
   `data/training_science/`, each with an optional `<paper>.pdf.meta.yaml`
   sidecar carrying its exact citation (see that dir's README).
2. Ingest them into the Pinecone `training-science` namespace:

   ```bash
   uv run python -m agentic_training_app.ingestion.ingest_training_science
   ```
3. Generate candidate cards mined from that corpus (citations attached from the
   ingested documents' metadata, never invented):

   ```bash
   uv run python -m agentic_training_app.ai.evidence_builder
   # -> config/evidencia_entrenamiento.candidato.yaml
   ```
4. Review the candidate (especially `citation_verified: false` cards) and
   promote it to `config/evidencia_entrenamiento.yaml`.

Like the cookbook pipeline, both scripts are standalone, idempotent, off the
request path, and degrade gracefully on an empty/missing corpus.

The live `evidencia_entrenamiento.yaml` was generated this way from 12 ingested
documents (sidecar-verified citations) and covers both the `reps_rest` and
`split` (weekly muscle-group frequency) dimensions for all three goal types. To refresh it, add/replace PDFs (+ sidecars), clear the
`training-science` namespace, re-run both scripts, and re-promote the candidate.

### Adding new recipes to the catalog

To grow `catalogo_recetas_base.yaml` with new dishes without hand-writing the
YAML entry, POST one or more dish names to `/recipe-catalog`. For each name,
one Bedrock call fills in `meal_type`/`cuisine`/`ingredientes_base`/
`prep_basica`/`macros_referencia` (the same fields/estimation method used for
every other catalog entry), validates the result, and appends it to the YAML
file on disk:

```bash
curl -X POST http://localhost:8000/recipe-catalog \
  -H 'Content-Type: application/json' \
  -d '{"dish_names": ["huevos en salsa de chile pasilla", "huevos en salsa verde"]}'
```

The response reports both `added` (the generated entries, already persisted)
and `failed` (dish name -> error, for any entry the LLM never produced a
valid response for after one retry) - one bad dish name never blocks the
others in the same request. New entries take effect on the next meal plan
generation (`load_catalog`'s cache is invalidated on write); no restart or
catalog sync is required.

### Tuning existing recipes ("nutritionist pass")

To revise recipes that are *already* in the catalog - e.g. swap frying for
boiling/grilling, cut oil/sugar, adjust portions - without hand-editing the
YAML, POST to `/recipe-catalog/tune`. Unlike R3 step 3c's per-slot LLM
adaptation (which lightens a dish fresh on every meal-plan request but never
saves that back), this persists the fitness pass onto the catalog entry
itself, so every future generation already starts from the improved base.

Tune specific recipes by name:

```bash
curl -X POST http://localhost:8000/recipe-catalog/tune \
  -H 'Content-Type: application/json' \
  -d '{"nombres": ["Huevos rancheros", "Pollo frito con arroz"]}'
```

Or tune the entire catalog in one pass (one Bedrock call per entry, so this
is slower/costlier - use deliberately):

```bash
curl -X POST http://localhost:8000/recipe-catalog/tune \
  -H 'Content-Type: application/json' \
  -d '{"all": true}'
```

The LLM can only ever revise `ingredientes_base`/`prep_basica`/
`macros_referencia` - `nombre`/`meal_type`/`cuisine` always come from the
existing entry, never from the LLM response, so tuning can't change a
recipe's identity. The response reports both `tuned` (entries updated
in-place, already persisted) and `failed` (`nombre` -> error, for an unknown
name or an LLM response that never validated after one retry).

## Tests

```bash
uv run pytest
```

All tests fake the Bedrock/Pinecone boundary (dependency injection / monkeypatching)

- no AWS credentials or network access required to run the suite.

## Project layout

- `src/agentic_training_app/api/` - FastAPI routes + request/response schemas
  (backend-developer).
- `src/agentic_training_app/models/` - SQLModel tables (backend-developer).
- `src/agentic_training_app/ai/` - Bedrock/Pinecone/LangGraph logic: R2 workout
  agent, R3 meal RAG (ai-engineer).
- `src/agentic_training_app/ingestion/` - R5's standalone cookbook ingestion
  pipeline (ai-engineer).
- `src/agentic_training_app/schemas/contracts.py` - the fixed interface between
  backend-developer and ai-engineer; both sides code against this, not each
  other's internals.
- `AI_NOTES.md` - ai-engineer's implementation notes/decisions (R2/R3/R5).
- `SPEC.md` / `ARCHITECTURE.md` - product spec and domain architecture.

## Run complete test:

uv run python scripts/probar_generacion.py
