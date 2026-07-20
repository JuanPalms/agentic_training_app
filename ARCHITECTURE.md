# ARCHITECTURE: fit_coach MVP

Status: implementation-ready, derived from SPEC.md (Draft v4) and `.claude/agents/CLAUDE.md`.
Owner: domain-architect. Implementation split: backend-developer (persistence + API),
ai-engineer (Bedrock/Pinecone/LangGraph logic), frontend-developer (none yet — no UI in
this phase).

This document is the domain model and system architecture for the fit_coach MVP: a
single synchronous `POST /goals` that generates a WorkoutPlan (agentic, R2) and a
Meal/diet plan (RAG, R3) from one structured Goal, plus `GET` endpoints (R4) proving
the Goal -> WorkoutPlan and Goal -> Meal linkage. It documents *where things live and
why*, not the agent/RAG internals, which are ai-engineer's to design and implement.

## 1. Guardrail check (Section 5 of this doc's job item #5)

Re-reading SPEC.md end to end against CLAUDE.md's "local-first, Pinecone + Bedrock are
the only cloud dependencies, no extra infra" guardrail: **nothing in the spec requires
infrastructure beyond that guardrail.** Specifically:

- Synchronous generation (R1) is explicitly chosen *to avoid* job-queue/worker infra —
  consistent, not a violation.
- R2's agentic approach (LangGraph) runs in-process, calling Bedrock; no separate
  agent-hosting service needed for MVP.
- R3's RAG runs in-process, calling Pinecone + Bedrock; no separate retrieval service.
- No auth, no multi-user, no background jobs, no deployment target beyond "runs
  locally, talks to two cloud APIs."

The only latency risk (tens-of-seconds synchronous requests) is already an
accepted, documented tradeoff in SPEC.md Section 5, not an infra gap. **No scope flag
required here.** The one open item worth surfacing to backend-developer is purely
operational, not architectural: FastAPI's default client/server timeouts (and any
reverse proxy the developer might put in front of it later) must be set generously
enough to survive a full R2+R3 run — noted here so it isn't lost, but it's a
configuration detail, not a design decision.

**R5 update:** the newly-added cookbook-ingestion pipeline (R5) does not change
this conclusion. It reads local PDF files from `data/cookbooks/` and writes only
to Pinecone (via ai-engineer's existing Bedrock/Pinecone dependencies) — no new
cloud service, no hosting/deployment target, no queue/worker. It runs out-of-band
from the request path (see Section 4.3), so it doesn't even affect the R1 latency
tradeoff discussion. **No scope flag required for R5 either.**

## 2. Domain model overview

Per CLAUDE.md, Goal is the entity that unifies the training and nutrition domains —
it is not just a request payload, it is a persisted root that two independent plan
generations hang off of. Entities:

```
User (1) ──< Goal (1) >── WorkoutPlan (1) ──< WorkoutExercise >── Exercise (catalog, read-only)
                  (1) >── MealPlan (1) ──< Meal >── (adapted-from) Recipe (local cache of a Pinecone hit)
```

Key relationship decisions:

- **Goal owns both plans, 1:1 each, in this MVP.** Since R1 says the POST blocks
  until *both* plans exist and there is no regeneration/edit flow (Section 7,
  out of scope), a Goal has at most one WorkoutPlan and at most one MealPlan.
  Modeling it as 1:1 (rather than 1:many) is deliberately narrow to match current
  scope — see Section 6 (migration notes) for how this would loosen if
  regeneration is added later.
- **WorkoutPlan does not embed Exercise rows for the catalog itself.** The catalog
  (63 hand-curated exercises) is reference/lookup data, not per-user data. A
  WorkoutPlan links to catalog exercises through a join entity,
  `WorkoutPlanExercise`, that carries the *per-plan, per-exercise* attributes
  (day index, sets, reps, rest, order) that the spec explicitly says do NOT belong
  on the catalog (SPEC.md Section 2: "catalog does not include sets/reps/rest").
- **MealPlan does not embed full Recipe content by reference to Pinecone alone.**
  Recipes are retrieved from Pinecone at generation time, but what gets served to
  a Meal within a MealPlan is the *adapted* recipe (portions scaled/adjusted by the
  RAG step to fit the caloric target) — this needs to be durable and independently
  readable via R4's GET without a live Pinecone round-trip. See Section 4 for the
  exact persistence shape.
- **User exists but carries no scoping logic.** Per SPEC.md Section 5 ("no auth
  layer... though User entity still exists per the domain model"), User is
  present in the schema for forward compatibility (multi-user later) but every
  MVP endpoint operates against a single implicit row — no `user_id` query
  params, no auth middleware.

## 3. SQLModel schema (backend-developer to implement)

All tables live in SQLite via SQLModel, one file, migration path to a hosted DB
deferred (per CLAUDE.md conventions — no schema decision here blocks that later
migration; nothing here is SQLite-specific beyond the `Enum`-as-`str` fields, which
port cleanly to Postgres).

### 3.1 `User`

```python
class User(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    created_at: datetime = Field(default_factory=datetime.utcnow)
    # No auth fields. Single implicit row for MVP; backend-developer should seed
    # exactly one User row on first run (or lazily create on first Goal POST) and
    # treat it as the sole tenant. Do not build user-scoping query logic yet —
    # that's the R2/multi-user follow-up, not MVP.
```

### 3.2 `Goal`

Full field list per SPEC.md R1, no `target_amount`, no rate-of-change fields:

```python
class GoalType(str, Enum):
    lose_weight = "lose_weight"
    gain_muscle = "gain_muscle"
    recomposition = "recomposition"

class EquipmentLevel(str, Enum):        # verbatim match to catalog's equipo_minimo
    casa = "casa"
    gym_basico = "gym_basico"
    gym_completo = "gym_completo"

class ExperienceLevel(str, Enum):       # verbatim match to catalog's nivel_minimo
    principiante = "principiante"
    intermedio = "intermedio"
    avanzado = "avanzado"

class SessionDuration(int, Enum):
    thirty = 30
    sixty = 60
    ninety = 90
    one_twenty = 120

class Sex(str, Enum):
    male = "male"
    female = "female"

class ActivityLevel(str, Enum):
    sedentary = "sedentary"
    light = "light"
    moderate = "moderate"
    active = "active"
    very_active = "very_active"

class Goal(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    user_id: int = Field(foreign_key="user.id")
    created_at: datetime = Field(default_factory=datetime.utcnow)

    goal_type: GoalType
    deadline: date | None = None            # informational only, per R1
    timeframe_weeks: int | None = None      # informational only; either this or
                                             # deadline populated, never drives calc
    days_per_week_available: int
    session_duration_minutes: SessionDuration
    equipment_available: EquipmentLevel
    experience_level: ExperienceLevel
    meal_days: int                          # validated 1-7 at the API layer (R1/AC12)
    cuisine_preferences: list[str] = Field(sa_column=Column(JSON))

    current_weight_kg: float
    height_cm: float
    age: int
    sex: Sex
    activity_level: ActivityLevel

    # Denormalized, computed once at generation time and stored for auditability/
    # QA (AC8) so QA and any later client can see the number the plans were built
    # against without recomputing it themselves.
    computed_tdee_kcal: float | None = None
    computed_target_kcal: float | None = None
    computed_protein_target_g: float | None = None  # see Section 5 — resolved:
                                                      # 2.0 g/kg x current_weight_kg,
                                                      # uniform across all 3 goal_types.
                                                      # Nullable retained for schema
                                                      # flexibility, not because it's
                                                      # conditional anymore.

    workout_plan: "WorkoutPlan" = Relationship(back_populates="goal",
                                                sa_relationship_kwargs={"uselist": False})
    meal_plan: "MealPlan" = Relationship(back_populates="goal",
                                         sa_relationship_kwargs={"uselist": False})
```

Notes:
- `deadline`/`timeframe_weeks` both nullable, both purely informational (R1);
  backend-developer should pick one primary representation at the API boundary
  (e.g. accept either, store both if given) but neither participates in any
  calculation — this must be enforced by *not wiring either field into R2 or R3
  logic at all*, which is as much a code-review discipline as a schema decision.
- `target_amount` is deliberately absent. AC14 requires that if a client sends it
  anyway, it's either rejected (if FastAPI/Pydantic model is strict, i.e.
  `model_config = ConfigDict(extra="forbid")`) or ignored. **Recommendation:
  `extra="forbid"` on the request schema** — fails loudly (4xx) rather than
  silently ignoring, which is more debuggable and is explicitly an acceptable
  outcome per AC14's "either/or."
- `computed_protein_target_g` is nullable and generic (not
  `recomposition_protein_target_g`) — this naming/typing choice is what let the
  Section 4 follow-up resolve (now confirmed: 2.0 g/kg x `current_weight_kg`,
  uniform across all three `goal_type` values, per coordinator update) without any
  schema migration. Only ai-engineer's R3 logic changes, to populate this field
  unconditionally for every Goal rather than only for `recomposition`. See
  Section 5.

### 3.3 `Exercise` (catalog mirror — see Section 4 for the "why mirror" decision)

```python
class Exercise(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    nombre: str = Field(unique=True, index=True)
    grupo_muscular: str      # one of 8 fixed values, validated at load time
    patron_movimiento: str   # one of 8 fixed values
    equipo_minimo: EquipmentLevel
    nivel_minimo: ExperienceLevel
    # No tipo field mirrored unless backend-developer finds it useful; catalog
    # header documents "tipo" (compuesto/aislamiento/isometrico) but no entry in
    # the current 63-exercise file populates it — mirror only fields actually
    # present in the YAML today, extend later if the YAML gains the field.
```

This table is populated by a one-way, idempotent load-on-startup routine (or an
explicit `scripts/sync_catalog.py`, backend-developer's call) that reads
`catalogo_ejercicios.yaml` and upserts by `nombre`. **The YAML remains the source of
truth**; `Exercise` rows are a derived, queryable mirror, never hand-edited directly
in SQLite. See Section 4.1 for the full reasoning.

### 3.4 `WorkoutPlan` and `WorkoutPlanExercise`

```python
class WorkoutPlan(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    goal_id: int = Field(foreign_key="goal.id", unique=True)  # 1:1 with Goal
    created_at: datetime = Field(default_factory=datetime.utcnow)
    days_count: int   # == Goal.days_per_week_available, denormalized for AC2 checks

    goal: Goal = Relationship(back_populates="workout_plan")
    exercises: list["WorkoutPlanExercise"] = Relationship(back_populates="workout_plan")

class WorkoutPlanExercise(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    workout_plan_id: int = Field(foreign_key="workoutplan.id")
    exercise_id: int = Field(foreign_key="exercise.id")  # FK enforces "must exist
                                                          # in catalog" at the DB
                                                          # level, in addition to
                                                          # ai-engineer's code-level
                                                          # validation step (R2 step 4)
    day_index: int          # 1..days_count, which training day this falls on
    order_in_day: int       # display/execution order within the day
    sets: int
    reps: str                # string, not int: rep guidance is often a range or
                              # a scheme like "8-12" or "AMRAP" per goal_type framing
    rest_seconds: int
    notes: str | None = None # optional free-text from the agent (tempo, cues, etc.)

    workout_plan: WorkoutPlan = Relationship(back_populates="exercises")
    exercise: Exercise = Relationship()
```

Why the FK to `Exercise.id` matters beyond convenience: it makes AC3 ("every
exercise referenced... exists in the real exercise catalog") partially
*structurally* enforced (an invalid exercise_id simply cannot be inserted) rather
than relying solely on ai-engineer's in-process validation step — defense in depth,
still fully compatible with R2 step 4 owning the *business logic* (equipment/level
ordinal checks) that a bare FK can't express.

### 3.5 `MealPlan`, `Meal`, `Recipe`

```python
class MealPlan(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    goal_id: int = Field(foreign_key="goal.id", unique=True)  # 1:1 with Goal
    created_at: datetime = Field(default_factory=datetime.utcnow)
    days_count: int              # == Goal.meal_days, denormalized for AC10 checks
    target_kcal_per_day: float   # copy of Goal.computed_target_kcal for convenience
    target_protein_g_per_day: float | None = None

    goal: Goal = Relationship(back_populates="meal_plan")
    meals: list["Meal"] = Relationship(back_populates="meal_plan")

class Meal(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    meal_plan_id: int = Field(foreign_key="mealplan.id")
    recipe_id: int = Field(foreign_key="recipe.id")
    day_index: int             # 1..days_count
    slot: str                  # e.g. "breakfast"/"lunch"/"dinner"/"snack" — exact
                                # vocabulary is ai-engineer/backend-developer's to
                                # fix, not spec-mandated
    adapted_kcal: float        # this specific serving's calories AFTER adaptation
    adapted_protein_g: float | None = None
    adapted_carbs_g: float | None = None
    adapted_fat_g: float | None = None
    adaptation_notes: str | None = None   # LLM's free-text on what was changed
                                           # from the base Recipe (e.g. "portion
                                           # scaled to 1.3x", "swapped rice for
                                           # quinoa")

    meal_plan: MealPlan = Relationship(back_populates="meals")
    recipe: "Recipe" = Relationship()

class Recipe(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    pinecone_id: str = Field(index=True)   # the vector store's id, for traceability
                                            # back to the source corpus entry (R5)
    source_cookbook: str | None = None     # e.g. filename/title under data/cookbooks/,
                                            # for traceability back to R5's PDF input
                                            # (AC19: "traceable to the ingested cookbook
                                            # corpus")
    name: str
    cuisine: str
    base_kcal: float                       # base/unadapted values as retrieved
    base_protein_g: float | None = None
    base_carbs_g: float | None = None
    base_fat_g: float | None = None
    nutrition_source: str                  # provenance of the nutrition numbers above,
                                            # e.g. "llm_estimated" / "nutrition_db_lookup"
                                            # — see Section 4.3 for why this field exists
    ingredients_summary: str | None = None
    retrieved_at: datetime = Field(default_factory=datetime.utcnow)
```

## 4. Where reference data lives, and why

### 4.1 Exercise catalog: mirrored into SQLite (not YAML-read-at-request-time-only)

Decision: **mirror the YAML into an `Exercise` table**, loaded/synced at startup,
rather than having R2 and R4 each independently parse the YAML file per request.

Reasoning:
- R4 needs a `GET` path that proves Goal -> WorkoutPlan -> (which exercises, with
  what equipment/level) linkage. If `WorkoutPlanExercise` only stored a bare
  string `nombre`, every read would need to re-open and re-parse the YAML to
  resolve `grupo_muscular`/`equipo_minimo`/`nivel_minimo` for display or
  re-validation — wasteful and it duplicates parsing logic in two owners
  (ai-engineer's R2 validation step and backend-developer's R4 read endpoint).
  A FK to a real `Exercise.id` row is simpler for both.
- The FK-as-defense-in-depth benefit described in 3.4 (AC3) only exists if
  `Exercise` is a real table with a primary key that `WorkoutPlanExercise` can
  reference.
- This does **not** contradict SPEC.md Section 5's "no Pinecone indexing needed
  for the catalog" — mirroring to SQLite is orthogonal to vector indexing. The
  catalog is still loaded directly from the YAML (as the spec allows) — it's just
  loaded *once, into SQL*, rather than being re-parsed live from disk on every
  request. ai-engineer's agent still receives catalog content as context (e.g. by
  querying the `Exercise` table or the YAML directly, whichever is more ergonomic
  inside the LangGraph node) — that in-agent-context representation is
  ai-engineer's call, not constrained by this decision.
- YAML remains authoritative: the sync is one-directional and idempotent
  (upsert by `nombre`), so hand-editing the YAML and restarting is the only
  supported way to change the catalog. No admin/write endpoint exists or is
  needed for MVP.

### 4.2 Recipe corpus: retrieval stays in Pinecone; adapted output is copied into SQLite

Decision: Pinecone remains the sole source of retrievable recipe content (ai-
engineer's RAG owns querying it). But once a recipe is retrieved and adapted for a
specific Goal's Meal slot, **both** a `Recipe` row (the base, as retrieved) and a
`Meal` row (the per-goal adaptation) are persisted in SQLite.

Reasoning:
- R4 (and AC15) requires `GET /goals/{id}` to return the Meal plan without a live
  round-trip to Pinecone — Pinecone is a retrieval-time dependency for
  *generation*, not a system of record for *what was actually served to this
  user*. If SQLite only stored `pinecone_id` + adaptation notes with no numeric
  copy, a read endpoint would either need to re-query Pinecone (extra latency,
  extra cloud dependency on the read path, and fragile if the corpus changes
  later) or would be unable to answer AC8/AC10 (caloric sum, day count) without
  recomputing.
- Storing a `Recipe` row (not just inlining fields onto `Meal`) rather than only
  storing adaptation notes on `Meal` preserves traceability to "what this was
  based on" independent of "what this became for this Goal" — useful if the same
  base recipe is reused across multiple Meals/Goals (R3 step 4: repeats are
  expected, not a defect), avoiding duplicate storage of `name`/`cuisine`/base
  macros for every repeat.
- `pinecone_id` on `Recipe` keeps the reference back to the vector store for
  provenance/debugging (e.g. "which corpus entry produced this'') without making
  reads depend on Pinecone being reachable.

**Explicit clarification now that R5 is a distinct pipeline (not an abstract
"recipe corpus" assumed already indexed):** this design's timing is unchanged and
stays consistent with R5. R5's ingestion pipeline populates **only Pinecone**
(the recipe-corpus namespace) — it does not write to SQLite at all, and it does
not create `Recipe` rows. A `Recipe` row (and its associated `Meal` row) is
created **only later, at R3 request time**, when that specific corpus entry is
actually retrieved and adapted for a Goal. This means:
- SQLite's `Recipe` table is a partial, demand-driven cache of "corpus entries
  that have actually been served to some Goal so far," not a mirror of the full
  ingested corpus (unlike `Exercise`, which mirrors the *entire* small catalog —
  the recipe corpus is comparatively large/heavier PDF-derived content, and only
  ever a subset of it will be retrieved by any given Goal, so full-mirroring it
  into SQLite would be wasted duplication of Pinecone's own storage).
- Two Goals that both retrieve the same corpus entry produce two independent
  `Recipe` rows (matched by `pinecone_id`) unless backend-developer chooses to
  dedupe by `pinecone_id` (upsert-by-`pinecone_id` instead of always-insert) —
  either approach is acceptable for MVP; domain-architect has no strong opinion
  here since neither affects correctness, only storage tidiness. If dedup is
  chosen, `Recipe.retrieved_at` should become "last retrieved at" rather than
  first-retrieved semantics.

### 4.3 R5 ingestion pipeline: location, invocation, idempotency

**Code location:** the ingestion pipeline is ai-engineer's code (it calls an LLM
and/or a nutrition DB/API for estimation, and calls Pinecone for embedding/upsert
— both squarely within ai-engineer's ownership per CLAUDE.md). Structurally, it
should live as its own module/script, separate from the FastAPI app's request-path
code, e.g. `src/agentic_training_app/ingestion/ingest_cookbooks.py` (a package
alongside wherever R2/R3's agent/RAG code lives) invoked via a thin
`scripts/ingest_cookbooks.py` entry point or a `uv run` console-script command
(e.g. `uv run ingest-cookbooks`) — exact packaging is ai-engineer's call, the only
architectural requirement is that it is **not imported or triggered by the FastAPI
app's startup or request-handling code**, per R5's explicit decoupling
requirement (AC20).

**Input path:** reads from `data/cookbooks/` (new top-level directory, per R5 —
deliberately separate from `src/agentic_training_app/config/`, which holds only
the small structured exercise catalog). `data/cookbooks/` holds the 1-3
text-selectable PDFs; this directory is not read by anything in the synchronous
request path.

**Invocation model:** manual, one-time (or re-run-on-demand) — a developer runs
the script explicitly after adding/changing cookbook PDFs. **Not** triggered on
app startup (unlike the exercise-catalog sync in Section 4.1, which is small/fast
enough to re-run every process start): parsing+estimating+embedding 1-3 full
cookbooks is comparatively slow (LLM calls per recipe for nutrition estimation,
plus embedding calls), and the corpus doesn't change on every deploy the way
"restart the app" implies — re-running it should be a deliberate action, not an
implicit side effect of starting the API server.

**Idempotency:** ai-engineer's implementation detail exactly which identity key
is used (SPEC.md leaves this open), but the architectural requirement is
**upsert-by-recipe-identity**, not always-insert — e.g. a stable id derived from
`(source_cookbook, recipe_name)` or a content hash of the parsed recipe text used
as the Pinecone vector id, so that re-running the pipeline after adding a 4th
cookbook re-embeds/upserts only new recipes and leaves the first three cookbooks'
vectors untouched (no duplicate vectors, no duplicate retrieval hits for the same
recipe). This is a pure ai-engineer implementation concern; no SQLite involvement
since ingestion writes only to Pinecone (see 4.2 above).

**Nutrition-provenance field decision:** Section 3.5's `Recipe.nutrition_source`
field (`"llm_estimated"` / `"nutrition_db_lookup"` / etc.) is worth adding now,
not over-engineering, because: (a) it's a single low-cost string column, not a
structural commitment; (b) R5's spec text explicitly flags the estimated-vs-
measured accuracy risk and cross-references it from R3's AC8/AC9 tolerance
checks — qa-reviewer needs *some* concrete, queryable signal that a given
recipe's calories/macros are estimates, not measurements, to correctly interpret
a tolerance failure (was it a bad estimate, or a bad retrieval/adaptation?); and
(c) it directly supports a plausible future re-estimation pass (e.g. swapping in
a real nutrition-DB lookup later) by making "which recipes were estimated via
which method" queryable without re-deriving it from ingestion logs. The field is
populated once at ingestion time (embedded in the Pinecone entry's metadata) and
copied onto the `Recipe` row at retrieval time, same mechanism as
`base_kcal`/`base_protein_g` etc.

## 5. Protein macro target — resolved: uniform 2.0 g/kg for all goal_types

SPEC.md Section 4's flagged follow-up is now closed out: the product decision is
**yes**, all three `goal_type` values (`lose_weight`, `gain_muscle`, and
`recomposition`) carry an elevated protein target, at a single fixed formula —
**2.0 g of protein per kg of `current_weight_kg`**, with no per-goal_type variation
(same multiplier for all three; product-owner is updating SPEC.md's R3 formula and
AC9 accordingly).

This requires **no schema change**, confirming the design intent from the prior
draft of this document:

- `Goal.computed_protein_target_g` and `MealPlan.target_protein_g_per_day` were
  already generic, goal_type-agnostic fields (not named/constrained around
  `recomposition` specifically) — they now simply get populated unconditionally,
  for every Goal, by ai-engineer's R3 logic (`2.0 * current_weight_kg`), instead
  of only for `recomposition`.
- `Meal.adapted_protein_g` is unaffected — it already existed regardless of
  `goal_type`.
- Both `Goal.computed_protein_target_g` and `MealPlan.target_protein_g_per_day`
  remain nullable at the schema level (harmless, and keeps the fields resilient
  to any future goal_type addition that might not carry a protein target), but
  in practice ai-engineer's R3 logic should populate them on every successful
  generation from here forward — a null value post-generation would now indicate
  a bug, not an intentionally-skipped case.
- This is purely an ai-engineer behavior change (R3 formula + AC9 verification
  logic); no backend-developer schema migration is needed.

## 6. API surface (structural — backend-developer to implement)

FastAPI, no auth, single implicit user. Pydantic request/response schemas are
separate from the SQLModel table models (standard SQLModel pattern: `GoalCreate`
request model without `id`/computed fields; `GoalRead` response model with nested
plans) to keep write and read shapes independent and to allow `extra="forbid"` on
the request model without constraining the response model.

```
POST /goals
    body: GoalCreate  (all R1 fields; extra="forbid"; meal_days: int = Field(ge=1, le=7);
                       session_duration_minutes restricted to {30,60,90,120} via enum)
    -> 201, body: GoalRead (Goal fields + nested workout_plan + nested meal_plan,
       fully populated — synchronous, per R1)
    -> 422 on any missing/invalid field (AC6, AC11, AC12, AC13), FastAPI/Pydantic
       validation handles this natively, no custom logic needed beyond the enums/
       Field constraints above

GET /goals/{goal_id}
    -> 200, body: GoalRead (same shape as POST response) — proves R4/AC15 linkage
    -> 404 if goal_id doesn't exist

GET /goals/{goal_id}/workout-plan
    -> 200, body: WorkoutPlanRead (days -> ordered list of exercises with
       sets/reps/rest, each exercise including its catalog fields inlined for
       convenience so a client doesn't need a second round-trip)
    -> 404

GET /goals/{goal_id}/meal-plan
    -> 200, body: MealPlanRead (days -> ordered list of meals, each with adapted
       macros, recipe name/cuisine, adaptation notes)
    -> 404
```

`GoalRead` nesting `workout_plan`/`meal_plan` directly satisfies R4's "prove the
linkage" requirement without a second request; the two standalone `GET .../workout-
plan` and `.../meal-plan` endpoints exist for convenience/QA (AC15 only strictly
requires the Goal GET to include both, but separate endpoints make Postman testing
and future frontend consumption cleaner) and are not a scope expansion — they read
the same rows.

No `PATCH`/`PUT`/`DELETE` on any of these resources — regeneration/editing is
explicitly out of scope (SPEC.md Section 7).

## 7. Ownership boundaries for what follows this document

- **backend-developer**: implements the SQLModel schema in Section 3 exactly (or
  proposes deltas back to domain-architect if something doesn't fit once coding
  starts), the catalog-sync routine (Section 4.1), the FastAPI routes and
  Pydantic request/response schemas (Section 6), and request-timeout
  configuration for the synchronous generation flow (Section 1).
- **ai-engineer**: implements the R2 LangGraph agent (muscle-group split, exercise
  assignment reading from `Exercise`/YAML, sets/reps/rest assignment, the
  code-level catalog+ordinal validation step); the R3 RAG flow (Mifflin-St
  Jeor + activity + goal_type calculation populating `Goal.computed_*` fields,
  Pinecone retrieval, recipe adaptation producing `Recipe`+`Meal` rows per
  Section 4.2); **and R5's cookbook-ingestion pipeline** (PDF text extraction,
  recipe segmentation, LLM/DB-based nutrition estimation populating
  `nutrition_source` and the base macro fields, chunking/embedding, and
  upsert-by-recipe-identity into the Pinecone recipe-corpus namespace — Section
  4.3), including choosing and documenting the recipe-identity key used for
  idempotent upserts. ai-engineer also documents the two implementation details
  SPEC.md Section 5 assigns (session-duration-to-exercise-count mapping; the
  exact nutrition-estimation method used in R5 — the protein target itself,
  2.0 g/kg, is already locked and needs no further decision).
- **frontend-developer**: no work in this phase (no UI, per Section 7 of
  SPEC.md); this document positions the API (Section 6) so a future web/React
  Native client can consume it without backend changes.

## 8. Forward-compatibility notes (not MVP work, recorded so later changes are traceable)

- If plan regeneration/editing is added later, `Goal` -> `WorkoutPlan`/`MealPlan`
  would need to move from 1:1 to 1:many (keep latest, or version them) — flagged
  here so that change is a schema migration, not a redesign.
- If multi-user/auth is added, `Goal.user_id` already exists and is already a
  real FK — no schema change needed there, only adding auth middleware and
  request-scoping logic (currently absent by design).
- If the exercise catalog moves to a licensed external database (SPEC.md Section
  7 notes it's currently hand-curated), the `Exercise` table's shape is already
  decoupled from "comes from a YAML file" — only the sync routine's data source
  changes, not the schema or the FK relationships built on top of it.
- If a 4th/5th cookbook is added later, or additional cuisines beyond
  Mexican/Japanese/Italian are sourced, this is a **re-run of the same R5
  pipeline** (Section 4.3) — drop the new PDF(s) into `data/cookbooks/`, re-run
  the ingestion script. Because the pipeline is designed to upsert-by-recipe-
  identity, this does not duplicate or disturb previously-ingested recipes, and
  requires no schema or architecture change — only new Pinecone vectors (and,
  incidentally, new `Recipe` rows in SQLite the first time each new recipe is
  retrieved by some future Goal, per Section 4.2).
