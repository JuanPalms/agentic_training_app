# SPEC: fit_coach MVP — Goal-Driven Workout + Diet Generation

Status: Draft v6 — implementation-ready, zero open items in Section 4. `target_amount` removed from the Goal schema; R3's caloric formula fully locked per goal_type; sync generation confirmed as the deliberate MVP tradeoff; protein target (2.0 g/kg) locked uniformly across all three goal_types; NEW: R5 adds a real cookbook-PDF ingestion pipeline into Pinecone, replacing the earlier recipe-corpus placeholder — this is a genuine scope addition, not a wording change.
Owner: product (this doc) — implementation split across backend-developer, ai-engineer, domain-architect per CLAUDE.md ownership boundaries.

## 1. High-Level Summary

The fit_coach MVP delivers a thin, end-to-end slice across both core domains at once:
a single user submits one structured **Goal** (e.g. "lose weight over 8 weeks,
4 days/week available, 60-minute sessions, gym_basico equipment, intermedio
experience, 5 days of meals, likes Mexican and Japanese food"), and the system
generates, in the same request/flow, both a **WorkoutPlan** and a **Meal/diet plan**
derived from that goal. This is validated purely through the FastAPI backend
(docs/Postman) — no web UI in this phase, no auth, no multi-user, no persistence of
progress over time. The goal is to prove the "one Goal drives two coordinated
domains" model end-to-end, not to build either domain to full depth. As of this
revision, the recipe side of that model is grounded in a real ingested cookbook
corpus (R5), not a hand-curated placeholder list.

## 2. Context

Per `.claude/agents/CLAUDE.md`, fit_coach's domain model treats Goal as the entity
that links WorkoutPlan and Meal/nutrition together — they are one system, not two
disconnected features. This MVP is the first vertical proof of that model. Stack:
SQLite/SQLModel + FastAPI (backend-developer), Bedrock + Pinecone RAG/agents
(ai-engineer), local-first with Pinecone as the sole cloud dependency. No React
Native/web client work happens yet; API-first only.

The real MVP exercise catalog now exists at
`src/agentic_training_app/config/catalogo_ejercicios.yaml` — 63 exercises, each with
`nombre`, `grupo_muscular` (8 values: pecho, espalda, piernas, hombros, brazos, core,
gluteos, pantorrillas), `patron_movimiento` (8 values, e.g. empuje_horizontal,
traccion_vertical, dominante_rodilla, bisagra_cadera, aislamiento_puro,
core_estabilidad, etc.), `equipo_minimo` (ordinal: `casa` < `gym_basico` <
`gym_completo`), and `nivel_minimo` (ordinal: `principiante` < `intermedio` <
`avanzado`). The catalog does not include sets/reps/rest — those remain an R2-agent
decision per goal, as already specified. This replaces the earlier "~15-20 exercise
placeholder estimate" referenced in prior drafts of this spec.

The recipe corpus, likewise, is no longer a placeholder: real cookbook source
material (1-3 text-selectable PDFs) will be added under `data/cookbooks/` and
ingested into the Pinecone recipe-corpus namespace via a new pipeline (R5). This
replaces the earlier "~15-20 team-curated placeholder recipes, real sourcing
deferred" framing used in prior drafts of this spec.

## 3. Requirements

### R1 — Structured Goal creation
**Behavior:** Client (Postman/docs) submits a Goal via a structured form-style
payload — not free text parsed by an LLM. Required fields:
- `goal_type` (enum, 3 values, confirmed: `lose_weight`, `gain_muscle`,
  `recomposition`)
- `deadline` or `timeframe` (e.g. target date, or number of weeks) — purely
  informational/motivational framing for the plan duration. It does **not**
  drive the caloric formula or any rate-of-change calculation (see R3 — the
  caloric adjustment is now a fixed percentage per `goal_type`, not a
  timeframe-derived rate).
- `days_per_week_available` (int, drives workout scheduling)
- `session_duration_minutes` (enum: `30`, `60`, `90`, `120`, required) — bounds how
  many exercises the R2 agent can realistically fit into a single session; exact
  duration-to-exercise-count mapping is an ai-engineer implementation detail (see
  Section 5), but the constraint itself (duration bounds session content) is
  decided, not open.
- `equipment_available` (enum: `casa` / `gym_basico` / `gym_completo`, required) —
  deliberately reuses the exercise catalog's Spanish `equipo_minimo` vocabulary
  verbatim (not translated to English), so the R2 agent/validation code can do a
  direct ordinal comparison against `exercise.equipo_minimo` with no translation
  layer. This is an intentional, isolated exception to the rest of the Goal
  schema being in English.
- `experience_level` (enum: `principiante` / `intermedio` / `avanzado`, required)
  — same reasoning: reuses the catalog's `nivel_minimo` vocabulary verbatim for
  direct ordinal comparison against `exercise.nivel_minimo`.
- `meal_days` (int, 1-7, required) — how many days of meals the user wants
  generated in this cut; independent from `days_per_week_available` (a user may
  train 4 days/week but only want 3 days of meals planned, e.g. because they eat
  similarly on other days or plan those themselves).
- `cuisine_preferences` (list of strings, e.g. `["mexican", "japanese"]`, drives
  recipe retrieval; must overlap with the cuisines actually covered by the
  ingested cookbook corpus — see R5 — for retrieval to have anything to draw on)
- `current_weight_kg` (numeric, required — needed for the Mifflin-St Jeor caloric
  target calculation and the protein macro target, see R3)
- `height_cm` (numeric, required — same)
- `age` (int, required — same)
- `sex` (enum, biological, required for the Mifflin-St Jeor formula — e.g.
  `male`/`female`; exact enum values/handling of intersex or non-binary users
  left to backend-developer as an implementation detail, but the field is
  required because the confirmed formula needs it)
- `activity_level` (enum, required — e.g. `sedentary`, `light`, `moderate`,
  `active`, `very_active` — drives the TDEE activity multiplier)

**`target_amount` is explicitly REMOVED from the Goal schema** (not just for
`recomposition` — for all three `goal_type` values). Rationale (confirmed): the
amount of weight/body-composition change should be a natural consequence of
adhering to the generated diet + workout plan over the stated timeframe, not a
fixed numeric target the user sets and the system engineers backward from. No
field in this schema represents a kg/percentage target; `deadline`/`timeframe`
is retained only as informational framing (see above), not as a rate-of-change
input.

**Confirmed synchronous behavior:** on submission, the Goal is persisted and the
request **blocks synchronously** until both the WorkoutPlan (R2, agentic
multi-step) and the Meal/diet plan (R3, RAG retrieval against the
already-ingested corpus — see R5) are fully generated; both are returned in the
same response (or are immediately queryable via R4's GET immediately after). No
background job, no polling endpoint, no queue/worker infrastructure for MVP —
see Section 5 for the accepted tradeoff (potentially slow requests, tens of
seconds) this implies. This latency tradeoff assumes R3 only ever performs
*retrieval* against an already-indexed corpus at request time — R5's ingestion
pipeline runs separately, ahead of time, not inside this request path (see R5).

### R2 — WorkoutPlan generation from Goal + real curated Exercise catalog (agentic, multi-step)
**Decided architecture:** implemented as a multi-step agent (e.g. LangGraph),
owned by ai-engineer per CLAUDE.md's ownership boundary ("anything that calls
Bedrock or Pinecone... or a LangGraph/LangChain agent"). This was an explicit
user choice after reviewing tradeoffs (direct-context vs. RAG vs. agentic):
agentic was chosen over the simpler direct-context approach specifically to
leave room for future extensibility (e.g. week-over-week progression logic),
even though that extensibility is out of scope for this MVP.

**Exercise source:** the real MVP catalog at
`src/agentic_training_app/config/catalogo_ejercicios.yaml` (63 exercises; see
Section 2 for schema). This is not a placeholder estimate anymore — it's the
actual MVP content, though still hand-curated by the team rather than sourced
from a licensed external database (see Section 7).

Proposed steps (ai-engineer to finalize exact implementation):
1. Propose a muscle-group split across the `days_per_week_available` training days.
2. Assign specific exercises per muscle group per day, drawn only from the valid
   exercise catalog, and constrained by `session_duration_minutes` (fewer
   exercises per session for shorter durations, more for longer — exact
   mapping/formula is an ai-engineer implementation detail; the count/distribution
   of exercises per session is intentionally not fixed by this spec, it's a
   function of duration and the agent's own logic).
3. Assign sets/reps/rest per exercise given `goal_type` (e.g. higher-rep framing
   for fat loss, progressive-overload framing for muscle gain, a hybrid framing
   for recomposition — exact rep/set scheme per goal_type left to ai-engineer).
4. A code-level validation step (not just an LLM self-check) that verifies the
   full output against the exercise catalog (no invented exercises/IDs), against
   the equipment/level constraint below, and basic structural constraints
   (e.g. correct day count, no empty days) before finalizing.

**Hard constraint (equipment + experience filtering):** the agent may only
assign an exercise if BOTH:
- `exercise.equipo_minimo <= Goal.equipment_available` (ordinal, per the
  `casa < gym_basico < gym_completo` ordering documented in the catalog file's
  header comments), AND
- `exercise.nivel_minimo <= Goal.experience_level` (ordinal, per the
  `principiante < intermedio < avanzado` ordering, same source).
This must be enforced by the code-level validation step (step 4 above), not left
to the LLM's judgment alone.

**Behavior (unchanged from prior drafts):** the resulting WorkoutPlan spans
`days_per_week_available` days, assigns muscle groups/exercises per day (no two
days identical unless the plan only has 1-2 days/week), and every exercise entry
includes sets/reps/rest guidance.

**Clarification on CLAUDE.md:** CLAUDE.md states recipe/exercise suggestions "go
through RAG against Pinecone" and reserves a Pinecone namespace for the exercise
library. That framing does not apply to R2 as scoped here — this is an agentic,
not a retrieval-augmented, approach; no exercise retrieval/RAG lookup occurs for
MVP. This is a decided clarification, not an open tension — CLAUDE.md's exercise
namespace may remain unused for MVP or be repurposed if/when retrieval is
introduced in a later phase.

### R3 — Meal/diet plan generation from Goal via RAG over recipe corpus
**Behavior:** Given a Goal, the system:
1. Derives a caloric target using the **Mifflin-St Jeor formula** (locked,
   confirmed): compute BMR from `current_weight_kg`, `height_cm`, `age`, `sex`,
   apply the `activity_level` multiplier to get TDEE. Then apply a **fixed,
   fully-locked adjustment per `goal_type`** (no per-user variability, no
   `target_amount`/`deadline` influence on the rate):
   - `lose_weight`: TDEE x 0.80 (a 20% deficit below TDEE)
   - `gain_muscle`: TDEE x 1.10 (a 10% surplus above TDEE)
   - `recomposition`: TDEE x 0.90 (a 10% deficit below TDEE — "déficit leve")
   This is the complete, final caloric formula for all three goal types — no
   remaining hedging or "implementation detail" on the deficit/surplus
   percentages themselves.
2. **Additionally derives a protein macro target for every goal, uniformly:
   2.0 g of protein per kg of `current_weight_kg`, applied identically across
   all three `goal_type` values** (`lose_weight`, `gain_muscle`, and
   `recomposition` all get the same 2.0 g/kg figure — not a
   recomposition-specific rule). Rationale (confirmed): 2.0 g/kg sits within
   the standard evidence-based range (1.6-2.2 g/kg) recommended for anyone
   doing resistance training regardless of caloric balance, and R2 always
   generates a workout regardless of `goal_type`, so the resistance-training
   justification for elevated protein applies uniformly. This number is fully
   locked — nothing left to decide on the protein target, only to implement.
3. Runs RAG retrieval against the Pinecone recipe-corpus namespace — populated
   by R5's ingestion pipeline, not a hardcoded/placeholder list — filtered/biased
   toward the Goal's `cuisine_preferences`, but not exclusively — plan should draw
   from multiple cuisines rather than repeating one, per the "interesting, not
   repetitive" requirement.
4. Produces a Meal/diet plan covering exactly `meal_days` days (as chosen by the
   user in the Goal request, 1-7), composed/adapted from retrieved recipes such
   that each day's (or the plan's, per the tolerance model chosen) total caloric
   sum meets the derived caloric target, and the plan's protein content meets
   the 2.0 g/kg target, within a reasonable tolerance (see Acceptance Criteria —
   **note the accuracy caveat in R5**: recipe caloric/macro values are
   themselves LLM/DB-estimated at ingestion time, not measured, so this
   tolerance is being checked against an estimate, not ground truth).
5. **Repeats are expected and acceptable, not a defect.** Users may deliberately
   want the same meal/recipe more than once within their `meal_days` window (e.g.
   they don't want to cook often). The system must not artificially block or
   penalize repeats. The "interesting, not repetitive" requirement instead means:
   when `cuisine_preferences` has more than one entry, the plan as a whole should
   still visibly draw from more than one cuisine across the `meal_days` window —
   it should not, for example, collapse to a single cuisine or a single recipe
   for every day when the user asked for variety and has more than 1 meal day.

### R4 — Retrieve Goal + generated plans
**Behavior:** API exposes read endpoints to fetch a Goal along with its associated
WorkoutPlan and Meal/diet plan, so QA and future clients can verify the linkage
(Goal -> WorkoutPlan, Goal -> Meal plan) is intact — this is the concrete proof of
the "one goal drives both domains" model, not just generation working in isolation.

### R5 — Recipe corpus ingestion pipeline (cookbook PDFs → Pinecone)
**NEW requirement — genuine scope addition, not a wording change.** Real cookbook
source material replaces the earlier "~15-20 team-curated placeholder recipes"
framing entirely; real recipe sourcing is now in scope for this MVP, owned by
ai-engineer per CLAUDE.md ("anything that calls Bedrock or Pinecone... RAG...").

**Input:** 1-3 text-selectable PDF cookbooks (not scanned; no OCR needed),
located at `data/cookbooks/` (a new directory, deliberately separate from
`src/agentic_training_app/config/` — cookbooks are heavier reference/source
material, not small structured config like the exercise catalog). Cookbooks
cover the cuisines already referenced in this spec's examples (Mexican,
Japanese, Italian) — no expansion of `cuisine_preferences` values is implied or
required by this requirement.

**Pipeline steps (ai-engineer to finalize exact implementation):**
1. Extract text from each PDF (text-selectable, so no OCR step needed).
2. Segment/parse extracted text into individual recipes: name, ingredients,
   cuisine (derived from source book or explicit tagging), and preparation
   steps.
3. **Estimate nutritional values (calories, protein, carbs, fat) per
   recipe/serving.** The cookbooks do NOT include this data — only
   ingredients/preparation text — so nutrition must be estimated (e.g. via an
   LLM reasoning over the ingredient list, or a nutrition database/API lookup
   per ingredient, summed per serving). Exact estimation method is an
   ai-engineer implementation detail; the requirement is only that some
   documented, consistent estimation method is used and that the resulting
   values are stored as part of the recipe's retrievable metadata/content for
   R3 to consume.
4. Chunk and embed each recipe (name/ingredients/preparation/estimated
   nutrition) and upsert into the Pinecone recipe-corpus namespace, with
   cuisine (and any other retrieval-relevant metadata) attached for the
   cuisine-filtered retrieval R3 already assumes.

**Critical accuracy risk (explicit, not to be papered over):** because
nutritional values are estimated at ingestion time rather than extracted from
verified source data, R3's caloric/protein tolerance checks (AC8, AC9) are
being validated against an *estimate of an estimate*: the Goal's caloric/protein
target is itself derived from the Mifflin-St Jeor formula (an estimation
formula, not a measurement of the actual user), and now the retrieved recipe's
actual caloric/macro content is also an estimate (LLM- or DB-derived from
ingredients), not verified nutritional ground truth. This compounds
uncertainty on both sides of the tolerance comparison. qa-reviewer should treat
the existing ±10% tolerance placeholders in AC8/AC9 as validating against
estimated, not measured, nutritional data — this is a known MVP accuracy
limitation, explicitly accepted for this phase, not a defect to file against
R3/R5 individually.

**Ingestion is NOT part of the synchronous `POST /goals` request path.** R1's
accepted latency tradeoff (Section 5) assumed R3 only performs retrieval against
an already-indexed corpus at request time. This pipeline runs separately —
ahead of time, as a distinct ingestion step (e.g. a standalone script/command
run once per cookbook set, or re-run when cookbooks change) — never triggered
by or embedded in a Goal-creation request. Exact idempotency/re-run behavior
(e.g. whether re-running safely upserts without duplicating vectors) is an
ai-engineer implementation detail, but the requirement that ingestion is
decoupled from the request path is not.

## 4. Ambiguities / Open Questions

**Zero substantive open questions remain in this spec as of this revision.** All
items raised across prior drafts have been explicitly resolved:
- Meal plan cadence — resolved: user-chosen `meal_days`, 1-7, not a fixed week.
- Caloric target formula — **fully resolved for all three goal types**:
  Mifflin-St Jeor + activity multiplier for TDEE, then a fixed percentage per
  `goal_type` (lose_weight -20%, gain_muscle +10%, recomposition -10%).
- Protein macro target — **fully resolved, uniform across all three goal
  types**: 2.0 g/kg of `current_weight_kg`, identical for `lose_weight`,
  `gain_muscle`, and `recomposition`.
- Exercise-generation architecture — resolved: agentic/multi-step (LangGraph),
  not RAG, not plain direct-context.
- Exercise catalog content — resolved: real 63-exercise catalog now exists at
  `src/agentic_training_app/config/catalogo_ejercicios.yaml`, no longer a
  placeholder estimate.
- Equipment/experience-level filtering for R2 — resolved: hard ordinal
  constraint (`equipo_minimo <= equipment_available`, `nivel_minimo <=
  experience_level`), enforced in code, not left to the LLM.
- `target_amount` field — resolved: removed entirely from the Goal schema for
  all goal types; not replaced by anything. `deadline`/`timeframe` remains but
  is informational only.
- Synchronous vs. async generation — resolved: confirmed synchronous for MVP,
  as a deliberate tradeoff (see R1 and Section 5). No longer an open question.
- Recipe corpus sourcing — resolved: real cookbook PDFs + a real ingestion
  pipeline (R5) are now in scope, replacing the earlier team-curated
  placeholder framing entirely.

This is not the same as saying the resulting data is high-fidelity: R5's
nutrition-estimation accuracy limitation (see R5) is an explicitly accepted
known limitation of this MVP, not an open question needing a decision — the
decision (estimate via LLM/DB lookup, accept the compounded uncertainty) has
already been made.

This spec is considered implementation-ready for domain-architect handoff.

## 5. Implementation Notes (non-binding — architecture owned by domain-architect / ai-engineer / backend-developer)

- Exercise catalog: real MVP content at
  `src/agentic_training_app/config/catalogo_ejercicios.yaml`, 63 exercises,
  hand-curated by the team (not from a licensed external database — that
  distinction still holds, see Section 7). Fields: `nombre`, `grupo_muscular`
  (8 values), `patron_movimiento` (8 values), `equipo_minimo` (ordinal, 3
  levels), `nivel_minimo` (ordinal, 3 levels). No sets/reps/rest in the catalog
  — the R2 agent decides those per goal, as before.
- Recipe corpus: real MVP content sourced from 1-3 cookbook PDFs at
  `data/cookbooks/`, ingested via the R5 pipeline into the Pinecone
  recipe-corpus namespace. This replaces the earlier "~15-20 team-curated
  placeholder recipes, sourcing deferred" note from prior drafts — recipe
  sourcing is resolved and in scope now, not deferred.
- Recipe corpus indexing into Pinecone (namespace: recipe corpus) — i.e. R5's
  pipeline — and R3's retrieval logic are both ai-engineer's responsibility.
- Exercise catalog for MVP does not need Pinecone indexing/retrieval given the
  decided agentic approach (R2) — the catalog can be loaded directly (e.g. from
  the YAML file) as context for the agent's exercise-assignment step, or mirrored
  into SQLite; ai-engineer to decide the concrete representation. The Pinecone
  exercise namespace referenced in CLAUDE.md is not required for this MVP.
- The multi-step agent for R2 (LangGraph or equivalent) is ai-engineer's
  responsibility, including the code-level validation step against the exercise
  catalog and the equipment/experience-level ordinal constraint.
- ai-engineer must document, before implementation: (a) the
  session-duration-to-exercise-count mapping for R2, and (b) the exact
  nutrition-estimation method used in R5 (LLM-based ingredient reasoning vs. a
  nutrition DB/API lookup, or some combination) — the protein macro target
  itself (2.0 g/kg) is fully locked and needs no further decision, but *how the
  recipe's own nutritional content is estimated* at ingestion time does need a
  documented method so QA has something concrete to test tolerances against.
- **Synchronous generation, confirmed tradeoff:** the Goal POST endpoint will
  block for the full duration of R2's multi-step agent run plus R3's RAG
  retrieval/composition — plausibly tens of seconds. This is an accepted MVP
  tradeoff in exchange for avoiding any job-queue/worker infrastructure,
  consistent with the local-first, no-extra-infra guardrail in CLAUDE.md. No
  polling/background-job endpoint is in scope; backend-developer should set
  client-facing timeout expectations accordingly (e.g. document a generous
  request timeout in the API docs) rather than introducing async
  infrastructure to work around it. This tradeoff depends on R5's ingestion
  running out-of-band, ahead of time — R3 must only ever retrieve, never
  ingest, inside the request path.
- SQLite schema for Goal/WorkoutPlan/Exercise/Meal/Recipe relationships is
  backend-developer's responsibility; this spec only requires that the
  relationships in the domain model (Goal -> WorkoutPlan, Goal -> Meal) be
  queryable per R4. Schema must also accommodate the full set of Goal fields
  from R1 (goal_type [3 values], deadline/timeframe [informational only],
  session_duration_minutes, equipment_available, experience_level, meal_days,
  current_weight_kg, height_cm, age, sex, activity_level). There is no
  `target_amount` field to accommodate — do not add one. The Meal/diet plan
  schema must have room for a protein (g) figure per day/plan, computed per the
  locked 2.0 g/kg formula, and each Meal/Recipe reference should be traceable
  back to its source (e.g. a `pinecone_id` or similar) per R5's ingestion
  output, per AC19.
- No auth layer; single implicit user, so no `user_id` scoping needed on requests
  for MVP, though the User entity still exists per the domain model (CLAUDE.md).

## 6. Acceptance Criteria (for qa-reviewer)

1. `POST` a Goal with valid structured fields (goal_type, deadline/timeframe,
   days_per_week_available, session_duration_minutes, equipment_available,
   experience_level, meal_days, cuisine_preferences, current_weight_kg,
   height_cm, age, sex, activity_level) returns 2xx with a Goal ID, and the
   response includes an associated WorkoutPlan and Meal/diet plan — both
   non-empty, returned synchronously in the same response (no polling
   required).
2. Submitting a Goal with `days_per_week_available = N` returns a WorkoutPlan with
   exactly N training days.
3. Every exercise referenced in the returned WorkoutPlan exists in the real
   exercise catalog (`catalogo_ejercicios.yaml`) — no invented exercise
   names/IDs — enforced by R2's code-level validation step, testable by
   cross-referencing plan output against the catalog file.
4. Every exercise entry in the WorkoutPlan includes sets, reps, and rest/method
   guidance (non-null, non-empty).
5. Every exercise in a returned WorkoutPlan satisfies both:
   `exercise.equipo_minimo <= Goal.equipment_available` and
   `exercise.nivel_minimo <= Goal.experience_level` (per the ordinal orderings
   documented in the catalog file's header comments). No exercise above the
   Goal's declared equipment or experience level should ever appear.
6. Submitting a Goal missing or with an invalid value for `equipment_available`
   or `experience_level` (e.g. missing, or a value outside the 3 allowed enum
   values) returns a 4xx validation error.
7. The number of exercises assigned per session is not fixed/hardcoded by this
   spec — it should plausibly vary with `session_duration_minutes` (e.g. a
   30-minute session should not receive the same exercise count as a 120-minute
   session for the same goal/days-per-week); exact expected counts are
   deliberately not specified here, but QA should sanity-check that shorter
   sessions are not overloaded and longer sessions are not trivially short, per
   whatever mapping ai-engineer documents.
8. The returned Meal/diet plan's total caloric sum is within an agreed tolerance
   (placeholder: +/-10%, exact number to be confirmed with ai-engineer/
   backend-developer) of the caloric target computed as: TDEE (Mifflin-St Jeor +
   activity multiplier) x 0.80 for `lose_weight`, x 1.10 for `gain_muscle`, or
   x 0.90 for `recomposition`. QA should independently recompute this from the
   submitted weight/height/age/sex/activity_level/goal_type and compare — the
   formula is fully locked for all three goal types, no exceptions. **Known
   accuracy caveat (see R5):** the recipe side of this comparison (each
   recipe's caloric content) is itself an LLM/DB-estimated value produced
   during R5's ingestion, not measured ground truth — QA is validating
   estimate-against-estimate, not estimate-against-measurement. This is an
   accepted MVP limitation, not a bug to file against R3 alone.
9. **For every `goal_type` (`lose_weight`, `gain_muscle`, and
   `recomposition` alike)**, the returned Meal/diet plan reflects a protein
   macro target of 2.0 g x `current_weight_kg` (within an agreed tolerance,
   same placeholder +/-10% pending confirmation), presented as an explicit
   protein figure in the plan's macro breakdown. QA should independently
   recompute the expected protein grams from the submitted `current_weight_kg`
   and confirm it is present and correctly applied regardless of `goal_type` —
   this is not recomposition-specific. Same accuracy caveat as AC8 applies:
   the recipe-side protein content is R5-estimated, not measured.
10. The returned Meal/diet plan contains exactly `meal_days` days worth of meals.
    When `cuisine_preferences` has more than one entry and `meal_days` > 1, the
    plan reflects more than one cuisine somewhere across the window. Repeated
    recipes/meals within the plan are explicitly NOT a violation and must not be
    flagged or blocked by the system.
11. Submitting a Goal missing a required structured field (e.g. no
    `days_per_week_available`, `meal_days`, `activity_level`,
    `session_duration_minutes`, `equipment_available`, or `experience_level`)
    returns a 4xx validation error, not a silent default or an LLM-guessed value.
12. Submitting a Goal with `meal_days` outside 1-7 (e.g. 0 or 8) returns a 4xx
    validation error.
13. Submitting a Goal with a `goal_type` outside the 3 allowed values, or a
    `session_duration_minutes` outside {30, 60, 90, 120}, returns a 4xx
    validation error.
14. Submitting a Goal that includes a `target_amount` field is either rejected
    (4xx, if the API is strict about unknown fields) or silently ignored
    without affecting generation (if the API allows extra fields) — but in no
    case should a submitted `target_amount` value influence the generated
    WorkoutPlan or Meal/diet plan's caloric target. Confirms the field is
    truly removed from the domain logic, not just from documentation.
15. `GET` on a Goal returns its linked WorkoutPlan and Meal plan (proving the
    Goal -> both-domains relationship, not just that generation ran once).
16. No endpoint in this MVP requires an auth token/login step.
17. No endpoint or schema field exists for logging workouts/meals eaten, fatigue,
    or weekly check-ins (confirms out-of-scope boundary is respected).
18. No endpoint requires polling for generation status — the Goal POST response
    (or an immediately-subsequent GET) already contains the fully-generated
    WorkoutPlan and Meal/diet plan, confirming synchronous generation.
19. Every recipe referenced in a returned Meal/diet plan is traceable to the
    ingested cookbook corpus (e.g. via a stored `pinecone_id`/source reference
    per R5), not from any other placeholder/hardcoded recipe list — confirming
    R3 is actually drawing from R5's real ingested content, not leftover
    placeholder data.
20. R5's ingestion pipeline runs as a distinct, standalone step, separate from
    and prior to any `POST /goals` request — submitting a Goal must never
    trigger PDF parsing/ingestion inline, and a `POST /goals` request timed
    against an already-ingested corpus should not include cookbook
    parsing/embedding time. (Exact idempotency/re-run behavior of the
    ingestion step itself is not specified here — left to ai-engineer.)

## 7. Out of Scope (explicit)

- **Progress logging / adaptive loop**: reporting fatigue, weekly check-ins, and
  any plan adjustment based on logged history. Deferred to a future phase; noted
  in CLAUDE.md as a plausible future LangGraph candidate, not needed now. (Note:
  R2's agentic approach is chosen partly to ease future extensibility here, but
  no progression/adaptation logic is implemented in this MVP.)
- **Auth / multi-user**: single implicit user, no login, no user-scoping of data.
- **Web UI / any client**: MVP is validated via FastAPI docs/Postman only. Local
  web client and React Native reuse are later phases.
- **Exercise data still hand-curated (not licensed):** unlike the recipe corpus
  (now sourced from real cookbook PDFs, R5), the exercise catalog remains
  team-curated rather than pulled from a licensed external exercise database.
  This is a narrower, separate caveat — worth keeping on record, but not a
  placeholder-content gap the way recipes used to be.
- **Plan editing/regeneration flows**: this MVP covers generation on initial Goal
  submission only; no "regenerate my plan" or manual-edit endpoints are in scope.
- **Any hosted deployment/infra beyond Pinecone + Bedrock**: local-first guardrail
  from CLAUDE.md remains in force; no servers to deploy/manage. No async job
  queue/worker infra, per the confirmed synchronous-generation decision.
- **Exercise retrieval/RAG**: explicitly not part of this MVP given the agentic
  decision in R2; the Pinecone exercise-library namespace is unused for now.
- **Numeric weight/body-composition targets**: no `target_amount` or equivalent
  field exists; the system does not track or validate progress toward a
  specific kg/percentage goal. Weight/composition change is an expected
  consequence of following the plan, not a tracked/engineered target in this
  MVP (also consistent with progress-logging being out of scope).
- **Other macros beyond protein**: this spec locks a protein target (2.0 g/kg)
  uniformly across goal types, but does not specify fat/carb macro splits or
  targets — left to ai-engineer/backend-developer as an unconstrained
  implementation detail, since no decision was requested or made on those.
- **Verified/measured nutritional ground truth**: R5 explicitly estimates
  recipe nutrition (calories/macros) via LLM or nutrition-DB lookup from
  ingredient lists, not from lab-verified or manufacturer-provided nutritional
  data. Sourcing/validating true measured nutritional ground truth is out of
  scope for this MVP (see R5's accuracy caveat).
- **OCR / scanned-PDF support**: R5 assumes text-selectable PDFs only; scanned
  cookbook images requiring OCR are out of scope for this MVP.
- **Cuisine expansion beyond what's already covered**: R5's 1-3 cookbooks cover
  the cuisines already referenced in this spec's examples (Mexican, Japanese,
  Italian); broadening `cuisine_preferences` beyond that is out of scope until
  more source material is added.
