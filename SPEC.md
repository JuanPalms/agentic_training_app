# SPEC: fit_coach MVP — Goal-Driven Workout + Diet Generation

Status: Draft v10 — **replaces Draft v9's day-aware sequential-generation
portion-balance guardrail (R3 step 6) after real production testing against
Bedrock revealed a concrete, reproducible design-level failure mode, not just
a code bug** (see R3 step 6a for the full account, including the actual
observed example: a well-quantified "tacos de pescado" meal — 120g filete de
pescado, 60g tortilla, 200g col — was rejected three times because its
aggregate grams-per-caloric-weight ratio (~1,100) didn't match that day's
running average (~2,557), itself inflated by an unrelated meal that used 400g
of chicken; after three rejections the system fell back to the deterministic,
**quantity-less** fallback, recreating — via the very mechanism meant to fix
portion imbalance — the "meal with no quantities" problem that had already
been solved separately). Draft v9's sequential, day-aware generation +
aggregate ratio guardrail is **retired, not merely tuned** — see R3 step 6a
for why a tolerance-band fix was judged insufficient. It is replaced by R3
step 6b: **independent/parallel slot generation is restored (as in Draft v8)**,
plus a new **per-day, post-hoc LLM-judge** that reviews an already-generated
day's meals and may apply bounded, light portion/quantity edits (never a full
recipe regeneration) across at most 2 correction rounds, governed by a hard
safety net: a judge edit may never replace a meal that already has valid
quantities with one that lacks them. This is "Option 2" from Draft v9's own
three-way evaluation (previously evaluated and deliberately set aside,
now activated in light of Draft v9's production failure). All Draft v8
decisions remain unchanged: `catalogo_recetas_base.yaml` as R3's exclusive
recipe-selection source, R5 as style/flavor-inspiration-only with no
nutrition data, the nutrition-estimation chain (catalog `macros_referencia`
-> LLM per-Goal adjustment), `wants_snack`, and AC19's catalog-based
traceability requirement.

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
revision, R3's concrete recipe suggestions are generated/adapted from a curated
recipe catalog (`catalogo_recetas_base.yaml`, analogous to the exercise
catalog) — the ingested cookbook corpus (R5) is used only as style/flavor
inspiration for how the LLM writes the adaptation, not as the source of which
recipe gets served, and carries no nutritional data at all. **As of Draft v10,
meal slots within a day are generated independently/in parallel again (as in
Draft v8) — Draft v9's sequential, day-aware generation requirement is
reverted (see R3 step 6a).** Instead, a separate, post-hoc, per-day LLM-judge
pass reviews each day's already-generated meals and may apply bounded, light
portion-quantity edits to reduce within-day portion imbalance, without ever
regenerating a recipe from scratch and without ever discarding valid
quantities in favor of the quantity-less deterministic fallback (see R3 step
6b).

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
material (1-3 text-selectable PDFs) has been added under `data/cookbooks/` and
ingested into the Pinecone recipe-corpus namespace via the R5 pipeline. As of
this revision, however, this corpus's *role* changes (see below and R3): it is
retained, but demoted from "sole recipe source" to "style/flavor inspiration
only," and (as of Draft v8) no longer carries any nutritional metadata at all
(see R5).

**NEW (this revision) — recipe catalog, analogous to the exercise catalog.** A
new curated recipe catalog exists (or is to be created) at
`src/agentic_training_app/config/catalogo_recetas_base.yaml`. It is
hand-curated by ai-engineer, LLM-assisted for the initial draft and reviewed
before being treated as final — the same process already used to produce
`catalogo_ejercicios.yaml`. It must contain a **minimum of 3 entries per
`meal_type` x `cuisine` combination**: 4 `meal_type` values (`desayuno`,
`comida`, `cena`, `colacion`) x 4 `cuisine` values (`mexicana`,
`japonesa_fusion`, `general_simple`, `mediterranea`) = 16 combinations x 3
minimum = **~48 entries minimum**. The `colacion` combinations (~12 entries)
must exist in the catalog regardless of whether any individual Goal actually
uses them — coverage is a property of the catalog, not conditional on a
particular Goal's `wants_snack` value (see R1). Each catalog entry includes:
- `nombre`
- `meal_type` (one of the 4 enum values above)
- `cuisine` (one of the 4 enum values above)
- `ingredientes_base` (list of ingredients, no exact quantities — quantities
  are decided by the LLM at generation time in R3, scaled to the Goal's
  caloric/protein target for that slot)
- `prep_basica` (summary-level preparation steps, not a full step-by-step
  recipe — the LLM expands/adapts this in R3)
- `macros_referencia` (approximate calories/protein/carbs/fat per serving —
  reference values only, an estimate, not the final per-Goal-adjusted macros
  that R3 produces). **This is now the only nutrition-estimation surface in
  the whole pipeline** — R5's ingested PDF corpus carries no nutritional data
  at all as of Draft v8 (see R5).

**No change to this catalog's schema for the portion-balance work, across
either Draft v9 or Draft v10 (explicit, confirmed):** neither the retired
Draft v9 mechanism nor its Draft v10 replacement (R3 step 6) require adding
per-ingredient base quantities or any other new field to this catalog. This
section's schema (as described above) remains exactly as specified since
Draft v8.

This catalog is the **primary** source for R3's concrete recipe suggestions —
a redefinition of the recipe corpus's role relative to Draft v6, where the
ingested PDF corpus (R5) was the sole recipe source. R5's ingested corpus is
retained but demoted to a secondary, **style/flavor-inspiration-only** role
(see R3 for the explicit mechanics of how these two sources combine).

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
- `wants_snack` (bool, required, must be submitted explicitly — not silently
  inferred or defaulted from any other field) — **NEW (this revision)**,
  independent of `meal_days` (which represents planned *days*, not meals per
  day). When `true`, every day of the generated Meal/diet plan includes a 4th
  meal slot of `meal_type = colacion`, in addition to desayuno/comida/cena. When
  `false`, every day has exactly 3 slots (desayuno/comida/cena). Whether the API
  requires the field on every request or allows a default value when omitted is
  a backend-developer implementation detail, but the underlying behavior
  (3 vs. 4 slots per day) must never be inferred implicitly from
  `cuisine_preferences` or any other field.
- `cuisine_preferences` (list of strings, e.g. `["mexican", "japanese"]`, drives
  recipe retrieval; must overlap with the cuisines actually covered by
  `catalogo_recetas_base.yaml` — see Section 2 and R3 — for the catalog-driven
  selection to have anything to draw on. See Section 7 for the note on cuisine
  coverage being gated by the catalog, not by the R5 PDF corpus.)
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
multi-step) and the Meal/diet plan (R3, catalog-driven generation, see R3) are
fully generated; both are returned in the same response (or are immediately
queryable via R4's GET immediately after). No background job, no polling
endpoint, no queue/worker infrastructure for MVP — see Section 5 for the
accepted tradeoff (potentially slow requests, tens of seconds — now
potentially longer given R3's per-slot generative step, see Section 5) this
implies.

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

### R3 — Meal/diet plan generation from Goal via catalog-driven recipe generation (LLM adapts catalog entries; ingested cookbook corpus is style-only inspiration)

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
3. **NEW (this revision) — per-slot catalog-driven recipe generation.** For
   every meal slot needed by the plan (desayuno, comida, cena — plus colación
   if `Goal.wants_snack = true` — repeated for each of `meal_days` days), the
   system:
   a. **Selects the recipe's identity from `catalogo_recetas_base.yaml`
      exclusively.** Filters catalog entries by that slot's `meal_type`
      and biases (but does not restrict exclusively) toward the Goal's
      `cuisine_preferences`, honoring the same "interesting, not repetitive"
      principle as before (when `cuisine_preferences` has >1 entry, the plan
      as a whole should draw from more than one cuisine across `meal_days`).
      Filtering is a direct lookup against the small catalog — RAG/embedding
      retrieval is not required, though ai-engineer may add embedding-based
      selection if it proves useful; either way, **this step is the only one
      that decides *which dish* gets served.**
   b. **Separately, and only for style/flavor influence — never for recipe
      selection —** the system may retrieve 0 or more passages from the
      Pinecone recipe-corpus namespace (R5's ingested cookbook PDFs), filtered
      by the same cuisine, to give the LLM stylistic/flavor grounding (e.g.
      typical seasoning choices, real-world phrasing, plating language) when it
      writes the adapted preparation text in step (c). **This retrieval must
      never determine or override which dish is served** — that decision was
      already made exclusively in step (a). **Nor does it ever supply
      nutritional values** — R5's corpus carries no macro/calorie data as of
      Draft v8 (see R5); the only nutrition figures involved are the catalog's
      `macros_referencia` and the LLM's adjustment in step (c) below. If no
      relevant PDF-corpus passage exists for that cuisine, the LLM proceeds
      using only the catalog entry; style-inspiration from R5 is optional
      enrichment, not a hard dependency. This is an explicit, deliberate
      narrowing of R5's role relative to Draft v6 (where the PDF corpus was
      the sole recipe source) — implementers must not treat R5 retrieval as a
      fallback recipe or nutrition source when the catalog "runs out," because
      with the ~48-entry minimum catalog (Section 2) it is not expected to run
      out for MVP's 4x4 meal_type/cuisine matrix.
   c. The LLM **generates/adapts a concrete recipe** (ingredient list with
      quantities, preparation steps, and macros adjusted for that slot's
      portion of the day's caloric/protein target) *inspired by* the catalog
      entry chosen in (a), optionally *style-influenced by* the corpus passage
      retrieved in (b). This is generated/adapted content — not a verbatim copy
      of the catalog entry's `prep_basica`, and not a verbatim copy of any
      PDF-corpus passage. See AC19 for the resulting traceability requirement.
      **As of Draft v10, this step is again performed independently per slot
      (no dependency on other same-day slots' output at generation time — see
      step 6a/6b below); the day-level portion-balance pass happens afterward,
      separately, per step 6.**
4. Produces a Meal/diet plan covering exactly `meal_days` days (as chosen by the
   user in the Goal request, 1-7), with each day containing 3 slots
   (desayuno/comida/cena) or 4 slots (adding colación) per `Goal.wants_snack`,
   such that each day's (or the plan's, per the tolerance model chosen) total
   caloric sum meets the derived caloric target, and the plan's protein content
   meets the 2.0 g/kg target, within a reasonable tolerance (see Acceptance
   Criteria — **note the compounded accuracy caveat**: the catalog's
   `macros_referencia` are themselves estimates, and the LLM's per-Goal macro
   adjustment in step 3c is an additional estimation layer on top of that, so
   this tolerance is being checked against a twice-estimated figure, not
   ground truth — see Section 5 and AC8/AC9).
5. **Repeats are expected and acceptable, not a defect.** Users may deliberately
   want the same meal/recipe more than once within their `meal_days` window (e.g.
   they don't want to cook often). The system must not artificially block or
   penalize repeats. The "interesting, not repetitive" requirement instead means:
   when `cuisine_preferences` has more than one entry, the plan as a whole should
   still visibly draw from more than one cuisine across the `meal_days` window —
   it should not, for example, collapse to a single cuisine or a single recipe
   for every day when the user asked for variety and has more than 1 meal day.
6. **Within-day portion-balance mechanism — Draft v9 retired after production
   testing; replaced by Draft v10's post-hoc per-day judge.**

   #### 6a. Historical record: Draft v9's mechanism and why it was retired (kept explicit, not deleted)

   Draft v9 introduced day-aware, sequential slot generation (fixed order per
   day; each slot's generation call received a running summary of prior
   same-day slots' total ingredient quantity and caloric weight) plus a
   deterministic guardrail: compute `ratio = total_generated_grams_ml /
   slot_caloric_weight` per slot and compare it to the day's running average
   of that ratio, triggering a single bounded corrective retry if a slot fell
   outside an (unlocked, placeholder ±35%) band, then falling back to a
   deterministic, quantity-less scaled-macro fallback if the retry still
   failed.

   **This was implemented and tested against real Bedrock output, and a
   concrete, reproducible design-level failure mode was found — not a code
   bug:** a well-quantified, entirely reasonable "tacos de pescado" meal
   (120g filete de pescado, 60g tortilla, 200g col, etc.) was rejected three
   times in a row by the guardrail, purely because its aggregate ratio
   (~1,100) did not match that day's running average (~2,557) — an average
   which was itself skewed upward by an unrelated meal that used 400g of
   chicken. After three rejections, generation fell through to the
   deterministic fallback, which **has no quantities at all** — meaning the
   very mechanism built to fix "one meal feels disproportionately large/small"
   ended up recreating, for a legitimately well-portioned meal, the "meal with
   no quantities" defect that had already been fixed separately (the
   quantity/unit corrective-retry logic already in `_generate_meal`). This
   confirms in practice the limitation Draft v9 had already flagged as an
   accepted risk ("grams-per-kcal legitimately varies by dish composition")
   but the real-world severity was worse than anticipated: **lighter,
   legitimately lower-density dishes (salads, fish, vegetable-forward meals)
   were systematically penalized relative to heavier, denser dishes (chicken,
   rice) served earlier the same day** — a structural bias against exactly the
   kind of dish a "lose_weight"/`recomposition` plan should be encouraging, not
   penalizing. Given this, product decided the correct fix is not a wider
   tolerance band (which only reduces, not eliminates, the same structural
   bias) but a different mechanism entirely — see 6b. **Draft v9's sequential,
   day-aware generation ordering requirement and its aggregate-ratio guardrail
   are retired as of Draft v10** — superseded, not merely tuned;
   independent/parallel per-slot generation (Draft v8's model) is restored.

   #### 6b. Draft v10 replacement: post-hoc, per-day LLM-judge with bounded, quantity-preserving portion edits

   **Generation reverts to independent/parallel per-slot generation, exactly
   as under Draft v8** — no slot's generation call depends on, or receives
   context from, any other same-day slot's output. This removes Draft v9's
   parallelization-foreclosing latency cost (see Section 5).

   **After all of a day's slots have been independently generated** (each
   already having gone through its own existing quantity/unit corrective-retry
   and deterministic-fallback logic per slot, unchanged from Draft v8/R3 step
   3c), a **separate, post-hoc judge pass runs once per day** (not once per
   whole plan, and never across multiple days at once — scope is confirmed as
   strictly per-day, consistent with the portion-balance problem itself being
   intra-day only):
   - The judge receives that day's full set of already-generated meals —
     their ingredient lists with quantities, calories/macros, and each slot's
     caloric weight (25/35/40/10 per the existing scheme) — and assesses
     whether any meal's overall portion size looks disproportionately large or
     small relative to the day's other meals, given their respective caloric
     weights.
   - **Correction type is confirmed as a light, targeted edit to
     quantities/portions of already-generated meals — never a full recipe
     regeneration.** The judge does not re-invoke the catalog-driven
     recipe-adaptation step (R3 step 3), does not choose a different catalog
     entry, and does not rewrite preparation text/recipe identity — it may
     only adjust the amounts of ingredients already present (and recompute
     the resulting calories/macros consistently with that edit, the same
     "scale deterministically, don't hallucinate" principle already used
     elsewhere in this pipeline).
   - **Bounded to at most 2 correction rounds per day, confirmed, never an
     open-ended loop:** round 1 — judge reviews the day's meals as generated
     and may propose edits; round 2 — judge reviews the (possibly edited)
     result once more and may propose a second round of edits. After round 2,
     whatever the state of each meal is at that point is accepted as final for
     that day, imperfections included — there is no third review, no retry
     loop, no iterating until a "good enough" verdict is reached.
   - **Critical safety net (learned directly from the Draft v9 production
     failure, must be enforced as a hard invariant, not a best-effort
     behavior):** a judge-proposed edit to a given meal must never replace a
     version of that meal which already has valid, well-formed quantities
     with a version that lacks valid quantities (whether because the judge's
     edit output was malformed, empty, or otherwise unusable). If a round's
     edit for a given meal is invalid, that edit is discarded and the **last
     known-valid, quantified version of that meal is retained** — whether that
     was the original R3 step 3c output or an earlier round's valid edit. The
     existing deterministic, quantity-less fallback remains reserved
     **exclusively** for the case where no version of that meal — not the
     original generation, not any judge edit across either round — ever
     produced valid quantities in the first place. In other words: the judge
     pass can only ever move a meal from "has valid quantities" to "has
     different, still-valid quantities," or leave it unchanged — never from
     "has valid quantities" to "has none."
   - This mechanism is "Option 2" from Draft v9's own three-option evaluation
     (day-aware sequential generation vs. post-hoc judge vs. pre-curated
     whole-day templates) — previously evaluated and deliberately deferred in
     Draft v9 pending real-world evidence of whether the lighter mechanism
     (Option 1) would suffice. Draft v9's production failure (6a) is that
     evidence; Option 2 is activated in response.
   - Draft v9's known limitation ("no external ground truth, self-referential
     to the day's own generated output") still applies here in a narrower
     form: the judge's assessment of "disproportionate" is still a
     model-driven qualitative judgment, not a measured ground truth, and its
     own criteria/prompt are ai-engineer implementation details, not locked by
     this spec — but the hard safety net above bounds the *worst-case*
     downside (never worse than Draft v8's original per-slot output for a
     given meal) in a way Draft v9's mechanism demonstrably did not.

### R4 — Retrieve Goal + generated plans
**Behavior:** API exposes read endpoints to fetch a Goal along with its associated
WorkoutPlan and Meal/diet plan, so QA and future clients can verify the linkage
(Goal -> WorkoutPlan, Goal -> Meal plan) is intact — this is the concrete proof of
the "one goal drives both domains" model, not just generation working in isolation.

### R5 — Recipe corpus ingestion pipeline (cookbook PDFs → Pinecone) — now a style/flavor-inspiration source only, no nutrition data
**Role change (this revision):** as of Draft v7, this pipeline's output is no
longer R3's primary recipe source — see R3 step 3, where
`catalogo_recetas_base.yaml` is the exclusive source of *which* recipe gets
served, and this corpus is consulted, if at all, only to influence *how* the
LLM stylistically writes the adaptation. **As of Draft v8, this pipeline no
longer estimates or stores any nutritional values at all** — see below.

**Input:** 1-3 text-selectable PDF cookbooks (not scanned; no OCR needed),
located at `data/cookbooks/` (a new directory, deliberately separate from
`src/agentic_training_app/config/` — cookbooks are heavier reference/source
material, not small structured config like the exercise or recipe catalogs).
Cookbooks cover the cuisines already referenced in this spec's examples
(Mexican, Japanese, Italian) — no expansion of `cuisine_preferences` values is
implied or required by this requirement; concrete cuisine coverage for what
R3 can actually *serve* is gated by `catalogo_recetas_base.yaml` (Section 2),
not by this pipeline (see Section 7).

**Pipeline steps (ai-engineer to finalize exact implementation):**
1. Extract text from each PDF (text-selectable, so no OCR step needed).
2. Segment/parse extracted text into individual recipes: name, ingredients,
   cuisine (derived from source book or explicit tagging), and preparation
   steps.
3. Chunk and embed each recipe (name/ingredients/preparation — **no
   nutritional data**, see below) and upsert into the Pinecone recipe-corpus
   namespace, with cuisine (and any other retrieval-relevant metadata)
   attached for the cuisine-filtered, style-inspiration-only retrieval R3
   step 3b performs.

**Nutrition-estimation step REMOVED (Draft v8, confirmed):** Draft v6 included
a step here that estimated calories/protein/carbs/fat per recipe/serving
(via LLM ingredient reasoning or a nutrition DB/API lookup). Draft v7 flagged
that step as no-longer-load-bearing given R5's narrowed style-only role;
**Draft v8 removes it entirely** — R5 never estimates or stores nutritional
values for any ingested PDF-corpus recipe, since R5 never determines recipe
selection or macros (see R3 step 3), and paying ingestion-time cost/latency
for nutrition data that is never consumed provided no value. Ingested
PDF-corpus recipes are pure text (name/ingredients/preparation/cuisine),
consumed by R3 exclusively for style/flavor grounding (R3 step 3b). **The only
nutrition-estimation surface remaining anywhere in the system is**
`catalogo_recetas_base.yaml`'s `macros_referencia` (Section 2), further
adjusted per-Goal by the LLM at generation time (R3 step 3c).

**Accuracy risk (revised, narrower than prior drafts):** because the recipe
catalog's `macros_referencia` values (Section 2) are estimates (not
lab-verified or measured), and because the LLM further adjusts those macros
per-Goal at generation time (R3 step 3c), R3's caloric/protein tolerance
checks (AC8, AC9) are being validated against an estimate compounded twice
over: the Goal's caloric/protein target is itself derived from the
Mifflin-St Jeor formula (an estimation formula, not a measurement of the
actual user), and the recipe's actual macro content passes through two
further estimation layers (the catalog's reference value, then the LLM's
per-Goal adjustment) before being compared. qa-reviewer should treat the
existing ±10% tolerance placeholders in AC8/AC9 as validating against
estimated, not measured, nutritional data — this is a known MVP accuracy
limitation, explicitly accepted for this phase, not a defect to file against
R3 alone. **This is no longer an R5 concern** — R5 carries no nutritional data
as of this revision (see above); the estimation chain lives entirely in the
catalog + R3's generation step.

**Ingestion is NOT part of the synchronous `POST /goals` request path.** R1's
accepted latency tradeoff (Section 5) assumed R3 only performs retrieval against
an already-indexed corpus at request time — this remains true even though R3's
use of this corpus is now style-inspiration-only (see R3 step 3b, still a
retrieval call, just a narrower-purpose one). This pipeline runs separately —
ahead of time, as a distinct ingestion step (e.g. a standalone script/command
run once per cookbook set, or re-run when cookbooks change) — never triggered
by or embedded in a Goal-creation request. Exact idempotency/re-run behavior
(e.g. whether re-running safely upserts without duplicating vectors) is an
ai-engineer implementation detail, but the requirement that ingestion is
decoupled from the request path is not.

## 4. Ambiguities / Open Questions

**Zero substantive open questions remain in this spec as of this revision.** All
items raised across prior drafts (and the decisions raised in the v7/v8/v9/v10
planning discussions) have been explicitly resolved:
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
- Recipe corpus sourcing (pipeline mechanics) — resolved: real cookbook PDFs +
  a real ingestion pipeline (R5) are in scope, now carrying no nutritional
  data (see below).
- **Recipe catalog vs. ingested PDF corpus role (resolved Draft v7):** they
  coexist, with distinct, non-overlapping roles — `catalogo_recetas_base.yaml`
  is the exclusive source of *which* recipe is served; R5's ingested PDF
  corpus is used only as optional style/flavor inspiration for *how* the LLM
  writes the adaptation. R5 never determines recipe selection.
- **Recipe catalog minimum size (resolved Draft v7):** at least 3 entries per
  `meal_type` x `cuisine` combination (16 combinations, ~48 entries minimum),
  including `colacion` combinations regardless of any given Goal's
  `wants_snack` value.
- **Recipe catalog curation ownership (resolved Draft v7):** ai-engineer,
  LLM-assisted draft, reviewed before treated as final — same process as
  `catalogo_ejercicios.yaml`.
- **Colación / 4th meal slot (resolved Draft v7):** new Goal field
  `wants_snack` (bool), independent of `meal_days`; when true, adds a 4th
  daily `colacion` slot.
- **R5 nutrition-estimation step (resolved Draft v8):** removed entirely.
  R5 carries no nutritional metadata for any ingested PDF-corpus recipe; it is
  consumed by R3 purely as style/flavor text. The sole nutrition-estimation
  chain is now catalog `macros_referencia` -> R3's per-Goal LLM adjustment.
- **Within-day meal portion-balance (resolved Draft v9, REVISED Draft v10
  after production testing):** Draft v9's day-aware sequential generation +
  aggregate ratio guardrail was implemented, tested against real Bedrock
  output, and retired after a concrete, reproducible failure mode was found
  (see R3 step 6a — a legitimately well-portioned, lighter meal was
  systematically penalized relative to a heavier meal served earlier the same
  day, and repeated rejection caused a fallback to quantity-less output).
  **Currently resolved as of Draft v10:** independent/parallel per-slot
  generation is restored, and a separate post-hoc, per-day LLM-judge applies
  bounded (max 2 rounds), light quantity-only edits, governed by a hard
  safety net that never discards already-valid quantities (see R3 step 6b).

This is not the same as saying the resulting data is high-fidelity: the
compounded nutrition-estimation accuracy limitation (see R3 step 4 and R5's
note that it now carries no nutritional data) is an explicitly accepted known
limitation of this MVP, not an open question needing a decision — the decision
(estimate via catalog reference macros + LLM adjustment only, accept the
compounded uncertainty) has already been made. As of Draft v10, the same
"accepted known limitation, not an open question" framing applies to R3 step
6b's judge pass: its qualitative "is this disproportionate" assessment is a
model judgment, not a measured ground truth — but the hard safety net (never
discard valid quantities) is a locked, non-negotiable invariant, not merely a
best-effort behavior, precisely because Draft v9's production failure showed
what happens without one.

This spec is considered implementation-ready for domain-architect handoff.

## 5. Implementation Notes (non-binding — architecture owned by domain-architect / ai-engineer / backend-developer)

- Exercise catalog: real MVP content at
  `src/agentic_training_app/config/catalogo_ejercicios.yaml`, 63 exercises,
  hand-curated by the team (not from a licensed external database — that
  distinction still holds, see Section 7). Fields: `nombre`, `grupo_muscular`
  (8 values), `patron_movimiento` (8 values), `equipo_minimo` (ordinal, 3
  levels), `nivel_minimo` (ordinal, 3 levels). No sets/reps/rest in the catalog
  — the R2 agent decides those per goal, as before.
- **Recipe catalog: `src/agentic_training_app/config/catalogo_recetas_base.yaml`.**
  Minimum ~48 entries (3 per `meal_type` x `cuisine`, 4x4 matrix, see Section
  2). Owned/curated by ai-engineer — LLM proposes an initial draft, ai-engineer
  reviews and finalizes it, mirroring how `catalogo_ejercicios.yaml` was
  produced. Fields per entry: `nombre`, `meal_type`, `cuisine`,
  `ingredientes_base`, `prep_basica`, `macros_referencia`. This is the
  exclusive source R3 uses to decide *which* recipe to serve per slot (see
  R3 step 3a); it does not need Pinecone indexing given its small size — direct
  YAML-driven filtering is sufficient, mirroring the exercise catalog's
  direct-load approach in R2. **It is also now the sole nutrition-estimation
  surface in the pipeline** (see R5). **Unchanged by either the retired Draft
  v9 mechanism or its Draft v10 replacement** — neither required adding
  per-ingredient base quantities or any other new field here (see Section 2).
- Recipe corpus (PDF-derived, R5): real MVP content sourced from 1-3 cookbook
  PDFs at `data/cookbooks/`, ingested via the R5 pipeline into the Pinecone
  recipe-corpus namespace. **As of Draft v7, this corpus is consulted by R3
  only for optional style/flavor inspiration (R3 step 3b), never for recipe
  selection; as of Draft v8, it also carries no nutritional metadata at all**
  — the nutrition-estimation pipeline step is removed entirely, not merely
  deprioritized (see R5).
- Recipe corpus indexing into Pinecone (namespace: recipe corpus) — i.e. R5's
  pipeline — and R3's style-inspiration retrieval logic are both ai-engineer's
  responsibility, as is the direct catalog-filtering logic for R3 step 3a.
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
  nutrition-estimation method used for `macros_referencia` in the recipe
  catalog — **the only nutrition-estimation surface remaining in this
  pipeline, since R5 no longer estimates nutrition at all (see R5)**. The
  protein macro target itself (2.0 g/kg) is fully locked and needs no further
  decision, but *how the catalog's own nutritional content is estimated* does
  need a documented method so QA has something concrete to test tolerances
  against.
- **Latency risk (flagged, not resolved):** R3's step 3 now performs a
  generative LLM call per meal slot (up to 4 slots/day x `meal_days` days —
  e.g. up to 28 generative calls for a 7-day, snack-enabled plan), on top of
  R2's multi-step agent run. This is a materially different latency profile
  than Draft v6's pure-retrieval R3 and may push `POST /goals` well beyond the
  "tens of seconds" tradeoff already accepted in R1/Section 5's original
  framing. This spec does **not** resolve this — ai-engineer/backend-developer
  must validate actual added latency against real Goal payloads and decide
  whether mitigation is needed (e.g. caching identical `meal_type` +
  `cuisine` + caloric-target combinations across repeated days — repeats are
  already explicitly acceptable per R3.5/AC10 — or other approaches). Flagged
  here as an open engineering risk to validate, not a spec requirement to
  implement a specific mitigation.
- **Latency, R3 step 6 (REVISED Draft v10):** Draft v9's sequential,
  day-aware generation requirement — which had deliberately foreclosed
  same-day slot parallelization as an accepted trade-off — is **reverted**.
  Independent/parallel per-slot generation (Draft v8's model) is restored, so
  parallelizing per-slot generation calls (within a day, and across days)
  remains available as a mitigation for the latency risk above, exactly as it
  was before Draft v9. **New latency cost, instead:** one additional post-hoc
  judge pass per day (R3 step 6b), bounded to at most 2 review-and-correct
  rounds — the exact number of LLM calls this implies per day (e.g. whether
  a single combined review+edit call is used per round, or separate
  review/edit calls) is an ai-engineer implementation detail, but the total
  added latency is bounded and per-day (not per-slot, and not proportional to
  `meal_days` x slot count the way Draft v9's per-slot corrective retries
  were) — a materially smaller latency addition than Draft v9's mechanism.
- **Judge criteria are not numerically locked by this spec (REVISED Draft
  v10):** unlike Draft v9's now-retired ±35% aggregate-ratio placeholder, this
  spec does not prescribe a specific numeric threshold/formula for the R3 step
  6b judge's "is this meal disproportionate" assessment — that determination,
  and its exact prompt/criteria, are left to ai-engineer, precisely because a
  rigid numeric ratio was the root cause of Draft v9's production failure
  (6a). The only numerically/behaviorally locked constraints are: max 2
  correction rounds (AC28'), light-edit-only corrections (AC27'), and the
  quantity-preserving safety net (AC29') — all three are hard requirements,
  not tuning parameters.
- **Synchronous generation, confirmed tradeoff:** the Goal POST endpoint will
  block for the full duration of R2's multi-step agent run plus R3's
  catalog-driven, per-slot generation — plausibly tens of seconds or more (see
  latency risk bullet above). This is an accepted MVP tradeoff in exchange for
  avoiding any job-queue/worker infrastructure, consistent with the
  local-first, no-extra-infra guardrail in CLAUDE.md. No polling/background-job
  endpoint is in scope; backend-developer should set client-facing timeout
  expectations accordingly (e.g. document a generous request timeout in the API
  docs) rather than introducing async infrastructure to work around it. This
  tradeoff depends on R5's ingestion running out-of-band, ahead of time — R3
  must only ever retrieve/generate, never ingest, inside the request path.
- SQLite schema for Goal/WorkoutPlan/Exercise/Meal/Recipe relationships is
  backend-developer's responsibility; this spec only requires that the
  relationships in the domain model (Goal -> WorkoutPlan, Goal -> Meal) be
  queryable per R4. Schema must also accommodate the full set of Goal fields
  from R1 (goal_type [3 values], deadline/timeframe [informational only],
  session_duration_minutes, equipment_available, experience_level, meal_days,
  **wants_snack [bool, NEW]**, current_weight_kg, height_cm, age, sex,
  activity_level). There is no `target_amount` field to accommodate — do not
  add one. The Meal/diet plan schema must have room for: a protein (g) figure
  per day/plan (computed per the locked 2.0 g/kg formula); 3 or 4 meal slots
  per day depending on `wants_snack`; and, per recipe, a mandatory reference to
  its `catalogo_recetas_base.yaml` source entry, an optional `pinecone_id`
  reference if a PDF-corpus passage influenced its style, and an explicit
  `is_generated: true` (or equivalent) flag — per R3 step 3 and AC19. **As of
  Draft v10, it should also have room to record, per meal: whether the R3 step
  6b judge pass ran for that meal's day, how many correction rounds actually
  produced an accepted edit (0, 1, or 2), and whether the quantity-preserving
  safety net (AC29') was ever triggered for that meal (i.e. an edit was
  discarded and a prior valid version retained)** — useful for QA
  traceability and for monitoring whether the safety net is firing often in
  practice (which would itself be a signal worth product's attention), not a
  new domain concept.

## 6. Acceptance Criteria (for qa-reviewer)

1. `POST` a Goal with valid structured fields (goal_type, deadline/timeframe,
   days_per_week_available, session_duration_minutes, equipment_available,
   experience_level, meal_days, wants_snack, cuisine_preferences,
   current_weight_kg, height_cm, age, sex, activity_level) returns 2xx with a
   Goal ID, and the response includes an associated WorkoutPlan and Meal/diet
   plan — both non-empty, returned synchronously in the same response (no
   polling required).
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
   accuracy caveat (see R3 step 4 and R5):** the recipe side of this comparison
   is a twice-compounded estimate — the catalog entry's `macros_referencia` is
   an estimate, and the LLM's per-Goal macro adjustment (R3 step 3c) is a
   further estimation layer on top of it — not measured ground truth. This is
   the entire estimation chain as of Draft v8; R5's ingested PDF corpus is not
   part of it (it carries no nutritional data at all). QA is validating
   estimate-against-doubly-estimated-value, not estimate-against-measurement.
   This is an accepted MVP limitation, not a bug to file against R3 alone.
9. **For every `goal_type` (`lose_weight`, `gain_muscle`, and
   `recomposition` alike)**, the returned Meal/diet plan reflects a protein
   macro target of 2.0 g x `current_weight_kg` (within an agreed tolerance,
   same placeholder +/-10% pending confirmation), presented as an explicit
   protein figure in the plan's macro breakdown. QA should independently
   recompute the expected protein grams from the submitted `current_weight_kg`
   and confirm it is present and correctly applied regardless of `goal_type` —
   this is not recomposition-specific. Same accuracy caveat as AC8 applies:
   the recipe-side protein content is catalog-reference-estimated and then
   LLM-adjusted, not measured.
10. The returned Meal/diet plan contains exactly `meal_days` days worth of meals.
    When `cuisine_preferences` has more than one entry and `meal_days` > 1, the
    plan reflects more than one cuisine somewhere across the window. Repeated
    recipes/meals within the plan are explicitly NOT a violation and must not be
    flagged or blocked by the system.
11. Submitting a Goal missing a required structured field (e.g. no
    `days_per_week_available`, `meal_days`, `wants_snack`, `activity_level`,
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
19. **(Rewritten Draft v8.)** Every recipe referenced in a returned
    Meal/diet plan declares an explicit, mandatory primary inspiration source —
    the `nombre`/id of the `catalogo_recetas_base.yaml` entry it was
    generated/adapted from — and is marked with an explicit generation flag
    (e.g. `is_generated: true`), confirming it is generated/adapted content,
    not a verbatim copy of the catalog entry. If a PDF-corpus passage (R5) was
    additionally used for style/flavor influence, a secondary reference (e.g.
    `pinecone_id`) may optionally also be recorded — but its absence must never
    fail this check; the catalog-entry reference is the only mandatory source
    field. A recipe with no catalog-entry reference, or with no generation
    flag, fails this AC. **(Draft v10 note: this AC still applies verbatim to
    any meal a Draft v10 judge pass edits — a judge-edited meal's catalog
    reference and generation flag must be preserved unchanged, since the judge
    only edits quantities, never recipe identity.)**
20. R5's ingestion pipeline runs as a distinct, standalone step, separate from
    and prior to any `POST /goals` request — submitting a Goal must never
    trigger PDF parsing/ingestion inline, and a `POST /goals` request timed
    against an already-ingested corpus should not include cookbook
    parsing/embedding time. (Exact idempotency/re-run behavior of the
    ingestion step itself is not specified here — left to ai-engineer.)
21. **(Draft v7.)** When a Goal is submitted with `wants_snack = true`,
    every day in the returned Meal/diet plan contains exactly 4 meal slots
    (desayuno, comida, cena, colación). When submitted with `wants_snack =
    false`, every day contains exactly 3 slots (desayuno, comida, cena). QA
    should verify slot count/composition on every day of the plan, not just
    the first, and confirm the colación slot's calories/protein contribute
    toward — and are consistent with — the day's overall caloric/protein
    target (AC8/AC9), not treated as "free" or excluded from the tolerance
    check.
22. **(Draft v7.)** For any `meal_type` x `cuisine` combination
    actually exercised by a Goal submitted in QA testing, `catalogo_recetas_base.yaml`
    contains at least 3 entries for that combination — confirming the
    documented minimum catalog coverage (Section 2) is real, not just
    documented.
23. **(Draft v8.)** No recipe or metadata retrieved from the Pinecone
    recipe-corpus namespace (R5) is ever used as the source of a calorie or
    macro figure in a returned Meal/diet plan — confirming R5's nutrition data
    is genuinely absent/unused, not merely undocumented. Every calorie/macro
    figure attributable to a specific recipe should trace back to
    `catalogo_recetas_base.yaml`'s `macros_referencia` (as adjusted by the LLM
    in R3 step 3c), never to an R5/Pinecone-sourced value.

**AC24-30 (Draft v9) are SUPERSEDED as of Draft v10 — replaced by AC24'-31'
below.** They are retained here in the historical record (not deleted)
because they described a mechanism (day-aware sequential generation with a
fixed aggregate ratio band) that was implemented, tested, and retired — QA
should no longer test against the original AC24-30 as written; see R3 step
6a for why, and AC24'-31' below for what replaced them.

24'. **(Draft v10, replaces Draft v9's AC24 — still valid, unchanged in
    substance.)** No catalog schema change is required or expected for the
    R3 step 6 portion-balance mechanism, under either the retired Draft v9
    approach or its Draft v10 replacement: every `MealResult`'s generated
    ingredient lines already declare a quantity + unit per the existing
    prompt directive (unchanged since Draft v8). Verifiable by confirming no
    new `catalogo_recetas_base.yaml` fields are present or required.
25'. **(Draft v10, replaces Draft v9's AC25 — reverts the requirement rather
    than extending it.)** Meal slots within the same day are generated
    independently — no slot's generation call receives, or depends on, any
    other same-day slot's already-generated output. Draft v9's fixed-order,
    context-passing sequential-generation requirement no longer applies.
    Verifiable by confirming no shared same-day context is passed into a
    slot's generation call prior to that day's post-hoc judge pass (AC26').
26'. **(Draft v10, new.)** A post-hoc judge pass runs exactly once per day
    (never once per whole plan, never spanning multiple days at once) after
    all of that day's slots have been independently generated, with
    visibility into that day's full set of already-generated meals
    (ingredients, quantities, macros, and each slot's caloric weight).
    Verifiable via logs/traces showing one judge invocation per day, scoped
    to that day's meals only.
27'. **(Draft v10, new.)** Any correction the judge applies is a light,
    targeted edit to an already-generated meal's ingredient quantities/
    portions only — the judge never re-invokes the catalog-driven recipe-
    adaptation step (R3 step 3), never selects a different catalog entry, and
    never rewrites the recipe's preparation text or identity. Verifiable by
    confirming a judge-edited meal retains the same `recipe_catalog_nombre`/
    catalog-entry reference and preparation text as before the edit, with
    only quantities/macros changed.
28'. **(Draft v10, new.)** Judge correction is bounded to at most 2
    review-and-correct rounds per day; after the second round, that day's
    meals are accepted as final regardless of whether the judge would still
    flag an imperfection — there is no third round, and no iterating until a
    "passing" verdict is reached. Verifiable by confirming no day's meals
    undergo more than 2 rounds of judge-driven edits, even under adversarial/
    repeated-imbalance test conditions.
29'. **(Draft v10, new — the critical safety-net AC, directly derived from
    the Draft v9 production failure.)** A judge-proposed edit must never
    replace a meal version that already has valid, well-formed quantities
    with a version lacking valid quantities. If a given round's proposed edit
    for a meal is invalid/quantity-less, that edit must be discarded and the
    last known-valid, quantified version of that meal (whether the original
    R3 step 3c output or an earlier round's valid edit) must be retained
    instead. The existing deterministic, quantity-less fallback may be used
    for a given meal **only if** no version of that meal — neither the
    original generation nor any judge round's edit — ever produced valid
    quantities. Verifiable by: (a) constructing/mocking a judge response that
    would strip quantities from an already-validly-quantified meal and
    confirming the system retains the prior valid version instead of adopting
    the stripped one; (b) confirming the quantity-less deterministic fallback
    only ever appears in output when no valid quantified version of that meal
    existed at any point in its generation/edit history.
30'. **(Draft v10, new.)** The judge pass remains intra-day only, consistent
    with the portion-balance problem being intra-day by design: two different
    days in the same plan may have completely different, non-proportional
    meal portions, and this is explicitly NOT a violation — no cross-day
    comparison or correction ever occurs.
31'. **(Draft v10, new.)** Each `MealResult`/day records, for QA traceability:
    whether the judge pass ran for that day, how many correction rounds
    actually produced an accepted edit for that specific meal (0, 1, or 2),
    and whether the AC29' safety net was triggered (i.e. an edit was
    discarded) for that meal at any point.

## 7. Out of Scope (explicit)

- **Progress logging / adaptive loop**: reporting fatigue, weekly check-ins, and
  any plan adjustment based on logged history. Deferred to a future phase; noted
  in CLAUDE.md as a plausible future LangGraph candidate, not needed now. (Note:
  R2's agentic approach is chosen partly to ease future extensibility here, but
  no progression/adaptation logic is implemented in this MVP.)
- **Auth / multi-user**: single implicit user, no login, no user-scoping of data.
- **Web UI / any client**: MVP is validated via FastAPI docs/Postman only. Local
  web client and React Native reuse are later phases.
- **Exercise data still hand-curated (not licensed):** unlike the recipe
  catalog (curated/estimated, not measured — see below), the exercise catalog
  remains team-curated rather than pulled from a licensed external exercise
  database. This is a narrower, separate caveat — worth keeping on record, but
  not a placeholder-content gap the way recipes used to be.
- **Plan editing/regeneration flows**: this MVP covers generation on initial Goal
  submission only; no "regenerate my plan" or manual-edit endpoints are in scope.
  (Note: the Draft v10 judge pass, R3 step 6b, is an internal, automatic part of
  generation itself, not a user-facing "regenerate/edit my plan" flow — it does
  not contradict this out-of-scope item.)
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
- **Verified/measured nutritional ground truth (revised Draft v8)**: the
  recipe catalog's `macros_referencia` values, and the LLM's further per-Goal
  macro adjustment at generation time (R3 step 3c), are estimates (LLM- or
  DB-derived from ingredient lists), not lab-verified or manufacturer-provided
  nutritional data. R5's ingested PDF-corpus recipes carry no nutritional data
  at all (that estimation step was removed in Draft v8) since R5 is consulted
  only for style/flavor text. Sourcing/validating true measured nutritional
  ground truth for the catalog is out of scope for this MVP.
- **OCR / scanned-PDF support**: R5 assumes text-selectable PDFs only; scanned
  cookbook images requiring OCR are out of scope for this MVP.
- **Cuisine expansion beyond the 4 covered by the recipe catalog (rewritten
  this revision):** `catalogo_recetas_base.yaml` covers exactly 4 cuisines
  (mexicana, japonesa_fusion, general_simple, mediterranea). The PDF corpus
  (R5) may reference an overlapping or different set of cuisines, but since R5
  is style-inspiration-only (see R3), it does not expand which cuisines R3 can
  actually serve as concrete recipes — that is gated entirely by the catalog.
  Broadening `cuisine_preferences` beyond these 4 is out of scope until the
  catalog itself is extended with new `cuisine` values and matching entries.
- **Snack customization beyond a single on/off flag (Draft v7):**
  `wants_snack` is a simple boolean gate for a single, uniform colación slot
  per day. No further snack customization (multiple snacks per day, custom
  snack timing, or a snack-specific macro formula different from the general
  per-slot target derivation) is in scope for this MVP.
- **Tuning of the style-inspiration retrieval step (Draft v7,
  R3 step 3b):** no requirement is made on how many corpus passages to
  retrieve, on ranking/relevance method, or on whether style-inspiration
  retrieval happens at all for a given slot (it is optional enrichment, not a
  hard dependency). Left entirely to ai-engineer; QA only needs to confirm it
  never overrides catalog-driven recipe selection (see AC19), not test its
  retrieval quality.
- **Re-adding R5 nutrition estimation later (Draft v8)**: if a future
  phase reintroduces R5 as a recipe-selection source (not just style
  inspiration), nutrition estimation for the PDF corpus would need to be
  re-added at that time — out of scope for this MVP, which relies solely on
  the catalog's `macros_referencia` for nutrition.
- **Cross-day portion balance**: the R3 step 6 judge pass (Draft v10, and its
  retired Draft v9 predecessor) is intra-day only (see AC30'); no requirement
  exists, nor is one planned for this MVP, that portion sizes be consistent
  for a given meal type across different days of the same plan.
- **Per-ingredient identity matching / catalog re-curation with base
  quantities**: explicitly evaluated and rejected during Draft v9's design as
  disproportionate effort/rigidity for the portion-balance problem, and this
  remains true for Draft v10's judge-based replacement — the judge edits
  aggregate quantities on already-generated meals without needing to resolve
  whether, e.g., "pollo" and "pechuga de pollo" across two different recipes
  are "the same" ingredient. Not planned as a near-term follow-up.
- **Day-aware sequential generation (Draft v9's retired mechanism)**: explicitly
  retired as of Draft v10 after the production failure documented in R3 step
  6a. Not planned to be revisited unless the Draft v10 judge-based mechanism
  itself proves insufficient in further real-world use, and even then a wider
  aggregate-ratio tolerance band alone is explicitly judged an insufficient
  fix per the 6a findings — any future revisit would need a materially
  different mechanism, not a retuned version of Draft v9's.
- **More than 2 judge correction rounds, or a judge scope wider than a single
  day (e.g. whole-plan or cross-day judge passes)**: out of scope for Draft
  v10 — the judge is deliberately bounded to at most 2 rounds and a single
  day's meals at a time (see AC26'/AC28'); an unbounded or multi-day judge
  loop is explicitly not implemented, to avoid recreating an open-ended
  correction loop of the kind this design has deliberately avoided throughout.
- **Full recipe regeneration by the judge**: the Draft v10 judge may only
  edit quantities/portions of an already-generated meal — it may never
  select a different catalog entry, rewrite preparation text, or otherwise
  re-run R3 step 3's recipe-adaptation logic. A future phase could explore a
  judge empowered to trigger full regeneration, but that is out of scope here
  (see AC27').
- **Pre-curated whole-day/whole-week diet-template catalog ("Option 3")**:
  evaluated during Draft v9's design and deliberately deferred — set aside
  because it reverses this project's deliberate move (Draft v7/v8) toward
  flexible, LLM-generated, catalog-inspired content, and would require an
  order-of-magnitude larger manual curation effort (whole-day templates
  spanning cuisine x calorie-tier x `wants_snack` combinations) than the
  ~48-entry recipe catalog it would replace. Still out of scope as of Draft
  v10; left as a candidate for a future phase, not ruled out permanently.
</content>
