# fit_coach
 
A unified app combining exercise-training coaching and nutrition tracking, using
LLMs to generate workout routines and recipe/meal ideas grounded in a knowledge base.
 
## Domain model
 
Core entities: User, Goal, WorkoutPlan, Exercise, Meal, Recipe. A Goal (e.g. "lose
4kg") links to both WorkoutPlan and Meal so a single goal drives both domains -
treat workouts and nutrition as one system, not two disconnected features.
 
## Stack and conventions
 
- Package management: `uv`
- Configuration: `pydantic-settings`
- Persistence: SQLite via SQLModel (migration path to a hosted DB later, not needed
  yet)
- API: FastAPI
- Logging: structured JSON logs with a `run_id` on every line
- LLM provider: Amazon Bedrock, preferred over calling the Claude API directly
- Vector store: Pinecone - the one cloud dependency in this otherwise local-first
  MVP. Two namespaces: exercise library and recipe corpus, kept separate.
- Client: local web app for now; structured so a React Native client can reuse the
  business logic later. No mobile build yet.
## MVP scope guardrails
 
- Local-first: no cloud hosting infrastructure beyond Pinecone and Bedrock API
  calls. No servers to deploy or manage yet.
- Ownership boundaries: backend-developer owns the SQLite schema and API,
  ai-engineer owns anything that calls Bedrock or Pinecone (direct calls, RAG, or a
  LangGraph/LangChain agent if a feature needs multi-step reasoning later),
  frontend-developer only talks to the backend API.
## Notes for ai-engineer
 
- Recipe and exercise suggestions grounded in the knowledge base go through RAG
  against Pinecone.
- Simple one-shot suggestions (e.g. "adjust today's workout given reported fatigue")
  may only need a direct Bedrock call - don't reach for RAG or an agent framework
  unless the task actually needs retrieval or multi-step logic.
- A multi-week adaptive coaching loop (plan changes based on weeks of logged
  progress) is a plausible future candidate for a LangGraph agent - not needed for
  the MVP.