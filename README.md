# GitHub Repos API

A FastAPI service that answers questions about a user's GitHub repositories — via
a REST API, LLM endpoints, and a **tool-using agent** that reasons over a SQLite
database by calling functions. Built to demonstrate the full production lifecycle
of an agentic LLM feature: **tool use, planning, memory, evaluation, observability,
guardrails, and deployment.**

## Live demo

- **Live:** https://github-repos-api-lbg6.onrender.com
- **Interactive API docs:** https://github-repos-api-lbg6.onrender.com/docs
- **Ask the agent:** https://github-repos-api-lbg6.onrender.com/agent?q=How many Python repositories do I have?

> Hosted on Render's free tier; the first request after an idle period takes
> ~30–60s to wake.

## Architecture

```mermaid
flowchart TD
    Q([Question]) --> Cache{cache hit?<br/>stateless only}
    Cache -->|yes| RetC([return cached])
    Cache -->|no| G1{injection classifier<br/>gpt-oss-20b}
    G1 -->|violation| R1([reject: unsafe])
    G1 -->|ok| Hist[load session history<br/>if session id]
    Hist --> Plan{plan=true?}
    Plan -->|yes| Planner[make_plan<br/>gpt-oss-20b → ordered steps]
    Plan -->|no| Loop
    Planner --> Loop

    subgraph AgentLoop["Agent loop — max 5 steps"]
      direction TB
      Loop[LLM call<br/>gpt-oss-20b + tools] --> Dec{tool calls?}
      Dec -->|yes| Tools[run tools<br/>count · list · breakdown<br/>detail · find · compare]
      Tools --> DB[(SQLite repos db)]
      DB --> Loop
    end

    Dec -->|no — final answer| Save[save session / cache answer]
    Save --> Out([answer + steps])
    Loop -.->|model / tool error| FB([graceful fallback])
```

## How it works

### The agent

`/agent` runs a reason–act–observe loop over the database, hardened for
production:

- **Tool use** — the model calls from a registry of **six tools**
  (`count_repos`, `list_repos`, `language_breakdown`, `repo_detail`,
  `find_repos`, `compare_repos`), each a parameterised SQLite query, and never
  guesses numbers or names. The loop is capped at 5 steps.
- **Opt-in planning** (`?plan=true`) — a planner call drafts a short ordered plan
  before execution, rendered from the _real_ tool registry so it can't plan
  against imaginary tools or assume a tool returns data it doesn't. The plan is
  advisory; the reactive loop still adapts.
- **Session memory** (`?session=<id>`) — the conversation transcript is replayed
  on the next call, so follow-ups like "what about the TypeScript ones?" resolve.
  History is capped and trimmed to a valid resumption point (never mid-tool-turn).
  Omit `session` for stateless calls (the path the eval gate exercises).
- **Response cache** — identical stateless questions skip the model and tools
  entirely. Only _successful_ answers are cached (never a rejection, so an attack
  can't earn a cached pass), and the cache is bypassed in stateful mode so one
  conversation's answer can't leak into another.

### Structured analysis

`/repos/{name}/analyze` forces the model's output into a Pydantic `RepoAnalysis`
schema (summary, 3–5 topic tags, a difficulty level). On a validation error it
feeds the error back and retries (up to 3 attempts), and falls back gracefully to
a degraded response rather than returning something malformed.

### Guardrails

- **Input — injection gate:** every `/agent` question is screened by a policy
  classifier _before_ any model call or tool runs. This matters because the agent
  holds live database tools — a successful injection is a real risk, not just bad
  text. Blocked requests never reach the database. Fails open on classifier error.
- **Output — schema enforcement:** the retry-with-feedback loop above.
- **Graceful fallback:** a model or tool failure returns a safe degraded response
  (HTTP 200), never a 500 stack trace.

### Observability

Every request is one Langfuse trace: the `/agent` handler opens a parent span and
nests the planner, injection check, each model call, and each tool call under it,
with prompt/response/latency/tokens/cost per step.

```
agent
├── guardrail:injection      (input screening)
├── plan                     (optional, when ?plan=true)
├── generation               (model picks a tool)
├── tool:find_repos          (DB query — arguments + result)
├── generation               (model picks another tool)
├── tool:compare_repos
└── generation               (final answer)
```

### Evaluation

A re-runnable **Promptfoo** suite runs as a **blocking CI gate** on every push and
PR — the build fails if any case fails or errors. The workflow seeds a **fixed
fixture database** (`seed_fixture.py`, `DB_FILE=fixture.db`) first, so the eval's
ground truth is decoupled from live repo data and stays stable across runs.

## Results

- The agent trace shows the full reason–act–observe–answer loop; injection
  attempts stop at the guard with **no tool execution**, verifiable in the trace.
- The agent makes several model calls per answer (an injection screen, each
  reasoning step, and the optional planner), so it costs more than a single-shot
  endpoint — quantified from the traces, not guessed.
- Structured analysis is schema-valid or gracefully degraded, never malformed.

## Stack

- **API:** FastAPI (`/repos`, `/repos/{name}`, `/pitch`, `/analyze`,
  `/analyze-all`, `/stats`, `/agent`), with per-IP rate limiting (X-Forwarded-For
  aware) and an optional `X-API-Key`.
- **Data:** SQLite with parameterised queries; language stats via pandas.
- **LLM:** Groq `openai/gpt-oss-20b` (generation, agent loop, planner, injection
  classifier, structured analysis).
- **Observability:** Langfuse.

## API

| Method | Path                    | Description                                                    |
| ------ | ----------------------- | -------------------------------------------------------------- |
| GET    | `/repos`                | List repos (optional `?language=`)                             |
| GET    | `/repos/{name}`         | One repo by name                                               |
| GET    | `/repos/{name}/pitch`   | LLM one-line pitch                                             |
| GET    | `/repos/{name}/analyze` | Schema-validated structured analysis                           |
| GET    | `/analyze-all`          | Analyse every repo                                             |
| GET    | `/stats`                | Repo counts by language (pandas)                               |
| GET    | `/agent`                | Tool-using agent; `?q=`, optional `?session=` and `?plan=true` |

## Running locally

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn main:app --reload
```

Environment variables (git-ignored `.env` locally; host secrets in production):

```bash
GROQ_API_KEY=...
# Observability (omit to run without tracing):
LANGFUSE_PUBLIC_KEY=...
LANGFUSE_SECRET_KEY=...
LANGFUSE_HOST=https://cloud.langfuse.com
# Optional: point at a different SQLite file (CI uses a seeded fixture.db)
DB_FILE=github.db
```

Requires a `github.db` SQLite file with a `repos` table (`name`, `stars`,
`language`, `url`); it is committed so it deploys with the app.

## Deployment

Runs as a Python web service on Render's free tier. Lightweight (no ML libraries),
so it fits the 512MB limit easily. Secrets are Render environment variables; the
SQLite database travels in the repo. Start command:
`uvicorn main:app --host 0.0.0.0 --port $PORT`.

## What it demonstrates

A production-grade LLM **agent**: multi-tool function calling over a real
datastore, opt-in planning, session memory, a response cache, input/output
guardrails, schema-enforced structured output, distributed tracing for
latency/token/cost, a blocking evaluation gate in CI, and free-tier cloud
deployment with managed secrets.

## <pre>

config:
flowchart:
curve: linear

---

graph TD;
**start**([<p>__start__</p>]):::first
supervisor(supervisor)
retriever(retriever)
analyst(analyst)
**end**([<p>__end__</p>]):::last
**start** --> supervisor;
analyst --> supervisor;
retriever --> supervisor;
supervisor -. &nbsp;finish&nbsp; .-> **end**;
supervisor -.-> analyst;
supervisor -.-> retriever;
classDef default fill:#f2f0ff,line-height:1.2
classDef first fill-opacity:0
classDef last fill:#bfb6fc

</pre>
