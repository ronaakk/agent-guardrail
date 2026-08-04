# agent-guardrail — project context for Claude Code

## What this is
An open-source Python library that puts a hard cost/step ceiling on AI
agent loops, priced by **wall-clock GPU-seconds** instead of tokens — built
for self-hosted / serverless GPU inference (RunPod Serverless specifically)
where token-based cost trackers (Helicone, Langfuse, LiteLLM proxy, etc.)
don't apply, because that's not how the billing works.

## Why it exists / the story behind it
Built after shipping a production LangGraph agent (a nonprofit AI
assistant) with a very loose on how long its ReAct loop could run (max retries 5 - possibly on expensive models) — it would grind through far more iterations than a task needed, driving up latency
and cost silently. This library is the fix, generalized. It's also timed
against a live news cycle: Amazon, Uber, and Microsoft have all had
public, expensive "AI agent cost overrun" stories in mid-2026, but nearly
all existing tooling in that conversation is about token-metered hosted
APIs, not GPU-second self-hosted inference. That's the specific gap this
fills.

## Who's building this and why
Ronak Patel — founding engineer background (multi-tenant SaaS, LangGraph
agents, Stripe billing/quota systems, RLS-based access control). Building
this as a public, usable project to (a) demonstrate real engineering
judgment beyond a resume line, and (b) as a genuine, useful tool for
RunPod's own developer community, ahead of applying to a Full-Stack
Engineer role there. The project needs to hold up to a "senior engineer
skepticism" pass, not just look impressive in a screen recording:
- Don't oversell what v1 does. It does NOT roll back side effects that
  already fired before a cap tripped — say so plainly, don't paper over it.
- Don't just do a hard on/off cost cap — the more interesting, defensible
  piece is refusing to blindly retry the same expensive step on failure
  (see `Guardrail.should_downgrade`).
- The public demo must default to mock mode with zero API keys / zero
  real GPU spend. A live demo silently burning a real RunPod bill on every
  visitor would be an actively bad look for a project about unwatched
  agent spend.

## Current state
Scaffolded and functional:
- `agent_guardrail/core.py` — `Guardrail` class: step-scoped context
  manager (`guardrail.step(name)`), hard cost/step cap with
  `BudgetExceededError` carrying the partial `RunReport`, and a
  failure-streak tracker (`record_failure` / `should_downgrade`) for the
  smart-retry hook.
- `agent_guardrail/cost.py` — `mock_cost_fn` (default, fake pricing, zero
  setup) and `runpod_gpu_second_cost_fn` (illustrative RunPod per-second
  rate table by GPU type — confirm against runpod.io/pricing before
  treating as authoritative).
- `agent_guardrail/report.py` — `StepRecord` / `RunReport` dataclasses,
  `.summary()` prints a readable per-step cost table.
- `agent_guardrail/integrations/runpod_adapter.py` — thin wrapper around
  the `runpod` SDK's `Endpoint.run_sync`, measures real wall-clock time and
  a cold-start heuristic (elapsed > 8s). Optional dependency — core library
  has zero dependency on RunPod.
- `examples/mock_demo.py` — runs today with `python examples/mock_demo.py`,
  no setup. Shows an unbounded loop vs. the same loop capped.
- `examples/runpod_demo.py` — real endpoint version, needs
  `RUNPOD_API_KEY` + `RUNPOD_ENDPOINT_ID` env vars and a deployed
  Serverless endpoint.
- `tests/test_core.py` — pytest covering step/cost caps, exception
  passthrough, and the failure-streak logic.

## What's NOT built yet (the actual next steps)
1. **A real RunPod Serverless endpoint to point the demo at.** Need to
   pick and deploy a small quantized open-source LLM (7-8B range) on the
   cheapest viable tier (RTX 4090 / Community Cloud). Nothing in this repo
   has touched real RunPod infra yet — that's the next milestone, and
   where actual (small) cost enters the picture.
2. **The "before/after" recorded demo** — one run showing a deliberately
   unbounded agent loop against the real endpoint (cold starts stacking,
   naive retries), one run showing the same task capped and using
   `should_downgrade` to avoid re-paying for the same failure. This is the
   asset that goes in the LinkedIn/Twitter post.
3. **Packaging polish** — confirm `pyproject.toml` builds cleanly, publish
   to PyPI (or at minimum make `pip install git+https://github.com/...`
   work), add a badge/GIF to the README once the demo exists.
4. Decide whether the RunPod rate table in `cost.py` should be fetched
   live from somewhere instead of hardcoded — hardcoded is fine for v1,
   flag if it goes stale.

## Ground rules for this session
- Keep the core library dependency-free. RunPod-specific code stays under
  `integrations/`, imported lazily.
- Every claim in the README needs to be true of what's actually in the
  repo — no aspirational feature descriptions. This project is partly a
  credibility signal for a job application; overclaiming defeats the point.
- Favor small, working, testable pieces over a bigger half-finished surface
  area. Two weeks total budget for the whole project, most of it not yet
  spent.
