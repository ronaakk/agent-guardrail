# agent-guardrail

Cost and step guardrails for AI agent loops.

Most agent cost-control tools track **tokens**, because they're built for
hosted, pay-per-token APIs. This one tracks **wall-clock time**, because
that's what actually gets billed on self-hosted / GPU-second infrastructure
(RunPod Serverless and similar) and it's also, not coincidentally, where
runaway agent loops actually burn money: cold starts, retries on the same
expensive step, and loops that just don't know when to stop.

This works with zero setup in mock mode. The RunPod integration is optional.

## Quickstart (no API key, no account, no real spend)

```bash
pip install agent-guardrail
python examples/mock_demo.py
```

That's it. It runs one unbounded loop and one capped loop side by side so
you can see the difference in about five seconds.

```python
from agent_guardrail import Guardrail, BudgetExceededError

guardrail = Guardrail(max_cost_usd=0.50, max_steps=8)

try:
    for i in range(50):
        with guardrail.step(f"llm_call_{i}"):
            call_llm(...)
except BudgetExceededError as e:
    # e.report has every step that ran before the cap tripped
    return best_effort_answer(e.report)
```

## Using it with RunPod Serverless

```bash
pip install "agent-guardrail[runpod]"
export RUNPOD_API_KEY=...
export RUNPOD_ENDPOINT_ID=...
python examples/runpod_demo.py
```

This wraps real calls to a deployed Serverless endpoint and prices each
step by actual GPU-seconds elapsed rather than tokens, using
`runpod_gpu_second_cost_fn`. Rate table in `cost.py` is an illustrative
snapshot, confirm current numbers at runpod.io/pricing before relying on
this for real budget decisions.

## The smart-retry hook

A hard cap alone is a blunt instrument. A meaningful share of real-world
agent overspend comes from retrying the *same failed step on the same
expensive path* instead of downgrading. `guardrail.call()` wires that up
for you — but it never retries `fn` verbatim, and it only reaches for
`fallback` once you've told it what "downgrade" means for this step:

```python
result = guardrail.call(
    "extract_field", call_expensive_model, prompt,
    fallback=call_cheap_model,   # don't pay full price twice for one failure
    threshold=1,
)
```

The first failure just propagates; once the streak for `"extract_field"`
exceeds `threshold`, every later call skips `call_expensive_model` entirely
and goes straight to `call_cheap_model`, until you call
`guardrail.reset_failure_streak("extract_field")` yourself (e.g. after a
cooldown). A decorator form is also available:

```python
@guardrail.guarded("extract_field", fallback=call_cheap_model, threshold=1)
def call_expensive_model(prompt): ...
```

`record_failure` / `should_downgrade` / `reset_failure_streak` are still
there directly if you want to make the retry/downgrade decision yourself —
useful for cases where something else already owns the control flow, like
a LangGraph conditional edge. See `examples/langgraph_runpod_demo.py` for
that pattern: a two-node LangGraph graph against one real RunPod endpoint,
where the fallback node just asks for a shorter generation on the *same*
endpoint (cheaper because RunPod bills by wall-clock GPU-second) instead
of retrying the failed call.

## Scope and known limitations (read this before relying on it)

- **This guards read-only / generation steps.** If a step already fired an
  irreversible side effect (a write, a send, a charge) before the cap hit,
  the guardrail can't undo it. It only stops the *next* step, don't wrap
  side-effecting tool calls and expect a rollback.
- **The public demo defaults to mock mode on purpose.** A live demo that
  hits a real GPU endpoint on every visitor is exactly the unwatched-spend
  problem this project exists to prevent. Real-mode requires your own
  RunPod key.
- **The RunPod cold-start detection is a heuristic**, not ground truth —
  RunPod's API doesn't expose a clean cold-start flag.

## Why this exists

Written after shipping a LangGraph agent in production and, in the
postmortem, realizing the loop had a loose bound on how long it could run —
it drove up both latency and cost before anyone noticed. This is the fix,
built so it's reusable outside that one codebase.
