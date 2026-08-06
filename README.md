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
# Not on PyPI yet -- install from source:
pip install git+https://github.com/ronaakk/agent-guardrail.git

# or, to run the examples, clone it:
git clone https://github.com/ronaakk/agent-guardrail.git
cd agent-guardrail && pip install -e .
python examples/mock_demo.py
```

That's it, no keys and no GPU spend. It runs each guard against a
before/after pair you can eyeball in a few seconds: an unbounded loop vs.
a capped one, hand-wired retry bookkeeping vs. `guardrail.call()`, a
time-only breaker vs. the throughput breaker, and prefix-cache drift
detection.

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

## Using it with RunPod Serverless (bring your own key)

**There is no shared/hosted endpoint behind this project, by design.** The
RunPod examples run against *your* endpoint, billed to *your* account. A
public demo that quietly spent someone else's GPU budget on every visitor
would be the exact problem this library exists to prevent, so real mode is
opt-in and requires credentials you supply yourself.

```bash
pip install "git+https://github.com/ronaakk/agent-guardrail.git#egg=agent-guardrail[runpod]"

export RUNPOD_API_KEY=...        # your key, from runpod.io/console/user/settings
export RUNPOD_ENDPOINT_ID=...    # your deployed Serverless endpoint

python examples/runpod_demo.py
```

Nothing runs against RunPod until both variables are set — the examples
read them at import and fail loudly rather than falling back to any
default endpoint. If you only want to see how the library behaves, use
`examples/mock_demo.py`, which never touches the network.

Before you point this at a real endpoint:

- **Set a spend limit on your RunPod account first.** `max_cost_usd` is a
  client-side estimate from this library's rate table, not an enforced
  limit at RunPod. It stops *your loop*; it cannot stop *their billing*.
  Treat it as the inner of two rings, with RunPod's own limits as the outer.
- **Deploy the cheapest tier that fits** (Community Cloud, a small
  quantized 7-8B model) while you're validating.
- **Set a short idle timeout** on the endpoint. Serverless keeps a worker
  warm after your request returns and you pay for those seconds, which is
  spend that happens *after* the guardrail has stopped measuring.
- **Validate agent logic against a local vLLM/Ollama endpoint first**, then
  swap the base URL, so you aren't debugging your agent and your deployment
  at the same time against a container that bills per second.

This wraps real calls to a deployed Serverless endpoint and prices each
step by actual GPU-seconds elapsed rather than tokens, using
`runpod_gpu_second_cost_fn`. The rate table in `cost.py` is a dated
snapshot, confirm current numbers at runpod.io/pricing before relying on
it for real budget decisions.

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

## The throughput circuit breaker

A step-count cap can't tell you a step is *going wrong*, only that you've
had a lot of them. The signal that actually matters on GPU-second billing
is **output tokens per wall-clock second** — because a step generating
2,000 tokens in 20s (100 tok/s) is healthy, while a step generating 20
tokens in 20s (1 tok/s) is stalling and you're paying full freight for
almost no real work. Raw elapsed time can't distinguish those two; tok/s
can:

```python
guardrail = Guardrail(max_cost_usd=0.50, min_throughput_ratio=0.3)

with guardrail.step("llm_call") as ctx:
    response = call_llm(prompt)
    ctx.output_tokens = response.usage.completion_tokens
```

That trips when a step drops below 30% of **its own** historical tok/s.
The baseline is self-calibrating per step name — there's no shipped
expected-tokens-per-GPU table, because real throughput depends on model
size, quantization, batch size and sequence length, not just the GPU. The
first call under a name establishes the baseline and can't trip; a
collapsed sample is never written into the baseline, so one bad step
can't drag the average down and mask the next one.

From the `call()` layer, pass an extractor instead:

```python
guardrail.call("llm", call_llm, prompt, tokens_from=lambda r: r.usage.completion_tokens)
```

For steps with no tokens to count (tool calls, retrieval, DB reads),
`max_step_time_multiplier` applies the same per-name comparison to raw
elapsed time. It's a genuinely weaker signal — with no token count it
cannot tell "slow because the input was more complex" from "slow because
it's stalling" — so prefer supplying `output_tokens` wherever you can.

`python examples/mock_demo.py` runs both against the same workload: the
time-only breaker false-positives on a large healthy response and never
reaches the real failure; the throughput breaker passes that step and
catches the actual collapse.

## Prefix-cache drift detection

vLLM and similar servers do Automatic Prefix Caching: a byte-identical
prompt prefix (system prompt + static tool definitions) hits the KV cache
and skips recomputation. Any drift — a reordered tool list, a timestamp
someone slipped into the system prompt — is a cache miss that recomputes
the whole prefix on the GPU and inflates wall-clock GPU-seconds while the
code path looks unchanged.

```python
with guardrail.step("llm_call", prefix=SYSTEM_PROMPT + TOOL_DEFS):
    call_llm(...)
```

Changed prefixes show up in `report.prefix_cache_misses` and are
annotated in `report.summary()`. This **detects** drift, it doesn't
prevent it — the guardrail doesn't own your prompt construction. It
compares a sha256 hash per step name (not the prefix text), so a long run
doesn't retain every system prompt in memory.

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
- **The throughput breaker needs repetition to work.** It compares a step
  against its own history, so the first call under a step name can't trip,
  and a step name called exactly once is never protected by it — the flat
  `max_cost_usd` / `max_steps` caps are what cover that case. It also
  doesn't split prefill from decode; time-to-first-token vs. inter-token
  latency would be the serving-grade version of this metric and isn't
  built.
- **Prefix drift detection is detection only**, and it's byte-equality on
  a hash — it tells you the prefix changed, not how much or why.

## Why this exists

Written after shipping a LangGraph agent in production and... in the
postmortem, realizing the loop had a loose bound on how long it could run which
drove up both latency and cost before anyone noticed. This is the fix,
built so it's reusable outside that one codebase.
