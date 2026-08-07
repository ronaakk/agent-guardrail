# agent-guardrail

Cost and step guardrails for AI agent loops.

Most agent cost-control tools track **tokens**, because they're built for
hosted, pay-per-token APIs. This one tracks **wall-clock time**, because
that's what actually gets billed on self-hosted / GPU-second infrastructure
(RunPod Serverless and similar) and it's also, not coincidentally, where
runaway agent loops actually burn money: cold starts, retries on the same
expensive step, and loops that just don't know when to stop.

> Measured on a real endpoint (Qwen2.5-7B, RunPod Serverless, 24GB tier):
> a draft → critique → revise loop ran 10 iterations for **$0.02451**
> across 129 GPU-seconds. **The answer stopped materially changing at
> iteration 4** — everything after that cost **66% of the run** and moved
> under 3% of the text. The guarded run stopped at 3 iterations for
> $0.00869 and produced an answer of the same length.
>
> Reproduce it free, no GPU or API key: `python examples/runaway_loop_demo.py`

Per-iteration cost is flat, because every round rents the GPU for the same
wall-clock time. Value per iteration is not flat. Nothing in a token count
shows you that gap.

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
time-only breaker vs. the throughput breaker, end-to-end throughput vs.
decode-only throughput (a heavy prompt vs. a stalling endpoint), a
cold-start detector, and prefix-cache drift detection.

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
pip install "git+https://github.com/ronaakk/agent-guardrail.git#egg=agent-guardrail[openai]"

export RUNPOD_API_KEY=...        # your key, from runpod.io/console/user/settings
export RUNPOD_ENDPOINT_ID=...    # your deployed Serverless endpoint

python examples/agent_loop_demo.py --runpod
```

Nothing runs against RunPod until both variables are set — the examples
exit with a message rather than falling back to any default endpoint. If
you only want to see how the library behaves, use `examples/mock_demo.py`,
which never touches the network.

### Develop locally, then flip one URL

The endpoint examples talk to any OpenAI-compatible server, so the same
agent code runs against free local inference and against a paid GPU —
`--runpod` is the only thing that changes:

```bash
# free: no GPU, no keys, no spend
ollama serve && ollama pull qwen2.5:3b
python examples/agent_loop_demo.py

# the identical loop, on your own RunPod endpoint
python examples/agent_loop_demo.py --runpod
```

Deploy the **preset vLLM worker** from the RunPod console — paste a
HuggingFace model ID and you're done. You do not need to write a handler
or build a Docker image for this; the custom-worker path in RunPod's docs
is for serving something they don't already package, and hand-rolling
vLLM serving would add a registry and image-build surface with no bearing
on what this library does. `agent_guardrail/integrations/openai_compat.py`
is what talks to it.

`RUNPOD_ENDPOINT_ID` accepts either a bare ID or the URL from the console.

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
`runpod_gpu_second_cost_fn`.

### What the cost model does and doesn't know

A cost guardrail that quietly mis-prices is worse than no guardrail, so
`cost.py` is explicit about its own limits:

- **The rate table is a hand-entered snapshot**, stamped with
  `RATES_VERIFIED_ON`. If that date looks old, it is. Override with
  `rate_table=` or `RUNPOD_USD_PER_SECOND` — your real number from your
  own console beats anything this repo ships.
- **An unknown GPU type raises** rather than falling back to some other
  GPU's rate. A silent fallback can be wrong by 5-10x and fails in the
  worst direction: the cap reads fine while real spend runs away.
- **Billed time ≠ your request's wall-clock time.** Serverless bills
  worker uptime, which includes container init on a cold start and the
  **idle-timeout window after your request returns**. A
  `with guardrail.step(...)` block sees neither.
  `estimate_idle_cost(60)` prices that trailing window so it's visible
  instead of just missing — with a 60s idle timeout it can dwarf a
  two-second request, and an agent firing bursts spaced just past the
  timeout pays it every time.
- **Queue time isn't billed to you**, but RunPod's `delayTime` bundles
  queue wait together with cold-start init, which is. The adapter
  (`call_endpoint_timed`) returns `executionTime` and `delayTime` raw and
  refuses to guess the split; `runpod_gpu_second_cost_fn` takes them as
  separate arguments so the assumption stays yours and stays visible.

`describe_rates()` prints exactly what a run priced against, so it can go
in a log instead of staying implicit.

## What it actually saves: a measured runaway loop

`examples/runaway_loop_demo.py` runs the most common agent shape there is —
draft, critique, revise, repeat — against a real GPU endpoint, twice. Same
loop, same endpoint, same task. The only difference is whether the guards
are switched on. Both runs are metered by the same `Guardrail` instance
type, so the two cost figures are directly comparable rather than one being
estimated.

Measured on Qwen2.5-7B, RunPod Serverless, 24GB tier:

| | unbounded | guarded |
| --- | --- | --- |
| iterations | 10 | 3 |
| steps | 21 | 8 |
| GPU-seconds | 129.0 | 45.7 |
| **cost** | **$0.02451** | **$0.00869** |
| final answer | 167 words | 169 words |

**The answer stopped materially changing at iteration 4. Everything after
that cost $0.01619 — 66% of the run — and moved under 3% of the text.**

That's the whole thesis in one number. Per-iteration cost is flat, because
every round rents the GPU for about the same wall-clock time. Value per
iteration is not flat; it decays. Nothing in a token count shows you that
gap, and RunPod's console shows you one aggregate figure for the month.

The similarity figure is stdlib `difflib`, so "stopped changing" is
measured, not asserted. Two runs produced 55% and 66% waste — the digits
move, the shape doesn't. It's a single task on a single model; treat the
shape as the finding.

Run it yourself for free against Ollama, no GPU or API key:

```bash
ollama serve && ollama pull qwen2.5:3b
python examples/runaway_loop_demo.py
```

The unbounded version isn't a strawman: it has an iteration cap, which is
the safeguard people actually reach for. That cap is the problem — it's a
guess about how many rounds are useful, made once, in units (iterations)
that have nothing to do with what you're billed for (seconds).
`--exit-condition` adds the other common fix, asking the critic to reply
DONE. Worth trying, and worth knowing it's a request rather than a bound:
on the first run of this demo the model said DONE on iteration 1, and on
others it never said it at all.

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

`call()` also takes `prefix=` and `fallback_prefix=` for cache tracking,
and `tokens_from=` / `ttft_from=` to feed the velocity breakers from the
return value. The two prefixes are separate because a downgrade normally
means a different prompt — sharing one baseline would report a cache miss
on every fallback and tell you nothing about real drift.

Against a live endpoint with a failure injected into the first `critique`
(`examples/agent_loop_demo.py --runpod --fail-critique`):

```
critique              1.71     0.00033
critique:short        1.52     0.00029
  ↳ downgraded from 'critique' after 1 failed attempt(s)
...
critique:short        1.36     0.00026
  ↳ downgraded from 'critique'
```

Round one paid for the failed call — **failed calls are not free**, and
the report says so. Round two never attempted `critique` at all. That
skipped call is the saving.

`record_failure` / `should_downgrade` / `reset_failure_streak` are still
there directly for when something else already owns control flow, like a
LangGraph conditional edge. See `examples/langgraph_runpod_demo.py`: the
nodes report outcomes to the guardrail and the conditional edge asks it
which way to go, rather than putting two routers in one graph. Its
fallback also just asks for a shorter generation on the *same* endpoint —
under per-second billing fewer tokens is less wall-clock, so that's a real
saving with no second deployment to maintain.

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

### Telling heavy reasoning apart from a stalling endpoint

Tokens per second over the *whole* step still has one confound worth
naming. Wall-clock elapsed for an LLM call is queue + cold start +
prefill + decode, and only the last of those emits tokens. So end-to-end
tok/s falls whenever the **input** grows, even when generation is
perfectly healthy — which means a math-heavy prompt with a long prefill
reads exactly like a degraded endpoint.

The fix isn't a cleverer threshold, it's a better denominator. If you're
streaming, mark the first token and prefill leaves the measurement:

```python
with guardrail.step("reason") as ctx:
    for i, chunk in enumerate(stream(prompt)):
        if i == 0:
            ctx.mark_first_token()   # everything before this produced no tokens
        ...
    ctx.output_tokens = n
```

That one line splits a single ambiguous number into two independent
diagnoses:

| | slow to start | slow to generate | diagnosis |
| --- | --- | --- | --- |
| heavy prompt / big prefill | yes | no | healthy, just thinking |
| queue backup or cold start | yes | no | you're paying to wait — `max_ttft_multiplier` |
| degraded endpoint | no | yes | real stall — `min_throughput_ratio` |

`max_ttft_multiplier` breaks on the second row. On Serverless that's the
cold-start bill this library was written about, and it is invisible to
any end-to-end rate — generation looks fine, because it is fine.

`run_end_to_end_throughput()` and `run_decode_throughput()` in the demo
run the identical workload both ways. Two steps that both take ~0.45s and
are both ~4x slower than baseline get opposite verdicts, correctly.

This isn't only a mock-demo effect. Real numbers from
`examples/agent_loop_demo.py --runpod` against a Qwen2.5-7B vLLM worker on
a 24GB RunPod endpoint:

| step | end-to-end | decode-only | TTFT |
| --- | --- | --- | --- |
| plan | 19.6 tok/s | 28.0 tok/s | 0.77s |
| draft | 15.5 tok/s | 25.7 tok/s | 2.25s |
| critique | 11.8 tok/s | 27.3 tok/s | 1.73s |
| revise | 20.1 tok/s | 26.1 tok/s | 1.29s |

The endpoint held ~26-28 tok/s the whole run. End-to-end swung **1.7x**;
decode swung **1.1x**. Every bit of that spread was prefill and queueing,
and a ratio breaker on the end-to-end number would have fired on a
perfectly healthy `critique` step.

If you can't stream, `prefill_grace_seconds=0.4` subtracts a fixed
estimate instead. Cruder — a wrong constant skews every number — but
better than folding prefill in at full weight. Decode-basis and
end-to-end samples are kept in separate baselines and never averaged
together, since they aren't the same unit.

### The floors, and why one of them isn't a token count

Two noise floors, both adjustable, neither pretending to be universal:

- `min_step_seconds` (default 0.25) gates **every** breaker. Under
  GPU-second billing a 20ms step cost nothing, so halting a run over its
  ratio is a false positive however bad the ratio looks.
- `min_output_tokens` (default 20) applies **only** to end-to-end
  measurements, where fixed overhead swamps a short response. Once you
  supply `mark_first_token()` the confound is gone and the floor is
  skipped — deliberately, because a token floor has a nasty property: the
  worse a stall gets the fewer tokens come back, so it stops catching
  exactly the failures that matter most.

That blind spot is what `min_tokens_per_second` closes:

```python
guardrail = Guardrail(max_cost_usd=0.50, min_throughput_ratio=0.3,
                      min_tokens_per_second=2.0)
```

An absolute floor needs no history, so unlike the ratio check it can fire
on a step name's very first call. It's safe to hardcode where an expected
tok/s-per-GPU table wouldn't be, because it claims much less: not "this
GPU should do 90 tok/s" (which depends on model size, quantization, batch
size and sequence length) but "nothing that is working runs at 2 tok/s,"
which holds across all of them. Set it well below anything healthy —
it's a smoke alarm, not a performance target.

A sample too noisy to judge falls through to the elapsed-time check
rather than escaping unmeasured, and never enters a baseline.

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
- **The ratio breakers need repetition to work.** They compare a step
  against its own history, so the first call under a step name can't trip
  one, and a step name called exactly once is never protected by them.
  `min_tokens_per_second` and the flat `max_cost_usd` / `max_steps` caps
  are what cover that case.
- **Prefill/decode separation depends on you supplying it.** Without
  `mark_first_token()` (or `prefill_grace_seconds`) the measurement is
  end-to-end and still confounds a long prompt with a slow endpoint. The
  library can't infer TTFT from a non-streaming response. Within decode
  it also treats generation as one flat rate — per-token inter-token
  latency, the fully serving-grade version, isn't built.
- **Baselines are unbounded per-name lists** for the life of one run, and
  a plain mean with no windowing or variance test. Fine at agent-loop
  scale; not built for thousand-iteration runs or for adapting to a
  baseline that legitimately shifts mid-run.
- **Cost estimates cover the request, not the whole bill.** Idle-timeout
  and cold-start seconds are billed by RunPod and are outside any step's
  scope; `estimate_idle_cost` makes that gap visible but nothing deducts
  it automatically, because the library doesn't know your endpoint config
  or traffic pattern. `max_cost_usd` is a client-side estimate that stops
  your loop, not an enforced limit at RunPod — set an account spend limit
  too.
- **Prefix drift detection is detection only**, and it's byte-equality on
  a hash — it tells you the prefix changed, not how much or why.

## Why this exists

Written after shipping a LangGraph agent in production and... in the
postmortem, realizing the loop had a loose bound on how long it could run which
drove up both latency and cost before anyone noticed. This is the fix,
built so it's reusable outside that one codebase.
