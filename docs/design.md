# Design notes

Why each guard exists, what it can and can't tell you, and the designs I
threw away getting here. If you want to know *how to use* something, the
README covers that. This is the reasoning underneath.

---

## The premise

Agent cost tooling is built for per-token APIs. Helicone, Langfuse, the
LiteLLM proxy — they all count tokens, because on OpenAI or Anthropic that
*is* the bill.

On self-hosted or serverless GPU inference it isn't. You rent a GPU by the
second. Two calls that produce identical token counts can differ 5x in
cost because one queued, cold-started, or crawled. Token counters can't
see any of that, structurally — they never look at the clock.

So the base unit here is a wall-clock-scoped step:

```python
with guardrail.step("llm_call"):
    call_llm(...)
```

Everything else is built on that.

---

## Guard 1: hard cost and step caps

The blunt one. `max_cost_usd` and `max_steps` stop a run that's gone long.

The only interesting decision: **`BudgetExceededError` carries the partial
`RunReport`.** When you hit a cap mid-task you usually still have something
usable — a draft from three steps ago — and throwing that away to raise a
bare exception makes the cap more expensive than the overrun. So the report
rides along on the exception.

What it can't do: **roll back side effects.** If a step already sent an
email or charged a card before the cap tripped, the guardrail can't undo
it. It stops the *next* step. Don't wrap side-effecting tool calls and
expect a transaction.

---

## Guard 2: the throughput circuit breaker

A step cap tells you a run got long. It can't tell you a step is going
*wrong*.

### The design I threw away first

My first version tripped on raw elapsed time: step N took 5x its baseline,
bail. It got rejected in review with a question I couldn't answer —

> *if we still can't distinguish "this call is slow because the input is
> more complex" from "this call is stalling," why would anyone use this?*

That's fatal, and it's fatal for a specific reason. Elapsed time conflates
**how much** was generated with **how fast**. These are identical to a
time-only check:

| | tokens | time | rate | verdict |
| --- | --- | --- | --- | --- |
| big healthy response | 2,000 | 20s | 100 tok/s | fine |
| stalled endpoint | 20 | 20s | 1 tok/s | broken |

A breaker that fires on both is a breaker you turn off after the second
false positive.

### What replaced it

Normalize by output tokens. `min_throughput_ratio` trips when a step's
tok/s falls below a fraction of **its own** history.

Two choices worth defending:

**Self-calibrating, per step name.** There's no shipped
expected-tok/s-per-GPU table. Real throughput depends on model size,
quantization, batch size and sequence length — not just the GPU — so any
such table is wrong for most deployments and goes stale immediately.
Per-name (not pooled) means a naturally-slow node is never measured
against a fast one. It fits how agents are actually written: LangGraph
nodes and ReAct loops repeat the same step name every iteration.

**A collapsed sample never enters the baseline.** Otherwise one bad step
drags the average down and masks the next one.

---

## Guard 3: separating prefill from decode

Tokens/second over the whole step still has a confound, and finding it was
the most useful thing I did on this project.

Wall-clock for an LLM call is:

```
queue  +  cold start  +  prefill  +  decode
                                     ^^^^^^ only this emits tokens
```

**Prefill** is the model reading your prompt — computing attention over
every input token before it can emit the first output token. It's real
GPU work and it scales with input length. **Decode** is the model writing,
one token at a time. Only decode produces output.

So "tokens per second" means two completely different things depending on
what you divide by:

| | prefill | decode | output | end-to-end tok/s | decode-only tok/s |
| --- | --- | --- | --- | --- | --- |
| normal prompt | 4s | 6s | 100 | 100/10 = **10** | 100/6 = **16.7** |
| 3x longer prompt | 14s | 6s | 100 | 100/20 = **5** | 100/6 = **16.7** |
| endpoint degraded | 4s | 26s | 100 | 100/30 = **3.3** | 100/26 = **3.8** |

Row 2 is the whole problem. The model is generating at *exactly* the same
speed as row 1 — nothing is wrong — but end-to-end tok/s halved, because
the prompt got longer. A ratio breaker watching that number fires on a
perfectly healthy call.

Decode-only tok/s is identical in rows 1 and 2 (correct — same generation
speed) and collapses only in row 3 (correct — the endpoint really is
degrading). That's the signal you want.

The fix isn't a better threshold, it's a better denominator. If you're
streaming, mark the first token:

```python
with guardrail.step("reason") as ctx:
    for i, chunk in enumerate(stream(prompt)):
        if i == 0:
            ctx.mark_first_token()
        ...
    ctx.output_tokens = n
```

One ambiguous number becomes two measurements that move independently:

| | TTFT (slow to start) | decode rate (slow to generate) | guard that fires |
| --- | --- | --- | --- |
| healthy, big prompt | high | normal | `max_ttft_multiplier` |
| queue / cold start | high | normal | `max_ttft_multiplier` |
| degraded endpoint | normal | **low** | `min_throughput_ratio` |

**Be precise about what this does and doesn't separate.** It cleanly
separates *slow to start* from *slow to generate* — rows 1–2 from row 3.
That's the split that matters, because only row 3 means the endpoint is
actually degrading, and end-to-end tok/s confuses all three.

It does **not** separate row 1 from row 2. A long prompt and a queue
backup both show up as high TTFT with healthy decode, and
`max_ttft_multiplier` fires on both. Telling those apart would need input
token counts — prefill time scales with input length, so TTFT normalized
by input tokens would do it. That isn't built.

So the honest claim: TTFT tells you *you're paying to wait rather than to
generate*. Which of the two reasons you're waiting for is still on you to
work out.

### Evidence this matters

From a real run (`agent_loop_demo.py --runpod`, Qwen2.5-7B, 24GB tier):

| step | end-to-end | decode-only | TTFT |
| --- | --- | --- | --- |
| plan | 19.6 tok/s | 28.0 tok/s | 0.77s |
| draft | 15.5 tok/s | 25.7 tok/s | 2.25s |
| critique | 11.8 tok/s | 27.3 tok/s | 1.73s |
| revise | 20.1 tok/s | 26.1 tok/s | 1.29s |

The endpoint held 26–28 tok/s the entire run. End-to-end swung **1.7x**,
decode **1.1x**. All of that spread was prefill and queueing. A ratio
breaker on the end-to-end number kills a healthy `critique` step.

### Implementation detail worth knowing

Decode-basis and end-to-end samples are kept in **separate baselines**,
keyed by `(step_name, basis)`. They aren't the same unit, and averaging
them produces a baseline that describes neither.

If you can't stream, `prefill_grace_seconds` subtracts a fixed estimate.
Cruder — a wrong constant skews everything — but better than folding
prefill in at full weight.

---

## Guard 4: the noise floors, and a bug I shipped

A ratio breaker will happily fire on garbage if you let it. Two floors
decide when a sample is even worth judging.

**`min_step_seconds`** (default 0.25) gates *every* breaker. If a step
took 20ms, it cost essentially nothing — halting the run over its ratio is
a false positive however bad the ratio looks. Under per-second billing the
question that matters isn't "was this ratio bad" but "did this burn real
time."

**`min_output_tokens`** (default 20) skips the throughput check on very
short responses. A 3-token answer like "Yes, correct." over 2 seconds
computes to 1.5 tok/s, which looks catastrophic and is completely
fine — the rate is dominated by fixed overhead, not by generation speed.

That second floor had a real bug in its first version, and it's worth
understanding because it's the kind that hides:

> **The harder a stall gets, the fewer tokens come back. So a token-count
> floor stops catching exactly the failures that matter most.**

A 30-token stall tripped. A 2-token stall — a *worse* failure — was
silently skipped as "too few tokens to judge." The floor was protecting
against false positives by creating a blind spot exactly where the failure
was most severe. Inverted logic.

Two fixes.

**First: the floor only applies to end-to-end samples now.** The reason
short responses were untrustworthy was fixed overhead swamping the rate —
but that overhead *is* prefill, and `mark_first_token()` removes it from
the denominator. On a decode-only measurement, 3 tokens over 0.2s of
decode is 15 tok/s (fine) and 3 tokens over 26s of decode is 0.1 tok/s
(broken). Both are now judgeable, so the floor would only be throwing away
good signal.

**Second:**

**`min_tokens_per_second`** — an absolute floor, no history needed. It's
the only throughput guard that can fire on a step name's *first* call,
which closes the ratio checks' other blind spot.

It's safe to hardcode where a per-GPU expected-rate table wouldn't be,
because it claims far less. Not "this GPU should do 90 tok/s" — that
depends on model, quantization, batch size, sequence length. Just
"nothing that is working runs at 2 tok/s," which holds across all of
them. It's a smoke alarm, not a performance target.

A sample too noisy to rate falls through to the elapsed-time check rather
than escaping unmeasured, and never enters a baseline.

---

## Guard 5: prefix-cache drift detection

vLLM does Automatic Prefix Caching: a byte-identical prompt prefix hits
the KV cache and skips recomputation. Any drift — a reordered tool list, a
timestamp someone slipped into the system prompt — is a cache miss that
recomputes the whole prefix on the GPU.

Nothing errors. The code path looks unchanged. Calls just get slower, and
on per-second billing slower is the bill.

```python
with guardrail.step("llm_call", prefix=SYSTEM_PROMPT + TOOL_DEFS):
    call_llm(...)
```

Stores a sha256 per step name, not the text, so a long run doesn't retain
every system prompt.

**This detects, it does not prevent.** The guardrail doesn't own your
prompt construction and shouldn't pretend to. It also can't confirm the
server actually missed cache — it tells you the prefix changed, which is
the precondition.

---

## Guard 6: the smart-retry hook

The most defensible piece, and not really a cap at all.

A meaningful share of agent overspend is retrying the **same failed step
on the same expensive path**. Under per-second billing a failed call costs
exactly what a successful one does, so a blind retry pays twice for one
answer.

```python
result = guardrail.call(
    "extract_field", call_expensive_model, prompt,
    fallback=call_cheap_model,
    threshold=1,
)
```

`call()` **never retries `fn` verbatim.** That's the whole point. Once the
failure streak for a name exceeds `threshold`, every later call skips the
primary entirely and goes straight to the fallback.

### Why the downgrade is sticky

Resetting the streak after a *successful fallback* would reintroduce
blind-retry-the-broken-path at half frequency — the exact thing this
exists to prevent. So it stays downgraded until you call
`reset_failure_streak()` yourself, e.g. after a cooldown.

### A design decision I got wrong and reversed

I originally refused to add `prefix=` to `call()`, arguing that a fallback
has a different prompt so there's no clean answer for its prefix.

That was wrong. Tracking them separately *is* the clean answer, and the
omission had a real cost: any step needing both prefix tracking and a
fallback had to hand-roll the failure streak — exactly the boilerplate
`call()` exists to delete. `call()` now takes `prefix=` and
`fallback_prefix=`, kept separate so a downgrade doesn't report a phantom
cache miss on every fire.

### When to use the manual API instead

`record_failure` / `should_downgrade` / `reset_failure_streak` are public
for when something else already owns control flow. A LangGraph conditional
edge is the clearest case: it's already the routing layer, and wrapping a
node in `call()` puts two routers in one graph disagreeing about what runs
next. See `examples/langgraph_runpod_demo.py`.

---

## Things deliberately not built

- **Rollback of side effects.** A different and much harder problem.
- **Per-token inter-token latency.** The fully serving-grade version of
  the throughput metric. Decode is treated as one flat rate.
- **Windowed or variance-based baselines.** Unbounded per-name lists and a
  plain mean. Fine at agent-loop scale, not built for thousand-iteration
  runs or baselines that legitimately shift mid-run.
- **A live pricing feed.** The rate table is a dated snapshot you're meant
  to override. See [cost-model.md](cost-model.md).
- **State checkpointing.** LangGraph already ships checkpointers.
  Rebuilding that would duplicate the framework and add an infra surface
  for no gain.
