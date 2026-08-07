# The cost model

How steps get priced, what the estimate can't see, and how to project it
to production scale.

A cost guardrail that quietly mis-prices is worse than no guardrail — it
gives you confidence instead of information. So this page is mostly about
limits.

---

## How a step gets priced

A cost function takes elapsed seconds and returns dollars:

```python
(elapsed_seconds: float, **kwargs) -> float
```

Two ship with the library:

- **`mock_cost_fn`** — the default. Fake pricing, zero setup, zero risk of
  an accidental bill.
- **`runpod_gpu_second_cost_fn`** — approximates RunPod Serverless.

Anything you passed to `guardrail.step(name, **kwargs)` reaches the cost
function, so per-step details (GPU tier, server-side timings) flow through
without the core knowing anything about RunPod.

---

## Rates are keyed by VRAM tier, not GPU model

This one I got wrong first and only found by deploying.

RunPod Serverless bills by **VRAM tier**. When you create an endpoint you
pick a tier and enable several GPU models inside it — a 24GB endpoint
might accept an RTX 3090, an L4, an RTX A5000 and a PRO 6000 MIG — and you
get whichever is free, at the same per-second price.

My original table was keyed by GPU model, which implies a precision the
billing doesn't have. It also meant the RunPod example (since retired) was
asking for `RTX4090`, which wasn't in the table, and silently getting
another GPU's rate — wrong by about 2x with no signal at all.

Now: tiers are the keys, GPU model names resolve through `GPU_TIERS`, and
**an unrecognized name raises** instead of falling back. A silent fallback
fails in the worst possible direction — your cap reads fine while real
spend runs away.

```python
resolve_rate("24GB")      # 0.00019
resolve_rate("RTX3090")   # 0.00019, via GPU_TIERS
resolve_rate("RTX5090")   # UnknownGpuTypeError, with the known list
```

### The rates are a snapshot, and you should replace them

`RATES_VERIFIED_ON` stamps when a human last checked. If that date looks
old, it is. Override in either direction:

```bash
export RUNPOD_USD_PER_SECOND=0.00021   # your real number, from your console
```

```python
runpod_gpu_second_cost_fn(elapsed, rate_table={"24GB": 0.00021})
```

Your console beats anything this repo ships. `describe_rates()` prints
what a run actually priced against, so it can go in a log instead of
staying implicit.

---

## What billed time includes that your request doesn't

This is the important part, and it's where a step-scoped guardrail is
structurally blind.

Serverless bills **worker uptime**, which is not the same as your
request's wall clock:

```
     |<--------------- billed worker uptime --------------->|
     |  cold start  |   your request   |    idle timeout    |
                    |<-- guardrail --->|
                        sees only this
```

**Cold start.** Container init happens before your request is served. The
adapter reports a *heuristic* (elapsed > 8s), not a duration — RunPod's
API doesn't expose a clean flag.

**Idle timeout.** The worker stays warm after your request returns so the
next one skips a cold start, and you pay for those seconds. At a 60s idle
timeout on a 24GB tier that's ~$0.0114 per window, which dwarfs a
two-second request. An agent firing bursts spaced just past the timeout
pays it every single time.

```python
estimate_idle_cost(60, "24GB")   # 0.0114
```

Nothing deducts this automatically, because the library doesn't know your
endpoint config or traffic pattern. It's exposed so the gap is visible
rather than just missing.

**Queue time is not billed to you** — you're waiting for capacity, not
holding a GPU. But RunPod's `delayTime` bundles queue wait *together with*
cold-start init, which is billed, and the API doesn't split them.
`call_endpoint_timed()` returns both raw and refuses to guess;
`runpod_gpu_second_cost_fn` takes them as separate arguments so the
assumption stays yours and stays visible.

---

## `max_cost_usd` is not an enforced limit

It's a client-side estimate from a rate table you can edit. It stops
**your loop**. It cannot stop **RunPod's billing**.

Treat it as the inner of two rings and set an account spend limit as the
outer one. If your rate table is stale, the inner ring is wrong by
whatever the table is wrong by.

---

## Projecting to production scale

`examples/savings_model.py` takes the per-call economics measured here and
multiplies them out. It's a **model**, not a measurement — every input is
a guess about your system, and the point is that you can argue with each
one individually.

```bash
python examples/savings_model.py
python examples/savings_model.py --tasks-per-day 25000 --usd-per-gpu-second 0.00021
```

### Three avoidable buckets

Only these three, because these are what the guards actually act on:

1. **Refinement past the stop point.** Measured: a draft/critique/revise
   loop stopped materially changing at iteration 4 of 10, and rounds 5–10
   were 66% of the run. Two runs gave 55% and 66%.
2. **Blind retries.** A failed call costs what a successful one costs, so
   re-running the same expensive path pays twice for one answer. Note the
   guardrail doesn't remove the *first* failure — you pay for that either
   way — it removes the blind repeats after it.
3. **Prefix-cache misses.** A drifting system prompt forces a prefix
   recompute on every affected call.

### What is deliberately excluded

**Idle-timeout and cold-start seconds are not counted as savings.** They're
real money and often the largest line, but this library doesn't reduce
them — it makes them visible. They're reported separately.

Counting them would inflate the number by a lot, and it would be the exact
overstatement the rest of this project tries to avoid. (Fewer calls does
mean fewer worker-seconds, so there's a second-order effect. It isn't
modelled, because doing that honestly needs your traffic shape, not just
your volume.)

### Worked example

With the defaults — 10,000 tasks/day, 6 calls each, 6.1s per call at
$0.00019/GPU-s:

| | annual |
| --- | --- |
| productive work | $25,382 |
| avoidable: refinement past stop point | $25,382 |
| avoidable: blind retries | $1,523 |
| avoidable: prefix-cache misses | $208 |
| **total** | **$52,495** |

Avoidable: **$27,113/yr, 52% of the bill.**

That number is only as good as its inputs, and the two that dominate are
`--useful-rounds` and `--share-of-tasks-with-refinement`. Both are things
you measure, not guess: run your own loop under a `Guardrail` and look at
where the output stops changing.

The defaults are one task on one 7B model. They're almost certainly wrong
for you. What should transfer is the shape — **flat cost per iteration
against decaying value per iteration** — not the digits.
