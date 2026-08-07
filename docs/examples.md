# The examples

Six runnable files. Two need nothing at all, three talk to any
OpenAI-compatible server (free local Ollama or a paid endpoint, one flag
apart), one is pure arithmetic.

| example | needs | what it demonstrates |
| --- | --- | --- |
| `mock_demo.py` | nothing | every guard, before/after, in ~30s |
| `runaway_loop_demo.py` | Ollama *or* RunPod | **the headline result** — what an unbounded loop costs |
| `agent_loop_demo.py` | Ollama *or* RunPod | a realistic 5-step agent with all guards live |
| `langgraph_runpod_demo.py` | + `langgraph` | failure-streak routing through LangGraph edges |
| `savings_model.py` | nothing | projecting per-call economics to production scale |

Anything that can spend money requires `--runpod` **and** your own
credentials. There is no shared endpoint. Without both, the endpoint
examples fall through to local Ollama.

---

## `mock_demo.py` — every guard, no setup

```bash
python examples/mock_demo.py
```

No keys, no network, no GPU. Seven scenarios, each a before/after pair
against the same simulated workload so the contrast is the point rather
than the absolute numbers.

**What each section tests:**

1. `run_unbounded` / `run_capped` — the flat cost and step caps. A loop
   that runs forever vs. the same loop stopped.
2. `run_manual_boilerplate` / `run_guarded_call` — hand-wired
   `record_failure`/`should_downgrade` vs. `guardrail.call()`. The
   auto-wired version costs *less*, because the sticky downgrade stops
   attempting the failing primary at all.
3. `run_naive_time_breaker` / `run_throughput_breaker` — **the design
   argument.** Same workload through both. The time-only breaker
   false-positives on a large healthy response and never reaches the real
   failure; the throughput breaker passes that step and catches the actual
   collapse.
4. `run_end_to_end_throughput` / `run_decode_throughput` — the same trick
   one level deeper. Two steps that both take ~0.45s and are both ~4x
   slower than baseline get *opposite* verdicts, correctly, once prefill
   is out of the denominator.
5. `run_cold_start_detector` — healthy generation, ballooning TTFT. The
   other half of the split.
6. `run_prefix_cache_detector` — a tool gets registered mid-run, the
   prefix changes, the miss is flagged.

Because it's mocked, the throughput tests don't sleep — elapsed is
near-zero either way, so tok/s comes out huge in absolute terms. The
breaker compares *ratios*, so varying token counts drives it
deterministically.

---

## `runaway_loop_demo.py` — the measured result

```bash
# free
ollama serve && ollama pull qwen2.5:3b
python examples/runaway_loop_demo.py

# real GPU-seconds
python examples/runaway_loop_demo.py --runpod
```

Draft → critique → revise, the most common agent shape there is, run
twice: once unbounded, once guarded. This is the file that produces the
number in the README.

**Methodology, because it's the whole value:** both runs execute the *same*
loop against the *same* endpoint, and both are metered by a `Guardrail`.
Only one has its caps switched on; the other gets limits high enough never
to fire, so it's purely an instrument. Same cost function, same clock,
same task. The only variable is whether the guards are live — which means
neither figure is estimated.

Draft-to-draft similarity is stdlib `difflib`, so "the answer stopped
changing" is measured rather than asserted.

**The unbounded version is not a strawman.** It has an iteration cap —
that's the safeguard people actually reach for. The cap is the problem:
it's a guess about how many rounds are useful, made once, in units
(iterations) with no relationship to what you're billed for (seconds).

`--exit-condition` adds the other common fix, letting the critic reply
DONE. Worth trying, and worth seeing that it's a request rather than a
bound — on the first run of this demo the model said DONE on iteration 1,
and on later runs it never said it at all.

**Flags:** `--iterations` (default 10), `--allow-rounds` (guarded budget,
derived from the unbounded run's own measured per-round cost so it isn't
a number picked to flatter the result), `--stable-at`, `--budget`.

---

## `agent_loop_demo.py` — a realistic agent

```bash
python examples/agent_loop_demo.py              # free, local
python examples/agent_loop_demo.py --runpod     # real GPU-seconds
```

plan → retrieve → draft → N × (critique → revise). Every guard has
something real to do, and none of them are set up to succeed:

- **the refine loop repeats step names**, which is what per-name baselines
  and prefix tracking need to have anything to compare against
- **`retrieve` returns no tokens**, so it falls through to the weaker
  elapsed-time check — the honest behavior, not a gap
- **`critique` is heavy prefill, small output** — a big input and a
  one-line answer. On end-to-end tok/s this reads like a stall. It isn't,
  and streaming is what proves it
- **a tool gets registered mid-run**, producing genuine prefix-cache
  misses on the repeated steps
- **`critique` has a fallback** wired through `guardrail.call()`, so
  `--fail-critique` shows the sticky downgrade

The end-of-run summary prints the end-to-end vs decode spread, which is
the single most useful number the run produces.

**`--fail-critique`** injects a simulated endpoint failure into the first
critique. Round 1 pays for the failed call — failed calls are not free —
then downgrades. Round 2 never attempts the expensive path at all.

**`--compare`** runs the loop unguarded first, for a before/after. Doubles
the cost.

---

## `langgraph_runpod_demo.py` — failure routing in a graph

```bash
pip install "agent-guardrail[langgraph,openai]"
python examples/langgraph_runpod_demo.py --runpod --fail-primary
```

A two-node graph where the conditional edge asks the guardrail which way
to go.

**Why this one uses the manual API on purpose.** LangGraph's conditional
edges already *are* the "decide what runs next" layer. Wrapping a node in
`guardrail.call()` would put two routers in one graph disagreeing about
control flow. So the nodes report outcomes via `record_failure`, and the
edge asks `should_downgrade`. Each layer does the job it's for.

The downgrade asks for a shorter generation on the **same** endpoint, not
a smaller model. Under per-second billing fewer tokens is less wall-clock,
so that's a real saving with no second deployment to maintain.

With `--fail-primary`, the primary fails once and then rounds 2 and 3 skip
it entirely — the sticky downgrade, visible in the report.

---

## `savings_model.py` — projecting to scale

```bash
python examples/savings_model.py
python examples/savings_model.py --tasks-per-day 25000 --useful-rounds 3
```

Pure arithmetic, no network. Takes the per-call economics measured by the
other examples and multiplies them out to an annual figure.

It is a **model, not a measurement**, and it's built so you can argue with
each assumption separately rather than with a vague claim. Three avoidable
buckets (refinement past the stop point, blind retries, prefix-cache
misses); idle-timeout and cold-start cost reported separately and never
counted as savings, because this library doesn't reduce them.

Full explanation in [cost-model.md](cost-model.md).

---

## Running against a real endpoint

Deploy the **preset vLLM worker** from the RunPod console — paste a
HuggingFace model ID, done. No handler and no Docker image: the
custom-worker path in RunPod's docs is for serving something they don't
already package.

```bash
export RUNPOD_API_KEY=...        # runpod.io/console/user/settings
export RUNPOD_ENDPOINT_ID=...    # bare ID or the console URL, either works
```

Or put them in a `.env` at the repo root — the examples read it, and it's
gitignored.

**Before you point anything at a real endpoint:**

- **Set an account spend limit first.** `max_cost_usd` stops your loop, not
  RunPod's billing.
- **Max workers: 1** while testing. This caps how many containers can bill
  you at once.
- **Idle timeout: short** (5s). You pay for the warm window after every
  request returns.
- **Expect the first request to take minutes** — it's pulling model
  weights. That's the cold start this project is about.

Every one of these examples runs free against Ollama first. Do that until
the logic is right, then flip the flag — otherwise you're debugging your
agent and your deployment simultaneously against a container that bills
per second.
