# agent-guardrail

Cost and step guardrails for AI agent loops, priced by **GPU-second**
instead of tokens.

Most agent cost tooling counts tokens, because it's built for hosted
per-token APIs. If you're running on RunPod Serverless, your own vLLM box,
or anything else that rents you a GPU by the second, token counts don't
map to your bill. Two calls with identical token counts can differ 5x in
cost because one of them queued, cold-started, or crawled.

I built this after shipping a LangGraph agent whose ReAct loop had a very
loose bound on how long it could run. It worked. It also quietly ground
through far more iterations than any task needed, and nobody noticed until
the postmortem. This is that fix, generalized.

## What an unbounded loop actually costs

I ran a draft → critique → revise loop against a real endpoint
(Qwen2.5-7B, RunPod Serverless, 24GB tier), twice — once unbounded, once
guarded. Same loop, same endpoint, same task.

| | unbounded | guarded |
| --- | --- | --- |
| iterations | 10 | 3 |
| GPU-seconds | 129.0 | 45.7 |
| **cost** | **$0.02451** | **$0.00869** |
| final answer | 167 words | 169 words |

**The answer stopped materially changing at iteration 4. Everything after
that cost 66% of the run and moved under 3% of the text.**

Per-iteration cost is flat — every round rents the GPU for about the same
wall-clock time. Value per iteration is not flat. Nothing in a token count
shows you that gap, and your provider's console shows you one aggregate
number for the month.

The similarity figure is stdlib `difflib`, so "stopped changing" is
measured rather than asserted. Two runs gave 55% and 66%. It's one task on
one model — treat the shape as the finding, not the digits.

Reproduce it free, no GPU and no API key:

```bash
ollama serve && ollama pull qwen2.5:3b
python examples/runaway_loop_demo.py
```

## Install

```bash
# not on PyPI yet
pip install git+https://github.com/ronaakk/agent-guardrail.git

# to run the examples
git clone https://github.com/ronaakk/agent-guardrail.git
cd agent-guardrail && pip install -e ".[openai]"
python examples/mock_demo.py
```

The core library has **zero dependencies**. `openai`, `runpod` and
`langgraph` are optional extras, imported lazily.

## Using it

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

That's the whole base API. Everything below is optional and off by
default.

**Don't blindly retry an expensive call that just failed.** Under
per-second billing a failed call costs exactly what a successful one does:

```python
result = guardrail.call(
    "extract_field", call_expensive_model, prompt,
    fallback=call_cheap_model,
    threshold=1,
)
```

`call()` never retries `fn` verbatim. Once the failure streak exceeds
`threshold` it skips the primary entirely and goes straight to the
fallback, until you reset it yourself.

**Catch a stalling endpoint, without false-positiving on a big prompt.**
If you're streaming, one line separates prefill from decode:

```python
guardrail = Guardrail(max_cost_usd=0.50, min_throughput_ratio=0.3)

with guardrail.step("reason") as ctx:
    for i, chunk in enumerate(stream(prompt)):
        if i == 0:
            ctx.mark_first_token()
        ...
    ctx.output_tokens = n
```

That matters more than it looks. Wall-clock for an LLM call is queue +
cold start + prefill + decode, and only decode emits tokens — so
end-to-end tok/s drops whenever the *input* grows, even when generation is
perfectly healthy. On a real run my endpoint held 26–28 tok/s throughout
while end-to-end swung 1.7x. A breaker on the naive number kills a healthy
step.

**Catch prompt drift that busts your KV cache:**

```python
with guardrail.step("llm_call", prefix=SYSTEM_PROMPT + TOOL_DEFS):
    call_llm(...)
```

vLLM's prefix caching only hits on a byte-identical prefix. A reordered
tool list is a full prefix recompute on the GPU — nothing errors, calls
just get slower.

## Examples

| example | needs | what it shows |
| --- | --- | --- |
| `mock_demo.py` | nothing | every guard, before/after, ~30s |
| `runaway_loop_demo.py` | Ollama *or* RunPod | the measured result above |
| `agent_loop_demo.py` | Ollama *or* RunPod | a realistic 5-step agent, all guards live |
| `langgraph_runpod_demo.py` | + `langgraph` | failure routing through LangGraph edges |
| `savings_model.py` | nothing | projecting per-call cost to production scale |

Full descriptions in [docs/examples.md](docs/examples.md).

The endpoint examples talk to any OpenAI-compatible server, so `--runpod`
is the only difference between free local iteration and a paid GPU:

```bash
python examples/agent_loop_demo.py            # local Ollama, free
python examples/agent_loop_demo.py --runpod   # your endpoint, your bill
```

**There is no shared endpoint behind this project.** A public demo quietly
spending someone else's GPU budget would be the exact problem this exists
to prevent. Real mode needs your own `RUNPOD_API_KEY` and
`RUNPOD_ENDPOINT_ID`, and without them the examples fall through to local
Ollama rather than failing into anything that costs money.

## Docs

- **[docs/design.md](docs/design.md)** — why each guard exists, what it
  can't tell you, and the designs I threw away getting here
- **[docs/cost-model.md](docs/cost-model.md)** — how pricing works, what
  the estimate structurally can't see, and projecting to scale
- **[docs/examples.md](docs/examples.md)** — every example and what it
  tests

## Known limitations

Read these before relying on it.

- **It doesn't roll back side effects.** If a step already sent an email
  or charged a card before the cap tripped, the guardrail can't undo it.
  It stops the *next* step. Don't wrap side-effecting tool calls and
  expect a transaction.
- **`max_cost_usd` is a client-side estimate, not an enforced limit.** It
  stops your loop; it can't stop your provider's billing. Set an account
  spend limit too.
- **Cost estimates cover the request, not the whole bill.** Cold-start and
  idle-timeout seconds are billed by RunPod and sit outside any step's
  scope. `estimate_idle_cost()` makes that visible; nothing deducts it
  automatically, because the library doesn't know your traffic pattern.
- **The rate table is a dated snapshot.** Check `RATES_VERIFIED_ON` and
  override with `RUNPOD_USD_PER_SECOND` from your own console. An
  unrecognized GPU raises rather than silently mis-pricing.
- **The ratio breakers need repetition.** They compare a step against its
  own history, so a step name called once is never protected by them.
  `min_tokens_per_second` and the flat caps cover that case.
- **Prefill/decode separation depends on you supplying it.** Without
  `mark_first_token()` the measurement is end-to-end and still confuses a
  long prompt with a slow endpoint. The library can't infer TTFT from a
  non-streaming response.
- **Prefix drift detection is detection only.** Byte-equality on a hash —
  it tells you the prefix changed, not how much, why, or whether the
  server actually missed cache.
- **Cold-start detection is a heuristic.** RunPod's API doesn't expose a
  clean flag.
- **Baselines are unbounded per-name lists with a plain mean.** Fine at
  agent-loop scale; not built for thousand-iteration runs.

## License

MIT.
