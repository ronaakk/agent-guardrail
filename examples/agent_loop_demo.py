"""
A realistic guarded agent loop against a real LLM endpoint.

    # free, local, no GPU spend -- iterate here first after downloading ollama:
    ollama serve && ollama pull qwen2.5:3b
    python examples/agent_loop_demo.py

    # real GPU-seconds, your own RunPod endpoint:
    #   set RUNPOD_API_KEY and RUNPOD_ENDPOINT_ID in .env
    python examples/agent_loop_demo.py --runpod

The task is a plan -> research -> draft -> critique -> revise loop: the
shape most production agents actually have, with a stable system prompt, a
tool call that returns no tokens, and several generation steps whose length
varies a lot by design. Every guard in the library has something real to do
here, and none of them are being set up to succeed:

  - the system prompt is passed as `prefix`, so a mid-run tool-schema change
    shows up as a likely vLLM prefix-cache miss
  - generation steps stream, so prefill and decode are measured separately
    and a long "think hard about this" prompt isn't mistaken for a stall
  - the retrieval step returns no tokens at all, so it falls through to the
    weaker elapsed-time check -- which is the honest behavior, not a gap
  - the critique step is allowed to fail, and the downgrade is a shorter
    generation on the SAME endpoint, which is cheaper under per-second
    billing without needing a second deployment

Pass --compare to run the loop unguarded first and diff the two reports.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _env import load_env  # noqa: E402

from agent_guardrail import Guardrail, BudgetExceededError  # noqa: E402
from agent_guardrail.cost import (  # noqa: E402
    describe_rates,
    estimate_idle_cost,
    runpod_gpu_second_cost_fn,
)
from agent_guardrail.integrations.openai_compat import (  # noqa: E402
    build_client,
    endpoint_base_url,
    first_model,
    is_local,
    stream_chat,
)

# The static prefix vLLM caches. Kept byte-identical across calls on purpose
# -- that's the whole point of the guard, and it's also just faster.
TOOLS_V1 = "[search_docs, summarize]"
TOOLS_V2 = "[search_docs, summarize, cite_sources]"

SYSTEM_PROMPT = (
    "You are a research assistant. Be concise and concrete.\n"
    "Available tools: {tools}\n"
)

TOPIC = "why serverless GPU billing makes agent retry loops expensive"

# Stands in for retrieval. Returns text, not tokens -- which is exactly the
# case the throughput breaker can't judge, so the guardrail falls back to
# comparing elapsed time against this step's own history.
DOCS = [
    "Serverless GPU platforms bill per second of worker uptime, not per token.",
    "A cold start can add 10-60s of billable time before any token is produced.",
    "Workers stay warm for an idle timeout after a request, and that is billed.",
    "Retrying a failed generation re-pays the full wall-clock cost of the call.",
]


def search_docs(query: str) -> str:
    time.sleep(0.4)  # a real retriever isn't instant
    return "\n".join(f"- {d}" for d in DOCS)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runpod", action="store_true",
        help="run against your RunPod endpoint (spends real money on your account)",
    )
    parser.add_argument("--model", default=None, help="model id (default: ask the server)")
    parser.add_argument(
        "--rounds", type=int, default=2,
        help="critique/revise rounds (default: 2 -- repeats step names so the "
             "per-name baselines and prefix tracking have something to compare)",
    )
    parser.add_argument(
        "--fail-critique", action="store_true",
        help="inject a simulated endpoint failure on the first critique, to show "
             "the automatic downgrade. Clearly labelled as injected -- the endpoint "
             "is not actually broken.",
    )
    parser.add_argument(
        "--compare", action="store_true",
        help="also run the loop unguarded first, for a before/after (doubles the cost)",
    )
    parser.add_argument(
        "--budget", type=float, default=None,
        help="max_cost_usd for the guarded run (default: 0.03 on RunPod, 0.05 local)",
    )
    parser.add_argument(
        "--gpu", default=os.environ.get("RUNPOD_GPU_TYPE", "24GB"),
        help="VRAM tier or GPU model, for pricing (default: 24GB)",
    )
    parser.add_argument(
        "--idle-timeout", type=float,
        default=float(os.environ.get("RUNPOD_IDLE_TIMEOUT", "5")),
        help="your endpoint's idle timeout, for the trailing-cost estimate",
    )
    return parser.parse_args()


def connect(args: argparse.Namespace):
    load_env()
    if args.runpod:
        endpoint = os.environ.get("RUNPOD_ENDPOINT_ID")
        api_key = os.environ.get("RUNPOD_API_KEY")
        if not endpoint or not api_key:
            sys.exit(
                "--runpod needs RUNPOD_API_KEY and RUNPOD_ENDPOINT_ID (in .env or\n"
                "your shell). This never falls back to a shared endpoint -- it runs\n"
                "against yours, billed to you. Drop --runpod to use local Ollama."
            )
        client = build_client(endpoint_base_url(endpoint), api_key)
    else:
        # No RunPod env read at all, so a stray .env can't silently start spending.
        client = build_client(os.environ.get("OPENAI_BASE_URL"), "local")

    try:
        model = args.model or first_model(client)
    except Exception as exc:
        sys.exit(
            f"Couldn't reach {client.base_url}\n  {exc}\n\n"
            + (
                "Is the endpoint awake? The first request after a deploy pulls model\n"
                "weights and can take several minutes."
                if args.runpod
                else "Start Ollama first:  ollama serve && ollama pull qwen2.5:3b"
            )
        )
    return client, model


def build_guardrail(args: argparse.Namespace, guarded: bool) -> Guardrail:
    """The guarded run's limits. Every one of them is doing a distinct job --
    see the comments, and note none of them require knowing the model."""
    if not guarded:
        # "Unbounded" still needs a hard stop so a broken run can't spin
        # forever. That IS the point: without the library this is the only
        # lever most people have, and it's a bad one.
        return Guardrail(max_steps=100)

    budget = args.budget if args.budget is not None else (0.03 if args.runpod else 0.05)

    def cost_fn(elapsed, **kwargs):
        if args.runpod:
            return runpod_gpu_second_cost_fn(elapsed, gpu_type=args.gpu, **kwargs)
        return elapsed * 0.00019  # price local runs at 24GB rates for comparability

    return Guardrail(
        max_cost_usd=budget,
        max_steps=20,
        cost_fn=cost_fn,
        # Endpoint degraded: generating far slower than this step normally does.
        min_throughput_ratio=0.35,
        # Nothing healthy generates this slowly. Needs no history, so it also
        # covers the first call to a step name -- which the ratio can't.
        min_tokens_per_second=1.5,
        # Long wait before the first token: a cold start or a queue, not a
        # slow model. Generous multiplier because real endpoints are spiky.
        max_ttft_multiplier=6.0,
        # For the retrieval step, which has no tokens to rate.
        max_step_time_multiplier=6.0,
        min_step_seconds=0.3,
    )


def raw_ask(client, model, system, user, max_tokens, temperature=0.3, fail_after=False):
    """
    An unguarded streamed call -- what you hand to guardrail.call(), which
    wraps it in the step itself.

    fail_after simulates the endpoint erroring *after* generating. The raise
    happens after the stream completes on purpose: the step is still recorded
    and billed, because a call that failed once it had already burned
    GPU-seconds cost you exactly what a successful one would have.
    """
    result = stream_chat(
        client,
        model,
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        max_tokens=max_tokens,
        temperature=temperature,
    )
    if fail_after:
        raise RuntimeError("simulated: endpoint returned 500 after generating")
    return result


def ask(guardrail, client, model, step_name, system, user, max_tokens, temperature=0.3):
    """One guarded, streamed LLM call via step(). The two instrumentation
    concerns -- which prefix vLLM will try to cache, and when the first token
    landed -- are handled here once rather than at every call site.

    Used for the steps that have no fallback; see critique() for the
    guardrail.call() form where a downgrade is wired up."""
    with guardrail.step(step_name, prefix=system) as ctx:
        result = stream_chat(
            client,
            model,
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            ctx,
            max_tokens=max_tokens,
            temperature=temperature,
        )
    return result


def critique(guardrail, client, model, system, text, notes, round_no, inject_failure):
    """
    Critique with an automatic downgrade, via guardrail.call().

    No hand-rolled try/except and no failure bookkeeping at this call site --
    call() owns the streak, and once it trips it stops even attempting the
    expensive path. Note what never happens: fn is not retried verbatim.
    Blindly re-running the call that just failed is the single most common
    way agent spend runs away, and it's the one thing this layer refuses to do.

    The downgrade asks for a shorter generation on the *same* endpoint. Under
    per-second billing fewer tokens is less wall-clock, so it's genuinely
    cheaper with no second deployment to maintain.
    """
    prompt = (
        f"Here is a draft:\n{text}\n\nAnd the source notes:\n{notes}\n\n"
        "Reply with only the single most important thing it gets wrong or omits."
    )
    fail = inject_failure and round_no == 1

    def full_critique():
        return raw_ask(client, model, system, prompt, max_tokens=80, fail_after=fail)

    def short_critique():
        return raw_ask(
            client, model, system,
            prompt + "\nAnswer in one short sentence.", max_tokens=30,
        )

    return guardrail.call(
        "critique",
        full_critique,
        fallback=short_critique,
        threshold=0,               # downgrade on the first failure
        fallback_name="critique:short",
        # The velocity breakers can't see inside fn from here, so hand them
        # the numbers off its return value. ttft_from is what keeps the
        # measurement decode-only rather than end-to-end.
        tokens_from=lambda r: r.output_tokens,
        ttft_from=lambda r: r.first_token_seconds,
        # Tracked separately: the fallback deliberately uses a different
        # prompt, so folding them together would report a cache miss on every
        # downgrade and tell you nothing about real prefix drift.
        prefix=system,
        fallback_prefix=system,
    )


def run_agent(guardrail: Guardrail, client, model: str, rounds: int,
              drift_tools: bool, inject_failure: bool = False) -> str:
    """
    plan -> retrieve -> draft, then N rounds of critique -> revise.

    Written the way you'd actually write it, with the guardrail wrapping calls
    rather than restructuring the agent around itself. The refine loop repeats
    step names by construction, which is what gives the per-name baselines
    something to calibrate against -- and it's also where unbounded agents
    quietly burn money, since nothing about round 5 looks different from
    round 1 at the call site.
    """
    system = SYSTEM_PROMPT.format(tools=TOOLS_V1)

    plan = ask(
        guardrail, client, model, "plan", system,
        f"List 3 short bullet points you'd need to cover to explain: {TOPIC}",
        max_tokens=150,
    )
    print(f"  plan          {plan.output_tokens:>4} tok  {_rate(plan)}")

    # No tokens come back from a tool call, so this step is judged on elapsed
    # time against its own history -- weaker, and the report says so.
    with guardrail.step("retrieve"):
        notes = search_docs(TOPIC)
    print("  retrieve         -       (no tokens -- time-based check only)")

    draft = ask(
        guardrail, client, model, "draft", system,
        f"Using this plan:\n{plan.text}\n\nAnd these notes:\n{notes}\n\n"
        f"Write a tight 120-word explanation of {TOPIC}.",
        max_tokens=400,
    )
    print(f"  draft         {draft.output_tokens:>4} tok  {_rate(draft)}")

    text = draft.text
    for round_no in range(1, rounds + 1):
        if drift_tools and round_no == 2:
            # Someone registers a new tool mid-run. Nothing errors and the code
            # path is identical -- but the cached prefix is now invalid, so the
            # GPU recomputes it and you pay for that in wall-clock seconds. This
            # is the failure the prefix guard exists to surface.
            system = SYSTEM_PROMPT.format(tools=TOOLS_V2)
            print(f"  -- round {round_no}: a tool was registered mid-run, prefix changed --")

        # Heavy prefill, small output: a big input and a one-line answer. On an
        # end-to-end tok/s measurement this reads like a stall. It isn't one,
        # and streaming is what proves the difference.
        note = critique(
            guardrail, client, model, system, text, notes, round_no, inject_failure
        )
        print(f"  critique[{round_no}]   {note.output_tokens:>4} tok  {_rate(note)}")

        revised = ask(
            guardrail, client, model, "revise", system,
            f"Draft:\n{text}\n\nFix exactly this:\n{note.text}\n\n"
            "Return the revised draft.",
            max_tokens=400,
        )
        print(f"  revise[{round_no}]     {revised.output_tokens:>4} tok  {_rate(revised)}")
        text = revised.text

    return text


def _rate(result) -> str:
    if not result.first_token_seconds:
        return ""
    note = f"{result.first_token_seconds:.2f}s to first token"
    if result.tokens_estimated:
        note += ", token count estimated"
    return note


def main() -> None:
    args = parse_args()
    client, model = connect(args)

    where = "RunPod Serverless" if args.runpod else "local Ollama"
    print(f"\nmodel: {model}\nserver: {client.base_url}  ({where})")
    if args.runpod:
        print(f"\n{describe_rates()}")
        print(
            f"\nPricing steps at the {args.gpu} tier. If that doesn't match your "
            "endpoint,\nset RUNPOD_USD_PER_SECOND to the rate in your own console."
        )
    else:
        print("\nNo GPU spend: local endpoint, priced at 24GB rates for comparison only.")

    if args.compare:
        print("\n" + "=" * 62)
        print(f"UNGUARDED -- only a step cap, the lever you have without this")
        print("=" * 62)
        loose = build_guardrail(args, guarded=False)
        run_agent(loose, client, model, rounds=args.rounds, drift_tools=True,
                  inject_failure=args.fail_critique)
        loose_report = loose.report()
        print(
            f"\n  {loose_report.total_steps} steps, ${loose_report.total_cost_usd:.5f}. "
            "Nothing was measured beyond time and cost:\n  no throughput floor, no "
            "cold-start signal, no prefix tracking."
        )

    print("\n" + "=" * 62)
    print("GUARDED RUN -- caps, breakers and prefix tracking all live")
    print("=" * 62)
    guardrail = build_guardrail(args, guarded=True)
    try:
        answer = run_agent(guardrail, client, model, rounds=args.rounds, drift_tools=True,
                           inject_failure=args.fail_critique)
        print(f"\n  final answer ({len(answer.split())} words):\n  {answer[:280]}...")
    except BudgetExceededError as e:
        print(f"\n  STOPPED: {e}")
        print("\n  The run halted mid-task. Everything completed before the stop is")
        print("  in e.report -- enough to answer with, or to resume from.")

    report = guardrail.report()
    print("\n" + report.summary())

    print(f"\n  steps: {report.total_steps}   cost: ${report.total_cost_usd:.5f}")
    _report_throughput_gap(report)
    if report.prefix_cache_misses:
        print(
            f"  prefix-cache misses: {len(report.prefix_cache_misses)} "
            "-- the tool list changed mid-run, so vLLM had to recompute the\n"
            "    cached prefix. Nothing errored; you just paid for it in seconds."
        )
    if report.velocity_trips:
        print(f"  circuit-breaker trips: {len(report.velocity_trips)}")
    else:
        print(
            "  circuit-breaker trips: 0 -- the endpoint behaved. See "
            "examples/mock_demo.py\n    for what a trip looks like without "
            "having to degrade a real endpoint."
        )
    if report.downgrades:
        print(f"  downgrades: {len(report.downgrades)}")

    if args.runpod and not is_local(client):
        idle = estimate_idle_cost(args.idle_timeout, gpu_type=args.gpu)
        print(
            f"\n  Plus ~${idle:.5f} for the {args.idle_timeout:.0f}s idle window after "
            f"the last call.\n  Real total ~${report.total_cost_usd + idle:.5f} -- no "
            "step-scoped guardrail can see that part."
        )


def _report_throughput_gap(report) -> None:
    """
    The single most useful number this run produces.

    Decode rate is what the endpoint is actually capable of; end-to-end is
    what you'd measure without splitting out prefill. When they diverge, any
    threshold set on the end-to-end number is calibrated against noise.
    """
    rated = [r for r in report.records if "generation_tokens_per_second" in r.metadata]
    if len(rated) < 2:
        return
    e2e = [r.metadata["tokens_per_second"] for r in rated]
    decode = [r.metadata["generation_tokens_per_second"] for r in rated]
    spread = max(e2e) / min(e2e) if min(e2e) > 0 else 0
    decode_spread = max(decode) / min(decode) if min(decode) > 0 else 0
    print(
        f"\n  end-to-end throughput ranged {min(e2e):.1f}-{max(e2e):.1f} tok/s "
        f"({spread:.1f}x spread)\n"
        f"  decode throughput ranged     {min(decode):.1f}-{max(decode):.1f} tok/s "
        f"({decode_spread:.1f}x spread)\n"
        "  Same endpoint, same health. The end-to-end spread is prefill and\n"
        "  queueing, not the model getting slower -- which is exactly what a\n"
        "  ratio breaker on the end-to-end number would have fired on."
    )


if __name__ == "__main__":
    main()
