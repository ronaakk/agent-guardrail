"""
The runaway self-critique loop: what unbounded agents actually cost.

    # free, no GPU, no keys -- anyone can run this:
    ollama serve && ollama pull qwen2.5:3b
    python examples/runaway_loop_demo.py

    # real GPU-seconds on your own endpoint:
    python examples/runaway_loop_demo.py --runpod

## The failure being reproduced

"Draft an answer, critique it, revise it, repeat" is one of the most common
agent shapes there is. It also has no natural stopping condition, because an
LLM asked "is this good enough?" will almost always find something else to
improve. So the loop runs until it hits whatever iteration limit someone
picked months ago, and every iteration costs the same as the first -- while
the answer stops meaningfully changing after a handful of rounds.

On per-token billing that's mildly wasteful. On per-second GPU billing you
are renting a GPU for the whole thing, so it is exactly as expensive as it
sounds.

## Methodology

Both runs execute the *same* loop against the *same* endpoint and are
measured by the *same* instrument: a Guardrail wraps both, but only one has
its caps switched on. The other is given limits high enough never to fire,
so it's purely a meter. Same cost function, same clock, same task -- the
only variable is whether the guards are live.

Similarity between consecutive drafts is stdlib difflib, so "the answer
stopped changing" is measured rather than asserted.

Nothing here is a strawman. The unbounded version has an iteration cap --
the safeguard people actually reach for -- and that cap is exactly the
problem: it's a guess about how many rounds are useful, made once, in
units (iterations) that have nothing to do with what you're billed for
(seconds). --exit-condition adds the other common fix, asking the model to
say DONE, which is a request rather than a bound.
"""

from __future__ import annotations

import argparse
import difflib
import os
import sys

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
    stream_chat,
)

SYSTEM_PROMPT = "You are a careful technical writer. Be concrete and concise."

TASK = (
    "Explain to a senior engineer why an AI agent running on per-second GPU "
    "billing can cost far more than the same agent on a per-token API, even "
    "when it processes the same number of tokens."
)

LOCAL_RATE = 0.00019  # price local runs at 24GB rates so both modes are comparable
DRAFT_TOKENS = 220    # keeps an iteration a few seconds, so 10 of them stay affordable


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runpod", action="store_true", help="use your own RunPod endpoint")
    parser.add_argument("--model", default=None)
    parser.add_argument("--gpu", default=os.environ.get("RUNPOD_GPU_TYPE", "24GB"))
    parser.add_argument(
        "--iterations", type=int, default=10,
        help="critique/revise rounds the unbounded loop will run (default: 10 -- "
             "the sort of 'safety limit' people set once and forget)",
    )
    parser.add_argument(
        "--allow-rounds", type=int, default=3,
        help="how many refinement rounds the guarded run is funded for. The "
             "budget is derived from the unbounded run's OWN measured per-round "
             "cost, so it isn't a number picked to flatter the result (default: 3)",
    )
    parser.add_argument(
        "--budget", type=float, default=None,
        help="explicit max_cost_usd for the guarded run, overriding --allow-rounds",
    )
    parser.add_argument(
        "--exit-condition", action="store_true",
        help="let the critic reply DONE. The obvious first fix -- try it and see "
             "whether it fires, and note that it still bounds nothing when it doesn't",
    )
    parser.add_argument(
        "--stable-at", type=float, default=0.97,
        help="similarity above which a revision counts as 'no longer changing' "
             "(default: 0.97)",
    )
    parser.add_argument(
        "--idle-timeout", type=float,
        default=float(os.environ.get("RUNPOD_IDLE_TIMEOUT", "5")),
    )
    return parser.parse_args()


def connect(args):
    load_env()
    if args.runpod:
        endpoint = os.environ.get("RUNPOD_ENDPOINT_ID")
        api_key = os.environ.get("RUNPOD_API_KEY")
        if not endpoint or not api_key:
            sys.exit(
                "--runpod needs RUNPOD_API_KEY and RUNPOD_ENDPOINT_ID.\n"
                "This runs against YOUR endpoint and bills YOUR account -- there is\n"
                "no shared one. Drop --runpod to run it free against local Ollama."
            )
        client = build_client(endpoint_base_url(endpoint), api_key)
    else:
        client = build_client(os.environ.get("OPENAI_BASE_URL"), "local")
    try:
        return client, (args.model or first_model(client))
    except Exception as exc:
        sys.exit(
            f"Couldn't reach {client.base_url}\n  {exc}\n\n"
            + ("Is the endpoint awake? A first request after deploy pulls weights."
               if args.runpod else
               "Start Ollama first:  ollama serve && ollama pull qwen2.5:3b")
        )


def make_cost_fn(args):
    def cost_fn(elapsed, **kwargs):
        if args.runpod:
            return runpod_gpu_second_cost_fn(elapsed, gpu_type=args.gpu, **kwargs)
        return elapsed * LOCAL_RATE
    return cost_fn


def generate(guardrail, client, model, step, user, max_tokens):
    with guardrail.step(step, prefix=SYSTEM_PROMPT) as ctx:
        result = stream_chat(
            client, model,
            [{"role": "system", "content": SYSTEM_PROMPT},
             {"role": "user", "content": user}],
            ctx, max_tokens=max_tokens, temperature=0.4,
        )
    return result.text


def critique_prompt(draft: str, exit_condition: bool) -> str:
    """
    The default prompt has NO exit condition, which is the bug being
    reproduced: asked "what would improve this?", a model will always find
    something, so the loop runs until an iteration cap it can't see.

    --exit-condition switches to a critic that may reply DONE. That's the
    obvious first fix and it's worth trying -- but it depends on the model
    choosing to stop, which is a request, not a bound. On the first run of
    this demo Qwen2.5-7B said DONE on iteration 1; it is not reliable across
    models or prompts, and it puts no ceiling on cost when it doesn't fire.
    """
    base = f"Here is a draft:\n\n{draft}\n\n"
    if exit_condition:
        return base + (
            "If it is already good, reply exactly DONE. Otherwise give the single "
            "most important improvement, in one sentence."
        )
    return base + "Give the single most important improvement, in one sentence."


def revise_prompt(draft: str, note: str) -> str:
    return f"Draft:\n\n{draft}\n\nApply this improvement:\n{note}\n\nReturn the full revised draft."


def run_loop(guardrail, client, model, iterations, label, exit_condition=False):
    """
    The loop itself. Byte-identical between both runs -- the only difference
    is which Guardrail gets passed in, which is the point.

    Returns (final_text, per_iteration) where per_iteration records what each
    round cost and how much it actually changed the answer.
    """
    per_iteration = []
    try:
        draft = generate(guardrail, client, model, "draft", TASK, max_tokens=DRAFT_TOKENS)
    except BudgetExceededError as e:
        print(f"  [{label}] STOPPED before the first draft: {e}")
        return "", per_iteration, True
    print(f"  [{label}] draft: {len(draft.split())} words")

    stopped = False
    for i in range(1, iterations + 1):
        before_cost = guardrail.report().total_cost_usd

        try:
            note = generate(
                guardrail, client, model, "critique",
                critique_prompt(draft, exit_condition), 100,
            )
        except BudgetExceededError as e:
            print(f"  [{label}] STOPPED at iteration {i}: {e}")
            stopped = True
            break
        if note.strip().upper().startswith("DONE"):
            # It happens, occasionally. Recorded honestly when it does.
            print(f"  [{label}] iteration {i}: critic said DONE -- loop self-terminated")
            per_iteration.append({"n": i, "cost": guardrail.report().total_cost_usd - before_cost,
                                  "similarity": 1.0, "done": True})
            break

        try:
            revised = generate(
                guardrail, client, model, "revise", revise_prompt(draft, note), DRAFT_TOKENS,
            )
        except BudgetExceededError as e:
            # The previous draft is still a complete, usable answer. That's why
            # stopping mid-loop is safe here and wouldn't be for a side effect.
            print(f"  [{label}] STOPPED at iteration {i}: {e}")
            stopped = True
            break
        similarity = difflib.SequenceMatcher(None, draft, revised).ratio()
        cost = guardrail.report().total_cost_usd - before_cost
        per_iteration.append({"n": i, "cost": cost, "similarity": similarity, "done": False})

        print(
            f"  [{label}] iteration {i}: ${cost:.5f}, "
            f"{(1 - similarity) * 100:>5.1f}% of the text changed"
        )
        draft = revised

    return draft, per_iteration, stopped


def find_stabilization(per_iteration, threshold):
    """First iteration after which the answer stopped materially changing."""
    for entry in per_iteration:
        if entry["similarity"] >= threshold:
            return entry["n"]
    return None


def main() -> None:
    args = parse_args()
    client, model = connect(args)
    cost_fn = make_cost_fn(args)

    where = "RunPod Serverless" if args.runpod else "local Ollama (free)"
    print(f"\nmodel:  {model}\nserver: {client.base_url}  ({where})")
    if args.runpod:
        print(f"\n{describe_rates()}")
    else:
        print(f"\nNo GPU spend. Steps priced at ${LOCAL_RATE}/s so the numbers are")
        print("comparable to a 24GB RunPod tier -- they are simulated, not billed.")

    # ---------------------------------------------------------------- run 1
    print("\n" + "=" * 64)
    print("UNBOUNDED -- an iteration cap and a retry, the usual safeguards")
    print("=" * 64)
    # Caps set high enough never to fire: this Guardrail is a meter, not a guard.
    meter = Guardrail(max_steps=10_000, max_cost_usd=1_000.0, cost_fn=cost_fn)
    naive_text, naive_iters, _ = run_loop(
        meter, client, model, args.iterations, "unbounded", args.exit_condition
    )
    naive = meter.report()

    # ---------------------------------------------------------------- run 2
    # Derived from what the unbounded run actually charged per round, not from
    # a fraction of its total -- that would be circular, and it would collapse
    # to less than a single draft on a run that terminated early.
    draft_cost = sum(r.cost_usd for r in naive.records if r.name == "draft")
    rounds = [i["cost"] for i in naive_iters if not i["done"]]
    per_round = sum(rounds) / len(rounds) if rounds else draft_cost
    budget = (
        args.budget if args.budget is not None
        else draft_cost + per_round * args.allow_rounds
    )
    print("\n" + "=" * 64)
    print(f"GUARDED -- same loop, same endpoint, ${budget:.5f} ceiling")
    print("=" * 64)
    guardrail = Guardrail(
        max_cost_usd=budget,
        max_steps=100,
        cost_fn=cost_fn,
        min_throughput_ratio=0.35,
        min_tokens_per_second=1.5,
        max_ttft_multiplier=6.0,
        min_step_seconds=0.3,
    )
    guarded_text, guarded_iters, guarded_stopped = run_loop(
        guardrail, client, model, args.iterations, "guarded", args.exit_condition
    )
    guarded = guardrail.report()

    # ------------------------------------------------------------ analysis
    print("\n" + "=" * 64)
    print("RESULT")
    print("=" * 64)

    completed = len([i for i in naive_iters if not i["done"]])
    guarded_completed = len([i for i in guarded_iters if not i["done"]])
    print(f"\n  budget: ${budget:.5f}  (draft ${draft_cost:.5f} + "
          f"{args.allow_rounds} rounds x ${per_round:.5f})")
    multiplier = naive.total_cost_usd / guarded.total_cost_usd if guarded.total_cost_usd else 0

    rows = [
        ("iterations run", f"{completed}", f"{guarded_completed}"),
        ("steps", f"{naive.total_steps}", f"{guarded.total_steps}"),
        ("GPU-seconds", f"{sum(r.elapsed_seconds for r in naive.records):.1f}",
         f"{sum(r.elapsed_seconds for r in guarded.records):.1f}"),
        ("cost", f"${naive.total_cost_usd:.5f}", f"${guarded.total_cost_usd:.5f}"),
        ("final answer", f"{len(naive_text.split())} words", f"{len(guarded_text.split())} words"),
    ]
    print(f"\n  {'':<18}{'UNBOUNDED':>14}{'GUARDED':>14}")
    print("  " + "-" * 46)
    for label, a, b in rows:
        print(f"  {label:<18}{a:>14}{b:>14}")
    print("  " + "-" * 46)
    print(f"  {'multiplier':<18}{multiplier:>13.1f}x{'':>14}")

    stable_at = find_stabilization(naive_iters, args.stable_at)
    if stable_at is not None:
        wasted = sum(i["cost"] for i in naive_iters if i["n"] >= stable_at)
        share = wasted / naive.total_cost_usd * 100 if naive.total_cost_usd else 0
        print(
            f"\n  The unbounded answer stopped materially changing at iteration "
            f"{stable_at}.\n  Everything from there on cost ${wasted:.5f} -- "
            f"{share:.0f}% of the run -- and\n  moved less than "
            f"{(1 - args.stable_at) * 100:.0f}% of the text."
        )
    else:
        print(
            "\n  The answer was still changing on the last iteration, so this run\n"
            "  doesn't show a stabilization point. Re-run with --iterations higher\n"
            "  to find it -- note that the loop had no way to tell you that itself."
        )

    if args.runpod:
        idle = estimate_idle_cost(args.idle_timeout, gpu_type=args.gpu)
        print(
            f"\n  Both figures exclude ~${idle:.5f} of idle-window billing per run "
            f"({args.idle_timeout:.0f}s\n  after the last call), which no step-scoped "
            "guardrail can see."
        )

    print(
        f"\n  Per-iteration cost is flat: every round rents the GPU for about the\n"
        f"  same wall-clock time. Value per iteration is not flat -- it decays.\n"
        f"  That gap is the entire argument for bounding the loop, and it is\n"
        f"  invisible in a token count."
    )

    _project(naive.total_cost_usd, guarded.total_cost_usd, args)
    print("\n" + guarded.summary())


def _project(naive_cost: float, guarded_cost: float, args) -> None:
    """
    Extrapolate the measured per-task difference to a production volume.

    Labelled as extrapolation on purpose. The per-task numbers above are
    measured; everything here is that one measurement multiplied by a task
    count you should replace with your own. It assumes every task runs the
    same loop, which no real workload does.
    """
    saving = naive_cost - guarded_cost
    if saving <= 0:
        return
    print("\n  " + "-" * 46)
    print("  EXTRAPOLATION (measured per-task cost x assumed volume)")
    print("  " + "-" * 46)
    print(f"  {'tasks/day':<14}{'unbounded/yr':>16}{'guarded/yr':>16}")
    for per_day in (100, 1_000, 10_000):
        naive_year = naive_cost * per_day * 365
        guarded_year = guarded_cost * per_day * 365
        print(f"  {per_day:<14,}{'$' + format(naive_year, ',.0f'):>16}"
              f"{'$' + format(guarded_year, ',.0f'):>16}")
    print(
        "\n  One measured run, one model, one task. Treat the shape as the\n"
        "  finding -- flat cost against decaying value -- not the digits."
    )


if __name__ == "__main__":
    main()
