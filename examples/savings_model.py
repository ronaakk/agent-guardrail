"""
What might this save at production scale?

    python examples/savings_model.py
    python examples/savings_model.py --tasks-per-day 25000 --useful-rounds 3

This is a **model**, not a measurement. Every input is explicit and every
one of them is a guess about your system that only you can make. What it
does is take the per-call economics this library actually measures and
multiply them out, so you can argue with the assumptions instead of arguing
with a vague claim.

## What counts as avoidable

Three buckets, because these are the three the guards actually act on:

1. **Refinement past the point of diminishing returns.** Measured in
   examples/runaway_loop_demo.py: a draft/critique/revise loop stopped
   materially changing at iteration 4 of 10, and rounds 5-10 were 66% of
   the run. Two runs gave 55% and 66%. The default here (4 useful rounds
   out of 10) is that measurement.
2. **Blind retries of a failing expensive call.** Under per-second billing
   a failed call costs exactly what a successful one does, so a retry
   policy that re-runs the same expensive path pays twice for one answer.
3. **Prefix-cache misses.** A drifting system prompt busts vLLM's KV cache
   and the GPU recomputes the prefix. Nothing errors; the call just takes
   longer, every time.

## What does NOT count, and why

Idle-timeout and cold-start seconds are real money and often the largest
line, but a step-scoped guardrail does not reduce them -- it makes them
visible. They're reported here separately, never inside the savings figure.
Counting them would be the kind of overstatement this project exists to
avoid. (Fewer calls does mean fewer worker-seconds, so there's some
second-order effect. It isn't modelled, because modelling it honestly needs
your traffic shape, not just your volume.)
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass

# Measured defaults, from the runs recorded in this repo. Sources given so
# you can decide whether they transfer to your workload -- they're one model
# on one task, and the honest answer for anyone else is "measure your own."
MEASURED = {
    # runaway_loop_demo.py, Qwen2.5-7B on a 24GB RunPod tier
    "seconds_per_call": 6.1,        # 129.0 GPU-s over 21 steps
    "usd_per_gpu_second": 0.00019,  # 24GB tier, cost.py snapshot
    "refinement_rounds": 10,
    "useful_rounds": 4,             # where the answer stopped changing
    # agent_loop_demo.py: prefix drift added a full prefix recompute
    "prefill_penalty_seconds": 0.5,
}


@dataclass
class Workload:
    tasks_per_day: int = 10_000
    llm_calls_per_task: int = 6
    seconds_per_call: float = MEASURED["seconds_per_call"]
    usd_per_gpu_second: float = MEASURED["usd_per_gpu_second"]

    # bucket 1: refinement loops
    refinement_rounds: int = MEASURED["refinement_rounds"]
    useful_rounds: int = MEASURED["useful_rounds"]
    share_of_tasks_with_refinement: float = 0.5

    # bucket 2: retries
    failure_rate: float = 0.03
    retries_per_failure: int = 2

    # bucket 3: prefix drift
    prefix_drift_rate: float = 0.10
    prefill_penalty_seconds: float = MEASURED["prefill_penalty_seconds"]

    # reported, never counted as savings
    idle_timeout_seconds: float = 5.0
    idle_windows_per_day: int = 2_000

    def call_cost(self) -> float:
        return self.seconds_per_call * self.usd_per_gpu_second

    def productive_calls_per_day(self) -> float:
        return self.tasks_per_day * self.llm_calls_per_task

    # -- avoidable buckets ---------------------------------------------

    def refinement_waste(self) -> float:
        """Rounds run after the answer stopped changing. Two calls per round
        (critique + revise), which is the shape the measurement came from."""
        wasted_rounds = max(0, self.refinement_rounds - self.useful_rounds)
        tasks = self.tasks_per_day * self.share_of_tasks_with_refinement
        return tasks * wasted_rounds * 2 * self.call_cost()

    def retry_waste(self) -> float:
        """Re-running the same expensive call. The guardrail doesn't remove
        the first failure -- you pay for that either way -- it removes the
        blind repeats after it."""
        failures = self.productive_calls_per_day() * self.failure_rate
        return failures * self.retries_per_failure * self.call_cost()

    def prefix_waste(self) -> float:
        affected = self.productive_calls_per_day() * self.prefix_drift_rate
        return affected * self.prefill_penalty_seconds * self.usd_per_gpu_second

    # -- visibility only -----------------------------------------------

    def idle_cost(self) -> float:
        return (
            self.idle_windows_per_day
            * self.idle_timeout_seconds
            * self.usd_per_gpu_second
        )

    def productive_cost(self) -> float:
        return self.productive_calls_per_day() * self.call_cost()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    d = Workload()
    p.add_argument("--tasks-per-day", type=int, default=d.tasks_per_day)
    p.add_argument("--llm-calls-per-task", type=int, default=d.llm_calls_per_task)
    p.add_argument("--seconds-per-call", type=float, default=d.seconds_per_call)
    p.add_argument("--usd-per-gpu-second", type=float, default=d.usd_per_gpu_second,
                   help="your real rate, from your own console")
    p.add_argument("--refinement-rounds", type=int, default=d.refinement_rounds)
    p.add_argument("--useful-rounds", type=int, default=d.useful_rounds,
                   help="where the answer stops changing (measured: 4 of 10)")
    p.add_argument("--share-of-tasks-with-refinement", type=float,
                   default=d.share_of_tasks_with_refinement)
    p.add_argument("--failure-rate", type=float, default=d.failure_rate)
    p.add_argument("--retries-per-failure", type=int, default=d.retries_per_failure)
    p.add_argument("--prefix-drift-rate", type=float, default=d.prefix_drift_rate)
    p.add_argument("--prefill-penalty-seconds", type=float, default=d.prefill_penalty_seconds)
    p.add_argument("--idle-timeout-seconds", type=float, default=d.idle_timeout_seconds)
    p.add_argument("--idle-windows-per-day", type=int, default=d.idle_windows_per_day)
    return p.parse_args()


def money(x: float) -> str:
    return f"${x:,.0f}"


def main() -> None:
    args = parse_args()
    w = Workload(**vars(args))

    buckets = [
        ("refinement past stop point", w.refinement_waste(),
         f"{w.refinement_rounds - w.useful_rounds} wasted rounds x 2 calls, on "
         f"{w.share_of_tasks_with_refinement:.0%} of tasks"),
        ("blind retries", w.retry_waste(),
         f"{w.failure_rate:.0%} failure rate x {w.retries_per_failure} retries"),
        ("prefix-cache misses", w.prefix_waste(),
         f"{w.prefix_drift_rate:.0%} of calls x {w.prefill_penalty_seconds}s recompute"),
    ]
    avoidable_day = sum(b[1] for b in buckets)
    productive_day = w.productive_cost()
    total_day = productive_day + avoidable_day

    print("\n  INPUTS")
    print("  " + "-" * 58)
    print(f"  {w.tasks_per_day:,} tasks/day x {w.llm_calls_per_task} LLM calls "
          f"x {w.seconds_per_call}s @ ${w.usd_per_gpu_second}/GPU-s")
    print(f"  = ${w.call_cost():.5f} per call, "
          f"{w.productive_calls_per_day():,.0f} productive calls/day")

    print("\n  ANNUAL SPEND")
    print("  " + "-" * 58)
    print(f"  {'productive work':<44}{money(productive_day * 365):>12}")
    for label, per_day, _ in buckets:
        print(f"  {'avoidable: ' + label:<44}{money(per_day * 365):>12}")
    print("  " + "-" * 58)
    print(f"  {'total':<44}{money(total_day * 365):>12}")

    share = avoidable_day / total_day * 100 if total_day else 0
    print(f"\n  Avoidable: {money(avoidable_day * 365)}/yr "
          f"-- {share:.0f}% of the bill.")
    print("  Assumptions behind each bucket:")
    for label, _, how in buckets:
        print(f"    - {label}: {how}")

    print("\n  NOT COUNTED AS SAVINGS")
    print("  " + "-" * 58)
    print(f"  {'idle-timeout billing':<44}{money(w.idle_cost() * 365):>12}")
    print(
        f"  {w.idle_windows_per_day:,} idle windows/day x {w.idle_timeout_seconds:.0f}s.\n"
        "  Real money, often a large line, and this library does not reduce it --\n"
        "  it makes it visible (estimate_idle_cost). Counting it as a saving would\n"
        "  be the kind of overstatement the rest of this repo tries to avoid."
    )

    print("\n  HOW TO USE THIS NUMBER")
    print("  " + "-" * 58)
    print(
        "  Don't. Not as-is. Replace every input with your own, starting with\n"
        "  --usd-per-gpu-second and --useful-rounds. The first you can read off\n"
        "  your console; the second you measure by running your own loop under\n"
        "  a Guardrail and looking at where the output stops changing. The\n"
        "  defaults are one task on one 7B model, and they are almost certainly\n"
        "  wrong for you -- what should transfer is the shape: flat cost per\n"
        "  iteration against decaying value per iteration."
    )
    print()


if __name__ == "__main__":
    sys.exit(main())
