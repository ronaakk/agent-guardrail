"""
Cost functions turn "elapsed seconds" into "dollars."

A cost function has the signature: (elapsed_seconds: float, **kwargs) -> float
Guardrail calls it as `cost_fn(elapsed, **cost_kwargs)`, where cost_kwargs is
whatever you passed to `guardrail.step(name, **cost_kwargs)`.

Two are provided out of the box:

- `mock_cost_fn` -- fake pricing so the library works with zero setup, zero
  API keys, and zero risk of an accidental bill. This is the default.
- `runpod_gpu_second_cost_fn` -- approximates real RunPod Serverless
  per-second billing.

## What this module can and cannot know

Be clear-eyed about this, because a cost guardrail that quietly mis-prices
is worse than no guardrail at all:

1. **The rate table below is a hand-entered snapshot, not a live feed.**
   Check `RATES_VERIFIED_ON`. If that date is old, the numbers are stale.
   Pass your own via `rate_table=` or `RUNPOD_USD_PER_SECOND` (see
   `resolve_rate`) rather than trusting these.
2. **An unknown GPU type raises rather than falling back.** A silent
   fallback to some other GPU's rate can be wrong by 5-10x, and it fails
   in the worst possible direction: your cap looks fine while real spend
   runs away. Fail at setup instead.
3. **Billed time is not the same as your request's wall-clock time.**
   Serverless bills worker uptime. That includes container init on a cold
   start (before your request is served) and the idle-timeout window
   *after* your request returns. A `with guardrail.step(...)` block sees
   neither. `estimate_idle_cost` exists to make that gap explicit rather
   than pretending it isn't there.
4. **Queue time is not billed to you** on flex workers -- you're waiting
   for capacity, not holding a GPU. So when the adapter hands you RunPod's
   `delayTime`, only the cold-start portion of it belongs in the bill.
   `runpod_gpu_second_cost_fn` takes them as separate arguments for that
   reason; it never guesses which is which.

Confirm everything against https://www.runpod.io/pricing before relying on
any of this for real budget decisions.
"""

from __future__ import annotations

import os
from typing import Optional

# Date the rates below were last checked by a human against RunPod's pricing
# page. Stale table -> wrong caps, so this is deliberately loud.
RATES_VERIFIED_ON = "2026-08-06"
PRICING_URL = "https://www.runpod.io/pricing"

# $ per GPU-second, approximate, Serverless flex pricing.
#
# Keyed by VRAM tier, because that's how Serverless actually bills. When you
# create an endpoint you pick a tier and enable several GPU models within it
# (a 24GB endpoint might accept an RTX 3090, an L4 and an RTX A5000), and
# RunPod hands you whichever is free at the same per-second price. Pricing by
# GPU model would imply a precision the billing doesn't have.
#
# TREAT AS ILLUSTRATIVE. These are here so the examples run and the math is
# inspectable, not because they're authoritative. Your real rate also depends
# on flex vs active workers and region. Override with rate_table= or
# RUNPOD_USD_PER_SECOND.
DEFAULT_RUNPOD_RATES = {
    "16GB": 0.00016,
    "24GB": 0.00019,
    "48GB": 0.00031,
    "80GB": 0.00076,
    "141GB": 0.00165,
}

# GPU model -> the tier it bills under, so gpu_type="RTX3090" still resolves.
# Convenience only: two models in one tier cost the same per second even
# though their throughput differs, which is precisely why the guardrail
# calibrates tok/s from observed behavior instead of from the GPU name.
GPU_TIERS = {
    "RTX4000": "16GB",
    "RTX3090": "24GB",
    "RTX4090": "24GB",
    "RTXA5000": "24GB",
    "A5000": "24GB",
    "L4": "24GB",
    "PRO6000MIG24GB": "24GB",
    "RTXPRO6000MIG24GB": "24GB",
    "A6000": "48GB",
    "L40S": "48GB",
    "A100": "80GB",
    "H100": "80GB",
    "H200": "141GB",
}

# Rough container-init time by model size, for estimating the cold-start
# portion of a bill when you aren't measuring it directly. Wildly
# deployment-specific (model size, quantization, whether weights are baked
# into the image or pulled from a network volume) -- measure your own.
TYPICAL_COLD_START_SECONDS = 15.0


class UnknownGpuTypeError(ValueError):
    """Raised instead of silently pricing an unrecognized GPU at some other
    GPU's rate, which would make every cap in the run quietly wrong."""


def resolve_rate(gpu_type: str, rate_table: Optional[dict] = None) -> float:
    """
    Returns $/GPU-second for a VRAM tier ("24GB") or a GPU model ("RTX3090",
    resolved to its tier via GPU_TIERS).

    Resolution order, most trustworthy first:
      1. `rate_table` passed by the caller
      2. `RUNPOD_USD_PER_SECOND` env var -- the escape hatch for "I read my
         own console and I know what I'm actually paying," which beats any
         table this library ships
      3. `DEFAULT_RUNPOD_RATES` (the dated snapshot above)

    Raises UnknownGpuTypeError rather than guessing, because a silently wrong
    rate makes every cap in the run wrong in the direction you'd notice last.
    """
    if rate_table is not None:
        table = rate_table
    elif os.environ.get("RUNPOD_USD_PER_SECOND"):
        return float(os.environ["RUNPOD_USD_PER_SECOND"])
    else:
        table = DEFAULT_RUNPOD_RATES

    key = gpu_type.upper().replace(" ", "").replace("-", "").replace("_", "")
    for candidate in (gpu_type, key, GPU_TIERS.get(key, "")):
        if candidate in table:
            return table[candidate]

    raise UnknownGpuTypeError(
        f"No rate for {gpu_type!r}. Known tiers: {sorted(table)}; known GPU "
        f"models: {sorted(GPU_TIERS)}. Pass rate_table={{{gpu_type!r}: "
        f"<usd_per_second>}} or set RUNPOD_USD_PER_SECOND from your own "
        f"console ({PRICING_URL}). Refusing to guess -- a wrong rate makes "
        "every cap in this run wrong."
    )


def mock_cost_fn(elapsed_seconds: float, rate_per_sec: float = 0.0001, **_) -> float:
    """Default cost function. No account, no API key, no real spend."""
    return elapsed_seconds * rate_per_sec


def runpod_gpu_second_cost_fn(
    elapsed_seconds: float,
    gpu_type: str = "24GB",
    rate_table: Optional[dict] = None,
    execution_seconds: Optional[float] = None,
    cold_start_seconds: float = 0.0,
    queue_seconds: float = 0.0,
    **_,
) -> float:
    """
    Approximates RunPod Serverless cost for a single step.

    Billed seconds = execution + cold start. Queue time is subtracted, not
    added: while your job sits in the queue you are waiting for a worker,
    not holding one.

        elapsed_seconds   wall-clock the guardrail measured, the fallback
                          when nothing better is available
        execution_seconds RunPod's own `executionTime` (ms -> seconds) if
                          you have it -- more accurate than wall clock,
                          which also includes your network round trip
        cold_start_seconds billable container init. The adapter reports a
                          cold-start *heuristic*, not a duration, so pass a
                          measured value or TYPICAL_COLD_START_SECONDS and
                          know that it's an estimate.
        queue_seconds     RunPod's `delayTime` minus whatever of it was cold
                          start. Only pass this if you actually know the
                          split; passing raw delayTime here would
                          under-count a cold start as free queue time.

    Note this prices the *request*. It does not include the idle window
    after your request returns -- see estimate_idle_cost.
    """
    rate = resolve_rate(gpu_type, rate_table)
    base = execution_seconds if execution_seconds is not None else elapsed_seconds
    billed = max(0.0, base - queue_seconds) + cold_start_seconds
    return billed * rate


def estimate_idle_cost(
    idle_timeout_seconds: float,
    gpu_type: str = "24GB",
    rate_table: Optional[dict] = None,
) -> float:
    """
    Cost of one idle window after a request finishes.

    This is the part a step-scoped guardrail structurally cannot see. When
    your call returns, the worker doesn't shut down -- it stays warm for
    the endpoint's idle timeout so the next request skips a cold start, and
    you pay for those seconds. With a 60s idle timeout on a $0.00031/s GPU
    that's ~$0.019 per idle window, which dwarfs a 2-second request; an
    agent that fires bursts spaced just past the timeout pays it repeatedly.

    Nothing in Guardrail deducts this automatically, because the library
    doesn't know your endpoint config or your traffic pattern. Call it
    yourself to sanity-check a budget:

        per_burst = guardrail.report().total_cost_usd + estimate_idle_cost(60)
    """
    return idle_timeout_seconds * resolve_rate(gpu_type, rate_table)


def describe_rates(rate_table: Optional[dict] = None) -> str:
    """Human-readable dump of the rates actually in effect, so a run can log
    exactly what it priced against instead of leaving it implicit."""
    env_rate = os.environ.get("RUNPOD_USD_PER_SECOND")
    if rate_table is None and env_rate:
        return f"RUNPOD_USD_PER_SECOND={env_rate} $/GPU-s (env override, all GPU types)"
    table = rate_table if rate_table is not None else DEFAULT_RUNPOD_RATES
    source = "caller-supplied" if rate_table is not None else f"snapshot {RATES_VERIFIED_ON}"
    rows = "\n".join(f"  {k:<10}{v:>12.6f} $/GPU-s" for k, v in sorted(table.items()))
    return f"RunPod rates in effect ({source}), verify at {PRICING_URL}:\n{rows}"
