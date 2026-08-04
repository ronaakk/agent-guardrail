"""
Cost functions turn "elapsed seconds" into "dollars."

A cost function has the signature: (elapsed_seconds: float, **kwargs) -> float

Two are provided out of the box:
- mock_cost_fn: fake pricing so the library works with zero setup, zero
  API keys, and zero risk of an accidental bill. This is the default.
- runpod_gpu_second_cost_fn: approximates real RunPod Serverless per-second
  billing by GPU type. Rates below are illustrative snapshots (RTX 4090 /
  L4 / A100 / H100 tiers) -> always confirm current rates against
  https://www.runpod.io/pricing before relying on this for real budgeting.
"""

from __future__ import annotations

# $ per GPU-second, approximate. Update against RunPod's live pricing page. rates are per second
DEFAULT_RUNPOD_RATES = {
    "L4": 0.00019,
    "RTX4000": 0.00016,
    "A100": 0.00076,
    "H200": 0.00165,
}


def mock_cost_fn(elapsed_seconds: float, rate_per_sec: float = 0.0001, **_) -> float:
    """Default cost function. No account, no API key, no real spend."""
    return elapsed_seconds * rate_per_sec


def runpod_gpu_second_cost_fn(
    elapsed_seconds: float,
    gpu_type: str = "RTX4000",
    cold_start: bool = False,
    rate_table: dict | None = None,
    **_,
) -> float:
    """
    Approximates real RunPod Serverless cost for a step.

    cold_start=True is a hook for callers to add a fixed cold-start
    penalty on top of elapsed time if they're tracking it separately --
    left as a no-op multiplier here (1.0) so behavior is explicit rather
    than silently padding numbers; wire in a real penalty once you're
    measuring actual cold starts from the RunPod adapter.
    """
    rates = rate_table or DEFAULT_RUNPOD_RATES
    rate = rates.get(gpu_type, DEFAULT_RUNPOD_RATES["RTX4000"])
    penalty = 1.0
    return elapsed_seconds * rate * penalty
