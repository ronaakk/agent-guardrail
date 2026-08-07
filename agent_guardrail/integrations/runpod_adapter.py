"""
Thin adapter around the `runpod` Python SDK's native job API.

## Which adapter you want

This one is for **custom workers** -- endpoints where you wrote the
handler and defined your own input schema. It uses `/runsync`, which
blocks until the whole result is ready.

If you deployed the **preset vLLM worker** (the usual choice for serving an
LLM), use `openai_compat.py` instead. It speaks the OpenAI-compatible API
that worker exposes, and more importantly it *streams* -- which is the only
way to observe time-to-first-token. Without TTFT the guardrail can't
separate prefill from decode, so its throughput check is stuck measuring
end-to-end and will confuse a long prompt with a slow endpoint.

The native path here also can't tell you a job is stalling until it either
finishes or times out, which on per-second billing is the expensive way to
find out.

Requires: pip install runpod
Requires: RUNPOD_API_KEY set in the environment, or passed explicitly.

This module is intentionally separate from core.py -- the core library
has zero dependency on RunPod and works fully in mock mode without it.
"""

from __future__ import annotations

import os
import time
from typing import Any, Optional

try:
    import runpod
except ImportError:  # pragma: no cover
    runpod = None


def call_endpoint(
    endpoint_id: str,
    payload: dict,
    api_key: Optional[str] = None,
    timeout: int = 90,
) -> tuple[Any, float, bool]:
    """
    Calls a RunPod Serverless endpoint synchronously.

    Returns (result, elapsed_seconds, likely_cold_start).

    likely_cold_start is a heuristic (elapsed time far exceeds a typical
    warm response) -- RunPod's API doesn't hand you a clean cold-start
    boolean, so treat this as a signal to log and eyeball, not ground truth.

    See call_endpoint_timed for the version that also returns RunPod's own
    server-side timings, which are more accurate than wall clock.
    """
    result, elapsed, timings = call_endpoint_timed(
        endpoint_id, payload, api_key=api_key, timeout=timeout
    )
    return result, elapsed, timings["likely_cold_start"]


def call_endpoint_timed(
    endpoint_id: str,
    payload: dict,
    api_key: Optional[str] = None,
    timeout: int = 90,
) -> tuple[Any, float, dict]:
    """
    Same call, but also returns whatever server-side timing RunPod reported.

    Returns (result, elapsed_seconds, timings), where timings holds:

        execution_seconds   RunPod's executionTime -- time the worker spent
                            on your job. Excludes your network round trip,
                            so it's a better cost basis than wall clock.
        delay_seconds       RunPod's delayTime -- time between submitting the
                            job and a worker picking it up. This is queue
                            wait *plus* container init on a cold start, and
                            the API does not split them. Billing treats those
                            two very differently (you don't hold a GPU while
                            queued, you do while it boots), so this is
                            returned raw and NOT passed straight into
                            runpod_gpu_second_cost_fn's queue_seconds.
        likely_cold_start   the heuristic, unchanged

    Whether either field is present depends on the SDK version and how the
    job was submitted; both come back None when unavailable rather than
    being guessed at.
    """
    if runpod is None:
        raise ImportError("Install the RunPod SDK first: pip install runpod")

    runpod.api_key = api_key or os.environ.get("RUNPOD_API_KEY")
    if not runpod.api_key:
        raise RuntimeError("Set RUNPOD_API_KEY or pass api_key explicitly.")

    endpoint = runpod.Endpoint(endpoint_id)

    start = time.monotonic()
    result = endpoint.run_sync(payload, timeout=timeout)
    elapsed = time.monotonic() - start

    timings = {
        "execution_seconds": _ms_to_seconds(result, "executionTime"),
        "delay_seconds": _ms_to_seconds(result, "delayTime"),
        # Heuristic threshold -- tune against your own model's warm latency.
        "likely_cold_start": elapsed > 8.0,
    }
    return result, elapsed, timings


def _ms_to_seconds(result: Any, key: str) -> Optional[float]:
    """RunPod reports these in milliseconds, and only sometimes. Missing or
    malformed means None -- an absent timing should read as 'unknown', never
    as zero, which would silently under-count cost."""
    if not isinstance(result, dict):
        return None
    value = result.get(key)
    if not isinstance(value, (int, float)):
        return None
    return value / 1000.0
