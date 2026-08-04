"""
Thin adapter around the `runpod` Python SDK so Guardrail steps can wrap a
real Serverless endpoint call and measure wall-clock time (including cold
start) rather than token count -- RunPod bills by GPU-second, not tokens,
so that's the number that actually maps to cost here.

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

    # Heuristic threshold -- tune against your own model's warm latency.
    likely_cold_start = elapsed > 8.0

    return result, elapsed, likely_cold_start
