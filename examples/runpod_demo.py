"""
Real RunPod Serverless demo. Requires:
  pip install runpod
  export RUNPOD_API_KEY=...
  export RUNPOD_ENDPOINT_ID=...   (a deployed Serverless endpoint)

Run it: python examples/runpod_demo.py

This spends real money on YOUR account. There is no shared endpoint behind
this project -- you point it at one you deployed, billed to you. Set a spend
limit on your RunPod account before running it: max_cost_usd here is a
client-side estimate that stops this loop, not an enforced limit at RunPod.

Each step is priced by actual wall-clock GPU-seconds rather than tokens,
using runpod_gpu_second_cost_fn. Set gpu_type to whatever you actually
deployed -- an unknown type raises rather than silently pricing at some
other GPU's rate.
"""

import os
import sys

from agent_guardrail import Guardrail, BudgetExceededError, runpod_gpu_second_cost_fn
from agent_guardrail.cost import describe_rates, estimate_idle_cost
from agent_guardrail.integrations.runpod_adapter import call_endpoint_timed

# Match this to your deployed endpoint. Wrong value -> wrong cost -> wrong cap.
GPU_TYPE = os.environ.get("RUNPOD_GPU_TYPE", "RTX4090")
# Your endpoint's idle timeout, for the after-the-fact spend estimate below.
IDLE_TIMEOUT_SECONDS = float(os.environ.get("RUNPOD_IDLE_TIMEOUT", "5"))

PROMPTS = [
    "Summarize the last message in one sentence.",
    "What's a good follow-up question?",
    "Turn that into three bullet points.",
    # ... a real agent loop would generate these dynamically; a fixed
    # list is enough to demonstrate the cap tripping.
]


def require_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        sys.exit(
            f"{name} is not set.\n\n"
            "This demo runs against your own RunPod endpoint and bills your own\n"
            "account, so it will not fall back to any default. Set both\n"
            "RUNPOD_API_KEY and RUNPOD_ENDPOINT_ID, or run examples/mock_demo.py\n"
            "instead -- that one never touches the network."
        )
    return value


def cost_fn(elapsed_seconds, **kwargs):
    return runpod_gpu_second_cost_fn(elapsed_seconds, gpu_type=GPU_TYPE, **kwargs)


def main():
    require_env("RUNPOD_API_KEY")
    endpoint_id = require_env("RUNPOD_ENDPOINT_ID")

    print(describe_rates(), "\n")

    guardrail = Guardrail(
        max_cost_usd=0.02,
        max_steps=10,
        cost_fn=cost_fn,
        # Absolute floor rather than a ratio: on a short run there may never
        # be enough history for a ratio to mean anything, and this still
        # catches an endpoint that isn't meaningfully generating.
        min_tokens_per_second=1.0,
    )

    for i, prompt in enumerate(PROMPTS):
        try:
            with guardrail.step(f"llm_call_{i}") as ctx:
                result, elapsed, timings = call_endpoint_timed(
                    endpoint_id, {"input": {"prompt": prompt}}
                )
                # Prefer RunPod's own execution time over wall clock when it's
                # there -- it excludes your network round trip. delay_seconds
                # is deliberately NOT passed as queue_seconds: it bundles queue
                # wait (not billed) with cold-start init (billed), and the API
                # doesn't split them.
                if timings["execution_seconds"] is not None:
                    ctx.add_cost_context(execution_seconds=timings["execution_seconds"])

                # Wire real token counts in if your handler returns them --
                # that's what turns on the throughput breaker.
                if isinstance(result, dict) and "output_tokens" in result:
                    ctx.output_tokens = result["output_tokens"]

                print(
                    f"[{i}] cold_start~{timings['likely_cold_start']} "
                    f"elapsed={elapsed:.2f}s "
                    f"delay={timings['delay_seconds']}s -> {result}"
                )
        except BudgetExceededError as e:
            print(f"\nGuardrail stopped the run: {e}")
            break

    report = guardrail.report()
    print("\n" + report.summary())

    idle = estimate_idle_cost(IDLE_TIMEOUT_SECONDS, gpu_type=GPU_TYPE)
    print(
        f"\nSteps above cost ~${report.total_cost_usd:.5f}. Your bill also includes "
        f"~${idle:.5f} for the {IDLE_TIMEOUT_SECONDS:.0f}s idle window after the last "
        f"call, which no step-scoped guardrail can see."
    )


if __name__ == "__main__":
    main()
