"""
Real RunPod Serverless demo. Requires:
  pip install runpod
  export RUNPOD_API_KEY=...
  export RUNPOD_ENDPOINT_ID=...   (a deployed Serverless endpoint)

Run it: python examples/runpod_demo.py

This wraps real calls to your endpoint in a Guardrail using
runpod_gpu_second_cost_fn, so the cap is based on actual wall-clock
GPU-second billing rather than token count. Uses the cheapest tier
(RTX4090) by default -- change gpu_type to match what you deployed.
"""

import os

from agent_guardrail import Guardrail, BudgetExceededError, runpod_gpu_second_cost_fn
from agent_guardrail.integrations.runpod_adapter import call_endpoint

ENDPOINT_ID = os.environ["RUNPOD_ENDPOINT_ID"]

PROMPTS = [
    "Summarize the last message in one sentence.",
    "What's a good follow-up question?",
    "Turn that into three bullet points.",
    # ... a real agent loop would generate these dynamically; a fixed
    # list is enough to demonstrate the cap tripping.
]


def cost_fn(elapsed_seconds, **kwargs):
    return runpod_gpu_second_cost_fn(elapsed_seconds, gpu_type="RTX4090", **kwargs)


def main():
    guardrail = Guardrail(max_cost_usd=0.02, max_steps=10, cost_fn=cost_fn)

    for i, prompt in enumerate(PROMPTS):
        try:
            with guardrail.step(f"llm_call_{i}"):
                result, elapsed, cold = call_endpoint(
                    ENDPOINT_ID, {"input": {"prompt": prompt}}
                )
                print(f"[{i}] cold_start~{cold} elapsed={elapsed:.2f}s -> {result}")
        except BudgetExceededError as e:
            print(f"\nGuardrail stopped the run: {e}")
            break

    print("\n" + guardrail.report().summary())


if __name__ == "__main__":
    main()
