"""
LangGraph + real RunPod Serverless demo. Requires:
  pip install langgraph runpod
  export RUNPOD_API_KEY=...
  export RUNPOD_ENDPOINT_ID=...   (a deployed Serverless endpoint)

Run it: python examples/langgraph_runpod_demo.py

A two-node LangGraph graph against one real RunPod endpoint. The primary
node makes a full-length generation call; on failure it records the
failure via Guardrail's low-level primitives (record_failure) and a
conditional edge routes to a fallback node that calls the *same* endpoint
with a much shorter max_tokens -- cheaper because RunPod bills by
wall-clock GPU-second, not because it's a different model/GPU tier.

This deliberately uses record_failure/should_downgrade directly (not
guardrail.call()) because LangGraph's own conditional-edge mechanism is
already the "decide what happens next" layer -- that's exactly the case
the low-level primitives were kept public for, elsewhere in this repo.

Note: this demo routes to the fallback on the *first* recorded failure
(threshold=0), not the library default of threshold=1, so it doesn't
spend on a second real failing GPU call just to demonstrate the default.
"""

import os
from typing import Optional, TypedDict

from langgraph.graph import END, StateGraph

from agent_guardrail import Guardrail, runpod_gpu_second_cost_fn
from agent_guardrail.integrations.runpod_adapter import call_endpoint

ENDPOINT_ID = os.environ["RUNPOD_ENDPOINT_ID"]


class AgentState(TypedDict):
    prompt: str
    result: Optional[str]
    downgraded: bool
    failed: bool


def cost_fn(elapsed_seconds, **kwargs):
    return runpod_gpu_second_cost_fn(elapsed_seconds, gpu_type="L4", **kwargs)


guardrail = Guardrail(max_cost_usd=0.05, max_steps=20, cost_fn=cost_fn)


def try_primary(state: AgentState) -> dict:
    try:
        with guardrail.step("primary_call"):
            result, elapsed, cold = call_endpoint(
                ENDPOINT_ID, {"input": {"prompt": state["prompt"], "max_tokens": 400}}
            )
        guardrail.reset_failure_streak("primary_call")
        print(f"  primary: cold_start~{cold} elapsed={elapsed:.2f}s -> {result}")
        return {"result": result, "downgraded": False, "failed": False}
    except Exception as e:
        guardrail.record_failure("primary_call")
        print(f"  primary: failed ({e})")
        return {"failed": True}


def route(state: AgentState) -> str:
    if state.get("failed") and guardrail.should_downgrade("primary_call", threshold=0):
        return "fallback"
    return END


def try_fallback(state: AgentState) -> dict:
    with guardrail.step("fallback_call"):
        result, elapsed, cold = call_endpoint(
            ENDPOINT_ID, {"input": {"prompt": state["prompt"], "max_tokens": 60}}
        )
    print(f"  fallback: cold_start~{cold} elapsed={elapsed:.2f}s -> {result}")
    return {"result": result, "downgraded": True}


graph = StateGraph(AgentState)
graph.add_node("try_primary", try_primary)
graph.add_node("try_fallback", try_fallback)
graph.set_entry_point("try_primary")
graph.add_conditional_edges("try_primary", route, {"fallback": "try_fallback", END: END})
graph.add_edge("try_fallback", END)
app = graph.compile()


def main():
    result = app.invoke({"prompt": "Summarize the last message in one sentence."})
    print(f"\nfinal: downgraded={result.get('downgraded', False)} -> {result.get('result')}")
    print("\n" + guardrail.report().summary())


if __name__ == "__main__":
    main()
