"""
LangGraph agent whose routing is driven by the guardrail's failure streak.

    pip install "agent-guardrail[langgraph,openai]"

    # free, local:
    ollama serve && ollama pull qwen2.5:3b
    python examples/langgraph_runpod_demo.py

    # real GPU-seconds, your own endpoint:
    python examples/langgraph_runpod_demo.py --runpod

Why this uses record_failure/should_downgrade directly instead of
guardrail.call(): LangGraph's conditional edges already ARE the "decide what
runs next" layer. Wrapping a node in call() would put two routers in the
graph disagreeing about control flow. So the nodes report outcomes to the
guardrail, and the graph asks it which way to go -- each layer doing the
job it's actually for.

The downgrade is a shorter generation on the SAME endpoint, not a smaller
model. Under per-second billing fewer tokens is less wall-clock time, so
that's a real saving without a second deployment to keep alive.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Optional, TypedDict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _env import load_env  # noqa: E402

from langgraph.graph import END, StateGraph  # noqa: E402

from agent_guardrail import Guardrail, BudgetExceededError  # noqa: E402
from agent_guardrail.cost import runpod_gpu_second_cost_fn  # noqa: E402
from agent_guardrail.integrations.openai_compat import (  # noqa: E402
    build_client,
    endpoint_base_url,
    first_model,
    stream_chat,
)

SYSTEM_PROMPT = "You are a concise assistant. Answer in plain prose."

PROMPTS = [
    "In two sentences, why is per-second GPU billing different from per-token billing?",
    "Name one failure mode of an agent retry loop on serverless GPUs.",
    "What does a cold start cost you that a warm request doesn't?",
]


class AgentState(TypedDict):
    prompt: str
    answer: Optional[str]
    failed: bool
    downgraded: bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runpod", action="store_true", help="use your RunPod endpoint")
    parser.add_argument("--model", default=None)
    parser.add_argument("--gpu", default=os.environ.get("RUNPOD_GPU_TYPE", "24GB"))
    parser.add_argument(
        "--fail-primary", action="store_true",
        help="inject a simulated failure in the primary node so the downgrade "
             "edge is exercised (the endpoint is not actually broken)",
    )
    return parser.parse_args()


def connect(args):
    load_env()
    if args.runpod:
        endpoint = os.environ.get("RUNPOD_ENDPOINT_ID")
        api_key = os.environ.get("RUNPOD_API_KEY")
        if not endpoint or not api_key:
            sys.exit(
                "--runpod needs RUNPOD_API_KEY and RUNPOD_ENDPOINT_ID. This runs\n"
                "against your endpoint, billed to you -- there is no shared one.\n"
                "Drop --runpod to use local Ollama instead."
            )
        client = build_client(endpoint_base_url(endpoint), api_key)
    else:
        client = build_client(os.environ.get("OPENAI_BASE_URL"), "local")
    try:
        return client, (args.model or first_model(client))
    except Exception as exc:
        sys.exit(f"Couldn't reach {client.base_url}\n  {exc}")


def build_graph(guardrail: Guardrail, client, model: str, fail_primary: bool):
    def generate(state: AgentState, step: str, max_tokens: int) -> str:
        with guardrail.step(step, prefix=SYSTEM_PROMPT) as ctx:
            result = stream_chat(
                client, model,
                [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": state["prompt"]},
                ],
                ctx,
                max_tokens=max_tokens,
                temperature=0.3,
            )
        return result.text

    def try_primary(state: AgentState) -> dict:
        # Sticky: once the streak trips, stop even attempting the expensive
        # path. Re-running a call you already know fails is the behavior this
        # whole library exists to prevent.
        if guardrail.should_downgrade("generate", threshold=0):
            return {"failed": True, "downgraded": True}
        try:
            answer = generate(state, "generate", max_tokens=400)
            if fail_primary:
                raise RuntimeError("simulated: endpoint returned 500")
        except RuntimeError as exc:
            count = guardrail.record_failure("generate")
            print(f"    ! primary failed ({count} in a row): {exc}")
            return {"failed": True, "downgraded": False}
        guardrail.reset_failure_streak("generate")
        return {"answer": answer, "failed": False, "downgraded": False}

    def route(state: AgentState) -> str:
        # The conditional edge asks the guardrail; the guardrail doesn't move
        # the graph itself. One router, one source of truth.
        if state["failed"] and guardrail.should_downgrade("generate", threshold=0):
            return "downgrade"
        return END

    def try_fallback(state: AgentState) -> dict:
        answer = generate(state, "generate:short", max_tokens=60)
        return {"answer": answer, "downgraded": True}

    graph = StateGraph(AgentState)
    graph.add_node("primary", try_primary)
    graph.add_node("downgrade", try_fallback)
    graph.set_entry_point("primary")
    graph.add_conditional_edges("primary", route, {"downgrade": "downgrade", END: END})
    graph.add_edge("downgrade", END)
    return graph.compile()


def main() -> None:
    args = parse_args()
    client, model = connect(args)

    def cost_fn(elapsed, **kwargs):
        if args.runpod:
            return runpod_gpu_second_cost_fn(elapsed, gpu_type=args.gpu, **kwargs)
        return elapsed * 0.00019

    guardrail = Guardrail(
        max_cost_usd=0.03,
        max_steps=15,
        cost_fn=cost_fn,
        min_throughput_ratio=0.35,
        min_tokens_per_second=1.5,
        max_ttft_multiplier=6.0,
        min_step_seconds=0.3,
    )

    where = "RunPod Serverless" if args.runpod else "local Ollama"
    print(f"\nmodel: {model}\nserver: {client.base_url}  ({where})\n")

    app = build_graph(guardrail, client, model, args.fail_primary)
    try:
        for i, prompt in enumerate(PROMPTS):
            state = app.invoke(
                {"prompt": prompt, "answer": None, "failed": False, "downgraded": False}
            )
            tag = "downgraded" if state["downgraded"] else "primary"
            answer = (state["answer"] or "").replace("\n", " ")[:90]
            print(f"  [{i}] ({tag}) {answer}...")
    except BudgetExceededError as e:
        print(f"\n  Guardrail stopped the graph: {e}")

    report = guardrail.report()
    print("\n" + report.summary())
    if report.downgrades:
        print(
            f"\n  {len(report.downgrades)} downgraded step(s). After the first "
            "failure the graph\n  stopped routing to the expensive node at all "
            "-- it never re-paid for a\n  call it already knew would fail."
        )


if __name__ == "__main__":
    main()
