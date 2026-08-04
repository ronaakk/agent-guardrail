"""
Zero-setup demo

Run it: python examples/mock_demo.py

Simulates an agent loop that would normally run away unbounded, then
shows the same loop stopped cleanly by Guardrail once it hits budget.
"""

import random
import time

from agent_guardrail import Guardrail, BudgetExceededError


def fake_agent_step(i: int) -> str:
    """Stands in for a real LLM/tool call -- sleeps to simulate GPU work."""
    time.sleep(random.uniform(0.03, 0.09))
    return f"step {i} result"


def unreliable_expensive_step(i: int, **_) -> str:
    """Stands in for an expensive path that's currently degraded (e.g. an
    overloaded model endpoint) -- always fails."""
    time.sleep(random.uniform(0.05, 0.09))
    raise RuntimeError(f"expensive model overloaded on iteration {i}")


def cheap_fallback_step(i: int, **_) -> str:
    """Stands in for a cheaper/smaller-context strategy -- always available."""
    time.sleep(random.uniform(0.01, 0.02))
    return f"iteration {i}: cheap fallback result"


def run_unbounded(n_steps: int = 30) -> None:
    print("=== UNBOUNDED RUN (no guardrail) ===")
    total_time = 0.0
    for i in range(n_steps):
        start = time.monotonic()
        fake_agent_step(i)
        total_time += time.monotonic() - start
    print(f"Ran all {n_steps} steps. {total_time:.2f}s elapsed. Nothing stopped it.\n")


def run_capped() -> None:
    print("=== CAPPED RUN (same loop, wrapped in Guardrail) ===")
    guardrail = Guardrail(max_cost_usd=0.00012, max_steps=30)

    i = 0
    try:
        while True:
            with guardrail.step(f"step_{i}"):
                fake_agent_step(i)
            i += 1
    except BudgetExceededError as e:
        print(f"Stopped after {i + 1} steps -- {e}\n")

    print(guardrail.report().summary())


def run_manual_boilerplate(n_iterations: int = 5) -> None:
    """BEFORE: today's manual wiring -- hand-rolled try/except plus explicit
    record_failure/should_downgrade/reset_failure_streak bookkeeping."""
    print("=== BEFORE: hand-wired record_failure/should_downgrade ===")
    guardrail = Guardrail(max_steps=30)
    for i in range(n_iterations):
        try:
            with guardrail.step(f"llm_call_{i}"):
                unreliable_expensive_step(i)
        except RuntimeError:
            count = guardrail.record_failure("llm_call")
            if guardrail.should_downgrade("llm_call", threshold=1):
                with guardrail.step(f"llm_call_{i}_fallback"):
                    cheap_fallback_step(i)
                print(f"  iteration {i}: downgraded after {count} failures")
            else:
                print(f"  iteration {i}: failed ({count} in a row), no downgrade yet")
        else:
            guardrail.reset_failure_streak("llm_call")
    print(guardrail.report().summary(), "\n")


def run_guarded_call(n_iterations: int = 5) -> None:
    """AFTER: same behavior, zero hand-rolled retry bookkeeping."""
    print("=== AFTER: guardrail.call() with an explicit fallback ===")
    guardrail = Guardrail(max_steps=30)
    for i in range(n_iterations):
        try:
            result = guardrail.call(
                "llm_call", unreliable_expensive_step, i, fallback=cheap_fallback_step,
            )
            print(f"  iteration {i}: {result}")
        except RuntimeError as e:
            print(f"  iteration {i}: failed, no downgrade yet ({e})")
    print(guardrail.report().summary())


if __name__ == "__main__":
    run_unbounded()
    run_capped()
    run_manual_boilerplate()
    run_guarded_call()
