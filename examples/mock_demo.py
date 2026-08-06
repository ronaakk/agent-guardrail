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


# One workload, used by both breaker demos below. (tokens, seconds) pairs:
# three normal calls, then a long-but-healthy call (10x the tokens over 10x
# the time -- same tok/s), then a real collapse (few tokens, lots of time).
GENERATION_WORKLOAD = [
    (200, 0.05),    # ~4000 tok/s  -- normal
    (200, 0.05),    # ~4000 tok/s  -- normal
    (200, 0.05),    # ~4000 tok/s  -- normal
    (2000, 0.50),   # ~4000 tok/s  -- big response, healthy throughput
    (30, 0.30),     # ~100 tok/s   -- endpoint degraded, barely generating
]


def simulated_generation(tokens: int, seconds: float) -> dict:
    """Stands in for an LLM call that returns a token count, like a vLLM
    worker's usage payload."""
    time.sleep(seconds)
    return {"output_tokens": tokens}


# The static prompt prefix vLLM would cache. V2 differs by one tool entry --
# enough to bust the cache and force a full prefix recompute on the GPU.
SYSTEM_PROMPT_V1 = "You are a helpful assistant. Tools: [search, calculator]"
SYSTEM_PROMPT_V2 = "You are a helpful assistant. Tools: [search, calculator, weather]"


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


def run_naive_time_breaker() -> None:
    """BEFORE: a breaker that only knows wall-clock time. It can't tell a big
    healthy response from a stalled endpoint, so it fires on the wrong one."""
    print("=== BEFORE: breaker on raw elapsed time only ===")
    guardrail = Guardrail(max_steps=30, max_step_time_multiplier=5.0, min_step_seconds=0.25)
    try:
        for i, (tokens, seconds) in enumerate(GENERATION_WORKLOAD):
            # No token count supplied -- all this breaker has to go on is time.
            with guardrail.step("llm_call"):
                simulated_generation(tokens, seconds)
            print(f"  call {i}: {tokens} tokens in {seconds:.2f}s -- ok")
    except BudgetExceededError as e:
        print(f"  call {i}: STOPPED -- {e}")
    print(f"\n{guardrail.report().summary()}")
    print(
        "\n^ False positive: it killed the big-but-healthy 2000-token response\n"
        "  (same tok/s as every other call) and never reached the real failure.\n"
    )


def run_throughput_breaker() -> None:
    """AFTER: the same workload, judged on output tokens per second. The big
    response passes; the actual collapse gets caught."""
    print("=== AFTER: breaker on throughput (tokens/second) ===")
    guardrail = Guardrail(max_steps=30, min_throughput_ratio=0.3, min_output_tokens=20)
    try:
        for i, (tokens, seconds) in enumerate(GENERATION_WORKLOAD):
            with guardrail.step("llm_call") as ctx:
                response = simulated_generation(tokens, seconds)
                ctx.output_tokens = response["output_tokens"]
            print(f"  call {i}: {tokens} tokens in {seconds:.2f}s -- ok")
    except BudgetExceededError as e:
        print(f"  call {i}: STOPPED -- {e}")
    print(f"\n{guardrail.report().summary()}")
    print(
        "\n^ Correct: the 2000-token call ran at normal tok/s so it passed,\n"
        "  and the breaker fired on the call that was actually stalling.\n"
    )


def run_prefix_cache_detector(n_steps: int = 5) -> None:
    """Shows a mid-run tool-schema change getting flagged as a likely vLLM
    prefix-cache miss -- the code path looks unchanged, but the GPU has to
    recompute the whole prefix."""
    print("=== PREFIX-CACHE DRIFT DETECTOR ===")
    guardrail = Guardrail(max_steps=30)
    for i in range(n_steps):
        # On iteration 3 someone registers a new tool, changing the prefix.
        prefix = SYSTEM_PROMPT_V2 if i >= 3 else SYSTEM_PROMPT_V1
        with guardrail.step("llm_call", prefix=prefix):
            fake_agent_step(i)
    print(guardrail.report().summary())
    misses = guardrail.report().prefix_cache_misses
    print(f"\n{len(misses)} likely prefix-cache miss(es) detected.\n")


if __name__ == "__main__":
    run_unbounded()
    run_capped()
    run_manual_boilerplate()
    run_guarded_call()
    run_naive_time_breaker()
    run_throughput_breaker()
    run_prefix_cache_detector()
