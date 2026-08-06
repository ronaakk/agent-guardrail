import time

import pytest

from agent_guardrail import Guardrail, BudgetExceededError


def test_caps_on_step_count():
    guardrail = Guardrail(max_steps=3)
    with pytest.raises(BudgetExceededError):
        for i in range(10):
            with guardrail.step(f"s{i}"):
                pass
    assert guardrail.report().total_steps == 3
    assert guardrail.is_capped()


def test_caps_on_cost():
    guardrail = Guardrail(max_cost_usd=0.001, cost_fn=lambda elapsed, **_: 0.0005)
    with pytest.raises(BudgetExceededError):
        for i in range(10):
            with guardrail.step(f"s{i}"):
                pass
    # trips on the 2nd step: 0.0005 + 0.0005 >= 0.001
    assert guardrail.report().total_steps == 2


def test_does_not_swallow_wrapped_exceptions():
    guardrail = Guardrail(max_steps=10)
    with pytest.raises(ValueError):
        with guardrail.step("boom"):
            raise ValueError("wrapped code failed")
    # the failed step still counted against budget
    assert guardrail.report().total_steps == 1


def test_requires_at_least_one_limit():
    with pytest.raises(ValueError):
        Guardrail()


def test_failure_streak_and_should_downgrade():
    guardrail = Guardrail(max_steps=100)
    assert guardrail.record_failure("call") == 1
    assert not guardrail.should_downgrade("call", threshold=1)
    assert guardrail.record_failure("call") == 2
    assert guardrail.should_downgrade("call", threshold=1)
    guardrail.reset_failure_streak("call")
    assert not guardrail.should_downgrade("call", threshold=1)


def test_call_returns_result_when_fn_succeeds():
    guardrail = Guardrail(max_steps=10)
    result = guardrail.call("llm", lambda x: x * 2, 3)
    assert result == 6
    assert not guardrail.should_downgrade("llm", threshold=1)
    assert guardrail.report().total_steps == 1


def test_call_raises_and_does_not_call_fallback_below_threshold():
    fallback_calls = []
    guardrail = Guardrail(max_steps=10)

    def failing():
        raise RuntimeError("boom")

    def fallback():
        fallback_calls.append(1)
        return "fallback"

    with pytest.raises(RuntimeError):
        guardrail.call("llm", failing, fallback=fallback)  # 1 failure, default threshold=1, not over yet

    assert fallback_calls == []
    assert guardrail.report().total_steps == 1


def test_call_downgrades_to_fallback_once_streak_exceeds_threshold():
    guardrail = Guardrail(max_steps=10)

    def failing():
        raise RuntimeError("boom")

    def fallback():
        return "cheap result"

    with pytest.raises(RuntimeError):
        guardrail.call("llm", failing, fallback=fallback)  # streak=1

    result = guardrail.call("llm", failing, fallback=fallback)  # streak=2, over threshold
    assert result == "cheap result"
    assert guardrail.report().total_steps == 3  # 2 failed primary + 1 fallback
    assert guardrail.report().downgrades[-1].metadata["downgraded_from"] == "llm"
    assert guardrail.report().downgrades[-1].metadata["failed_attempts"] == 2


def test_call_stays_sticky_and_skips_fn_after_downgrade():
    fn_calls = []
    guardrail = Guardrail(max_steps=10)

    def failing():
        fn_calls.append(1)
        raise RuntimeError("boom")

    def fallback():
        return "cheap result"

    with pytest.raises(RuntimeError):
        guardrail.call("llm", failing, fallback=fallback)
    guardrail.call("llm", failing, fallback=fallback)  # downgrades here
    assert len(fn_calls) == 2

    result = guardrail.call("llm", failing, fallback=fallback)
    assert result == "cheap result"
    assert len(fn_calls) == 2  # fn was NOT called a 3rd time -- sticky downgrade
    assert guardrail.report().total_steps == 4


def test_successful_fn_call_resets_streak():
    guardrail = Guardrail(max_steps=10)
    calls = {"n": 0}

    def sometimes_failing():
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("boom")
        return "ok"

    with pytest.raises(RuntimeError):
        guardrail.call("llm", sometimes_failing, fallback=lambda: "fallback")
    result = guardrail.call("llm", sometimes_failing, fallback=lambda: "fallback")
    assert result == "ok"
    assert not guardrail.should_downgrade("llm", threshold=1)


def test_call_never_swallows_without_fallback():
    guardrail = Guardrail(max_steps=10)

    def failing():
        raise RuntimeError("boom")

    for _ in range(3):
        with pytest.raises(RuntimeError):
            guardrail.call("llm", failing)

    assert guardrail.report().total_steps == 3


def test_call_bypasses_fallback_on_budget_exceeded():
    fallback_calls = []
    guardrail = Guardrail(max_steps=1)  # on_exceed="raise" (default)

    def failing():
        raise RuntimeError("down")

    def fallback():
        fallback_calls.append(1)
        return "fallback"

    with pytest.raises(BudgetExceededError):
        guardrail.call("llm", failing, fallback=fallback, threshold=0)

    assert fallback_calls == []
    assert guardrail.report().total_steps == 1


def test_call_skips_fallback_once_capped_in_degrade_mode():
    fallback_calls = []
    guardrail = Guardrail(max_steps=1, on_exceed="degrade")

    def failing():
        raise RuntimeError("down")

    def fallback():
        fallback_calls.append(1)
        return "fallback"

    with pytest.raises(RuntimeError):
        guardrail.call("llm", failing, fallback=fallback, threshold=0)

    assert guardrail.is_capped()
    assert fallback_calls == []


def test_guarded_decorator_matches_call_behavior():
    fn_calls = []
    guardrail = Guardrail(max_steps=10)

    @guardrail.guarded("llm", fallback=lambda: "cheap result")
    def flaky():
        fn_calls.append(1)
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        flaky()
    result = flaky()
    assert result == "cheap result"
    assert len(fn_calls) == 2


def test_report_tracks_downgrade_metadata_and_summary():
    guardrail = Guardrail(max_steps=10)

    def failing():
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        guardrail.call("llm", failing, fallback=lambda: "ok")
    guardrail.call("llm", failing, fallback=lambda: "ok")

    report = guardrail.report()
    assert len(report.downgrades) == 1
    assert "downgraded from 'llm'" in report.summary()


# -- throughput circuit breaker ---------------------------------------
#
# These don't sleep: elapsed time is near-zero either way, so tok/s comes
# out huge in absolute terms. What the breaker actually compares is the
# *ratio* against the step's own history, so varying the token count
# across calls is enough to drive it deterministically.


def _tokened_step(guardrail, name, tokens, sleep_for=0.0):
    with guardrail.step(name) as ctx:
        if sleep_for:
            time.sleep(sleep_for)
        ctx.output_tokens = tokens


def test_throughput_breaker_off_by_default():
    guardrail = Guardrail(max_steps=10)
    _tokened_step(guardrail, "llm", 1000)
    _tokened_step(guardrail, "llm", 20, sleep_for=0.05)  # ~1 tok/s, a real collapse
    assert not guardrail.is_capped()


def test_throughput_breaker_can_be_the_only_limit():
    guardrail = Guardrail(min_throughput_ratio=0.3)  # no ValueError
    _tokened_step(guardrail, "llm", 100)


def test_throughput_first_tokened_call_never_trips():
    guardrail = Guardrail(max_steps=10, min_throughput_ratio=0.99, min_output_tokens=1)
    _tokened_step(guardrail, "llm", 20, sleep_for=0.05)
    assert not guardrail.is_capped()


def test_throughput_ignores_tiny_token_counts():
    guardrail = Guardrail(max_steps=10, min_throughput_ratio=0.3, min_output_tokens=20)
    _tokened_step(guardrail, "llm", 5000)
    _tokened_step(guardrail, "llm", 5, sleep_for=0.05)  # below min_output_tokens
    assert not guardrail.is_capped()


def test_throughput_collapse_trips():
    guardrail = Guardrail(max_steps=10, min_throughput_ratio=0.3, min_output_tokens=20)
    _tokened_step(guardrail, "llm", 5000)
    with pytest.raises(BudgetExceededError) as exc_info:
        _tokened_step(guardrail, "llm", 25, sleep_for=0.05)
    assert guardrail.is_capped()
    assert "llm" in str(exc_info.value)
    assert "tok/s" in str(exc_info.value)


def test_slow_but_healthy_step_does_not_trip():
    """
    The regression test for this whole feature: a step that takes far longer
    in wall-clock time but generates proportionally more tokens is healthy.
    A raw elapsed-time breaker would false-positive here.
    """
    guardrail = Guardrail(max_steps=10, min_throughput_ratio=0.3, min_output_tokens=20)
    _tokened_step(guardrail, "llm", 100, sleep_for=0.02)
    _tokened_step(guardrail, "llm", 100, sleep_for=0.02)
    # 10x the tokens over ~10x the time -- same tok/s, just a bigger response.
    _tokened_step(guardrail, "llm", 1000, sleep_for=0.2)
    assert not guardrail.is_capped()


def test_collapsed_sample_does_not_enter_baseline():
    guardrail = Guardrail(
        max_steps=10, min_throughput_ratio=0.3, min_output_tokens=20, on_exceed="degrade",
    )
    _tokened_step(guardrail, "llm", 5000)
    baseline_before = list(guardrail._tps_history["llm"])
    _tokened_step(guardrail, "llm", 25, sleep_for=0.05)  # collapses, doesn't raise
    assert guardrail.is_capped()
    assert guardrail._tps_history["llm"] == baseline_before


def test_throughput_respects_degrade_mode():
    guardrail = Guardrail(
        max_steps=10, min_throughput_ratio=0.3, min_output_tokens=20, on_exceed="degrade",
    )
    _tokened_step(guardrail, "llm", 5000)
    _tokened_step(guardrail, "llm", 25, sleep_for=0.05)  # does not raise
    assert guardrail.is_capped()
    assert "tok/s" in guardrail.report().cap_reason


# -- elapsed-time fallback breaker (steps with no token count) ---------


def test_step_time_fallback_trips_without_tokens():
    guardrail = Guardrail(max_steps=10, max_step_time_multiplier=5.0, min_step_seconds=0.01)
    with guardrail.step("tool"):
        time.sleep(0.02)
    with pytest.raises(BudgetExceededError):
        with guardrail.step("tool"):
            time.sleep(0.3)
    assert guardrail.is_capped()


def test_step_time_baseline_is_per_step_name():
    """A naturally-slower step type must not trip just for being slower
    than a different, faster-named step."""
    guardrail = Guardrail(max_steps=10, max_step_time_multiplier=3.0, min_step_seconds=0.01)
    with guardrail.step("fast_classify"):
        time.sleep(0.01)
    with guardrail.step("fast_classify"):
        time.sleep(0.01)
    with guardrail.step("slow_reasoning"):  # 10x slower, but a different name
        time.sleep(0.1)
    assert not guardrail.is_capped()


def test_step_time_ignores_tiny_absolute_times():
    guardrail = Guardrail(max_steps=10, max_step_time_multiplier=2.0, min_step_seconds=1.0)
    for _ in range(5):
        with guardrail.step("tiny"):
            pass
    assert not guardrail.is_capped()


# -- report / call() plumbing for throughput ---------------------------


def test_report_exposes_velocity_trips_and_summary():
    guardrail = Guardrail(
        max_steps=10, min_throughput_ratio=0.3, min_output_tokens=20, on_exceed="degrade",
    )
    _tokened_step(guardrail, "llm", 5000)
    _tokened_step(guardrail, "llm", 25, sleep_for=0.05)

    report = guardrail.report()
    assert len(report.velocity_trips) == 1
    assert report.velocity_trips[0].name == "llm"
    summary = report.summary()
    assert "tok/s" in summary
    assert "⚠" in summary


def test_call_tokens_from_populates_throughput():
    guardrail = Guardrail(max_steps=10)
    guardrail.call("llm", lambda: {"tokens": 128}, tokens_from=lambda r: r["tokens"])
    record = guardrail.report().records[-1]
    assert record.metadata["output_tokens"] == 128
    assert record.metadata["tokens_per_second"] > 0


def test_call_tokens_from_failure_is_not_treated_as_a_step_failure():
    guardrail = Guardrail(max_steps=10)

    def bad_extractor(_result):
        raise KeyError("wrong shape")

    result = guardrail.call("llm", lambda: "ok", tokens_from=bad_extractor)
    assert result == "ok"  # the call itself still succeeded
    assert not guardrail.should_downgrade("llm", threshold=0)
    assert "tokens_per_second" not in guardrail.report().records[-1].metadata


# -- prefix-cache drift detection --------------------------------------


def test_prefix_not_tracked_when_omitted():
    guardrail = Guardrail(max_steps=10)
    with guardrail.step("llm"):
        pass
    with guardrail.step("llm"):
        pass
    assert guardrail.report().prefix_cache_misses == []


def test_prefix_first_call_is_not_a_cache_miss():
    guardrail = Guardrail(max_steps=10)
    with guardrail.step("llm", prefix="system prompt v1"):
        pass
    assert guardrail.report().prefix_cache_misses == []


def test_prefix_unchanged_is_not_flagged():
    guardrail = Guardrail(max_steps=10)
    with guardrail.step("llm", prefix="system prompt v1"):
        pass
    with guardrail.step("llm", prefix="system prompt v1"):
        pass
    assert guardrail.report().prefix_cache_misses == []


def test_prefix_change_is_flagged():
    guardrail = Guardrail(max_steps=10)
    with guardrail.step("llm", prefix="system prompt v1"):
        pass
    with guardrail.step("llm", prefix="system prompt v2 -- one tool added"):
        pass
    misses = guardrail.report().prefix_cache_misses
    assert len(misses) == 1
    assert misses[0].name == "llm"
    assert misses[0].metadata["prefix_changed"] is True


def test_prefix_change_appears_in_summary():
    guardrail = Guardrail(max_steps=10)
    with guardrail.step("llm", prefix="v1"):
        pass
    with guardrail.step("llm", prefix="v2"):
        pass
    assert "expect a cache miss" in guardrail.report().summary()


def test_prefix_tracked_independently_per_step_name():
    guardrail = Guardrail(max_steps=10)
    with guardrail.step("planner", prefix="shared prefix"):
        pass
    with guardrail.step("executor", prefix="shared prefix"):
        pass  # different name -- no baseline yet for "executor", not a change
    assert guardrail.report().prefix_cache_misses == []
