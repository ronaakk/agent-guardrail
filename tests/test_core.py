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
