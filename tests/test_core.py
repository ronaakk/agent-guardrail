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
    guardrail = Guardrail(
        max_steps=10, min_throughput_ratio=0.99, min_output_tokens=1, min_step_seconds=0.01,
    )
    _tokened_step(guardrail, "llm", 20, sleep_for=0.05)
    assert not guardrail.is_capped()


def test_throughput_ignores_tiny_token_counts():
    guardrail = Guardrail(
        max_steps=10, min_throughput_ratio=0.3, min_output_tokens=20, min_step_seconds=0.01,
    )
    _tokened_step(guardrail, "llm", 5000)
    _tokened_step(guardrail, "llm", 5, sleep_for=0.05)  # below min_output_tokens
    assert not guardrail.is_capped()


def test_throughput_collapse_trips():
    guardrail = Guardrail(
        max_steps=10, min_throughput_ratio=0.3, min_output_tokens=20, min_step_seconds=0.01,
    )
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
    guardrail = Guardrail(
        max_steps=10, min_throughput_ratio=0.3, min_output_tokens=20, min_step_seconds=0.01,
    )
    _tokened_step(guardrail, "llm", 100, sleep_for=0.02)
    _tokened_step(guardrail, "llm", 100, sleep_for=0.02)
    # 10x the tokens over ~10x the time -- same tok/s, just a bigger response.
    _tokened_step(guardrail, "llm", 1000, sleep_for=0.2)
    assert not guardrail.is_capped()


def test_collapsed_sample_does_not_enter_baseline():
    guardrail = Guardrail(
        max_steps=10, min_throughput_ratio=0.3, min_output_tokens=20,
        min_step_seconds=0.01, on_exceed="degrade",
    )
    _tokened_step(guardrail, "llm", 5000)
    baseline_before = list(guardrail._tps_history[("llm", "e2e")])
    _tokened_step(guardrail, "llm", 25, sleep_for=0.05)  # collapses, doesn't raise
    assert guardrail.is_capped()
    assert guardrail._tps_history[("llm", "e2e")] == baseline_before


def test_throughput_respects_degrade_mode():
    guardrail = Guardrail(
        max_steps=10, min_throughput_ratio=0.3, min_output_tokens=20,
        min_step_seconds=0.01, on_exceed="degrade",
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
        max_steps=10, min_throughput_ratio=0.3, min_output_tokens=20,
        min_step_seconds=0.01, on_exceed="degrade",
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


# -- decode-only throughput (prefill separated out) --------------------
#
# The confound these cover: wall-clock elapsed for an LLM call is
# queue + cold start + prefill + decode, and only decode emits tokens. So
# end-to-end tok/s drops whenever the *input* grows, even when generation
# is perfectly healthy. Supplying first_token_seconds removes prefill from
# the denominator and the confusion with it.


def _decode_step(guardrail, name, tokens, ttft, decode_seconds):
    with guardrail.step(name) as ctx:
        time.sleep(ttft)
        ctx.mark_first_token()
        time.sleep(decode_seconds)
        ctx.output_tokens = tokens


def test_mark_first_token_records_ttft_and_decode_rate():
    guardrail = Guardrail(max_steps=10)
    _decode_step(guardrail, "llm", 100, ttft=0.05, decode_seconds=0.05)
    md = guardrail.report().records[-1].metadata
    assert md["throughput_basis"] == "decode"
    assert 0.03 < md["time_to_first_token"] < 0.15
    # Decode rate must exceed the end-to-end rate: same tokens, smaller denominator.
    assert md["generation_tokens_per_second"] > md["tokens_per_second"]


def test_heavy_prefill_does_not_look_like_a_stall():
    """
    The reasoning-vs-stalling regression test. A step whose prompt got much
    bigger spends far longer before the first token but generates at a normal
    rate once it starts. End-to-end tok/s calls that a collapse; decode-only
    tok/s correctly calls it healthy.
    """
    guardrail = Guardrail(
        max_steps=10, min_throughput_ratio=0.3, min_output_tokens=1, min_step_seconds=0.01,
    )
    _decode_step(guardrail, "reason", 100, ttft=0.02, decode_seconds=0.05)
    _decode_step(guardrail, "reason", 100, ttft=0.02, decode_seconds=0.05)
    # Same generation speed, 10x the prefill -- a much longer step, still healthy.
    _decode_step(guardrail, "reason", 100, ttft=0.30, decode_seconds=0.05)
    assert not guardrail.is_capped()

    # ...and end-to-end throughput on the identical workload is fooled by it.
    naive = Guardrail(
        max_steps=10, min_throughput_ratio=0.3, min_output_tokens=1, min_step_seconds=0.01,
    )
    _tokened_step(naive, "reason", 100, sleep_for=0.07)
    _tokened_step(naive, "reason", 100, sleep_for=0.07)
    with pytest.raises(BudgetExceededError):
        _tokened_step(naive, "reason", 100, sleep_for=0.35)


def test_decode_and_e2e_baselines_do_not_mix():
    """Different denominators are different units; averaging them would give a
    baseline that describes neither measurement."""
    guardrail = Guardrail(
        max_steps=10, min_throughput_ratio=0.3, min_output_tokens=1, min_step_seconds=0.01,
    )
    _decode_step(guardrail, "llm", 100, ttft=0.02, decode_seconds=0.05)
    _tokened_step(guardrail, "llm", 100, sleep_for=0.05)
    assert ("llm", "decode") in guardrail._tps_history
    assert ("llm", "e2e") in guardrail._tps_history
    assert not guardrail.is_capped()


def test_prefill_grace_adjusts_the_denominator():
    guardrail = Guardrail(max_steps=10, prefill_grace_seconds=0.03)
    _tokened_step(guardrail, "llm", 100, sleep_for=0.06)
    md = guardrail.report().records[-1].metadata
    assert md["throughput_basis"] == "grace"
    assert md["generation_tokens_per_second"] > md["tokens_per_second"]


def test_step_that_is_all_prefill_reports_no_generation_rate():
    """If the first token never arrives there's no decode phase to rate --
    say nothing rather than divide by ~0 and manufacture a spike."""
    guardrail = Guardrail(max_steps=10, prefill_grace_seconds=10.0)
    _tokened_step(guardrail, "llm", 100, sleep_for=0.02)
    md = guardrail.report().records[-1].metadata
    assert "generation_tokens_per_second" not in md
    assert not guardrail.is_capped()


# -- time-to-first-token breaker (queueing / cold starts) --------------


def test_ttft_breaker_off_by_default():
    guardrail = Guardrail(max_steps=10)
    _decode_step(guardrail, "llm", 100, ttft=0.01, decode_seconds=0.01)
    _decode_step(guardrail, "llm", 100, ttft=0.40, decode_seconds=0.01)
    assert not guardrail.is_capped()


def test_ttft_blowup_trips_and_names_the_right_cause():
    """Healthy generation, ballooning wait -- a queue or a cold start, not a
    degraded endpoint. The distinction is the point of a separate breaker."""
    guardrail = Guardrail(max_steps=10, max_ttft_multiplier=4.0, min_step_seconds=0.01)
    _decode_step(guardrail, "llm", 100, ttft=0.02, decode_seconds=0.02)
    _decode_step(guardrail, "llm", 100, ttft=0.02, decode_seconds=0.02)
    with pytest.raises(BudgetExceededError) as exc_info:
        _decode_step(guardrail, "llm", 100, ttft=0.30, decode_seconds=0.02)
    message = str(exc_info.value)
    assert "first token" in message
    assert "cold-starting" in message


def test_ttft_first_call_never_trips():
    guardrail = Guardrail(max_steps=10, max_ttft_multiplier=1.01, min_step_seconds=0.01)
    _decode_step(guardrail, "llm", 100, ttft=0.05, decode_seconds=0.01)
    assert not guardrail.is_capped()


# -- absolute tokens/second floor (works without any history) ----------


def test_absolute_floor_can_trip_on_a_first_call():
    """The ratio check needs a baseline, so a step name called once is
    unprotected by it. A flat floor covers that -- it only asserts that
    nothing healthy runs this slow, which holds across GPUs and model sizes."""
    guardrail = Guardrail(max_steps=10, min_tokens_per_second=5.0, min_step_seconds=0.01)
    with pytest.raises(BudgetExceededError) as exc_info:
        _tokened_step(guardrail, "llm", 1, sleep_for=0.3)  # ~3 tok/s
    assert "absolute floor" in str(exc_info.value)


def test_absolute_floor_ignores_cheap_steps():
    guardrail = Guardrail(max_steps=10, min_tokens_per_second=5.0, min_step_seconds=1.0)
    _tokened_step(guardrail, "llm", 1, sleep_for=0.3)
    assert not guardrail.is_capped()


def test_absolute_floor_catches_the_token_floors_blind_spot():
    """
    A hard stall returns *fewer* tokens the worse it gets, so a token-count
    noise floor stops catching exactly the failures that matter most. The
    absolute rate floor has no such hole.
    """
    settings = dict(max_steps=10, min_throughput_ratio=0.3, min_output_tokens=20,
                    min_step_seconds=0.01)
    ratio_only = Guardrail(**settings)
    _tokened_step(ratio_only, "llm", 5000)
    _tokened_step(ratio_only, "llm", 2, sleep_for=0.3)  # ~7 tok/s, under the token floor
    assert not ratio_only.is_capped()  # the blind spot

    with_floor = Guardrail(min_tokens_per_second=10.0, **settings)
    _tokened_step(with_floor, "llm", 5000)
    with pytest.raises(BudgetExceededError):
        _tokened_step(with_floor, "llm", 2, sleep_for=0.3)


def test_noisy_sample_falls_back_to_the_time_check():
    """A rate too noisy to judge isn't a free pass -- elapsed time is still
    something, so the weak check takes over rather than nothing running."""
    guardrail = Guardrail(
        max_steps=10, min_throughput_ratio=0.3, min_output_tokens=20,
        max_step_time_multiplier=3.0, min_step_seconds=0.01,
    )
    _tokened_step(guardrail, "llm", 100, sleep_for=0.02)
    _tokened_step(guardrail, "llm", 100, sleep_for=0.02)
    with pytest.raises(BudgetExceededError) as exc_info:
        _tokened_step(guardrail, "llm", 3, sleep_for=0.3)  # too few tokens to rate
    assert "its own" in str(exc_info.value)


def test_noisy_sample_does_not_enter_the_baseline():
    guardrail = Guardrail(
        max_steps=10, min_throughput_ratio=0.3, min_output_tokens=20, min_step_seconds=0.01,
    )
    _tokened_step(guardrail, "llm", 500, sleep_for=0.02)
    before = list(guardrail._tps_history[("llm", "e2e")])
    _tokened_step(guardrail, "llm", 2, sleep_for=0.02)
    assert guardrail._tps_history[("llm", "e2e")] == before


def test_cheap_steps_never_trip_the_throughput_check():
    """Under GPU-second billing a 20ms step cost nothing; halting a run over
    its ratio is a false positive however bad the ratio looks."""
    guardrail = Guardrail(
        max_steps=10, min_throughput_ratio=0.3, min_output_tokens=1, min_step_seconds=0.25,
    )
    _tokened_step(guardrail, "llm", 10000, sleep_for=0.01)
    _tokened_step(guardrail, "llm", 1, sleep_for=0.02)
    assert not guardrail.is_capped()


def test_call_ttft_from_populates_decode_basis():
    guardrail = Guardrail(max_steps=10)
    guardrail.call(
        "llm",
        lambda: {"tokens": 128, "ttft": 0.4},
        tokens_from=lambda r: r["tokens"],
        ttft_from=lambda r: r["ttft"],
    )
    md = guardrail.report().records[-1].metadata
    assert md["time_to_first_token"] == 0.4
    # elapsed here is ~0, so ttft exceeds it and there's no decode window to rate
    assert "generation_tokens_per_second" not in md


def test_summary_reports_decode_rate_and_ttft():
    guardrail = Guardrail(max_steps=10)
    _decode_step(guardrail, "llm", 100, ttft=0.05, decode_seconds=0.05)
    summary = guardrail.report().summary()
    assert "to first token" in summary
    assert "generating" in summary


def test_add_cost_context_reaches_the_cost_fn():
    """Timings you only learn after the call (RunPod's executionTime) still
    need to reach the cost function."""
    seen = {}

    def cost_fn(elapsed, **kwargs):
        seen.update(kwargs)
        return kwargs.get("execution_seconds", elapsed) * 0.001

    guardrail = Guardrail(max_steps=10, cost_fn=cost_fn)
    with guardrail.step("llm", gpu_type="A100") as ctx:
        ctx.add_cost_context(execution_seconds=2.0)

    assert seen == {"gpu_type": "A100", "execution_seconds": 2.0}
    assert guardrail.report().records[-1].cost_usd == 0.002


# -- prefix tracking through call() / guarded() ------------------------


def test_call_tracks_prefix_drift_on_the_primary_step():
    guardrail = Guardrail(max_steps=10)
    guardrail.call("llm", lambda: "ok", prefix="system v1")
    guardrail.call("llm", lambda: "ok", prefix="system v2")
    misses = guardrail.report().prefix_cache_misses
    assert len(misses) == 1
    assert misses[0].name == "llm"


def test_call_without_prefix_tracks_nothing():
    guardrail = Guardrail(max_steps=10)
    guardrail.call("llm", lambda: "ok")
    guardrail.call("llm", lambda: "ok")
    assert guardrail.report().prefix_cache_misses == []


def test_fallback_prefix_is_tracked_separately_from_the_primary():
    """
    A downgrade normally means a different prompt. If both steps shared one
    prefix baseline, every fallback would report a cache miss and tell you
    nothing about whether the primary prefix is actually drifting.
    """
    def failing():
        raise RuntimeError("down")

    guardrail = Guardrail(max_steps=20)
    for _ in range(3):
        try:
            guardrail.call(
                "llm", failing, fallback=lambda: "cheap", threshold=0,
                prefix="primary system prompt",
                fallback_prefix="shorter fallback prompt",
            )
        except RuntimeError:
            pass

    # Both prefixes were constant across the run, so nothing drifted --
    # despite primary and fallback prompts differing from each other.
    assert guardrail.report().prefix_cache_misses == []


def test_fallback_prefix_drift_is_still_detected():
    guardrail = Guardrail(max_steps=20)
    guardrail.record_failure("llm")  # push it straight to the sticky fallback
    for version in ("fb v1", "fb v1", "fb v2"):
        guardrail.call(
            "llm", lambda: "primary", fallback=lambda: "cheap", threshold=0,
            prefix="constant primary", fallback_prefix=version,
        )
    misses = guardrail.report().prefix_cache_misses
    assert len(misses) == 1
    assert misses[0].name == "llm:fallback"


def test_guarded_decorator_passes_prefix_through():
    guardrail = Guardrail(max_steps=10)

    @guardrail.guarded("llm", prefix="system v1")
    def call_model():
        return "ok"

    call_model()
    assert "prefix_changed" not in guardrail.report().records[-1].metadata
    assert guardrail._last_prefix_hash.get("llm") is not None
