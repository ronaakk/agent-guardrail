from __future__ import annotations

import functools
import hashlib
import time
from typing import Any, Callable, Optional

from .cost import mock_cost_fn
from .exceptions import BudgetExceededError
from .report import RunReport, StepRecord


class Guardrail:
    """
    Wraps an agent loop with a hard cost/step ceiling and graceful degrade.

    Scope, on purpose: this guards read-only / generation steps. If a step
    has already fired an irreversible side effect (a write, an email sent,
    a charge made) when the cap is hit, the guardrail cannot undo that --
    it can only stop the NEXT step from starting. 
    
    Don't wrap steps with side effects and expect a clean rollback; that's a different, harder
    problem this v1 does not solve.

    Usage:
        guardrail = Guardrail(max_cost_usd=0.50, max_steps=8)
        try:
            for i in range(50):
                with guardrail.step(f"llm_call_{i}"):
                    call_llm(...)
        except BudgetExceededError as e:
            return best_effort_answer(e.report)
    """

    def __init__(
        self,
        max_cost_usd: Optional[float] = None,
        max_steps: Optional[int] = None,
        cost_fn: Callable[..., float] = mock_cost_fn,
        on_exceed: str = "raise",  # "raise" | "degrade"
        min_throughput_ratio: Optional[float] = None,
        min_tokens_per_second: Optional[float] = None,
        max_ttft_multiplier: Optional[float] = None,
        max_step_time_multiplier: Optional[float] = None,
        prefill_grace_seconds: Optional[float] = None,
        min_output_tokens: int = 20,
        min_step_seconds: float = 0.25,
    ):
        if (
            max_cost_usd is None
            and max_steps is None
            and min_throughput_ratio is None
            and min_tokens_per_second is None
            and max_ttft_multiplier is None
            and max_step_time_multiplier is None
        ):
            raise ValueError(
                "Set at least one of max_cost_usd, max_steps, min_throughput_ratio, "
                "min_tokens_per_second, max_ttft_multiplier, or max_step_time_multiplier."
            )
        self.max_cost_usd = max_cost_usd
        self.max_steps = max_steps
        # the cost function
        self.cost_fn = cost_fn
        self.on_exceed = on_exceed

        # Throughput circuit breaker: trip when a step's generation rate drops
        # BELOW this fraction of that same step's own historical rate.
        # e.g. 0.3 == "bail if this step is running at under 30% of normal."
        # None disables the check entirely.
        self.min_throughput_ratio = min_throughput_ratio
        # Absolute tokens/second floor. Unlike the ratio check this needs no
        # history, so it's the only throughput guard that can fire on a step
        # name's FIRST call. Set it well under anything healthy (0.5-2 tok/s):
        # it's asserting "nothing working ever runs this slow," not predicting
        # normal speed, which is why it doesn't need a per-GPU table.
        self.min_tokens_per_second = min_tokens_per_second
        # Time-to-first-token breaker: trip when TTFT balloons relative to the
        # step's own average. Diagnoses the opposite problem from the
        # throughput check -- queueing / cold starts / prefill blowup, where
        # the endpoint generates fine once it starts. Needs ctx.first_token_seconds.
        self.max_ttft_multiplier = max_ttft_multiplier
        # Fallback breaker for steps with no usable token count (tool calls, DB
        # reads): trip when elapsed time exceeds this multiple of the step's own
        # average. Weaker signal -- see _check_step_time. None disables.
        self.max_step_time_multiplier = max_step_time_multiplier
        # Non-streaming approximation of TTFT: assume roughly this much of each
        # step is prefill and exclude it from the throughput denominator. Use
        # only when you can't measure ctx.first_token_seconds; a wrong constant
        # here skews every throughput number. None means no adjustment.
        self.prefill_grace_seconds = prefill_grace_seconds
        # Noise floor for end-to-end throughput: below this many output tokens,
        # fixed overhead swamps the rate and it stops meaning anything. Only
        # applies when we could NOT separate prefill from decode -- with
        # ctx.first_token_seconds supplied the confound is gone and the floor
        # would just create a blind spot. See _throughput_is_noise.
        self.min_output_tokens = min_output_tokens
        # Floor on billable time for every breaker. A step that took 0.02s cost
        # essentially nothing; halting a run over its ratio is a false positive
        # no matter how bad the ratio looks. Under GPU-second billing "did this
        # burn real time" is the question that actually matters.
        self.min_step_seconds = min_step_seconds

        self._report = RunReport()
        self._failure_streak: dict[str, int] = {}
        # Self-calibrating baseline for the throughput breaker, keyed by
        # (step name, basis) -- see _throughput_basis. Per name so a slow node
        # type is never compared against a fast one; per basis so a
        # decode-only rate is never compared against an end-to-end one, which
        # would be a straight units mismatch.
        self._tps_history: dict[tuple, list[float]] = {}
        # Same idea for the elapsed-time fallback breaker.
        self._step_time_history: dict[str, list[float]] = {}
        # And for time-to-first-token.
        self._ttft_history: dict[str, list[float]] = {}
        # Last-seen prompt-prefix hash per step name, for detecting drift that
        # would blow vLLM's prefix cache. Stores hashes, not the prefixes
        # themselves, so a long run doesn't retain every system prompt.
        self._last_prefix_hash: dict[str, str] = {}

    # -- budget tracking -----------------------------------------------

    # tracks the time allocated at every step
    def step(self, name: str, prefix: Optional[str] = None, **cost_kwargs):
        """
        Scope a step for timing and cost. Pass `prefix` (the step's static
        prompt prefix -- system prompt plus tool definitions) to also get
        prefix-cache drift detection; see _check_prefix_cache.
        """
        return _StepContext(self, name, cost_kwargs, prefix=prefix)

    def _record(
        self,
        name: str,
        elapsed: float,
        cost_kwargs: dict,
        output_tokens: Optional[int] = None,
        first_token_seconds: Optional[float] = None,
        prefix: Optional[str] = None,
    ) -> StepRecord:
        cost = self.cost_fn(elapsed, **cost_kwargs)
        record = StepRecord(name=name, elapsed_seconds=elapsed, cost_usd=cost)
        self._measure(record, elapsed, output_tokens, first_token_seconds)
        if prefix is not None:
            self._check_prefix_cache(name, prefix, record)
        self._report.records.append(record)
        self._report.total_cost_usd += cost
        self._check_limits(name)
        return record

    def _measure(
        self,
        record: StepRecord,
        elapsed: float,
        output_tokens: Optional[int],
        first_token_seconds: Optional[float],
    ) -> None:
        """
        Derive the throughput numbers the breakers compare against.

        The important bit is the denominator. Wall-clock elapsed time for an
        LLM call is queue + cold start + prefill + decode, and only the last
        of those produces output tokens. So end-to-end tokens/second falls
        whenever the *input* gets bigger, even though generation itself is
        perfectly healthy -- which is exactly the "heavy reasoning prompt vs.
        stalling endpoint" confusion this needs to avoid. Dividing by
        decode-only time removes it.
        """
        if first_token_seconds is not None:
            record.metadata["time_to_first_token"] = first_token_seconds
        if output_tokens is None:
            return

        record.metadata["output_tokens"] = output_tokens
        if elapsed > 0:
            # Kept for reporting: this is the rate you "felt," overhead included.
            record.metadata["tokens_per_second"] = output_tokens / elapsed

        if first_token_seconds is not None:
            generation_seconds = elapsed - first_token_seconds
            basis = "decode"
        elif self.prefill_grace_seconds:
            generation_seconds = elapsed - self.prefill_grace_seconds
            basis = "grace"
        else:
            generation_seconds = elapsed
            basis = "e2e"

        if generation_seconds <= 0:
            # The whole step was spent before the first token appeared. There
            # is no decode phase to rate, so say nothing rather than divide by
            # ~0 and manufacture a spike.
            return

        record.metadata["throughput_basis"] = basis
        record.metadata["generation_tokens_per_second"] = output_tokens / generation_seconds

    # this function will check if limits have been exceeded
    def _check_limits(self, last_step_name: str) -> None:
        over_cost = self.max_cost_usd is not None and self._report.total_cost_usd >= self.max_cost_usd
        over_steps = self.max_steps is not None and self._report.total_steps >= self.max_steps
        velocity_reason = self._check_velocity(last_step_name)

        if velocity_reason is None:
            # Only remember healthy samples -- letting a collapsed step into the
            # baseline would drag the average down and mask the next collapse.
            self._remember_step(last_step_name)

        if not (over_cost or over_steps or velocity_reason):
            return

        if over_cost:
            reason = f"cost ${self._report.total_cost_usd:.4f} >= cap ${self.max_cost_usd}"
        elif over_steps:
            reason = f"steps {self._report.total_steps} >= cap {self.max_steps}"
        else:
            reason = velocity_reason
            self._report.records[-1].metadata["velocity_tripped"] = reason

        self._report.capped = True
        self._report.cap_reason = reason

        if self.on_exceed == "raise":
            raise BudgetExceededError(
                f"Guardrail tripped after '{last_step_name}': {reason}",
                self._report,
            )
        # on_exceed == "degrade": caller is expected to check guardrail.is_capped()
        # after each step and break out of their own loop.

    # -- throughput / step-time circuit breaker --------------------------
    #
    # Both breakers are self-calibrating: a step is compared against its own
    # past behavior under the same step name, never against a hardcoded
    # expected rate. Real throughput depends on model size, quantization,
    # batch size and sequence length -- not just GPU type -- so any shipped
    # tokens/second table would be wrong for most deployments and would go
    # stale. Comparing per name (not pooled across names) also means a
    # naturally-slower node type is never measured against a faster one.

    def _remember_step(self, name: str) -> None:
        """
        Append this step's timing/throughput to that name's own history, so
        the next call under the same name has a baseline. Called after the
        velocity check, so a step is never compared against itself.
        """
        record = self._report.records[-1]
        self._step_time_history.setdefault(name, []).append(record.elapsed_seconds)
        ttft = record.metadata.get("time_to_first_token")
        if ttft is not None:
            self._ttft_history.setdefault(name, []).append(ttft)
        tps = record.metadata.get("generation_tokens_per_second")
        if tps is not None and not self._throughput_is_noise(record):
            # A sample too noisy to judge is also too noisy to become the
            # yardstick the next call gets judged against.
            basis = record.metadata["throughput_basis"]
            self._tps_history.setdefault((name, basis), []).append(tps)

    def _throughput_is_noise(self, record: StepRecord) -> bool:
        """
        Whether this sample's generation rate is too contaminated to judge.

        Only end-to-end measurements get the token floor. When the caller
        supplied first_token_seconds, prefill is already out of the
        denominator, so a 3-token answer is a legitimate 3-token answer and
        its rate is real. Applying the floor there would create a genuinely
        dangerous blind spot: the worse a stall gets, the fewer tokens come
        back, so a token floor silently stops catching exactly the failures
        it most needs to catch.
        """
        if record.metadata.get("throughput_basis") != "e2e":
            return False
        return record.metadata.get("output_tokens", 0) < self.min_output_tokens

    def _check_velocity(self, name: str) -> Optional[str]:
        """
        Runs the enabled breakers in order of how much they can prove, and
        returns the first reason to stop (or None).

        1. absolute tok/s floor -- needs no history, so it's the only one that
           can catch a first call
        2. time-to-first-token -- distinguishes "queueing / cold-starting"
           from "generating slowly," which are different incidents
        3. throughput ratio -- the main signal, when there's a usable rate
        4. elapsed time -- the weak fallback, for steps with no tokens or a
           rate too noisy to judge
        """
        record = self._report.records[-1]

        reason = self._check_absolute_throughput(name)
        if reason is not None:
            return reason

        reason = self._check_ttft(name)
        if reason is not None:
            return reason

        usable_rate = (
            record.metadata.get("generation_tokens_per_second") is not None
            and not self._throughput_is_noise(record)
        )
        if usable_rate:
            return self._check_throughput(name)
        return self._check_step_time(name)

    def _check_absolute_throughput(self, name: str) -> Optional[str]:
        """
        Trips below a flat tokens/second floor, no history required.

        This is the answer to the ratio check's blind spot -- a step name
        called once, or a stall that starts on call one, has no baseline to
        be compared against. It's deliberately not a per-GPU expected-rate
        table: this asserts only that nothing healthy generates at (say) 1
        tok/s, which stays true across model sizes, quantizations and GPU
        tiers in a way that a predicted *normal* rate never would.
        """
        if self.min_tokens_per_second is None:
            return None
        record = self._report.records[-1]
        tps = record.metadata.get("generation_tokens_per_second")
        if tps is None or record.elapsed_seconds < self.min_step_seconds:
            return None
        if tps >= self.min_tokens_per_second:
            return None
        return (
            f"step '{name}' generated {record.metadata['output_tokens']} tokens at "
            f"{tps:.2f} tok/s over {record.elapsed_seconds:.2f}s, under the absolute "
            f"floor of {self.min_tokens_per_second} tok/s -- the endpoint is not "
            f"meaningfully generating"
        )

    def _check_ttft(self, name: str) -> Optional[str]:
        """
        Trips when time-to-first-token balloons relative to this step name's
        own average.

        Separate from the throughput check on purpose, because it points at a
        different problem. Throughput collapse means the endpoint is degraded.
        TTFT collapse with healthy throughput means you're queueing, cold
        starting, or paying for a prefill that grew -- the GPU is fine, you're
        just paying to wait for it. On Serverless that's the cold-start bill
        this whole library was written about, and it's invisible to any
        end-to-end rate.
        """
        if self.max_ttft_multiplier is None:
            return None
        record = self._report.records[-1]
        ttft = record.metadata.get("time_to_first_token")
        if ttft is None or ttft < self.min_step_seconds:
            return None
        prior = self._ttft_history.get(name, [])
        if not prior:
            return None  # first measured call under this name -- baseline only
        baseline = sum(prior) / len(prior)
        if baseline <= 0:
            return None
        ratio = ttft / baseline
        if ratio < self.max_ttft_multiplier:
            return None
        return (
            f"step '{name}' waited {ttft:.2f}s for its first token, {ratio:.1f}x its own "
            f"{baseline:.2f}s average over {len(prior)} prior call(s) "
            f"(cap {self.max_ttft_multiplier}x) -- queueing or cold-starting, "
            f"not generating slowly"
        )

    def _check_throughput(self, name: str) -> Optional[str]:
        """
        Trips when this step's generation throughput (output tokens per
        wall-clock second) collapses relative to this same step name's own
        prior calls.

        Normalizing by tokens is the whole point: raw elapsed time can't tell
        "generated 2000 tokens, took 20s" (healthy, 100 tok/s) from "generated
        20 tokens, took 20s" (stalled, 1 tok/s). Under GPU-second billing the
        second case is paying full freight for almost no real work -- that's
        the thing worth breaking the circuit over.

        Compared only against samples measured the same way (see
        throughput_basis in _measure): a decode-only rate and an end-to-end
        rate are different units, and averaging them together would produce a
        baseline that describes neither.
        """
        if self.min_throughput_ratio is None:
            return None
        current = self._report.records[-1]
        if current.elapsed_seconds < self.min_step_seconds:
            return None  # too cheap to be worth halting a run over
        basis = current.metadata["throughput_basis"]
        prior = self._tps_history.get((name, basis), [])
        if not prior:
            return None  # first tokened call for this name -- establishes the baseline
        baseline = sum(prior) / len(prior)
        if baseline <= 0:
            return None
        tps = current.metadata["generation_tokens_per_second"]
        ratio = tps / baseline
        if ratio >= self.min_throughput_ratio:
            return None
        measured = {"decode": "decode-only", "grace": "prefill-adjusted", "e2e": "end-to-end"}[basis]
        return (
            f"step '{name}' generated {current.metadata['output_tokens']} tokens at "
            f"{tps:.1f} tok/s ({measured}), {ratio:.0%} of its own {baseline:.1f} tok/s "
            f"average over {len(prior)} prior call(s) (floor {self.min_throughput_ratio:.0%})"
        )

    def _check_step_time(self, name: str) -> Optional[str]:
        """
        Fallback for steps with no token count (tool calls, retrieval, ...).

        Deliberately weaker than the throughput check, and worth stating
        plainly: with no token count to normalize by, this cannot distinguish
        "slow because the input was more complex" from "slow because it's
        stalling." Set ctx.output_tokens wherever you can and rely on
        _check_throughput instead; use this only where no token count exists.
        """
        if self.max_step_time_multiplier is None:
            return None
        current = self._report.records[-1]
        if current.elapsed_seconds < self.min_step_seconds:
            return None
        prior = self._step_time_history.get(name, [])
        if not prior:
            return None  # first call under this name -- establishes the baseline
        baseline = sum(prior) / len(prior)
        if baseline <= 0:
            return None
        ratio = current.elapsed_seconds / baseline
        if ratio < self.max_step_time_multiplier:
            return None
        return (
            f"step '{name}' took {current.elapsed_seconds:.3f}s, {ratio:.1f}x its own "
            f"{baseline:.3f}s average over {len(prior)} prior call(s) "
            f"(cap {self.max_step_time_multiplier}x)"
        )

    # -- prefix-cache drift detection ------------------------------------

    def _check_prefix_cache(self, name: str, prefix: str, record: StepRecord) -> None:
        """
        Flags when a step's prompt prefix changed since the last call under
        the same name.

        vLLM (and similar servers) do Automatic Prefix Caching: a byte-
        identical prefix -- system prompt plus static tool definitions --
        hits the KV cache and skips recomputation. Any drift, even a
        reordered tool list or a timestamp someone slipped into the system
        prompt, is a cache miss that recomputes the whole prefix on the GPU
        and inflates wall-clock GPU-seconds while the code path looks
        unchanged.

        This only *detects* drift -- the guardrail doesn't own prompt
        construction and can't enforce consistency. Stores a hash rather
        than the prefix text so a long run doesn't hold every system prompt
        in memory. The first call under a name has nothing to compare
        against and just establishes the baseline.
        """
        digest = hashlib.sha256(prefix.encode()).hexdigest()
        previous = self._last_prefix_hash.get(name)
        if previous is not None and previous != digest:
            record.metadata["prefix_changed"] = True
        self._last_prefix_hash[name] = digest

    # -- failure-streak / smart-retry hook ------------------------------

    def record_failure(self, name: str) -> int:
        """
        Call this when a step fails. Returns the current consecutive
        failure count for that step name.

        This is deliberately *not* auto-wired into retries -- the point
        raised in review is that blind retries on the same expensive path
        are where a lot of real-world agent spend goes. Callers should
        check this count and downgrade (cheaper model, smaller context,
        different strategy) rather than retrying the same call verbatim.
        """
        self._failure_streak[name] = self._failure_streak.get(name, 0) + 1
        return self._failure_streak[name]

    def reset_failure_streak(self, name: str) -> None:
        self._failure_streak.pop(name, None)

    def should_downgrade(self, name: str, threshold: int = 1) -> bool:
        return self._failure_streak.get(name, 0) > threshold

    # -- auto-wired downgrade convenience layer --------------------------
    #
    # call()/guarded() are a thin layer on top of record_failure/
    # should_downgrade/reset_failure_streak above -- those stay directly
    # usable for custom logic. Nothing happens automatically unless a
    # `fallback` is supplied: no fallback means the same contract as
    # guardrail.step() today (exceptions always propagate).
    #
    # Once a name's failure streak exceeds `threshold`, call() goes
    # sticky: every later call() for that name skips `fn` and goes
    # straight to `fallback`, until reset_failure_streak(name) is called
    # explicitly (e.g. after a cooldown). Resetting automatically on a
    # successful fallback would silently reintroduce blind-retry-the-
    # broken-path behavior, just at half frequency -- the one thing this
    # library exists to prevent.

    @staticmethod
    def _extract_telemetry(
        ctx: "_StepContext",
        result: Any,
        tokens_from: Optional[Callable[[Any], int]],
        ttft_from: Optional[Callable[[Any], float]],
    ) -> None:
        """
        Best-effort extraction of token count and time-to-first-token from
        fn's return value. Deliberately swallows extractor errors: a
        malformed extractor must never be misread as a failure of the call it
        was measuring (which would record a bogus failure streak and could
        trigger a fallback over what is really a telemetry bug).
        """
        if tokens_from is not None:
            try:
                ctx.output_tokens = tokens_from(result)
            except Exception:
                pass
        if ttft_from is not None:
            try:
                ctx.first_token_seconds = ttft_from(result)
            except Exception:
                pass

    def _invoke_fallback(
        self,
        name: str,
        fallback: Callable[..., Any],
        fallback_name: Optional[str],
        args: tuple,
        kwargs: dict,
        failed_attempts: Optional[int] = None,
        tokens_from: Optional[Callable[[Any], int]] = None,
        ttft_from: Optional[Callable[[Any], float]] = None,
        fallback_prefix: Optional[str] = None,
    ) -> Any:
        fb_name = fallback_name or f"{name}:fallback"
        ctx = self.step(fb_name, prefix=fallback_prefix)
        with ctx:
            result = fallback(*args, **kwargs)
            self._extract_telemetry(ctx, result, tokens_from, ttft_from)
        ctx.record.metadata["downgraded_from"] = name
        if failed_attempts is not None:
            ctx.record.metadata["failed_attempts"] = failed_attempts
        return result

    def call(
        self,
        name: str,
        fn: Callable[..., Any],
        *args: Any,
        fallback: Optional[Callable[..., Any]] = None,
        threshold: int = 1,
        fallback_name: Optional[str] = None,
        tokens_from: Optional[Callable[[Any], int]] = None,
        ttft_from: Optional[Callable[[Any], float]] = None,
        prefix: Optional[str] = None,
        fallback_prefix: Optional[str] = None,
        **kwargs: Any,
    ) -> Any:
        """
        Run fn(*args, **kwargs) through a guarded step. fn is never
        retried verbatim. Only once the consecutive-failure streak for
        `name` exceeds `threshold` AND a `fallback` was supplied does a
        failure route to fallback(*args, **kwargs) (its own guarded step)
        instead of propagating.

        fallback receives fn's same args/kwargs -- wrap it in a lambda if
        it needs different ones (e.g. a shorter prompt). Note: call()
        doesn't take per-call cost_fn kwargs (e.g. gpu_type) since those
        would collide with fn's own kwargs -- use guardrail.step()
        directly if you need that level of control.

        tokens_from / ttft_from are how the velocity breakers get their
        numbers from this layer, since the caller never sees the step context
        here. Both are applied to fn's (or the fallback's) return value, e.g.
        tokens_from=lambda r: r.usage.completion_tokens. Supplying ttft_from
        is what upgrades the throughput check from end-to-end to decode-only,
        so it stops confusing a long prompt with a slow endpoint.

        prefix / fallback_prefix turn on prefix-cache drift detection for the
        two steps this may run. They're separate because a downgrade usually
        means a different prompt, and folding both into one value would
        report a cache miss every time a fallback fired -- which says nothing
        about whether your *primary* prefix is drifting. Leave either None to
        skip tracking for that step.
        """
        if fallback is not None and self.should_downgrade(name, threshold):
            # Already over threshold for this name -- don't pay for fn again.
            return self._invoke_fallback(
                name, fallback, fallback_name, args, kwargs,
                tokens_from=tokens_from, ttft_from=ttft_from,
                fallback_prefix=fallback_prefix,
            )

        ctx = self.step(name, prefix=prefix)
        try:
            with ctx:
                result = fn(*args, **kwargs)
                self._extract_telemetry(ctx, result, tokens_from, ttft_from)
        except BudgetExceededError:
            raise  # budget's gone -- don't spend more on a fallback
        except Exception:
            count = self.record_failure(name)
            if fallback is None or not self.should_downgrade(name, threshold) or self.is_capped():
                raise
            return self._invoke_fallback(
                name, fallback, fallback_name, args, kwargs,
                failed_attempts=count, tokens_from=tokens_from, ttft_from=ttft_from,
                fallback_prefix=fallback_prefix,
            )
        else:
            self.reset_failure_streak(name)
            return result

    def guarded(
        self,
        name: str,
        fallback: Optional[Callable[..., Any]] = None,
        threshold: int = 1,
        fallback_name: Optional[str] = None,
        tokens_from: Optional[Callable[[Any], int]] = None,
        ttft_from: Optional[Callable[[Any], float]] = None,
        prefix: Optional[str] = None,
        fallback_prefix: Optional[str] = None,
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Decorator form of call(): @guardrail.guarded("llm_call", fallback=cheaper_fn)"""

        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            @functools.wraps(fn)
            def wrapper(*args: Any, **kwargs: Any) -> Any:
                return self.call(
                    name,
                    fn,
                    *args,
                    fallback=fallback,
                    threshold=threshold,
                    fallback_name=fallback_name,
                    tokens_from=tokens_from,
                    ttft_from=ttft_from,
                    prefix=prefix,
                    fallback_prefix=fallback_prefix,
                    **kwargs,
                )

            return wrapper

        return decorator

    # -- state -----------------------------------------------------------

    def is_capped(self) -> bool:
        return self._report.capped

    def report(self) -> RunReport:
        return self._report


class _StepContext:
    """
    Context manager returned by Guardrail.step().

    Usage note: token count and time-to-first-token aren't known until
    *after* the call runs, so they can't be step() arguments -- set them on
    the context object inside the block and __exit__ picks them up:

        with guardrail.step("llm_call") as ctx:
            response = call_llm(prompt)
            ctx.output_tokens = response.usage.completion_tokens

    If you're streaming, timing the first chunk costs one line and is worth
    it -- it's what lets the guardrail measure decode speed on its own
    instead of averaging it together with prefill:

        with guardrail.step("llm_call") as ctx:
            for i, chunk in enumerate(stream(prompt)):
                if i == 0:
                    ctx.mark_first_token()
                ...
            ctx.output_tokens = n
    """

    def __init__(
        self,
        guardrail: Guardrail,
        name: str,
        cost_kwargs: dict,
        prefix: Optional[str] = None,
    ):
        self._guardrail = guardrail
        self._name = name
        self._cost_kwargs = cost_kwargs
        # Static prompt prefix for this step, if the caller supplied one --
        # compared against the previous call's prefix to catch cache-busting
        # drift. None means prefix tracking is off for this step.
        self._prefix = prefix
        self._start: float = 0.0
        self.record: Optional[StepRecord] = None  # populated in __exit__
        # Set by the caller inside the with-block. Leaving it None just means
        # no throughput data for this step -- the guardrail then falls back to
        # the weaker elapsed-time check.
        self.output_tokens: Optional[int] = None
        # Seconds from step start to the first output token. Set it directly,
        # or call mark_first_token() and let the context do the arithmetic.
        # None means prefill and decode can't be separated for this step.
        self.first_token_seconds: Optional[float] = None

    def add_cost_context(self, **cost_kwargs) -> None:
        """
        Add arguments for the cost function that only become known once the
        call has run -- RunPod's server-side executionTime, say, which is a
        better basis than wall clock because it excludes your network round
        trip. Merged into whatever was passed to step().
        """
        self._cost_kwargs.update(cost_kwargs)

    def mark_first_token(self) -> float:
        """
        Stamp time-to-first-token as "right now."

        Call it when the first streamed chunk arrives. Everything before this
        point is queue, cold start and prefill -- none of which produces
        output tokens -- so splitting there is what lets the guardrail rate
        generation speed on its own.
        """
        self.first_token_seconds = time.monotonic() - self._start
        return self.first_token_seconds

    def __enter__(self):
        self._start = time.monotonic()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        elapsed = time.monotonic() - self._start
        # Record cost/time even if the wrapped code raised, so a failed
        # step still counts against budget -- failed calls aren't free.
        self.record = self._guardrail._record(
            self._name,
            elapsed,
            self._cost_kwargs,
            output_tokens=self.output_tokens,
            first_token_seconds=self.first_token_seconds,
            prefix=self._prefix,
        )
        return False  # never swallow exceptions from the wrapped code
