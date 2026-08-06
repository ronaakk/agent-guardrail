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
        max_step_time_multiplier: Optional[float] = None,
        min_output_tokens: int = 20,
        min_step_seconds: float = 0.25,
    ):
        if (
            max_cost_usd is None
            and max_steps is None
            and min_throughput_ratio is None
            and max_step_time_multiplier is None
        ):
            raise ValueError(
                "Set at least one of max_cost_usd, max_steps, min_throughput_ratio, "
                "or max_step_time_multiplier."
            )
        self.max_cost_usd = max_cost_usd
        self.max_steps = max_steps
        # the cost function
        self.cost_fn = cost_fn
        self.on_exceed = on_exceed

        # Throughput circuit breaker: trip when a step's output tokens/second
        # drops BELOW this fraction of that same step's own historical rate.
        # e.g. 0.3 == "bail if this step is running at under 30% of normal."
        # None disables the check entirely.
        self.min_throughput_ratio = min_throughput_ratio
        # Fallback breaker for steps with no token count (tool calls, DB reads):
        # trip when elapsed time exceeds this multiple of the step's own average.
        # Weaker signal than throughput - see _check_step_time. None disables.
        self.max_step_time_multiplier = max_step_time_multiplier
        # Noise floor for the throughput check: below this many output tokens,
        # tokens/second is statistical noise, so the check is skipped.
        self.min_output_tokens = min_output_tokens
        # Noise floor for the elapsed-time fallback: a 0.001s -> 0.01s jump is a
        # "real" 10x by ratio but meaningless in absolute terms.
        self.min_step_seconds = min_step_seconds

        self._report = RunReport()
        self._failure_streak: dict[str, int] = {}
        # Per-step-name history of observed tokens/second, used as the
        # self-calibrating baseline for the throughput breaker. Keyed by step
        # name so a slow node type is never compared against a fast one.
        self._tps_history: dict[str, list[float]] = {}
        # Same idea for the elapsed-time fallback breaker.
        self._step_time_history: dict[str, list[float]] = {}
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
        prefix: Optional[str] = None,
    ) -> StepRecord:
        cost = self.cost_fn(elapsed, **cost_kwargs)
        record = StepRecord(name=name, elapsed_seconds=elapsed, cost_usd=cost)
        if output_tokens is not None:
            record.metadata["output_tokens"] = output_tokens
            if elapsed > 0:
                record.metadata["tokens_per_second"] = output_tokens / elapsed
        if prefix is not None:
            self._check_prefix_cache(name, prefix, record)
        self._report.records.append(record)
        self._report.total_cost_usd += cost
        self._check_limits(name)
        return record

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
        tps = record.metadata.get("tokens_per_second")
        if tps is not None:
            self._tps_history.setdefault(name, []).append(tps)

    def _check_velocity(self, name: str) -> Optional[str]:
        """
        Dispatches to the throughput check when the caller supplied a token
        count for this step, and to the weaker elapsed-time check when they
        didn't -- non-LLM tool calls have no tokens to normalize by.

        Returns a human-readable reason string if the breaker tripped, else None.
        """
        if self._report.records[-1].metadata.get("tokens_per_second") is not None:
            return self._check_throughput(name)
        return self._check_step_time(name)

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
        """
        if self.min_throughput_ratio is None:
            return None
        current = self._report.records[-1]
        if current.metadata.get("output_tokens", 0) < self.min_output_tokens:
            return None  # too few tokens for tokens/second to mean anything
        prior = self._tps_history.get(name, [])
        if not prior:
            return None  # first tokened call for this name -- establishes the baseline
        baseline = sum(prior) / len(prior)
        if baseline <= 0:
            return None
        tps = current.metadata["tokens_per_second"]
        ratio = tps / baseline
        if ratio >= self.min_throughput_ratio:
            return None
        return (
            f"step '{name}' generated {current.metadata['output_tokens']} tokens at "
            f"{tps:.1f} tok/s, {ratio:.0%} of its own {baseline:.1f} tok/s average over "
            f"{len(prior)} prior call(s) (floor {self.min_throughput_ratio:.0%})"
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
    def _extract_tokens(ctx: "_StepContext", tokens_from: Optional[Callable[[Any], int]], result: Any) -> None:
        """
        Best-effort token extraction. Deliberately swallows extractor errors:
        a malformed extractor must never be misread as a failure of the call
        it was measuring (which would record a bogus failure streak and could
        trigger a fallback over what is really a telemetry bug).
        """
        if tokens_from is None:
            return
        try:
            ctx.output_tokens = tokens_from(result)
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
    ) -> Any:
        fb_name = fallback_name or f"{name}:fallback"
        ctx = self.step(fb_name)
        with ctx:
            result = fallback(*args, **kwargs)
            self._extract_tokens(ctx, tokens_from, result)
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

        tokens_from is how the throughput breaker gets its token count from
        this layer, since the caller never sees the step context here. It's
        applied to fn's (or the fallback's) return value, e.g.
        tokens_from=lambda r: r.usage.completion_tokens.
        """
        if fallback is not None and self.should_downgrade(name, threshold):
            # Already over threshold for this name -- don't pay for fn again.
            return self._invoke_fallback(
                name, fallback, fallback_name, args, kwargs, tokens_from=tokens_from
            )

        ctx = self.step(name)
        try:
            with ctx:
                result = fn(*args, **kwargs)
                self._extract_tokens(ctx, tokens_from, result)
        except BudgetExceededError:
            raise  # budget's gone -- don't spend more on a fallback
        except Exception:
            count = self.record_failure(name)
            if fallback is None or not self.should_downgrade(name, threshold) or self.is_capped():
                raise
            return self._invoke_fallback(
                name, fallback, fallback_name, args, kwargs,
                failed_attempts=count, tokens_from=tokens_from,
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

    Usage note: output token count isn't known until *after* the call
    returns, so it can't be a step() argument -- set it on the context
    object inside the block and __exit__ picks it up:

        with guardrail.step("llm_call") as ctx:
            response = call_llm(prompt)
            ctx.output_tokens = response.usage.completion_tokens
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
            prefix=self._prefix,
        )
        return False  # never swallow exceptions from the wrapped code
