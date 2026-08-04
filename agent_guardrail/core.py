from __future__ import annotations

import functools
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
    it can only stop the *next* step from starting. 
    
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
    ):
        if max_cost_usd is None and max_steps is None:
            raise ValueError("Set at least one of max_cost_usd or max_steps.")
        self.max_cost_usd = max_cost_usd
        self.max_steps = max_steps
        self.cost_fn = cost_fn
        self.on_exceed = on_exceed

        self._report = RunReport()
        self._failure_streak: dict[str, int] = {}

    # -- budget tracking -----------------------------------------------

    def step(self, name: str, **cost_kwargs):
        return _StepContext(self, name, cost_kwargs)

    def _record(self, name: str, elapsed: float, cost_kwargs: dict) -> StepRecord:
        cost = self.cost_fn(elapsed, **cost_kwargs)
        record = StepRecord(name=name, elapsed_seconds=elapsed, cost_usd=cost)
        self._report.records.append(record)
        self._report.total_cost_usd += cost
        self._check_limits(name)
        return record

    # this function will check if limits have been exceeded 
    def _check_limits(self, last_step_name: str) -> None:
        over_cost = self.max_cost_usd is not None and self._report.total_cost_usd >= self.max_cost_usd
        over_steps = self.max_steps is not None and self._report.total_steps >= self.max_steps

        if not (over_cost or over_steps):
            return

        reason = (
            f"cost ${self._report.total_cost_usd:.4f} >= cap ${self.max_cost_usd}"
            if over_cost
            else f"steps {self._report.total_steps} >= cap {self.max_steps}"
        )
        self._report.capped = True
        self._report.cap_reason = reason

        if self.on_exceed == "raise":
            raise BudgetExceededError(
                f"Guardrail tripped after '{last_step_name}': {reason}",
                self._report,
            )
        # on_exceed == "degrade": caller is expected to check guardrail.is_capped()
        # after each step and break out of their own loop.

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

    def _invoke_fallback(
        self,
        name: str,
        fallback: Callable[..., Any],
        fallback_name: Optional[str],
        args: tuple,
        kwargs: dict,
        failed_attempts: Optional[int] = None,
    ) -> Any:
        fb_name = fallback_name or f"{name}:fallback"
        ctx = self.step(fb_name)
        with ctx:
            result = fallback(*args, **kwargs)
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
        """
        if fallback is not None and self.should_downgrade(name, threshold):
            # Already over threshold for this name -- don't pay for fn again.
            return self._invoke_fallback(name, fallback, fallback_name, args, kwargs)

        ctx = self.step(name)
        try:
            with ctx:
                result = fn(*args, **kwargs)
        except BudgetExceededError:
            raise  # budget's gone -- don't spend more on a fallback
        except Exception:
            count = self.record_failure(name)
            if fallback is None or not self.should_downgrade(name, threshold) or self.is_capped():
                raise
            return self._invoke_fallback(
                name, fallback, fallback_name, args, kwargs, failed_attempts=count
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
    def __init__(self, guardrail: Guardrail, name: str, cost_kwargs: dict):
        self._guardrail = guardrail
        self._name = name
        self._cost_kwargs = cost_kwargs
        self._start: float = 0.0
        self.record: Optional[StepRecord] = None  # populated in __exit__

    def __enter__(self):
        self._start = time.monotonic()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        elapsed = time.monotonic() - self._start
        # Record cost/time even if the wrapped code raised, so a failed
        # step still counts against budget -- failed calls aren't free.
        self.record = self._guardrail._record(self._name, elapsed, self._cost_kwargs)
        return False  # never swallow exceptions from the wrapped code
