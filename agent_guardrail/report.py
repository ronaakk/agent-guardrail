from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class StepRecord:
    name: str
    elapsed_seconds: float
    cost_usd: float
    metadata: dict = field(default_factory=dict)


@dataclass
class RunReport:
    records: list[StepRecord] = field(default_factory=list)
    total_cost_usd: float = 0.0
    capped: bool = False
    cap_reason: str | None = None

    @property
    def total_steps(self) -> int:
        return len(self.records)

    @property
    def downgrades(self) -> list[StepRecord]:
        """Steps that ran as a fallback after a failure-streak downgrade (see Guardrail.call)."""
        return [r for r in self.records if "downgraded_from" in r.metadata]

    @property
    def velocity_trips(self) -> list[StepRecord]:
        """Steps that tripped the throughput / step-time circuit breaker."""
        return [r for r in self.records if "velocity_tripped" in r.metadata]

    @property
    def prefix_cache_misses(self) -> list[StepRecord]:
        """Steps whose prompt prefix changed since the last call under the same
        step name -- a likely vLLM Automatic-Prefix-Cache miss."""
        return [r for r in self.records if r.metadata.get("prefix_changed")]

    def summary(self) -> str:
        header = f"{'STEP':<24}{'TIME(s)':>10}{'COST($)':>12}"
        lines = [header, "-" * len(header)]
        for r in self.records:
            lines.append(f"{r.name:<24}{r.elapsed_seconds:>10.2f}{r.cost_usd:>12.5f}")
            if "downgraded_from" in r.metadata:
                note = f"  ↳ downgraded from '{r.metadata['downgraded_from']}'"
                if "failed_attempts" in r.metadata:
                    note += f" after {r.metadata['failed_attempts']} failed attempt(s)"
                lines.append(note)
            if "tokens_per_second" in r.metadata:
                note = (
                    f"  {r.metadata['tokens_per_second']:.1f} tok/s "
                    f"({r.metadata['output_tokens']} tokens)"
                )
                # When prefill was separated out, show the decode rate too --
                # that's the number the breaker actually judged, and it can be
                # far higher than the end-to-end rate on a long prompt.
                if r.metadata.get("throughput_basis") in ("decode", "grace"):
                    note += (
                        f", {r.metadata['generation_tokens_per_second']:.1f} tok/s generating"
                    )
                if "time_to_first_token" in r.metadata:
                    note += f", {r.metadata['time_to_first_token']:.2f}s to first token"
                lines.append(note)
            elif "time_to_first_token" in r.metadata:
                lines.append(f"  {r.metadata['time_to_first_token']:.2f}s to first token")
            if r.metadata.get("prefix_changed"):
                lines.append(
                    f"  ⚠ prefix changed since last '{r.name}' call -- expect a cache miss"
                )
            if "velocity_tripped" in r.metadata:
                lines.append(f"  ⚠ {r.metadata['velocity_tripped']}")
        lines.append("-" * len(header))
        lines.append(f"{'TOTAL':<24}{'':>10}{self.total_cost_usd:>12.5f}")
        if self.capped:
            lines.append(f"\n⚠ CAPPED — {self.cap_reason}")
        return "\n".join(lines)
