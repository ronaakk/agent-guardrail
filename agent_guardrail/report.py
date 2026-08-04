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
        lines.append("-" * len(header))
        lines.append(f"{'TOTAL':<24}{'':>10}{self.total_cost_usd:>12.5f}")
        if self.capped:
            lines.append(f"\n⚠ CAPPED — {self.cap_reason}")
        return "\n".join(lines)
