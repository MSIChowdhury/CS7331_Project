"""Sequential APOLLO tuner loop scaffold."""

from __future__ import annotations

from dataclasses import dataclass, field

from src.apollo.constraints import ConstraintBudget, ConstraintReport, check_constraints


@dataclass(slots=True)
class TuningObservation:
    layer_name: str
    precision: str
    metrics: dict[str, float]
    accepted: bool


@dataclass(slots=True)
class TuningState:
    baseline_metrics: dict[str, float]
    current_metrics: dict[str, float]
    budget: ConstraintBudget = field(default_factory=ConstraintBudget)
    history: list[TuningObservation] = field(default_factory=list)


class ApolloTuner:
    """Minimal stateful tuner shell used by future APOLLO policy code."""

    def __init__(self, state: TuningState):
        self.state = state

    def observe(self, layer_name: str, precision: str, metrics: dict[str, float]) -> ConstraintReport:
        report = check_constraints(self.state.baseline_metrics, metrics, self.state.budget)
        accepted = report.passed
        if accepted:
            self.state.current_metrics = metrics
        self.state.history.append(
            TuningObservation(
                layer_name=layer_name,
                precision=precision,
                metrics=metrics,
                accepted=accepted,
            )
        )
        return report
