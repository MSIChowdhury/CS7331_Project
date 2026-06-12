"""Mixed-precision assignment serialization and application."""

from __future__ import annotations

import json
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from src.common import PRECISIONS
from src.precision.apply import precision_context


@dataclass(frozen=True, slots=True)
class PrecisionAssignment:
    assignments: dict[str, str]

    def validate(self) -> None:
        bad = {layer: precision for layer, precision in self.assignments.items() if precision not in PRECISIONS}
        if bad:
            raise ValueError(f"Unsupported precision assignments: {bad}")

    def save(self, path: str | Path) -> None:
        self.validate()
        with Path(path).open("w", encoding="utf-8") as handle:
            json.dump(self.assignments, handle, indent=2, sort_keys=True)

    @classmethod
    def load(cls, path: str | Path) -> "PrecisionAssignment":
        with Path(path).open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        assignment = cls({str(key): str(value) for key, value in payload.items()})
        assignment.validate()
        return assignment


@contextmanager
def apply_assignment(
    model: object,
    assignment: PrecisionAssignment,
    *,
    simulate: bool = True,
) -> Iterator[PrecisionAssignment]:
    assignment.validate()
    with ExitStack() as stack:
        for layer_name, precision in assignment.assignments.items():
            stack.enter_context(precision_context(model, layer_name, precision, simulate=simulate))
        yield assignment
