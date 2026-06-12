"""Random precision assignment baseline."""

from __future__ import annotations

import random

from src.common import PRECISIONS
from src.precision.assignment import PrecisionAssignment


def random_assignment(
    layer_names: list[str],
    precisions: tuple[str, ...] = PRECISIONS,
    seed: int | None = None,
) -> PrecisionAssignment:
    rng = random.Random(seed)
    return PrecisionAssignment({layer: rng.choice(precisions) for layer in layer_names})
