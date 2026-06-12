"""Apply and restore per-layer precision settings."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator

from src.common import PRECISIONS


@dataclass(slots=True)
class PrecisionHandle:
    model: object
    layer_name: str
    precision: str
    original_state: dict
    original_precision: str | None

    def restore(self) -> None:
        module = resolve_module(self.model, self.layer_name)
        if hasattr(module, "load_state_dict"):
            module.load_state_dict(self.original_state)
        if self.original_precision is None:
            if hasattr(module, "_apollo_precision"):
                delattr(module, "_apollo_precision")
        else:
            setattr(module, "_apollo_precision", self.original_precision)


def set_layer_precision(
    model: object,
    layer_name: str,
    precision: str,
    *,
    simulate: bool = True,
) -> PrecisionHandle:
    """Set one layer precision and return a handle that can restore it."""
    if precision not in PRECISIONS:
        raise ValueError(f"Unsupported precision: {precision}")
    module = resolve_module(model, layer_name)
    if not hasattr(module, "state_dict"):
        raise TypeError(f"Layer {layer_name} does not expose state_dict()")

    original_state = {
        key: value.detach().clone() if hasattr(value, "detach") else value
        for key, value in module.state_dict().items()
    }
    original_precision = getattr(module, "_apollo_precision", None)
    setattr(module, "_apollo_precision", precision)
    if not simulate:
        _cast_module_parameters(module, precision)
    return PrecisionHandle(model, layer_name, precision, original_state, original_precision)


@contextmanager
def precision_context(
    model: object,
    layer_name: str,
    precision: str,
    *,
    simulate: bool = True,
) -> Iterator[PrecisionHandle]:
    handle = set_layer_precision(model, layer_name, precision, simulate=simulate)
    try:
        yield handle
    finally:
        handle.restore()


def resolve_module(model: object, layer_name: str) -> object:
    current = model
    for part in layer_name.split("."):
        if not part:
            continue
        if part.isdigit() and hasattr(current, "__getitem__"):
            current = current[int(part)]
        elif hasattr(current, part):
            current = getattr(current, part)
        elif hasattr(current, "_modules") and part in current._modules:
            current = current._modules[part]
        else:
            raise KeyError(f"Could not resolve layer '{layer_name}' at '{part}'")
    return current


def _cast_module_parameters(module: object, precision: str) -> None:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("torch is required for real precision casting") from exc

    dtype_by_precision = {
        "fp16": torch.float16,
        "fp8": getattr(torch, "float8_e4m3fn", None),
        "fp4": getattr(torch, "float4_e2m1fn", None),
    }
    dtype = dtype_by_precision.get(precision)
    if dtype is None:
        raise RuntimeError(f"{precision} dtype is unavailable in this PyTorch build")
    for parameter in getattr(module, "parameters", lambda: [])():
        parameter.data = parameter.data.to(dtype=dtype)
