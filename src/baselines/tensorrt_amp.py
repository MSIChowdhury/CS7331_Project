"""TensorRT Automatic Mixed Precision wrapper placeholder."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class TensorRTAMPConfig:
    onnx_path: Path
    engine_path: Path
    workspace_gb: int = 8
    allow_fp16: bool = True
    allow_fp8: bool = True
    allow_fp4: bool = False


def build_trtexec_command(config: TensorRTAMPConfig) -> list[str]:
    command = [
        "trtexec",
        f"--onnx={config.onnx_path}",
        f"--saveEngine={config.engine_path}",
        f"--memPoolSize=workspace:{config.workspace_gb * 1024}",
    ]
    if config.allow_fp16:
        command.append("--fp16")
    if config.allow_fp8:
        command.append("--fp8")
    if config.allow_fp4:
        command.append("--fp4")
    return command
