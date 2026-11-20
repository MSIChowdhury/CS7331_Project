"""Phase B shards on the F3 glue (STATUS 2026-11-21): scripts/run_active_study.py unchanged, with
src/pipeline/fused_lowering.configure_f3 installed on each lowered cell harness it builds (FP4 cell: F3 packer +
fused epilogue; matched FP16*: one-pass FP16 gather + fused epilogue). Detections are bitwise identical to the pinned
glue (experiments/phase_b/2026-11-20-fused-e2e-f3/check). Same arguments as run_active_study; run.json is stamped.
"""
import json
from pathlib import Path
import sys
from scripts import run_active_study as active
from src.data.kitti_manifest import sha256
from src.pipeline import fused_lowering

SOURCES = ("scripts/run_f3_study.py", "src/pipeline/fused_lowering.py", "src/pipeline/native/nvfp4_gather.cu",
           "src/pipeline/native/nvfp4_gather.cpp")
USED = []
_build = active.study_harness_from_spec


def harness(spec, precision, root, evidence):
    built = _build(spec, precision, root, evidence)
    USED.append(fused_lowering.configure_f3(precision))  # raises unless the cell runs on lowered glue
    return built


def main():
    active.study_harness_from_spec = harness
    result = active.main()
    output = Path(sys.argv[sys.argv.index("--output") + 1]) / "run.json" if "--output" in sys.argv else None
    if output is not None and output.exists():
        record = json.loads(output.read_text())
        if not USED:
            raise RuntimeError("No harness was built on the F3 glue")
        record["glue"] = "f3"
        record["f3_glue"] = [list(u) for u in USED]
        record.setdefault("implementation_sha256", {}).update({p: sha256(Path(p)) for p in SOURCES})
        output.write_text(json.dumps(record, indent=2) + "\n")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
