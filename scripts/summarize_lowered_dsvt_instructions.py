"""Summarize a lowered DSVT instruction capture with the unchanged worker (W5, 2026-10-31).

summarize_lowered_instructions.py is pinned by the PointPillars FP4 and SECOND proofs, so it stays
unchanged. Its INT8 pattern was written before any INT8 lowered capture existed and does not admit the
saturating form cuBLAS executes for torch._int_mm on SM120: IMMA.16832.S8.S8.SAT (S8 operands, INT32
accumulator that saturates instead of wrapping). Only that suffix is added; every other tier's pattern,
and every other check, is the worker's. The proof is stamped with this entry point afterwards.
"""
import json
import sys
from pathlib import Path
from scripts import summarize_lowered_instructions as worker
from src.data.kitti_manifest import sha256

INT8 = r"IMMA\.\d+\.S32\.S8\.S8|IMMA\.\d+\.S8\.S8(\.SAT)?"


def main():
    original = worker.PATTERNS
    try:
        worker.PATTERNS = {**original, "int8": INT8}
        worker.main()
    finally:
        worker.PATTERNS = original
    path = Path(sys.argv[sys.argv.index("--root") + 1]) / "proof.json"
    record = json.loads(path.read_text())
    record["implementation_sha256"][str(Path(__file__))] = sha256(Path(__file__))
    record["entry_point"] = "scripts/summarize_lowered_dsvt_instructions.py over the unchanged summarizer"
    record["int8_pattern"] = INT8
    path.write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
