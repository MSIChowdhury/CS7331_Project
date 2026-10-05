"""Cross-check saved per-frame summaries against every raw timing sample."""
from collections import defaultdict
import math
import statistics

from src.pipeline.pilot_results import percentile


def validate_shard_samples(rows, samples):
    grouped = defaultdict(list)
    for sample in samples:
        key = (sample["frame_id"], sample["precision"], sample["measurement"], sample["stage"])
        grouped[key].append(sample)
    expected = [(r["frame_id"], r["backbone_precision"], r["measurement"], r["stage"]) for r in rows]
    if len(expected) != len(set(expected)) or set(expected) != set(grouped):
        raise ValueError("Raw timing samples do not match shard result identities")
    for row, key in zip(rows, expected):
        values = grouped[key]
        if len(values) != 100 or {int(v["repeat"]) for v in values} != set(range(100)):
            raise ValueError("Every measured condition requires exactly 100 unique raw repeats")
        wall = [float(v["wall_ms"]) for v in values]
        cuda = [float(v["cuda_ms"]) for v in values]
        if any(not math.isfinite(v) or v < 0 for v in wall + cuda) or any(v <= 0 for v in wall):
            raise ValueError("Raw timing samples must be finite and nonnegative")
        calculations = {
            "latency_median_ms": statistics.median(wall),
            "latency_p95_ms": percentile(wall, .95),
            "cuda_median_ms": statistics.median(cuda),
            "cuda_p95_ms": percentile(cuda, .95),
        }
        for field, expected_value in calculations.items():
            actual = float(row[field])
            if not math.isfinite(actual) or not math.isclose(actual, expected_value, rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError("Saved timing summary disagrees with raw samples: " + field)
    return {"status": "passed", "conditions": len(rows), "raw_samples": len(samples),
            "statistics": "per-condition raw median and p95 recomputed; no pooling across frames"}
