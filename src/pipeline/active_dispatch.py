"""Top-level active dispatcher (W6, 2026-10-31).

Composition, outermost first: native DSVT FP16/BF16 cells run on the explicit-projection path
(native_dsvt.py); lowered cells run on the operand-first glue (fast_lowering.py); DSVT runs on the fixed-order
encoder (fixed_order_dsvt.py); detections compare order-free (order_free_harness.py); then the earlier
registered-family dispatch chain. Each layer refuses evidence that was not produced on it.
"""
from src.pipeline import fast_lowering, native_dsvt
from src.pipeline.study_backends import verify_record


def native_dsvt_cell(spec, precision, evidence):
    return spec["pipeline"] == "dsvt" and precision in ("fp16", "bf16") and evidence.get("family") is None


def study_harness_from_spec(spec, precision, root, evidence):
    native = native_dsvt_cell(spec, precision, evidence)
    if native:
        record, _ = verify_record(evidence["source"], evidence["source_sha256"])
        if record.get("dsvt_native_attention") != native_dsvt.ATTENTION:
            raise ValueError("Native DSVT evidence was not produced on the explicit-projection path")
        native_dsvt.install()
    harness = fast_lowering.study_harness_from_spec(spec, precision, root, evidence)
    if native:
        harness.wrapper.report["dsvt_native_attention"] = native_dsvt.ATTENTION
    return harness
