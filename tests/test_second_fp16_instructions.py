"""Protect native arithmetic claims against static-only and wrong-format evidence."""
import pytest
from scripts.summarize_second_fp16_instructions import fp16_matrix_sites


def test_matrix_accumulator_is_separate_from_boundary_dtype():
    rows = fp16_matrix_sites([
        ("HMMA.1688.F16 R0, R4, R8, R0;", 64),
        ("HMMA.16816.F32 R0, R4, R8, R0;", 128),
        ("FFMA R0, R4, R8, R0;", 1000),
    ])
    assert [row["matrix_accumulator_precision"] for row in rows] == ["FP16", "FP32"]


@pytest.mark.parametrize("opcode", [
    "HMMA.16816.F32.BF16", "HMMA.1688.F32.TF32", "IMMA.16816.S8.S8",
    "QMMA.16832.F32.E4M3.E4M3", "OMMA.16832.F32", "HMMA.999.F32",
])
def test_other_formats_or_unknown_variants_do_not_pass(opcode):
    with pytest.raises(ValueError, match="accepted FP16"):
        fp16_matrix_sites([(opcode + " R0, R4, R8, R0;", 64)])


@pytest.mark.parametrize("sites", [
    [], [("HMMA.16816.F32 R0, R4, R8, R0;", 0)], [("FFMA R0, R4, R8, R0;", 64)],
])
def test_static_or_unrelated_evidence_does_not_pass(sites):
    with pytest.raises(ValueError, match="Executed matrix"):
        fp16_matrix_sites(sites)


def test_negative_execution_counter_is_rejected():
    with pytest.raises(ValueError, match="Invalid"):
        fp16_matrix_sites([("HMMA.16816.F32 R0, R4, R8, R0;", -1)])
