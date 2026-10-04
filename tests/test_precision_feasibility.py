"""Prevent successful Q/DQ builds from being mislabeled as native arithmetic."""
from scripts.check_low_precision_feasibility import weighted_kernel_evidence


def test_fp4_conversion_does_not_make_half_convolution_native():
    details = {"Layers": [
        {"Name": "fp4_conversion", "LayerType": "kgen",
         "Inputs": [{"Format/Datatype": "FP4"}], "TacticName": "cast_fp4_to_half"},
        {"Name": "conv", "LayerType": "CaskConvolution",
         "Inputs": [{"Format/Datatype": "Half"}, {"Format/Datatype": "Half"}],
         "TacticName": "sm80_xmma_fprop_f16f16"},
    ]}
    evidence = weighted_kernel_evidence(details, "fp4")
    assert evidence["weighted_kernel_count"] == 1
    assert evidence["requested_type_weighted_input_count"] == 0
    assert evidence["kernels"][0]["input_formats"] == ["half", "half"]


def test_fp8_weighted_coverage_preserves_half_fallback():
    evidence = weighted_kernel_evidence({"Layers": [
        {"Name": "native_conv", "LayerType": "correlation",
         "Inputs": [{"Format/Datatype": "FP8"}]},
        {"Name": "fallback_conv", "LayerType": "CaskConvolution",
         "Inputs": [{"Format/Datatype": "Half"}]},
    ]}, "fp8")
    assert evidence["weighted_kernel_count"] == 2
    assert evidence["requested_type_weighted_input_count"] == 1
    assert not evidence["kernels"][1]["requested_type_input"]


def test_uninspectable_kernel_never_proves_native_execution():
    evidence = weighted_kernel_evidence({"Layers": [
        {"Name": "opaque", "LayerType": "gemm", "TacticName": "fp4_in_name_only"}
    ]}, "fp4")
    assert evidence["weighted_kernel_count"] == 1
    assert evidence["requested_type_weighted_input_count"] == 0
