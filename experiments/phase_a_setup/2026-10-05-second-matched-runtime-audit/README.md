# SECOND matched deployment audit

Both compared tiers pass runtime geometry, finite prediction and normalization checks on the first three frozen calibration identities: 000095, 000131 and 000142. They retain the same checkpoint, logical topology, stride/padding/dilation, submanifold settings and sparse MaskImplicitGemm algorithm family. INT8 zero-pads the three channel-ineligible sparse operators; FP16 uses the original channel counts. This required extra work stays inside the deployed forward call.

The audit records twelve sparse native inputs/outputs and two GEMM deconvolution boundaries per frame/tier, exact FP32 sparse checkpoint normalization, both native weight dtypes and channel geometry, and the two non-overlapping deconvolution matrix shapes. Frozen engine inspection separately maps the twelve dense weighted operators. Diagnostic hooks are removed in finally and cleanup is verified.

The runtime is RTX 5080 capability 12.0, Torch 2.7.1+cu128, TensorRT 10.9.0.34, spconv 2.3.8, audited CUDA 12.8 NVRTC preload, one CPU thread and TF32 disabled. These are backend prerequisite checks, not a performance benchmark. JIT compilation and audit duration are not detector latency.

[Runtime audit](audit.json) and [preserved INT8 evidence recheck](int8_recheck.json) retain source/artifact hashes. The latter re-runs the existing INT8 verifier against its frozen setup, calibration tensors, all 26 instruction mappings, numerical checks, full accuracy and production-stage checks. Original historical records are preserved.

Reproduce:

    python -m scripts.audit_second_matched_family \
      --setup experiments/phase_a_setup/2026-10-05-second-gemm-native-int8/setup.json \
      --output NEW_RUNTIME_DIR
