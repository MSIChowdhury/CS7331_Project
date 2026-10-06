# Matched SECOND FP16 instruction evidence

The actual SecondMatchedGemmBackend baseline executes FP16 matrix arithmetic at all 26 weighted backbone operators on frozen training frame 000095 after ten untouched production warmups. PC-correlated Nsight Compute counters prove execution; static SASS, parameter dtypes and FP32 boundary outputs are not substituted for arithmetic evidence.

| Component | Weighted operators | Observed matrix accumulator |
|---|---:|---|
| Sparse convolutions | 12 | First convolution FP32; remaining 11 FP16 |
| TensorRT dense convolutions | 12 | FP16 |
| Non-overlapping deconvolution GEMMs | 2 | FP32 |
| Total | 26 | 23 FP16, 3 FP32 |

These are matrix accumulator types for this captured shape. The sparse default fp32_accum=None permits tactic-dependent selection; the evidence does not establish every validation/sweep shape or the precision of every epilogue intermediate. Native FP16 operands with an FP32 accumulator are still FP16 weighted arithmetic. No production setting or already evaluated baseline was changed.

The sparse capture adds only diagnostic NVTX labels after warmup. All hooks are removed in finally and cleanup is verified. Dense and deconvolution labels already exist in deployment. Profiler overhead is excluded from any future performance windows; production casts, padding, quantization, layout, scales, bias and synchronization remain included. No latency or energy result is claimed.

Artifacts: [proof](proof.json), [production capture](capture/capture.json), [filtered executed instructions](native_instructions.txt), [120-test regression run](tests.txt). The raw Nsight report remains in ignored cache and its SHA256 is recorded.

Reproduce in bmq:sparse-int8 with GPU access, SYS_ADMIN, seccomp=unconfined and repository mounted at /workspace:

    ncu --profile-from-start off --nvtx --nvtx-include "regex:bmq_second_.*/" \
      --kernel-name-base function --kernel-name "regex:(conv_kernel|gemm|xmma|Kernel2)" \
      --section InstructionStats --target-processes all -o NEW_ROOT/cache/native_fp16 \
      python -m scripts.capture_second_matched_fp16 \
      --setup experiments/phase_a_setup/2026-10-05-second-gemm-native-int8/setup.json \
      --output NEW_ROOT/capture

    python -m scripts.summarize_second_fp16_instructions --root NEW_ROOT \
      --setup experiments/phase_a_setup/2026-10-05-second-gemm-native-int8/setup.json

The native counter reader is the installed Nsight Compute report API. It rejects unexecuted matrix sites and unknown/BF16/TF32/integer instruction variants rather than deriving arithmetic from the output dtype. See NVIDIA's [CUDA 12.8 instruction reference](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-binary-utilities/index.html#instruction-set-reference).
