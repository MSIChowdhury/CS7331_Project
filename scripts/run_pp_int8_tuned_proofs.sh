#!/usr/bin/env bash
# Nsight instruction proofs for the tuned PointPillars INT8 setups (re-registration 2026-11-22): the same ncu capture
# and summarize commands as experiments/phase_a_setup/2026-10-05-pp-gemm-instructions/run.json, new setup paths.
set -u
A=experiments/phase_a_setup; P=$A/2026-11-22-pp-gemm-tuned-instructions
mkdir -p $P
for d in kitti nuscenes; do for t in fp16 int8; do
  S=$A/2026-11-22-pp-$d-gemm-int8-tuned/setup.json; R=$P/${d}_$t
  mkdir -p $R/cache
  docker run --gpus all --rm --cap-add SYS_ADMIN --cap-add PERFMON -e PYTHONPATH=/workspace --shm-size 8g \
    -v "$(pwd)":/workspace -w /workspace bmq:latest bash -c "
    ncu --profile-from-start off --nvtx --nvtx-include 'regex:bmq_pointpillars_.*/' --kernel-name-base function \
      --kernel-name 'regex:(conv_kernel|gemm|xmma|Kernel2)' --section InstructionStats --target-processes all \
      -o $R/cache/native_$t python -m scripts.capture_pointpillars_gemm_backend --setup $S --precision $t \
      --output $R/capture > $R/capture.log 2>&1 &&
    python -m scripts.summarize_pointpillars_gemm_instructions --root $R --setup $S > $R/summary.log 2>&1; s=\$?
    chown -R 1000:1000 $P; exit \$s"
  echo "$(date -u +%FT%TZ) proof $d $t exit=$?" | tee -a $P/driver.log
done; done
