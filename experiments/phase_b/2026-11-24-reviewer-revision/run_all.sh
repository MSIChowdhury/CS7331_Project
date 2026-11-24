#!/bin/bash
# Reviewer-revision measurements (registered in STATUS 2026-11-24), run sequentially on an otherwise idle GPU.
# Each step is skipped if its output exists, so the script can be resumed. Log: run_all.log
cd "$(dirname "$0")/../../.."
D=experiments/phase_b/2026-11-24-reviewer-revision
I=experiments/phase_b/2026-11-22-implicit-conv
RUN="docker run --rm --gpus all -e LD_PRELOAD=/usr/local/cuda/lib64/libnvrtc.so -e PYTHONPATH=/workspace -v $(pwd):/workspace -w /workspace"
log() { echo "$(date -u +%FT%TZ) $*" >> $D/run_all.log; }
own() { docker run --rm -v "$(pwd)":/w bmq:latest chown -R "$(id -u):$(id -g)" /w/$D /w/$I >/dev/null 2>&1; }
step() {  # name, done-marker, command
  [ -e "$2" ] && { log "skip $1"; return 0; }
  log "start $1"; $RUN bmq:sparse-int8 bash -c "$3" > $D/log-$1.txt 2>&1; s=$?; own; log "end $1 exit=$s"; return $s
}
idle() { log "idle $1 s"; sleep "$1"; }

# R1: three independent sessions, fine-tuned weights, monitored
for s in 1 2 3; do
  step session$s $D/session$s/summary.json \
    "python $I/e2e.py measure --qat --monitor --frames 100 --seed $((s * 101)) --output $D/session$s" || exit 1
  [ $s -lt 3 ] && idle 900
done
idle 300
# R2: in-pipeline attribution
step attribution $D/attribution/summary.json \
  "python $I/e2e.py measure --qat --monitor --roundtrip --frames 50 --seed 404 --output $D/attribution" || exit 1
# R3: kernel ablation
step kernels $D/kernels/kernel_ablation.json "python $D/kernel_ablation.py --output $D/kernels" || exit 1
# R4: DRAM traffic per variant (Nsight Compute)
mkdir -p $D/traffic
for i in 0 7 12 19; do
  for v in pc_chain pc_plus_fp32 pc_fp32_pack pc_fp32 explicit_fp32 explicit_fp16 cudnn_fp16 trt_fp16_hwc8; do
    f=$D/traffic/shape$i-$v.csv
    [ -s $f ] && continue
    docker run --rm --gpus all --cap-add SYS_ADMIN --cap-add PERFMON -e LD_PRELOAD=/usr/local/cuda/lib64/libnvrtc.so \
      -e PYTHONPATH=/workspace -v "$(pwd)":/workspace -w /workspace bmq:sparse-int8 \
      ncu --profile-from-start off --csv --metrics dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum \
      python $D/kernel_ablation.py --traffic $v --shape $i > $f 2> $D/traffic/shape$i-$v.err
  done
done
own; log "traffic done"
# R5: FP16-input packer, 3 runs
for r in 1 2 3; do step p16-run$r $D/p16-run$r.json "python $D/p16.py sweep --output $D/p16-run$r.json" || exit 1; done
# R6: fused-GEMM model, 3 runs
for r in 1 2 3; do step m2-run$r $D/m2-run$r.json "python $D/m2.py sweep --seed $((7331 + r)) --output $D/m2-run$r.json" || exit 1; done
log "all done"
