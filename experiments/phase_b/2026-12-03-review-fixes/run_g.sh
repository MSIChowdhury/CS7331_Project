#!/bin/bash
# Review fixes G1-G3 (STATUS 2026-12-03). GPU alone, core 2 (e2e.py pins), one Docker process at a time. Log: run_g.log.
cd "$(dirname "$0")/../../.."
D=experiments/phase_b/2026-12-03-review-fixes
I=experiments/phase_b/2026-11-22-implicit-conv
RUN="docker run --rm --gpus all --privileged -e LD_PRELOAD=/usr/local/cuda/lib64/libnvrtc.so -e PYTHONPATH=/workspace -v $(pwd):/workspace -w /workspace"
V="production_fp16 fp16_best int8_best fp4_implicit"
log() { echo "$(date -u +%FT%TZ) $*" >> $D/run_g.log; }
own() { docker run --rm -v "$(pwd)":/w bmq:latest chown -R "$(id -u):$(id -g)" /w/$D >/dev/null 2>&1; }
locked() { echo "nvidia-smi -lgc $1,$1 >/dev/null && { $2; }; r=\$?; nvidia-smi -rgc >/dev/null; exit \$r"; }
step() {  # name, done-marker, command
  [ -e "$2" ] && { log "skip $1"; return 0; }
  local s; log "start $1"; $RUN bmq:sparse-int8 bash -c "$3" > $D/log-$1.txt 2>&1; s=$?; own; log "end $1 exit=$s"; return $s
}
step g1-cold $D/g1-cold/summary.json "$(locked 2715 "python $I/e2e.py measure --qat --monitor --frames 100 --seed 2026 --cold 20 --variants $V --output $D/g1-cold")" || exit 1
log "idle 300"; sleep 300
step g2-1500mhz $D/g2-1500mhz/summary.json "$(locked 1500 "python $I/e2e.py measure --qat --monitor --frames 100 --seed 2027 --variants $V --output $D/g2-1500mhz")" || exit 1
mkdir -p $D/g3-dram
for c in pointpillars_kitti second_kitti pointpillars_nuscenes dsvt_kitti; do for v in $V; do
  step g3-$c-$v $D/g3-dram/$c-$v.csv "ncu --profile-from-start off --metrics dram__bytes_read.sum,dram__bytes_write.sum --csv --log-file $D/g3-dram/$c-$v.csv python $D/dram.py --config $c --variant $v --frames 3" || exit 1
done; done
log "all done"
