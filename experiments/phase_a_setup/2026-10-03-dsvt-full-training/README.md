# Approved DSVT/KITTI training

This is Phase A model preparation, authorized by Sameer on October 3, 2026.
The fixed run trains the existing pinned DSVT-pillar detector for 80 epochs on
all 3,712 official OpenPCDet KITTI training frames. Validation frames are
excluded from training and no validation score selects the final checkpoint.
No Observation E1-E4 result or Phase B transition is claimed.

Recipe: native FP32 with TF32 disabled; seed 7331; Adam one-cycle; 928 optimizer
steps per epoch; microbatch 2 and gradient accumulation 2 (effective batch 4).
The original physical batch 4 exceeded RTX 5080 memory. BatchNorm statistics
therefore differ from that original recipe. Config/source hashes are preserved
in the manifest and checkpoint identity. The final fixed checkpoint still
needs dataset-native held-out accuracy evaluation before study acceptance.

Raw inputs and the generated full augmentation database live under ignored
data/dsvt_training. Local checkpoints live under ignored weights/dsvt_kitti.
The latest and previous completed epochs are retained; a failed partial epoch
is replayed from its last completed boundary. Step CSVs retain each attempt
separately, so duplicated steps after a restart are not mistaken for new work.
Training loss is a diagnostic, never detection AP or study latency.
The first 110 steps provide a 10-warmup/100-measure setup diagnostic using CUDA
events and wall time. Its ResultRow is saved locally and in results/csvs;
it is not a new study figure or an Observation E1-E4.

Preparation (Docker only):

    docker run --rm --entrypoint python -v "$PWD":/workspace -w /workspace bmq:latest \
      -m scripts.prepare_dsvt_training --output experiments/phase_a_setup/2026-10-03-dsvt-full-training

Launch (do not launch a second copy while the named container is running):

    docker run -d --name bmq-dsvt-training --gpus all --shm-size=8g \
      --entrypoint bash -v "$PWD":/workspace -w /workspace bmq:latest -lc \
      'exec python -u -m scripts.train_dsvt_kitti --manifest experiments/phase_a_setup/2026-10-03-dsvt-full-training/data_manifest.json --config experiments/phase_a_setup/2026-10-03-dsvt-full-training/training_config.yaml --output experiments/phase_a_setup/2026-10-03-dsvt-full-training --checkpoints weights/dsvt_kitti > experiments/phase_a_setup/2026-10-03-dsvt-full-training/training.log 2>&1'

Monitor:

    docker exec bmq-dsvt-training tail -n 5 experiments/phase_a_setup/2026-10-03-dsvt-full-training/training.log
    docker exec bmq-dsvt-training cat experiments/phase_a_setup/2026-10-03-dsvt-full-training/progress.json

If a stopped or failed run has a completed checkpoint, use the same launch
arguments with --resume weights/dsvt_kitti/latest.pth and a new container name.
Identity mismatches or partial-epoch checkpoints are rejected. The resume test
verifies the next Adam/one-cycle update against uninterrupted execution.
SIGTERM/SIGINT request a stop after the current epoch and checkpoint; use a
Docker stop timeout long enough for an epoch, rather than its default 10 seconds.

The user approved an additional ~28 reservation hours (about 115 total study
planning hours). The submitted proposal remains unchanged. The 11.168-hour
probe extrapolation is only a planning estimate; live progress reports use
the observed full-training rate and include loading/checkpoint overhead.
Training in a detached container continues after this chat turn ends, but
failures stop the process and are recorded in progress.json; it does not
automatically retrain or advance to Phase B.

The run was launched successfully on October 3 at 21:14 UTC in
bmq-dsvt-training. All 14,848 official input files passed verification; the
generated augmentation database has 14,357 Car, 2,207 Pedestrian and 734 Cyclist
objects before recipe filtering. The first full-data diagnostic reports a
533.840 ms median and 553.321 ms p95 optimizer step, with 6.537 GiB allocated
peak memory and an 11.022-hour initial training-loop extrapolation. These
figures do not establish convergence or accuracy. Live progress and the frozen
first-epoch review record distinguish launch evidence from the final result.

The [first-epoch review](first_epoch_review.json) verifies all 3,712 training
frames exactly once, finite training rows, strict real-model reload and CUDA
optimizer restoration. A frozen first-epoch checkpoint stays local under
weights/dsvt_kitti/checkpoint_epoch_1_review.pth; it is not the final study model.
Epoch 1 took 496.591 seconds (8.28 minutes). Live training continues toward the
fixed epoch-80 checkpoint; native KITTI accuracy remains unmeasured.

## Completed — October 4, 2026

All 80 epochs and 74,240 updates completed at 08:18 UTC (03:18 CDT), with
Docker exit code 0 and no OOM kill. Actual wall time: 11.067678 hours.
Every epoch's source-frame coverage and finite training records were verified;
the final checkpoint hash and strict CUDA model loading passed.

[Completion review](completion_review.json) and
[all completed epoch summaries](completed_epochs.json) preserve the result.
The fixed local artifact is weights/dsvt_kitti/checkpoint_epoch_80.pth.
The final epoch's mean training loss is 0.153915; held-out accuracy is still
unmeasured. Native KITTI validation and baseline integration are the next
Phase A work. No Phase B transition or accuracy claim follows from training.

Full native KITTI FP32 and FP16 validation subsequently completed on October 4.
See [FP16 accuracy](../2026-10-04-dsvt-kitti-fp16-evaluated/accuracy.json) and
[updated readiness](../2026-10-04-dsvt-validated-inventory/README.md).
The fixed checkpoint is now registered for study integration; Phase B remains gated.
