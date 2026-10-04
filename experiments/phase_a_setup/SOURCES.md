# Phase A model and dataset availability — checked 2026-09-29; DSVT updated 2026-10-03

Setup findings only. Revision: SECOND/KITTI now replaces CenterPoint/KITTI; four configurations remain.

| Configuration | Config / checkpoint | Execution |
|---|---|---|
| PointPillars / KITTI | Pinned config and existing official checkpoint, hash verified | Native FP32 frame passed, 17 detections |
| PointPillars / nuScenes | Pinned cbgs_pp_multihead.yaml; downloaded official checkpoint, strict state load passed | Dataset absent |
| SECOND / KITTI | Pinned official config/checkpoint, complete weight coverage verified | Three native FP32 real-frame smoke checks passed |
| DSVT / KITTI | Pinned official LION DSVT-pillar config; trained checkpoint unresolved | Architecture construction passed; no trained inference |

## PointPillars / nuScenes

[OpenPCDet model zoo at our pinned commit](https://github.com/open-mmlab/OpenPCDet/blob/233f849829b6ac19afb8af8837a0246890908755/README.md)
links PointPillar-MultiHead to the downloaded 24,429,928-byte checkpoint.
Exact hashes are in [nuscenes_checkpoint.json](nuscenes_checkpoint.json).
It strictly loads into the pinned model after the Dockerfile NumPy compatibility fix.

MultiHead changes the head, classes, input features and dataset processing relative
to KITTI. This is a backbone-family control, not a perfect sensor-only experiment.
No nuScenes inference or accuracy claim is made.

## SECOND / KITTI (replacement authorized 2026-09-29)

Official config and weights come from the pinned OpenPCDet model zoo linked
above. Checkpoint size: 21,355,695 bytes. SHA256 and config hash are recorded in
[second_kitti_smoke.json](second_kitti_smoke.json).
OpenPCDet's own sparse-convolution layout conversion loaded all 163 state
entries with no missing/unexpected keys. Three real frames passed on RTX 5080.
No training, accuracy measurement or precision sweep was performed.
SECOND is a sparse-CNN pipeline control; do not claim voxelization/head and
other pipeline differences disappear. The submitted proposal is preserved.

## CenterPoint / KITTI (superseded investigation)

The author's [OpenPCDet-derived KITTI repository](https://github.com/tianweiy/CenterPoint-KITTI)
provides a sparse-convolution config. Saved candidate commit:
df2b099c057686aec832a55046c272108e310e2f. Its older CenterHead implementation
is not assumed compatible with our pinned OpenPCDet.

[Issue 9](https://github.com/tianweiy/CenterPoint-KITTI/issues/9) links a historical
checkpoint, but the author later reports the Drive account was deactivated
and no local copy remained. This is a broken lead, not a ready model.

[OpenPCDet PR 1455](https://github.com/open-mmlab/OpenPCDet/pull/1455) provides
a newer KITTI config and reported training/evaluation. Its head includes unrelated
changes and was not merged. Only the original config commit
1b19cbd0900fe41b53c0f1d77ecbb706653fbb28 was downloaded; provenance/hash are
in centerpoint_pr1455.json. No weights were linked in the checked PR description/comments.

## DSVT / KITTI

The [official repository](https://github.com/Haiyang-W/DSVT) and pinned OpenPCDet
provide Waymo configs, not a released KITTI checkpoint.
[Issue 44](https://github.com/Haiyang-W/DSVT/issues/44) records the author's
statement that they had not tested KITTI.

Later [issue 64](https://github.com/Haiyang-W/DSVT/issues/64#issuecomment-1847696539)
contains a community configuration and reported successful KITTI training.
Early NaN problems were later resolved to some extent; the entire thread must
not be described as unsuccessful. No downloadable checkpoint appears in the
comments checked. This is an adaptation lead, not a verified trained artifact.
The old STATUS.md DSVT KITTI published-AP range lacks a verified source.

Additional searches covered the pinned model zoo/config tree, official DSVT tree
and issues 44/59/64, CenterPoint-KITTI issues 9/31/36, PR 1455, hova88/OpenPCDet,
and Hugging Face model-name searches. No exact compatible trained KITTI control
checkpoint was verified; this does not prove none exists elsewhere.

### DSVT follow-up — 2026-10-03

[Recorded source audit](2026-10-03-dsvt-reviewed/source_audit.json) pins
the official DSVT, [LION](https://github.com/happinesslz/LION) and
[DiffuBox](https://github.com/cxy1997/DiffuBox) repository commits. It rechecks
all comments in DSVT issues 44/64/79/85. No compatible trained KITTI checkpoint
was verified in these sources; this is not proof none exists elsewhere.
DiffuBox's public Detector Checkpoints folder was fully listed (one page):
only PointRCNN and PV-RCNN weights were present.

The [pinned LION candidate](2026-10-03-dsvt-reviewed/cfgs/kitti_models/second_with_DSVT_pillar.yaml)
and its base dataset config construct successfully using our installed
OpenPCDet on RTX 5080. The detector shell is SECONDNet, the 3D backbone is
DSVT, and the head is AnchorHeadSingle. This remains the committed transformer
control, not another sparse-CNN model. Construction loaded no checkpoint and
ran no inference; training, memory fit, accuracy and precision are unverified.

If checkpoint acquisition fails, the candidate's 80 epochs at batch 4 imply
74,240 optimizer steps on all 3,712 KITTI training frames using one GPU.
The later [bounded training probe](2026-10-03-dsvt-training-ready-probe/summary.json)
passes with physical batch 2 and accumulation 2; physical batch 4 ran out of
memory. Its mean step time projects an 11.168-hour training loop, with a
proposed 27.921-hour separate reservation allowance. This subset probe does
not establish full-data memory fit, convergence or accuracy. Detector training
is excluded from the original 85-hour plan; the full run still needs a separate
resource review and full training data preparation. No full training or
contact with source authors was initiated.
Reproduce this setup audit in Docker:

    python scripts/audit_dsvt_sources.py --output <new-directory>

## Dataset dependencies

All 400 pilot data files and its checkpoint passed SHA256 verification.
Only 100 KITTI frames are local. Full validation/sweep manifests remain unprepared.

nuScenes data is absent. The [official download site](https://www.nuscenes.org/download)
requires registration/login and dataset terms. Access must come through the
user's account. The model needs configured multi-sweep input. Mini can support
smoke tests but cannot substitute for full trainval evaluation.

Training the remaining DSVT/KITTI model would change the resource plan: 85 hours explicitly
excludes checkpoint training. Do not silently replace controls, claim random-weight
accuracy, or start unbudgeted training.

## Precision

TensorRT 10.9 exposes six relevant type names including FP4; the PyTorch float4
dtype probe is false. Neither establishes native per-backbone kernels.
Only existing PP/KITTI FP16/INT8 execution is verified. Remaining tiers are
open Phase A work; fake-quant latency must not be labeled native. If native FP4
proves unavailable, follow the AGENTS.md stop-and-review gate.

## Availability follow-up — October 4, 2026

Historical checkpoint/data gaps above are superseded where noted here:
the trained fixed DSVT epoch-80 checkpoint has completed native KITTI FP32/FP16
validation, and SECOND completes native FP16 validation. T1 contains three
measured KITTI configurations. Full nuScenes data is still being acquired.

The [official AWS registry](https://registry.opendata.aws/motional-nuscenes/)
provides anonymous bucket/CloudFront access. Official bucket listing and
metadata download were verified; all ten LiDAR trainval archives plus metadata
are being downloaded, with S3 multipart checksums and local SHA-256. The
older statement that account credentials are the only download route is
superseded. Raw data and live download state remain ignored.

[Phase B setup](../phase_b_setup/README.md) documents queued native nuScenes
preparation/evaluation and outstanding precision/backend gaps. It does not
claim completed nuScenes accuracy or E1-E4 characterization.
