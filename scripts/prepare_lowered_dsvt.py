"""Build the frozen lowered DSVT FP16/FP8/INT8/FP4 family (W5) with the unchanged W4 setup worker.

prepare_lowered_kitti.py is pinned by the SECOND setup, so it stays unchanged.
DSVT has no pillarize/pfn methods and its raw frames carry no FOV filter, so
the worker's backbone helper is replaced by the stage harness path
(preprocess, encode, backbone), and stage checks use the approved order-free
harness. The record is stamped with this entry point afterwards.
Every tier runs on the fixed-order encoder (src/pipeline/fixed_order_dsvt.py, approved 2026-10-31).
"""
import json
import sys
from pathlib import Path
from scripts import prepare_lowered_kitti as worker
from src.data.kitti_manifest import sha256
from src.pipeline.fixed_order_dsvt import install, stamp
from src.pipeline.order_free_harness import OrderFreeStageHarness


def backbone(wrapper, pipeline, raw):
    from pcdet.datasets.kitti.kitti_dataset import KittiDataset
    harness = OrderFreeStageHarness(wrapper, pipeline, "lowered")
    raw = {**raw, "fov_filter": raw.get("fov_filter", KittiDataset.get_fov_flag)}
    return harness.backbone(harness.encode(harness.preprocess(raw)))


def main():
    if "--configuration" in sys.argv:
        raise SystemExit("This entry point fixes --configuration dsvt_kitti")
    sys.argv[1:1] = ["--configuration", "dsvt_kitti"]
    install()
    originals = {"backbone": worker.backbone, "StageHarness": worker.StageHarness}
    try:
        worker.backbone, worker.StageHarness = backbone, OrderFreeStageHarness
        result = worker.main()
    finally:
        for name, value in originals.items():
            setattr(worker, name, value)
    output = Path(sys.argv[sys.argv.index("--output") + 1]) / "setup.json"
    record = json.loads(output.read_text())
    record["implementation_sha256"].update({name: sha256(Path(name)) for name in (
        "scripts/prepare_lowered_dsvt.py", "src/pipeline/order_free_harness.py")})
    record["entry_point"] = "scripts/prepare_lowered_dsvt.py over the unchanged prepare_lowered_kitti.py worker"
    output.write_text(json.dumps(record, indent=2) + "\n")
    stamp(output)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
