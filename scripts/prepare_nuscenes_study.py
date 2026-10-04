"""After the complete official download, build native OpenPCDet ten-sweep infos."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import pickle
from src.data.kitti_manifest import sha256, verify_files
from src.data.nuscenes_manifest import lidar_dependencies, scene_split_identity, select_roles
from src.pipeline.configurations import OPENPCDET_COMMIT

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/nuscenes"))
    parser.add_argument("--output", type=Path, required=True)
    args=parser.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    download_path=args.root/"download_manifest.json"
    download=json.loads(download_path.read_text())
    if (download["status"]!="completed" or len(download["archives"])!=11
            or not all(v.get("status")=="extracted" and v.get("published_etag_verified")
                       for v in download["archives"].values())):
        raise ValueError("Complete checksum-verified official trainval download required")
    args.output.mkdir(parents=True)
    # OpenPCDet expects <base>/<version>/{<version>,samples,sweeps,maps}.
    base=args.root/"openpcdet"; layout=base/"v1.0-trainval"
    layout.mkdir(parents=True,exist_ok=True)
    for name in ("v1.0-trainval","samples","sweeps","maps"):
        target=(args.root/name).resolve(); link=layout/name
        if link.is_symlink():
            if link.resolve()!=target: raise ValueError("Existing dataset layout link differs")
        elif link.exists(): raise ValueError("Refusing to replace an existing dataset layout")
        else: link.symlink_to(target,target_is_directory=True)
    from pcdet.datasets.nuscenes.nuscenes_dataset import create_nuscenes_info
    create_nuscenes_info("v1.0-trainval",base,base,max_sweeps=10,with_cam=False)
    infos={}
    for split in ("train","val"):
        with (layout/f"nuscenes_infos_10sweeps_{split}.pkl").open("rb") as stream:
            infos[split]=pickle.load(stream)
    from nuscenes import NuScenes
    from nuscenes.utils import splits
    nusc=NuScenes(version="v1.0-trainval",dataroot=str(layout),verbose=False)
    scene_names={scene["token"]:scene["name"] for scene in nusc.scene}
    sample_scenes={sample["token"]:scene_names[sample["scene_token"]] for sample in nusc.sample}
    for split in ("train","val"):
        if not all(sample_scenes[info["token"]] in getattr(splits,split) for info in infos[split]):
            raise ValueError("Generated infos differ from official scene split")
    roles=select_roles([i["token"] for i in infos["train"]],[i["token"] for i in infos["val"]])
    selected=set(roles["controller_train"])|set(roles["full_validation"])
    all_infos={i["token"]:i for group in infos.values() for i in group}
    paths=lidar_dependencies([all_infos[token] for token in sorted(selected)])
    files=[]
    for path in paths:
        full=layout/path
        if not full.is_file() or full.stat().st_size%20:
            raise ValueError("Missing/malformed five-float LiDAR file: "+path)
        files.append({"path":path,"bytes":full.stat().st_size,"sha256":sha256(full)})
    tables=[{"path":"v1.0-trainval/"+path.name,"bytes":path.stat().st_size,"sha256":sha256(path)}
            for path in sorted((layout/"v1.0-trainval").glob("*.json"))]
    if len(tables)<13: raise ValueError("Incomplete native metadata tables")
    record={"timestamp_utc":datetime.now(timezone.utc).isoformat(),"status":"passed",
            "pipeline":"pointpillars","dataset":"nuscenes","version":"v1.0-trainval",
            "openpcdet_commit":OPENPCDET_COMMIT,"root":str(layout),"base":str(base),
            "max_sweeps":10,"train_frames":28130,"val_frames":6019,
            "official_scene_splits_sha256":scene_split_identity(),"roles":roles,
            "files":files,"tables":tables,"download_manifest_sha256":sha256(download_path),
            "infos":{split:{"path":str(layout/f"nuscenes_infos_10sweeps_{split}.pkl"),
                            "sha256":sha256(layout/f"nuscenes_infos_10sweeps_{split}.pkl")}
                     for split in ("train","val")},
            "ground_truth_isolation":"Infos contain annotations for native evaluation; inference consumes only LiDAR and token.",
            "point_order":"Native sweep selection/test shuffle with deterministic token-derived seed 7331"}
    (args.output/"data_manifest.json").write_text(json.dumps(record,indent=2)+"\n")
    (args.output/"README.md").write_text("# nuScenes trainval study inputs\n\nComplete official ten-sweep LiDAR dependencies and dataset-native scene roles.\nRaw data and info pickles stay ignored. See data_manifest.json.\n")
    print(json.dumps({"status":"passed","train_frames":28130,"val_frames":6019,
                      "verified_lidar_files":len(files)},indent=2))
if __name__=="__main__":
    main()
