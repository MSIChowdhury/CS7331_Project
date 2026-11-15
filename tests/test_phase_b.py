"""Reject invalid study gates, false precision, corrupted caches and wrong ablations."""
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import tarfile
import torch
from scripts.download_nuscenes import archive_digests, extract_archive, safe_member
from scripts.run_phase_b import job_plan, require_study_gate, verify_job_artifacts
from src.data.nuscenes_manifest import lidar_dependencies, numpy_frame_seed, select_roles
from src.metrics.energy import counter_delta
from src.pipeline.configurations import CONFIGURATIONS, PRECISIONS
from src.pipeline.stage_harness import StageHarness, STAGES, validate_predictions
from src.profiling.hardware import cpu_command, gpu_command


def test_phase_b_requires_complete_setup_and_existing_authorization():
    record={"phase_b_ready":False,"blockers":["FP4 unverified"],"phase_a_review":"authorized_pending_prerequisites"}
    with pytest.raises(ValueError,match="prerequisites"):
        require_study_gate(record)
    with pytest.raises(ValueError):
        require_study_gate({**record,"phase_b_ready":True})
    require_study_gate({"phase_b_ready":True,"blockers":[],"phase_a_review":"passed"})


def test_all_24_jobs_remain_visible_and_unknown_tiers_are_never_scheduled():
    configs=[{**s,"artifacts_ready":True,"precision":{tier:{"status":"unverified"} for tier in PRECISIONS}} for s in CONFIGURATIONS]
    configs[0]["precision"]["fp16"]={"status":"passed"}
    inventory={"configs":configs,"phase_b_ready":False,
               "baseline_accuracy":{"pointpillars_kitti":{"status":"passed"}}}
    jobs=job_plan(inventory,{"roles":{"sweep":[str(i) for i in range(200)]}},
                  [s["id"] for s in CONFIGURATIONS])
    assert len(jobs)==24
    assert sum(job["setup_smoke_ready"] for job in jobs)==1
    assert not any(job["study_run_ready"] or job["measured"] for job in jobs)
    assert not next(job for job in jobs if job["backbone_precision"]=="fp4")["setup_smoke_ready"]


def test_changed_model_or_engine_blocks_measurements(tmp_path):
    def artifact(name,data):
        path=tmp_path/name;path.write_bytes(data)
        return {"path":str(path),"expected_sha256":hashlib.sha256(data).hexdigest()}
    entry={"checkpoint_sha256":"model","config_sha256":"config","artifacts":{"checkpoint":artifact("model.pth",b"fixed")}}
    spec={"checkpoint_sha256":"model","config_sha256":"config"}
    evidence={"engine":artifact("engine.engine",b"compiled")}
    verify_job_artifacts(spec,entry,evidence)
    Path(evidence["engine"]["path"]).write_bytes(b"stale")
    with pytest.raises(ValueError,match="Engine changed"):
        verify_job_artifacts(spec,entry,evidence)
    Path(entry["artifacts"]["checkpoint"]["path"]).write_bytes(b"wrong")
    with pytest.raises(ValueError,match="Model artifact"):
        verify_job_artifacts(spec,entry,{})


class ArithmeticHarness(StageHarness):
    def __init__(self):
        self.pipeline="pointpillars";self.dataset="kitti";self.validation={}
        self.wrapper=SimpleNamespace(config=SimpleNamespace(CLASS_NAMES=["Car"]),run=lambda raw:self.run(raw))
        self.model=SimpleNamespace(
            dense_head=lambda value:value,
            post_processing=lambda value:(self.head_nms(value),{}))
    def preprocess(self,value):return {"value":value["value"]+1}
    def encode(self,value):return {"value":value["value"]*2}
    def backbone(self,value):return {"value":value["value"]+3}
    def head_nms(self,value):
        return [{"pred_boxes":torch.tensor([[float(value["value"]),0,0,1,1,1,0]]),
                 "pred_scores":torch.tensor([.9]),"pred_labels":torch.tensor([1])}]
    def cache_stages(self,raw):
        value=raw;outputs={}
        for stage in STAGES:
            value=getattr(self,stage)(dict(value));outputs[stage]=value
        return outputs


def test_correct_ablation_cache_and_nms_preserve_predictions_but_wrong_cache_fails():
    harness=ArithmeticHarness()
    raw={"value":2}
    cache,head,_=harness.check_frame(raw)
    assert harness.run(raw)[0]["pred_boxes"][0,0]==9
    cache["encode"]={"value":100}
    with pytest.raises(AssertionError):
        torch.testing.assert_close(harness.run(raw,"encode",cache)[0]["pred_boxes"],harness.run(raw)[0]["pred_boxes"])
    with pytest.raises(ValueError,match="Unknown"):
        harness.condition(raw,"ablation","bogus",cache,head)


def test_detection_validation_rejects_wrong_dimensions_nonfinite_and_labels():
    pred={"pred_boxes":torch.zeros(1,9),"pred_scores":torch.tensor([.8]),"pred_labels":torch.tensor([1])}
    validate_predictions([pred],10,box_dimensions=9)
    with pytest.raises(ValueError,match="shape"):
        validate_predictions([pred],10)
    with pytest.raises(ValueError,match="Nonfinite"):
        validate_predictions([{**pred,"pred_scores":torch.tensor([float("nan")])}],10,9)
    with pytest.raises(ValueError,match="classes"):
        validate_predictions([{**pred,"pred_labels":torch.tensor([0])}],10,9)


def test_energy_wrap_and_reset_do_not_produce_fabricated_energy():
    assert counter_delta(10,30)==20
    assert counter_delta(90,10,100)==20
    with pytest.raises(ValueError,match="reset/wrap"):
        counter_delta(90,10)
    with pytest.raises(ValueError):
        counter_delta(110,10,100)


def test_profiler_commands_isolate_counters_and_keep_setup_out_of_cpu_window(tmp_path):
    cpu=cpu_command(["python","worker.py"],2,tmp_path/"cpu.csv",tmp_path/"ctl",tmp_path/"ack")
    assert cpu[cpu.index("-D")+1]=="-1"
    assert "--control=fifo:" in " ".join(cpu)
    assert ["taskset","-c","2"]==cpu[cpu.index("taskset"):cpu.index("taskset")+3]
    gpu=gpu_command(["python","worker.py"],tmp_path/"gpu.csv")
    assert gpu[gpu.index("--nvtx-include")+1]=="bmq_backbone/"
    assert "--csv" in gpu


def test_download_checksum_and_archive_path_checks(tmp_path):
    path=tmp_path/"archive";path.write_bytes(b"official content")
    sha,etag=archive_digests(path)
    assert sha==hashlib.sha256(b"official content").hexdigest()
    assert etag==hashlib.md5(hashlib.md5(b"official content").digest()).hexdigest()+"-1"
    for name in ("/absolute","../../escape"):
        assert not safe_member(tarfile.TarInfo(name))
    link=tarfile.TarInfo("samples/link");link.type=tarfile.SYMTYPE;link.linkname="/etc/passwd"
    assert not safe_member(link)
    archive=tmp_path/"unsafe.tgz"
    with tarfile.open(archive,"w:gz") as stream:stream.addfile(link)
    with pytest.raises(ValueError,match="Unsafe"):
        extract_archive(archive,tmp_path/"out")


def test_nuscenes_split_refuses_mini_or_duplicate_data():
    with pytest.raises(ValueError,match="Complete trainval"):
        select_roles(["train"],["val"])
    with pytest.raises(ValueError,match="overlapping"):
        select_roles(["same"],["same"])
    roles=select_roles([f"train-{i}" for i in range(28130)],[f"val-{i}" for i in range(6019)])
    assert len(roles["sweep"])==200
    assert set(roles["calibration"])<=set(roles["controller_train"])
    assert not set(roles["controller_validation"])&set(roles["controller_test"])


def test_nuscenes_sweeps_require_exact_multisweep_inputs_and_safe_paths():
    info={"lidar_path":"samples/LIDAR_TOP/current.bin","sweeps":[{"lidar_path":f"sweeps/LIDAR_TOP/{i}.bin"} for i in range(9)]}
    assert len(lidar_dependencies([info]))==10
    with pytest.raises(ValueError,match="nine"):
        lidar_dependencies([{**info,"sweeps":[]}])
    with pytest.raises(ValueError,match="Unsafe"):
        lidar_dependencies([{**info,"lidar_path":"../escape.bin"}])


def test_nuscenes_point_order_is_repeatable_without_disturbing_other_frames():
    np.random.seed(7);before=np.random.get_state()
    with numpy_frame_seed("token"):
        first=np.random.permutation(25)
    after=np.random.get_state()
    np.testing.assert_equal(before[1],after[1]);assert before[2:]==after[2:]
    with numpy_frame_seed("token"):
        second=np.random.permutation(25)
    np.testing.assert_array_equal(first,second)

def test_perf_unavailable_counter_stays_missing_instead_of_zero(tmp_path):
    from src.profiling.hardware import parse_cpu_counters, CPU_EVENTS
    path=tmp_path/"perf.csv"
    path.write_text("\n".join((("<not supported>" if event=="LLC-load-misses" else "1000")+",,"+event+",123,100.00") for event in CPU_EVENTS))
    counters=parse_cpu_counters(path)
    missing=next(c for c in counters if c["event"]=="LLC-load-misses")
    assert missing["status"]=="unavailable" and missing["value"] is None


def test_characterization_rejects_partial_smoke_duplicate_and_nonfinite_results():
    from src.metrics.characterization import summarize, validate_rows
    from src.pipeline.stage_harness import CONDITIONS
    frames=[str(i) for i in range(200)]
    # Synthetic latency: half the baseline is backbone; FP4 backbone is 8x faster,
    # with extra pipeline cost. This exercises Amdahl math, not a measured result.
    rows=[]
    for tier in PRECISIONS:
        full=10 if tier=="fp16" else 8
        marginal={"preprocess":3,"encode":1,"backbone":5 if tier=="fp16" else .625,"head_nms":1}
        for frame in frames:
            for kind,stage in CONDITIONS:
                latency=full if kind=="full" else .5 if kind=="isolated" else full-marginal[stage]
                rows.append({"frame_id":frame,"backbone_precision":tier,"measurement":kind,"stage":stage,
                             "pipeline":"synthetic","dataset":"synthetic","experiment":"phase_b_characterization",
                             "warmup":10,"repeats":100,"latency_median_ms":latency})
    result=summarize(rows,frames)
    assert result["tiers"]["fp4"]["amdahl_predicted_speedup"]==pytest.approx(1/.5625)
    assert result["tiers"]["fp4"]["measured_speedup"]==pytest.approx(1.25)
    assert result["tiers"]["fp4"]["nonadditivity_residual_ms"]==pytest.approx(2.375)
    assert result["observations"]["E3"]["confirmed"] is None
    with pytest.raises(ValueError,match="Incomplete"):
        validate_rows(rows[:-1],frames)
    with pytest.raises(ValueError,match="duplicate"):
        validate_rows(rows+[rows[0]],frames)
    corrupted=[dict(r) for r in rows];corrupted[0]["latency_median_ms"]=float("nan")
    with pytest.raises(ValueError,match="Nonpositive"):
        validate_rows(corrupted,frames)
    corrupted[0]["latency_median_ms"]=10;corrupted[0]["experiment"]="setup_smoke"
    with pytest.raises(ValueError,match="Smoke"):
        validate_rows(corrupted,frames)

def test_native_precision_evidence_rejects_fallback_and_wrong_training_role(tmp_path):
    from scripts.inventory_phase_a import native_precision_evidence
    from src.data.kitti_manifest import sha256
    from src.pipeline.configurations import OPENPCDET_COMMIT,DATASET_CONFIG_HASHES
    spec=next(s for s in CONFIGURATIONS if s["pipeline"]=="dsvt")
    manifest=tmp_path/"manifest.json"
    manifest.write_text(json.dumps({"roles":{"calibration":["a","b","c"]}}))
    execution={"vfe":{"dtype":"torch.float32","cuda":True},"head_input":{"dtype":"torch.float32","cuda":True},
               "backbone_3d":{"dtype":"torch.bfloat16","cuda":True},"backbone_2d":{"dtype":"torch.bfloat16","cuda":True}}
    record={"pipeline":"dsvt","dataset":"kitti","requested_precision":"bf16","status":"passed",
            "checkpoint_sha256":spec["checkpoint_sha256"],"config_sha256":spec["config_sha256"],
            "dataset_config_sha256":spec["dataset_config_sha256"],"openpcdet_commit":OPENPCDET_COMMIT,
            "manifest_sha256":sha256(manifest),
            "frames":[{"frame":f,"status":"passed","backbone_execution":execution} for f in ("a","b","c")],
            "weighted_execution":{"qkv":{"input_dtype":"torch.bfloat16","cuda":True}}}
    path=tmp_path/"precision.json";path.write_text(json.dumps(record))
    assert native_precision_evidence(path,spec,manifest)["status"]=="passed"
    execution["backbone_3d"]["dtype"]="torch.float16";path.write_text(json.dumps(record))
    assert native_precision_evidence(path,spec,manifest)["status"]=="blocked"
    execution["backbone_3d"]["dtype"]="torch.bfloat16"
    record["frames"][0]["frame"]="heldout";path.write_text(json.dumps(record))
    assert native_precision_evidence(path,spec,manifest)["status"]=="blocked"


def test_native_casts_use_module_dtype_and_preserve_integer_voxel_indices():
    from src.pipeline.dsvt import DSVTKitti
    from src.pipeline.second import SecondKitti
    for dtype in (torch.float16,torch.bfloat16):
        module=torch.nn.Linear(2,2).to(dtype=dtype)
        for wrapper in (DSVTKitti,SecondKitti):
            batch={"voxel_features":torch.ones(2,2),"voxel_coords":torch.ones(2,4,dtype=torch.int64)}
            wrapper._cast_voxels(module,(batch,))
            assert batch["voxel_features"].dtype==dtype and batch["voxel_coords"].dtype==torch.int64


def test_nuscenes_inference_never_passes_ground_truth(monkeypatch):
    from src.pipeline.nuscenes import PointPillarsNuScenes
    from pcdet import models
    monkeypatch.setattr(models,"load_data_to_gpu",lambda batch:None)
    def prepare(data):
        assert set(data)=={"points","frame_id","metadata"}
        return data
    wrapper=object.__new__(PointPillarsNuScenes)
    wrapper.dataset=SimpleNamespace(prepare_data=prepare,collate_batch=lambda rows:rows[0])
    raw={"points":np.ones((2,5),dtype=np.float32),"frame_id":"token","gt_boxes":np.ones((1,9))}
    assert "gt_boxes" not in wrapper.pillarize(raw)
    wrapper.dataset.prepare_data=lambda data:{**data,"gt_boxes":np.ones((1,9))}
    with pytest.raises(ValueError,match="Ground truth"):
        wrapper.pillarize(raw)


def test_gpu_profile_runs_one_pass_with_duration_and_can_target_a_matched_baseline(tmp_path):
    from argparse import Namespace
    from scripts.profile_active_study import worker_command
    from src.profiling.hardware import GPU_METRICS
    args = Namespace(inventory="i", precision_contract="c", manifest="m", config="dsvt_kitti", precision="fp16",
                     stage="backbone", mode="gpu", output=tmp_path, matched_baseline="fp4")
    from src.profiling.hardware import gpu_command
    from src.data.kitti_manifest import sha256
    worker = worker_command(args, 2)
    assert "--profile-repeats" not in worker
    assert worker[worker.index("--matched-baseline") + 1] == "fp4"
    ncu = gpu_command(worker, tmp_path / "c.csv")
    assert ncu[ncu.index("--range-filter") + 1] == ":0:1"
    assert "gpu__time_duration.sum" in GPU_METRICS
    args.mode, args.matched_baseline, args.stage = "cpu", None, "preprocess"
    assert "--matched-baseline" not in worker_command(args, 2)
    # Registered SECOND evidence pins this file; profiling must not change it.
    family = json.loads(Path("experiments/phase_a_setup/2026-10-05-second-registered-family/family.json").read_text())
    assert sha256(Path("scripts/run_phase_b.py")) == family["implementation_sha256"]["scripts/run_phase_b.py"]


def test_t5_parser_reads_nvtx_json_lines_and_weights_by_duration(tmp_path):
    from scripts.render_hpc_counters import parse_gpu
    # Nsight leaves TensorRT's NVTX layer JSON unescaped inside a quoted field; a CSV reader would split it.
    nvtx = '"1  ""TensorRT:Conv:JsonRegistered:{\\n  "Name": "conv",\\n  "Location": "Device"\\n}"" "'
    lines = ["==PROF== Connected", '"ID","Process ID","NVTX","Kernel Name","Metric Name","Metric Unit","Metric Value"']
    for kernel, (sm, dram, warps, ns) in enumerate(((20, 80, 50, 3000), (60, 20, 90, 1000))):
        for name, unit, value in (("sm__throughput.avg.pct_of_peak_sustained_elapsed", "%", sm),
                                  ("dram__throughput.avg.pct_of_peak_sustained_elapsed", "%", dram),
                                  ("sm__warps_active.avg.pct_of_peak_sustained_active", "%", warps),
                                  ("gpu__time_duration.sum", "ns", f"{ns:,}")):
            lines.append(f'"{kernel}","1",{nvtx},"k","{name}","{unit}","{value}"')
    path = tmp_path / "counters.csv"
    path.write_text("\n".join(lines) + "\n")
    summary = parse_gpu(path)
    assert summary["kernels"] == 2 and summary["kernel_time_ms"] == pytest.approx(.004)
    assert summary["sm_pct"] == pytest.approx(30) and summary["dram_pct"] == pytest.approx(65)
    # Per kernel: the 3 us kernel is memory-bound (DRAM 80%), the 1 us kernel compute-bound (SM 60%).
    assert (summary["latency_bound_time_pct"], summary["memory_bound_time_pct"],
            summary["compute_bound_time_pct"]) == pytest.approx((0, 75, 25))
    path.write_text("\n".join(lines[:-1]) + "\n")
    with pytest.raises(ValueError, match="lacks a requested metric"):
        parse_gpu(path)
