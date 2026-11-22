"""The approved reduction preserves arithmetic/provenance gates and historical behavior."""
import copy, json, subprocess, sys
from pathlib import Path
import pytest
from test_precision_contract import complete_contract, save_report
from src.data.kitti_manifest import sha256
from src.pipeline.configurations import CONFIGURATIONS, PRECISIONS
from src.pipeline.active_scope import (
    ACTIVE_PRECISIONS, REPOSITORY_ROOT, approved_scope, validate_active_inventory, require_active_study_gate)
from src.pipeline.active_precision_contract import require_active_precision_contract
from scripts.run_active_study import job_plan
from scripts.apply_native_scope import compute_budget

INVENTORY=REPOSITORY_ROOT/"experiments/phase_a_setup/2026-10-07-five-native-scope/inventory.json"

def active_fixture(tmp_path):
    path,inventory,report,evidence=complete_contract(tmp_path)
    data=json.loads(INVENTORY.read_text())
    data["synthetic_test_fixture"]=True
    inventory.write_text(json.dumps(data))
    report["inventory"]={"path":str(inventory),"sha256":sha256(inventory)}
    report["scope"]=approved_scope()[1]
    report["cells"]=[c for c in report["cells"] if c["precision"] in ACTIVE_PRECISIONS]
    save_report(path,report)
    return path,inventory,report,evidence

def test_twenty_jobs_exclude_int4_and_restore_historical_axis():
    data=json.loads(INVENTORY.read_text())
    jobs=job_plan(data,{"roles":{"sweep":[str(i) for i in range(200)]}},[s["id"] for s in CONFIGURATIONS])
    assert len(jobs)==20 and {j["backbone_precision"] for j in jobs}==set(ACTIVE_PRECISIONS)
    assert not any(j["study_run_ready"] or j["measured"] for j in jobs)
    assert sum(j["backbone_precision"]=="fp4" for j in jobs)==4
    from scripts import run_phase_b
    assert run_phase_b.PRECISIONS==PRECISIONS and len(PRECISIONS)==6
    assert len(data["excluded_historical_cells"])==4

def test_complete_twenty_cell_contract_uses_original_acceptance_rules(tmp_path):
    path,inventory,report,_=active_fixture(tmp_path)
    require_active_precision_contract(path,inventory)
    from src.pipeline.precision_contract import require_precision_contract
    with pytest.raises(ValueError,match="24-cell"): require_precision_contract(path,inventory)

@pytest.mark.parametrize("mutation",["missing","duplicate","int4"])
def test_incomplete_or_extra_grid_cannot_pass_ready_flag(tmp_path,mutation):
    path,inventory,report,_=active_fixture(tmp_path)
    if mutation=="missing": report["cells"].pop()
    elif mutation=="duplicate": report["cells"][-1]=copy.deepcopy(report["cells"][0])
    else: report["cells"][-1]["precision"]="int4"
    save_report(path,report)
    with pytest.raises(ValueError,match="20-cell"): require_active_precision_contract(path,inventory)

@pytest.mark.parametrize("mutation",["arithmetic","accumulator","policy","scope","config","provenance"])
def test_original_safety_and_evidence_requirements_still_hold(tmp_path,mutation):
    path,inventory,report,evidence=active_fixture(tmp_path)
    c=report["cells"][0]
    if mutation=="arithmetic": c["acceptance"]["native_arithmetic"]="pending"
    elif mutation=="accumulator": c["accumulator_precision"]="unknown"
    elif mutation=="policy": c["accumulator_policy"]["review"]="pending"
    elif mutation=="scope": report["scope"]["sha256"]="0"*64
    elif mutation=="config": c["pipeline"]="wrong"
    else: evidence.write_text("changed")
    save_report(path,report)
    with pytest.raises(ValueError): require_active_precision_contract(path,inventory)

def test_scope_approval_does_not_approve_a5_or_missing_cells():
    data=json.loads(INVENTORY.read_text())
    with pytest.raises(ValueError,match="20 active"): require_active_study_gate(data)
    data["phase_b_ready"]=True;data["blockers"]=[]
    with pytest.raises(ValueError,match="A5"): require_active_study_gate(data)
    data["configs"][0]["precision"]["int4"]={"status":"passed"}
    with pytest.raises(ValueError,match="extra"): validate_active_inventory(data)

def test_int4_cli_is_rejected_before_loading_inputs(tmp_path):
    r=subprocess.run([sys.executable,"-m","scripts.run_active_study","--inventory","absent",
        "--precision","int4","--output",str(tmp_path/"never")],cwd=REPOSITORY_ROOT,capture_output=True,text=True)
    assert r.returncode==2 and "invalid choice" in r.stderr
    assert not (tmp_path/"never").exists()

def test_recomputed_budget_keeps_training_fixed():
    b=compute_budget(0.006564384465004878,27.921133372745373)
    assert b["explicit_study_subtotal_hours"]==pytest.approx(27.104721956431674)
    assert b["rounded_study_reservation_hours"]==70
    assert b["fixed_training_reservation_hours"]==27.921133372745373
    assert b["rounded_combined_reservation_hours"]==100
    assert not b["training_scope_scaled"]

def test_active_observation_math_keeps_fp4_and_rejects_partial_grid():
    from src.metrics.active_characterization import summarize,validate_rows
    from src.pipeline.stage_harness import CONDITIONS
    frames=[str(i) for i in range(200)];rows=[]
    for tier in ACTIVE_PRECISIONS:
        full=10 if tier=="fp16" else 8
        marginal={"preprocess":3,"encode":1,"backbone":5 if tier=="fp16" else .625,"head_nms":1}
        for frame in frames:
            for kind,stage in CONDITIONS:
                latency=full if kind=="full" else .5 if kind=="isolated" else full-marginal[stage]
                rows.append({"frame_id":frame,"backbone_precision":tier,"measurement":kind,"stage":stage,
                    "pipeline":"synthetic","dataset":"synthetic","experiment":"phase_b_characterization",
                    "warmup":10,"repeats":100,"latency_median_ms":latency})
    result=summarize(rows,frames)
    assert len(result["tiers"])==5
    assert result["tiers"]["fp4"]["amdahl_predicted_speedup"]==pytest.approx(1/.5625)
    assert result["observations"]["E3"]["confirmed"] is None
    with pytest.raises(ValueError,match="Incomplete"): validate_rows(rows[:-1],frames)

def synthetic_matched_summaries(tmp_path):
    # Synthetic renderer fixture only; nothing enters repository study results.
    summaries,sources=[],[]
    for index,spec in enumerate(CONFIGURATIONS):
        root=tmp_path/str(index);root.mkdir()
        (root/"results.csv").write_text("synthetic fixture\n")
        (root/"samples.csv").write_text("synthetic fixture\n")
        run={"synthetic_test_fixture":True,"scope":approved_scope()[1],"status":"passed","study_results":True,
            "result_sha256":sha256(root/"results.csv"),"sample_sha256":sha256(root/"samples.csv")}
        (root/"run.json").write_text(json.dumps(run))
        cell={"marginal_share_pct":{s:25 for s in ("preprocess","encode","backbone","head_nms")},
            "nonadditivity_residual_ms":0,"full_mean_frame_median_ms":10}
        view={"measured_speedup":.9,"amdahl_predicted_speedup":.9,"amdahl_valid":True}
        tiers={t:{**cell,"matched_fp16":"own FP16 cell","versus_matched_fp16":view,"versus_production_fp16":view}
            for t in ACTIVE_PRECISIONS}
        for tier in ("int8","fp4"):
            tiers[tier].update(matched_fp16="separate family baseline",matched_fp16_summary=dict(cell))
        record={"synthetic_test_fixture":True,"scope":approved_scope()[1],
            "kind":"phase_b_matched_characterization_summary","frames":200,"pipeline":spec["pipeline"],
            "dataset":spec["dataset"],"tiers":tiers,"sources":[{"run":str(root),"run_sha256":sha256(root/"run.json")}],
            "observations":{"E1":{"gap_at_fp4_pct":0,"production_view_gap_at_fp4_pct":0,"confirmed":False},
                "E2":{"fp16":"backbone","fp4":"backbone","production_fp16":"backbone","confirmed":False},
                "E3":{"nms_range_over_mean":0,"absolute_latency_varies_less_than_10pct":True,"fp4_minus_fp16_share_pp":0,"production_view_fp4_minus_fp16_share_pp":0,"confirmed":None}}}
        path=root/"summary.json";path.write_text(json.dumps(record));summaries.append(str(path))
        sources.append({"configuration":spec["id"],"sha256":sha256(path)})
    verdict={v:{"same_verdict":True} for v in ("E1","E2","E3_latency_flat")}
    e4={"kind":"phase_b_e4_synthesis","sources":sources,
        "contrasts":{k:verdict for k in ("cnn_density","dataset","architecture_class")}}
    e4_path=tmp_path/"e4.json";e4_path.write_text(json.dumps(e4))
    return summaries,e4_path

def test_renderer_shows_each_family_beside_its_matched_fp16_in_both_views(tmp_path,monkeypatch):
    from scripts import render_active_study as renderer
    from matplotlib.figure import Figure
    summaries,e4_path=synthetic_matched_summaries(tmp_path)
    checked=[]
    def inspect_figure(fig,path,**kwargs):
        name=Path(path).stem
        if name=="stage_share_by_precision":
            assert len(fig.axes)==4
            for ax in fig.axes:
                assert [t.get_text() for t in ax.get_xticklabels()]==["FP16","BF16","FP8","FP16*","INT8","FP4"]
            checked.append("F1")
        elif name=="amdahl_predicted_vs_measured":
            assert len(fig.axes)==2
            checked.append("F2")
    monkeypatch.chdir(tmp_path)
    figure_root=tmp_path/"results/figures";figure_root.mkdir(parents=True)
    (figure_root/"captions.yaml").write_text("{}\n")
    monkeypatch.setattr(Figure,"savefig",inspect_figure)
    monkeypatch.setattr(sys,"argv",["render_active_study","--summaries",*summaries,"--e4",str(e4_path)])
    renderer.main()
    assert checked.count("F1")==2 and checked.count("F2")==2
    assert "H4" in (tmp_path/"results/tables/master_observations_table.tex").read_text()
    assert (tmp_path/"results/csvs/phase_b_dsvt_kitti_characterization.csv").exists()

def test_renderer_refuses_e4_from_different_summaries(tmp_path,monkeypatch):
    from scripts import render_active_study as renderer
    summaries,e4_path=synthetic_matched_summaries(tmp_path)
    e4=json.loads(e4_path.read_text());e4["sources"][0]["sha256"]="0"*64;e4_path.write_text(json.dumps(e4))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys,"argv",["render_active_study","--summaries",*summaries,"--e4",str(e4_path)])
    with pytest.raises(ValueError,match="E4 was not synthesized"): renderer.main()

def test_output_equals_form_stamps_scope_and_runner_provenance(tmp_path):
    output=tmp_path/"plan"
    r=subprocess.run([sys.executable,"-m","scripts.run_active_study","--inventory",str(INVENTORY),
        "--output="+str(output)],cwd=REPOSITORY_ROOT,capture_output=True,text=True)
    assert r.returncode==0,r.stderr
    record=json.loads((output/"run.json").read_text())
    assert record["scope"]==approved_scope()[1]
    assert len(record["jobs"])==20
    assert "scripts/run_active_study.py" in record["implementation_sha256"]

def test_t2_marks_e3_not_supported_when_either_half_fails():
    from scripts.render_active_study import t2_rows
    from src.pipeline.configurations import CONFIGURATIONS
    def record(flat, share):
        e = {"gap_at_fp4_pct":0,"production_view_gap_at_fp4_pct":0,"confirmed":False}
        return {"observations":{"E1":e,"E2":{"fp16":"backbone","fp4":"backbone","production_fp16":"backbone","confirmed":False},
            "E3":{"nms_range_over_mean":0,"absolute_latency_varies_less_than_10pct":flat,"fp4_minus_fp16_share_pp":share,
                  "production_view_fp4_minus_fp16_share_pp":0,"confirmed":None}}}
    cases = [(False, 1.0), (True, -0.5), (True, 0.0), (True, 0.4)]
    records = {spec["id"]: record(*case) for spec, case in zip(CONFIGURATIONS, cases)}
    # PP KITTI is not flat and the other three are, so every H3 contrast differs (consistent synthetic E4)
    verdict = {"E1":{"same_verdict":True},"E2":{"same_verdict":True},"E3_latency_flat":{"same_verdict":False}}
    e4 = {"contrasts":{k:verdict for k in ("cnn_density","dataset","architecture_class")}}
    rows, _ = t2_rows(records, e4)
    assert [row[-1] for row in rows] == ["No", "No", "No", "Undetermined"]

def test_t5_bound_follows_speed_of_light_rule():
    from scripts.render_hpc_counters import sol_bound
    assert sol_bound(42.7, 57.5) == "latency"
    assert sol_bound(29.2, 62.7) == "memory"
    assert sol_bound(70.0, 61.0) == "compute"
