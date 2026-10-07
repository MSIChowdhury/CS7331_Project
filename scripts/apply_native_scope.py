"""Apply approved five-tier scope to a new inventory and planning estimate."""
import argparse, copy, csv, json, math
from datetime import datetime, timezone
from pathlib import Path
from src.data.kitti_manifest import sha256
from src.pipeline.active_scope import ACTIVE_PRECISIONS, approved_scope, validate_active_inventory
from src.pipeline.precision_contract import checked_json

def identity(path):
    return {"path":str(path),"sha256":sha256(path)}

def compute_budget(seconds, training_reservation):
    if not math.isfinite(seconds) or seconds<=0 or training_reservation<0:
        raise ValueError("Positive pilot time and nonnegative fixed training allowance required")
    def components(tiers):
        return {
            "characterization":seconds*500*4*tiers*110*5/3600,
            "calibration_reference":seconds*30*100*4*tiers*110/3600,
            "learning_development":seconds*42*5*tiers*(4*250+250)/3600,
            "heldout_comparison":seconds*10*5*4*tiers*500/3600,
            "paced_replay":5*5*tiers*500*0.1/3600}
    previous,current=components(6),components(len(ACTIVE_PRECISIONS))
    subtotal=sum(current.values());contingency=subtotal*2.5
    rounded_study=math.ceil(contingency/5)*5
    combined=rounded_study+training_reservation
    return {"seconds_per_frame":seconds,"precisions":list(ACTIVE_PRECISIONS),
        "study_components_hours":current,"historical_six_tier_components_hours":previous,
        "explicit_study_subtotal_hours":subtotal,"contingency_multiplier":2.5,
        "study_with_contingency_hours":contingency,"rounded_study_reservation_hours":rounded_study,
        "fixed_training_reservation_hours":training_reservation,"training_scope_scaled":False,
        "combined_reservation_hours":combined,"rounded_combined_reservation_hours":math.ceil(combined/5)*5,
        "historical_approved_combined_reservation_hours":115,
        "limitations":["Planning extrapolation, not measured whole-study cost or remaining-hours balance",
            "Every explicit work package is recomputed; full-validation/profiling/reruns remain in the existing 2.5x contingency",
            "Checkpoint training allowance remains unchanged; downloads/builds excluded",
            "Heavier detectors and kernels can change costs; these reservations are not upper bounds",
            "Replay reserves paced wall time, not continuous GPU execution"]}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("experiments/phase_a_setup/2026-10-07-five-native-scope"))
    args=parser.parse_args()
    if (args.output/"inventory.json").exists(): raise FileExistsError(args.output/"inventory.json")
    approval,scope=approved_scope()
    prior,prior_identity=checked_json(approval["prior_inventory"]["path"],approval["prior_inventory"]["sha256"])
    inventory=copy.deepcopy(prior);excluded=[];missing=[]
    for entry in inventory["configs"]:
        excluded.append({"configuration":entry["id"],"precision":"int4",
            "historical_support":copy.deepcopy(entry["precision"].pop("int4")),
            "exclusion_basis":"Explicit user approval of five native tiers; tested INT4 routes widen to S8/S8"})
        entry["all_native_tiers_verified"]=all(entry["precision"][p]["status"]=="passed" for p in ACTIVE_PRECISIONS)
        missing.extend({"configuration":entry["id"],"precision":p} for p in ACTIVE_PRECISIONS
            if entry["precision"][p]["status"]!="passed")
    if len(missing)!=8 or len(excluded)!=4: raise ValueError("Unexpected historical support count")
    implementations={str(p):sha256(p) for p in [Path(__file__).relative_to(Path.cwd()),
        Path("src/pipeline/active_scope.py"),Path("src/pipeline/active_precision_contract.py"),
        Path("scripts/run_active_study.py"),Path("scripts/profile_active_study.py"),
        Path("scripts/audit_active_precision_contract.py"),Path("src/metrics/active_characterization.py"),
        Path("scripts/summarize_active_study.py"),Path("scripts/render_active_study.py")]}
    inventory.update(timestamp_utc=datetime.now(timezone.utc).isoformat(),kind="active_native_backend_inventory",
        scope=scope,active_precisions=list(ACTIVE_PRECISIONS),prior_inventory=prior_identity,
        excluded_historical_cells=excluded,required_measurement_contract_cells=20,
        execution_validated_cells=12,reviewed_measurement_contract_cells=0,missing_complete_paths=missing,
        phase_b_ready=False,phase_a_review="pending",implementation_sha256=implementations,
        blockers=["Eight active complete native backends remain missing",
            "Six historical PointPillars non-FP16 paths contain weighted FP16 fallbacks; new native families require integration",
            "All 20 active measurement contracts and explicit A5 review remain required"])
    inventory["notes"].append("Five native tiers explicitly approved 2026-10-07; original inventory and excluded INT4 evidence retained.")
    validate_active_inventory(inventory)
    pilot_path=Path("experiments/phase_0_pilot/run/compute_estimate.json")
    pilot,_=checked_json(pilot_path)
    training_path=Path("experiments/phase_a_setup/2026-10-03-dsvt-training-ready-probe/budget_review.json")
    training,_=checked_json(training_path)
    training_approval=Path("experiments/phase_a_setup/2026-10-03-dsvt-full-training/approval.json")
    budget=compute_budget(pilot["seconds_per_frame"],training["additional_training_reservation_hours"])
    budget.update(timestamp_utc=datetime.now(timezone.utc).isoformat(),kind="five_native_tier_resource_plan",
        scope=scope,status="recomputed_planning_estimate",pilot=identity(pilot_path),
        training_budget=identity(training_path),training_approval=identity(training_approval),
        implementation_sha256={str(Path(__file__).relative_to(Path.cwd())):sha256(Path(__file__))},
        phase_b_ready=False,submission_action="none")
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"inventory.json").write_text(json.dumps(inventory,indent=2)+"\n")
    (args.output/"compute_estimate.json").write_text(json.dumps(budget,indent=2)+"\n")
    with (args.output/"compute_estimate.csv").open("w",newline="") as f:
        writer=csv.writer(f);writer.writerow(["work_package","six_tier_hours","five_tier_hours"])
        for key,value in budget["study_components_hours"].items():
            writer.writerow([key,budget["historical_six_tier_components_hours"][key],value])
        writer.writerow(["fixed_training_reservation",budget["fixed_training_reservation_hours"],budget["fixed_training_reservation_hours"]])
    print(json.dumps({"cells":20,"excluded_historical_int4_cells":4,"missing_paths":8,
        "study_reservation_hours":budget["rounded_study_reservation_hours"],
        "combined_reservation_hours":budget["rounded_combined_reservation_hours"],"phase_b_ready":False}))

if __name__=="__main__": main()
