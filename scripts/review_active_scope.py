"""Freeze the scope application, provenance preservation and blocked measurement checks."""
import argparse,json,re
from datetime import datetime,timezone
from pathlib import Path
from src.data.kitti_manifest import sha256
from src.pipeline.active_scope import approved_scope,ACTIVE_PRECISIONS,validate_active_inventory
from src.pipeline.precision_contract import checked_json
from src.pipeline.study_backends import verify_record

def identity(path):
    return {"path":str(path),"sha256":sha256(path)}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("experiments/phase_a_setup/2026-10-07-five-native-scope"))
    args=p.parse_args()
    if (args.root/"review.json").exists(): raise FileExistsError(args.root/"review.json")
    approval,scope=approved_scope()
    inventory,inv_id=checked_json(args.root/"inventory.json");validate_active_inventory(inventory)
    for name,digest in inventory["implementation_sha256"].items():
        if sha256(Path(name))!=digest: raise ValueError("Active implementation changed: "+name)
    prior,_=checked_json(approval["prior_inventory"]["path"],approval["prior_inventory"]["sha256"])
    for name,digest in prior["implementation_sha256"].items():
        if sha256(Path(name))!=digest: raise ValueError("Historical source changed: "+name)
    for artifact in approval["preserved_proposal_artifacts"]:
        checked=artifact["archive"]
        if sha256(Path(checked["path"]))!=checked["sha256"]: raise ValueError("Archived proposal artifact changed")
    # Previously frozen native operator/accuracy proof sources stay valid.
    preserved=[]
    for path in (Path("experiments/phase_a_setup/2026-10-07-visible-family-review/review.json"),
        Path("experiments/phase_a_setup/2026-10-07-backend-progress-review/review.json")):
        verify_record(path);preserved.append(identity(path))
    plan_path=args.root/"plan/run.json";plan,_=checked_json(plan_path)
    expected={(s["id"],t) for s in inventory["configs"] for t in ACTIVE_PRECISIONS}
    actual={(j["configuration"],j["backbone_precision"]) for j in plan["jobs"]}
    if len(plan["jobs"])!=20 or actual!=expected or plan["scope"]!=scope or any(j["measured"] or j["study_run_ready"] for j in plan["jobs"]):
        raise ValueError("Expected exactly 20 unmeasured active jobs")
    audit_path=args.root/"contract-audit/contract.json";audit,_=checked_json(audit_path)
    if (len(audit["cells"])!=20 or audit["scope"]!=scope or audit["phase_b_ready"]
            or audit["study_ready_cells"]!=0 or audit["execution_validated_cells"]!=12):
        raise ValueError("Contract audit must remain pending at its actual evidence level")
    for name,digest in audit["implementation_sha256"].items():
        if sha256(Path(name))!=digest: raise ValueError("Audited source changed: "+name)
    blocked_path=args.root/"blocked-measurement-check/run.json";blocked,_=checked_json(blocked_path)
    if blocked["status"]!="blocked" or blocked["study_results"] or "A5" not in blocked["error"]["message"]:
        raise ValueError("Real measurement preflight must remain blocked")
    if (args.root/"forbidden-int4").exists() or "invalid choice" not in (args.root/"command-check-3.txt").read_text():
        raise ValueError("INT4 CLI exclusion failed")
    budget_path=args.root/"compute_estimate.json";budget,_=checked_json(budget_path)
    if (budget["scope"]!=scope or budget["training_scope_scaled"]
            or budget["rounded_study_reservation_hours"]!=70 or budget["rounded_combined_reservation_hours"]!=100):
        raise ValueError("Recomputed budget or fixed training allowance changed")
    tests_path=args.root/"full-tests.txt"
    match=re.search(r"(\d+) passed, (\d+) warnings in ([0-9.]+)s",tests_path.read_text())
    if match is None or int(match[1])!=263: raise ValueError("Complete 263-test suite required")
    pages=re.findall(r"Output written on proposal.pdf \((\d+) pages", (args.root/"proposal-build.txt").read_text())
    if not pages or any(int(n)!=2 for n in pages): raise ValueError("Working proposal must compile to two pages")
    from src.pipeline.configurations import PRECISIONS
    if len(PRECISIONS)!=6 or "int4" not in PRECISIONS: raise ValueError("Historical precision axis changed")
    record={"timestamp_utc":datetime.now(timezone.utc).isoformat(),"status":"passed",
        "kind":"approved_five_native_scope_application_review","scope":scope,"required_cells":20,
        "planned_jobs":20,"excluded_historical_int4_cells":4,"remaining_missing_native_paths":inventory["missing_complete_paths"],
        "execution_registered_cells":12,"reviewed_measurement_contract_cells":0,
        "historical_source_hashes_preserved":True,"historical_precision_count":6,
        "regression_tests":{"passed":int(match[1]),"warnings":int(match[2]),"seconds":float(match[3])},
        "proposal_pages":2,"proposal_resubmitted":False,"study_reservation_hours":70,
        "fixed_training_reservation_hours":budget["fixed_training_reservation_hours"],"combined_planning_reservation_hours":100,
        "phase_b_ready":False,"study_results":False,"measurements_executed":False,"observations_E1_E4":"not measured",
        "evidence":{name:identity(path) for name,path in (
            ("approval",args.root/"approval.json"),("inventory",args.root/"inventory.json"),
            ("plan",plan_path),("pending_contract_audit",audit_path),("blocked_measurement_preflight",blocked_path),
            ("resource_estimate",budget_path),("resource_rows",args.root/"compute_estimate.csv"),
            ("regressions",tests_path),("proposal_build",args.root/"proposal-build.txt"),
            ("working_proposal_source",Path("proposal/proposal.tex")),("working_proposal_pdf",Path("proposal/proposal.pdf")),
            ("methodology",Path("METHODOLOGY.md")),("contract",Path("PRECISION_CONTRACT.md")),
            ("figure_catalog",Path("FIGURES.md")),("status",Path("STATUS.md")) )},
        "preserved_prior_reviews":preserved,
        "implementation_sha256":{str(Path(__file__).relative_to(Path.cwd())):sha256(Path(__file__))}}
    (args.root/"review.json").write_text(json.dumps(record,indent=2)+"\n")
    print(json.dumps({"status":"passed","active_cells":20,"tests":263,"proposal_pages":2,"phase_b_ready":False}))

if __name__=="__main__": main()
