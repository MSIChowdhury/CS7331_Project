"""The A5 review opens both Phase B gates only for its own inventory and unaltered reviewed cells."""
import copy
import json
from pathlib import Path
import pytest
from src.pipeline.active_precision_contract import require_active_precision_contract
from src.pipeline.active_scope import require_active_study_gate

ROOT = Path("experiments/phase_a_setup/2026-11-01-a5-review")
PRE = Path("experiments/phase_a_setup/2026-10-31-native-dsvt-registration/inventory.json")
reviewed = pytest.mark.skipif(not (ROOT / "contract.json").exists(), reason="A5 review record required")


@reviewed
def test_reviewed_gates_pass_and_record_sameers_words():
    require_active_study_gate(json.loads((ROOT / "inventory.json").read_text()))
    require_active_precision_contract(ROOT / "contract.json", ROOT / "inventory.json")
    review = json.loads((ROOT / "review.json").read_text())
    assert review["user_instruction"] == "Accept all four as recommended, keep both untracked"


@reviewed
def test_pre_review_inventory_is_still_refused():
    with pytest.raises(ValueError):
        require_active_study_gate(json.loads(PRE.read_text()))
    with pytest.raises(ValueError):
        require_active_precision_contract(ROOT / "contract.json", PRE)


@reviewed
@pytest.mark.parametrize("change", ["blocker", "policy", "review"])
def test_altered_reviewed_contract_is_refused(tmp_path, change):
    contract = json.loads((ROOT / "contract.json").read_text())
    altered = copy.deepcopy(contract)
    if change == "blocker":
        altered["cells"][0]["blockers"] = ["x"]
    elif change == "policy":
        altered["cells"][5]["accumulator_policy"]["review"] = "pending"
    else:
        altered["contract_review"] = "pending"
    path = tmp_path / "contract.json"
    path.write_text(json.dumps(altered))
    with pytest.raises(ValueError):
        require_active_precision_contract(path, ROOT / "inventory.json")


@reviewed
def test_lowered_cells_carry_the_latency_reporting_rule():
    cells = json.loads((ROOT / "contract.json").read_text())["cells"]
    lowered = [c for c in cells if c["backend_kind"] == "lowered"]
    assert len(lowered) == 8 and all("latency_reporting" in c["comparison_policy"] for c in lowered)
    assert all("latency_reporting" not in c["comparison_policy"] for c in cells if c["backend_kind"] != "lowered")
