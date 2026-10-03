"""Training probes must reject held-out/corrupt inputs and invalid budgets."""
import hashlib
import pytest
from scripts.probe_dsvt_training import training_estimate, verify_training_subset, KINDS

def fixture(root):
    records = []
    for kind, ext in KINDS.items():
        relative = f"training/{kind}/000001.{ext}"
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"verified")
        records.append({"path": relative, "sha256": hashlib.sha256(b"verified").hexdigest()})
    return {"calibration_ids": ["000001"], "evaluation_ids": ["000002"], "files": records}

def test_probe_rejects_heldout_training_and_corrupt_inputs(tmp_path):
    manifest = fixture(tmp_path)
    assert len(verify_training_subset(manifest, ["000001"], tmp_path)[1]) == 4
    with pytest.raises(ValueError, match="official training"):
        verify_training_subset(manifest, ["000002"], tmp_path)
    leaked = {**manifest, "evaluation_ids": ["000001"]}
    with pytest.raises(ValueError, match="evaluation"):
        verify_training_subset(leaked, ["000001"], tmp_path)
    (tmp_path / manifest["files"][0]["path"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="Unverified"):
        verify_training_subset(manifest, ["000001"], tmp_path)

def test_budget_counts_effective_batches_and_all_epochs():
    result = training_estimate([1000, 2000])
    assert result["optimizer_steps"] == 74240
    assert result["training_loop_hours"] == pytest.approx(74240 * 1.5 / 3600)
    assert training_estimate([1000], frames=5, effective_batch=4, epochs=2)["optimizer_steps"] == 4

@pytest.mark.parametrize("samples", [[], [0], [-1], [float("nan")], [float("inf")]])
def test_budget_refuses_invalid_training_measurements(samples):
    with pytest.raises(ValueError, match="positive finite"):
        training_estimate(samples)
