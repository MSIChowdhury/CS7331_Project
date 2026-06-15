from src.apollo.constraints import ConstraintBudget, check_constraints
from src.common import ResultRow


def test_constraints_pass_when_all_drops_are_within_budget():
    baseline = {"map_50_95": 53.0, "recall": 0.9, "specificity": 0.98, "fppi": 0.1}
    current = {"map_50_95": 52.7, "recall": 0.8, "specificity": 0.95, "fppi": 0.15}
    report = check_constraints(baseline, current, ConstraintBudget())
    assert report.passed


def test_constraints_fail_on_specificity_drop():
    baseline = {"map_50_95": 53.0, "recall": 0.9, "specificity": 0.98, "fppi": 0.1}
    current = {"map_50_95": 52.9, "recall": 0.89, "specificity": 0.90, "fppi": 0.1}
    report = check_constraints(baseline, current, ConstraintBudget(specificity_drop_max=0.05))
    assert not report.passed
    assert round(report.specificity_drop, 6) == 0.08


def test_constraints_accept_result_rows_with_fppi():
    baseline = ResultRow(map_50_95=53.0, recall=0.9, specificity=0.98, fppi=0.1)
    current = ResultRow(map_50_95=52.8, recall=0.88, specificity=0.96, fppi=0.25)
    report = check_constraints(baseline, current, ConstraintBudget(fppi_increase_max=0.1))
    assert not report.passed
    assert round(report.fppi_increase, 6) == 0.15
