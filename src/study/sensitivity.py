"""Per-layer sensitivity measurement scaffolding."""

from __future__ import annotations

import csv
from pathlib import Path

from src.common import ResultRow
from src.metrics.sensitivity_score import multi_metric_sensitivity_score, sensitivity_score


def build_sensitivity_row(
    experiment: str,
    network: str,
    dataset: str,
    layer_name: str,
    layer_type: str,
    precision: str,
    baseline: dict[str, float],
    measured: dict[str, float],
) -> ResultRow:
    map_delta = baseline.get("map_50_95", 0.0) - measured.get("map_50_95", 0.0)
    recall_delta = baseline.get("recall", 0.0) - measured.get("recall", 0.0)
    specificity_delta = baseline.get("specificity", 0.0) - measured.get("specificity", 0.0)
    fppi_delta = measured.get("fppi", 0.0) - baseline.get("fppi", 0.0)
    throughput_gain = measured.get("throughput_gain", 1.0)
    return ResultRow(
        experiment=experiment,
        network=network,
        dataset=dataset,
        layer_name=layer_name,
        layer_type=layer_type,
        precision=precision,
        map_50_95=measured.get("map_50_95", 0.0),
        map_50=measured.get("map_50", 0.0),
        map_75=measured.get("map_75", 0.0),
        map_s=measured.get("map_s", 0.0),
        map_m=measured.get("map_m", 0.0),
        map_l=measured.get("map_l", 0.0),
        precision_score=measured.get("precision_score", 0.0),
        recall=measured.get("recall", 0.0),
        f1=measured.get("f1", 0.0),
        auc_pr=measured.get("auc_pr", 0.0),
        specificity=measured.get("specificity", 0.0),
        false_positive_rate=measured.get("false_positive_rate", 0.0),
        fppi=measured.get("fppi", 0.0),
        lamr=measured.get("lamr", 0.0),
        map_delta=map_delta,
        recall_delta=recall_delta,
        specificity_delta=specificity_delta,
        fppi_delta=fppi_delta,
        latency_median_ms=measured.get("latency_median_ms", 0.0),
        latency_p95_ms=measured.get("latency_p95_ms", 0.0),
        throughput_fps=measured.get("throughput_fps", 0.0),
        throughput_gain=throughput_gain,
        gpu_energy_mj=measured.get("gpu_energy_mj", 0.0),
        peak_memory_mb=measured.get("peak_memory_mb", 0.0),
        bw_utilization_pct=measured.get("bw_utilization_pct", 0.0),
        flop_utilization_pct=measured.get("flop_utilization_pct", 0.0),
        roofline_bound=measured.get("roofline_bound", "unknown"),
        sensitivity_score=sensitivity_score(map_delta, throughput_gain),
        multi_metric_sensitivity=multi_metric_sensitivity_score(
            map_delta,
            recall_delta,
            specificity_delta,
            throughput_gain,
        ),
    )


def write_result_rows(path: str | Path, rows: list[ResultRow]) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=ResultRow.csv_header())
        writer.writeheader()
        for row in rows:
            writer.writerow(row.to_dict())
