from src.common import ResultRow


def test_result_row_header_matches_dict_keys():
    row = ResultRow(experiment="smoke", network="yolov9c")
    assert ResultRow.csv_header() == list(row.to_dict().keys())
    assert "map_50_95" in ResultRow.csv_header()
    assert "fppi" in ResultRow.csv_header()
    assert "multi_metric_sensitivity" in ResultRow.csv_header()
