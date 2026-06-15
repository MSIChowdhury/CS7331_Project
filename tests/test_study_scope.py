import ast
from pathlib import Path


def test_phase_b_study_modules_do_not_import_baselines():
    for path in Path("src/study").glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert node.module is None or not node.module.startswith("src.baselines"), path
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("src.baselines"), path
