"""Run a pinned lowered-family entry point on the operand-first glue and stamp its record.

Usage: python -m scripts.run_fast_lowering [--stamp PATH] MODULE [ARGS...]
PATH is the record to stamp after MODULE.main() returns. The fixed-order DSVT encoder is installed as
well (it only affects DynamicVoxelVFE); DSVT records also receive its stamp. Target modules are unchanged.
"""
import importlib
import json
import sys
from pathlib import Path
from src.pipeline import fast_lowering, fixed_order_dsvt


def main():
    args = sys.argv[1:]
    record = None
    if args[:1] == ["--stamp"]:
        record, args = Path(args[1]), args[2:]
    if not args:
        raise SystemExit(__doc__)
    fixed_order_dsvt.install()
    fast_lowering.install()
    module = importlib.import_module(args[0])
    sys.argv = [module.__file__] + args[1:]
    result = module.main()
    if record:
        fast_lowering.stamp(record)
        content = json.loads(record.read_text())
        if "dsvt" in (content.get("pipeline"), content.get("configuration", "").split("_")[0]):
            fixed_order_dsvt.stamp(record)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
