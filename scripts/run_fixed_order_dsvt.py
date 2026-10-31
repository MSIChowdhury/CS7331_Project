"""Run a pinned DSVT entry point on the fixed-order encoder and stamp its record.

Usage: python -m scripts.run_fixed_order_dsvt [--stamp RECORD] MODULE [ARGS...]
RECORD is a file name inside the target's --output directory (for example accuracy.json).
The target module is unchanged; src/pipeline/fixed_order_dsvt.py is installed first.
"""
import importlib
import sys
from pathlib import Path
from src.pipeline.fixed_order_dsvt import install, stamp


def main():
    args = sys.argv[1:]
    record = None
    if args[:1] == ["--stamp"]:
        record, args = args[1], args[2:]
    if not args:
        raise SystemExit(__doc__)
    install()
    module = importlib.import_module(args[0])
    sys.argv = [module.__file__] + args[1:]
    result = module.main()
    if record:
        stamp(Path(args[args.index("--output") + 1]) / record)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
