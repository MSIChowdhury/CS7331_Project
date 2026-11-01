"""Run a pinned DSVT entry point on the explicit-projection native path and stamp its record.

Usage: python -m scripts.run_native_dsvt [--stamp PATH] MODULE [ARGS...]
Installs the fixed-order DSVT encoder and src/pipeline/native_dsvt.py, runs MODULE.main(), then stamps
PATH with both. Target modules are unchanged.
"""
import importlib
import sys
from pathlib import Path
from src.pipeline import fixed_order_dsvt, native_dsvt


def main():
    args = sys.argv[1:]
    record = None
    if args[:1] == ["--stamp"]:
        record, args = Path(args[1]), args[2:]
    if not args:
        raise SystemExit(__doc__)
    fixed_order_dsvt.install()
    native_dsvt.install()
    module = importlib.import_module(args[0])
    sys.argv = [module.__file__] + args[1:]
    result = module.main()
    if record:
        native_dsvt.stamp(record)
        fixed_order_dsvt.stamp(record)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
