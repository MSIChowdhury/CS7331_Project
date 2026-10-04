"""Evaluate the fixed DSVT epoch-80 checkpoint on complete native KITTI validation."""
from scripts.evaluate_native_kitti import main, verify_validation

if __name__ == "__main__":
    raise SystemExit(main("dsvt"))
