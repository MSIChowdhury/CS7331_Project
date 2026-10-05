"""Audit the explicit CUDA 12.8 NVRTC override used by sparse INT8 probes."""
import ctypes
import os
from pathlib import Path
from src.data.kitti_manifest import sha256


def nvrtc_identity():
    # LD_PRELOAD makes this the process-global symbol provider. Do not merely
    # query a separate 12.8 library while Cumm continues calling bundled 12.6.
    if os.environ.get("LD_PRELOAD") != "/usr/local/cuda/lib64/libnvrtc.so":
        raise ValueError("Sparse INT8 requires the explicit audited CUDA 12.8 NVRTC preload")
    library = ctypes.CDLL(None)
    major, minor = ctypes.c_int(), ctypes.c_int()
    if library.nvrtcVersion(ctypes.byref(major), ctypes.byref(minor)) != 0:
        raise ValueError("Cannot query active NVRTC")
    count = ctypes.c_int()
    if library.nvrtcGetNumSupportedArchs(ctypes.byref(count)) != 0:
        raise ValueError("Cannot query NVRTC targets")
    targets = (ctypes.c_int * count.value)()
    if library.nvrtcGetSupportedArchs(targets) != 0:
        raise ValueError("Cannot query NVRTC targets")
    class DlInfo(ctypes.Structure):
        _fields_ = [("fname", ctypes.c_char_p), ("fbase", ctypes.c_void_p),
                    ("sname", ctypes.c_char_p), ("saddr", ctypes.c_void_p)]
    info = DlInfo()
    libc = ctypes.CDLL(None)
    libc.dladdr.argtypes = [ctypes.c_void_p, ctypes.POINTER(DlInfo)]
    if not libc.dladdr(ctypes.cast(library.nvrtcCompileProgram, ctypes.c_void_p), ctypes.byref(info)):
        raise ValueError("Cannot resolve active compiler symbol")
    path = Path(info.fname.decode()).resolve()
    if (major.value, minor.value) != (12, 8) or 120 not in targets or path.parent != Path("/usr/local/cuda/lib64").resolve():
        raise ValueError("Active NVRTC does not match the pinned Blackwell-compatible toolkit")
    builtins = Path("/usr/local/cuda/lib64/libnvrtc-builtins.so").resolve()
    return {"version": [major.value, minor.value], "supported_architectures": list(targets),
            "symbol_provider": str(path), "sha256": sha256(path),
            "builtins": str(builtins), "builtins_sha256": sha256(builtins),
            "ld_preload": os.environ["LD_PRELOAD"]}
