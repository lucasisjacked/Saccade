"""ctypes bindings for the compiled core (csrc/saccade_core.c)."""
from __future__ import annotations

import ctypes as C
import glob
import os
import subprocess
import sys
import sysconfig

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SOURCE = os.path.join(ROOT, "csrc", "saccade_core.c")

KIND = {"neuron": 0, "poisson": 1, "train": 2}
MODEL = {"lif_delta": 0, "lif_cuba": 1, "lif_coba": 2}
METHOD = {"exact": 0, "euler": 1, "exponential_euler": 2}
PORT = {"v": 0, "ge": 1, "gi": 2}
MODE = {"dense": 0, "sparse": 1, "auto": 2}

P_I32 = C.POINTER(C.c_int32)
P_I64 = C.POINTER(C.c_int64)
P_F64 = C.POINTER(C.c_double)
P_U8 = C.POINTER(C.c_uint8)


class PopParams(C.Structure):
    _fields_ = [
        ("kind", C.c_int64), ("n", C.c_int64), ("model", C.c_int64), ("method", C.c_int64),
        ("flag_v", C.c_int64), ("flag_ge", C.c_int64), ("flag_gi", C.c_int64), ("reset_g", C.c_int64),
        ("mode", C.c_int64), ("ref_steps", C.c_int64), ("ref_arr", P_I32),
        ("v_rest", C.c_double), ("v_reset", C.c_double), ("v_th", C.c_double),
        ("tau_m", C.c_double), ("tau_e", C.c_double), ("tau_i", C.c_double),
        ("E_e", C.c_double), ("E_i", C.c_double),
        ("i_ext", C.c_double), ("i_ext_arr", P_F64),
        ("rate_hz", C.c_double),
        ("train_len", C.c_int64), ("train_step", P_I64), ("train_id", P_I32),
    ]


class Group(C.Structure):
    _fields_ = [("delay", C.c_int64), ("nrows", C.c_int64), ("rowptr", P_I64), ("post", P_I32), ("w", P_F64)]


def _candidates():
    pats = ["_saccade_core*.so", "_saccade_core*.dylib", "_saccade_core*.pyd", "_saccade_core*.dll",
            "libsaccade_core*.so"]
    out = []
    for d in (HERE, os.path.join(ROOT, "build")):
        for pat in pats:
            out += glob.glob(os.path.join(d, pat))
    return out


def build(dest=None, flags=None):
    """Compile the core with the system C compiler (development use; `pip install .` does this too)."""
    cc = os.environ.get("CC", "gcc")
    dest = dest or os.path.join(HERE, "_saccade_core.so")
    flags = flags or os.environ.get("SACCADE_CFLAGS", "-O3 -march=native -ffast-math -fno-finite-math-only").split()
    cmd = [cc, *flags, "-shared", "-fPIC", SOURCE, "-o", dest, "-lm"]
    subprocess.check_call(cmd)
    return dest


def _load():
    found = _candidates()
    if not found:
        if os.path.exists(SOURCE):
            found = [build()]
        else:
            raise ImportError("compiled core not found; install the package with `pip install .`")
    lib = C.CDLL(found[0])
    lib.sac_create.restype = C.c_void_p
    lib.sac_create.argtypes = [C.c_double, C.c_uint64]
    lib.sac_last_error.restype = C.c_char_p
    lib.sac_add_pop.argtypes = [C.c_void_p, C.POINTER(PopParams)]
    lib.sac_add_projection.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_int, C.c_int, C.POINTER(Group)]
    lib.sac_add_drive.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_int, P_I32, C.c_double, C.c_double, C.c_int64]
    lib.sac_add_spike_monitor.argtypes = [C.c_void_p, C.c_int, P_U8]
    lib.sac_add_state_monitor.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_int, P_I32, C.c_int64]
    lib.sac_set_state.argtypes = [C.c_void_p, C.c_int, C.c_int, P_F64]
    lib.sac_get_state.argtypes = [C.c_void_p, C.c_int, C.c_int, P_F64]
    lib.sac_step.restype = C.c_int64
    lib.sac_step.argtypes = [C.c_void_p]
    lib.sac_pop_active.restype = C.c_int64
    lib.sac_pop_active.argtypes = [C.c_void_p, C.c_int]
    lib.sac_pop_sparse.argtypes = [C.c_void_p, C.c_int]
    lib.sac_spike_count.restype = C.c_int64
    lib.sac_spike_count.argtypes = [C.c_void_p, C.c_int]
    lib.sac_spike_copy.argtypes = [C.c_void_p, C.c_int, P_I64, P_I32]
    lib.sac_spike_clear.argtypes = [C.c_void_p, C.c_int]
    lib.sac_state_count.restype = C.c_int64
    lib.sac_state_count.argtypes = [C.c_void_p, C.c_int]
    lib.sac_state_copy.argtypes = [C.c_void_p, C.c_int, P_F64]
    lib.sac_state_clear.argtypes = [C.c_void_p, C.c_int]
    lib.sac_total_spikes.restype = C.c_int64
    lib.sac_total_spikes.argtypes = [C.c_void_p]
    lib.sac_test_binom.argtypes = [C.c_int64, C.c_double, C.c_int64, C.c_uint64, P_I64]
    lib.sac_run.argtypes = [C.c_void_p, C.c_int64]
    lib.sac_reset.argtypes = [C.c_void_p, C.c_uint64]
    lib.sac_free.argtypes = [C.c_void_p]
    return lib


lib = _load()


def check(code: int) -> int:
    if code < 0:
        raise RuntimeError(lib.sac_last_error().decode())
    return code
