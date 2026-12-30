"""Compiling a generated file and loading it. Libraries are cached by the hash of everything that went in."""
from __future__ import annotations

import ctypes as C
import functools
import hashlib
import os
import platform
import subprocess
import tempfile
import time

RUNTIME = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runtime")
DEFAULT_FLAGS = "-O3 -march=native -ffast-math -fno-finite-math-only"

P_I32 = C.POINTER(C.c_int32)
P_I64 = C.POINTER(C.c_int64)
P_F64 = C.POINTER(C.c_double)


def cache_dir() -> str:
    d = os.environ.get("SACCADE_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "saccade_myriad")
    os.makedirs(d, exist_ok=True)
    return d


@functools.lru_cache(maxsize=None)
def _compiler_tag(cc: str) -> str:
    version = subprocess.run([cc, "--version"], capture_output=True, text=True, check=True).stdout
    cpu = platform.machine()
    try:                                   # -march=native output depends on the processor
        with open("/proc/cpuinfo") as f:
            cpu += next((line for line in f if line.startswith("flags")), "")
    except OSError:
        cpu += platform.processor()
    return version + cpu


@functools.lru_cache(maxsize=None)
def _header() -> str:
    with open(os.path.join(RUNTIME, "myriad_rt.h")) as f:
        return f.read()


def compile_source(source: str) -> str:
    """Returns the path of the shared library for this source, compiling it if needed."""
    cc = os.environ.get("CC", "gcc")
    flags = os.environ.get("SACCADE_CFLAGS", DEFAULT_FLAGS).split()
    key = hashlib.sha256("\0".join([source, _header(), " ".join(flags), _compiler_tag(cc)]).encode()).hexdigest()[:24]
    base = os.path.join(cache_dir(), "net_" + key)
    lib = base + ".so"
    if os.path.exists(lib):
        return lib
    with open(base + ".c", "w") as f:
        f.write(source)
    fd, tmp = tempfile.mkstemp(suffix=".so", dir=cache_dir())
    os.close(fd)
    cmd = [cc, *flags, "-std=gnu11", "-fPIC", "-shared", "-fvisibility=hidden", "-fopenmp-simd", "-I", RUNTIME,
           base + ".c", "-o", tmp, "-lm"]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode:
        os.unlink(tmp)
        raise RuntimeError(f"compiling the model failed (source kept in {base}.c):\n{res.stderr[:4000]}")
    os.replace(tmp, lib)
    return lib


@functools.lru_cache(maxsize=None)
def load(path: str):
    lib = C.CDLL(path)
    lib.myr_create.restype = C.c_void_p
    lib.myr_create.argtypes = [C.c_uint64, C.c_int, P_I64, C.c_int, C.c_int, P_I64, C.c_int, P_I64]
    lib.myr_free.argtypes = [C.c_void_p]
    lib.myr_reset.argtypes = [C.c_void_p, C.c_uint64]
    lib.myr_step.restype = C.c_int64
    lib.myr_step.argtypes = [C.c_void_p]
    lib.myr_active.restype = C.c_int64
    lib.myr_active.argtypes = [C.c_void_p, C.c_int]
    lib.myr_spike_count.restype = C.c_int64
    lib.myr_spike_count.argtypes = [C.c_void_p, C.c_int]
    lib.myr_spike_copy.argtypes = [C.c_void_p, C.c_int, P_I64, P_I32]
    lib.myr_spike_clear.argtypes = [C.c_void_p, C.c_int]
    lib.myr_state_count.restype = C.c_int64
    lib.myr_state_count.argtypes = [C.c_void_p, C.c_int]
    lib.myr_state_copy.argtypes = [C.c_void_p, C.c_int, P_F64]
    lib.myr_state_clear.argtypes = [C.c_void_p, C.c_int]
    lib.myr_run.restype = C.c_int
    lib.myr_run.argtypes = [C.c_void_p, C.POINTER(C.c_void_p), P_I64, P_F64, C.c_int64]
    return lib


def timed_compile(source: str):
    t0 = time.perf_counter()
    path = compile_source(source)
    return load(path), time.perf_counter() - t0
