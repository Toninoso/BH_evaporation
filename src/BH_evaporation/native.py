"""The C++ solver, called from Python with the same arguments as fast.py.

It is compiled on first use if g++ (or clang++ outside Windows) is there. Without a compiler, transmission() uses fast.py instead:
the same method and the same results, only slower.
"""
import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np

from . import fast, precise
from .fast import Result

CPP = Path(__file__).parent / "cpp"
FLAGS = ["-std=c++17", "-O3", "-march=native", "-fcx-limited-range", "-shared", "-pthread"]
FLAGS += ["-static"] if sys.platform == "win32" else ["-fPIC"]
_function, _failed = None, False


def _compiler():
    return shutil.which("g++") or (shutil.which("clang++") if sys.platform != "win32" else None)


def library():
    """Where the compiled library belongs: in the user's cache, with a name that depends on the sources, the compiler flags and the computer."""
    if sys.platform == "win32":
        folder = os.environ.get("LOCALAPPDATA") or tempfile.gettempdir()
    elif sys.platform == "darwin":
        folder = Path.home() / "Library" / "Caches"
    else:
        folder = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    text = b"".join((CPP / name).read_bytes() for name in ("library.cpp", "greybody.hpp"))
    text += repr((FLAGS, _compiler(), platform.machine(), platform.node())).encode()
    return Path(folder) / "BH_evaporation" / f"greybody_{hashlib.sha256(text).hexdigest()[:16]}{'.dll' if sys.platform == 'win32' else '.so'}"


def build():
    """Compile the library for this computer."""
    if _compiler() is None:
        raise RuntimeError("no C++ compiler found")
    target = library()
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as folder:
        fresh = Path(folder) / target.name
        done = subprocess.run([_compiler(), *FLAGS, str(CPP / "library.cpp"), "-o", str(fresh)], capture_output=True, text=True, errors="replace")
        if done.returncode:
            raise RuntimeError(f"the C++ compiler failed: {done.stderr[-500:]}")
        fresh.replace(target)


def _load():
    global _function
    if _function is None:
        if not library().exists():
            build()
        _function = ctypes.CDLL(str(library())).greybody_transmission
        real = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
        whole = np.ctypeslib.ndpointer(np.intc, flags="C_CONTIGUOUS")
        _function.argtypes = [ctypes.c_longlong, real, real, real, real, whole, ctypes.c_double, ctypes.c_int, real]
        _function.restype = None
    return _function


def available():
    """True if the C++ solver works on this computer. If not, transmission() uses fast.py."""
    global _failed
    if _function is None and not _failed:
        try:
            _load()
        except (RuntimeError, OSError, AttributeError) as problem:
            _failed = True
            if _compiler():
                warnings.warn(f"the C++ solver is not used: {problem}")
    return not _failed


def transmission(spin, x, mu, ell, sign=1, tol=1e-10, limit=1e-8, fallback=True, threads=0):
    """As fast.transmission; here spin may be an array too. threads=0 uses all cores."""
    arrays = np.broadcast_arrays(*(np.asarray(v, float) for v in (spin, x, mu, ell, sign)))
    shape = arrays[0].shape
    spin, x, mu, ell, sign = (np.ascontiguousarray(v).ravel() for v in arrays)
    good = np.isin(spin, (0, 0.5, 1, 2)) & np.isfinite(x) & (x > 0) & (mu >= 0) & (x >= mu)
    good &= (ell >= spin) & ((ell - spin) % 1 == 0) & (abs(sign) == 1) & ((spin < 1) | (mu == 0))
    if not good.all():
        i = np.flatnonzero(~good)[0]
        raise ValueError(f"invalid wave: spin={spin[i]}, x={x[i]}, mu={mu[i]}, ell={ell[i]}, sign={sign[i]}")
    out = np.empty((len(x), 5))
    if not available():
        for s in np.unique(spin):
            some = spin == s
            out[some] = np.stack(fast.transmission(s, x[some], mu[some], ell[some], sign[some], tol, limit, fallback), 1)
        return Result(*(v.reshape(shape)[()] for v in out.T))
    _load()(len(x), spin, x, mu, ell, sign.astype(np.intc), tol, threads, out)
    if fallback:
        for i in np.flatnonzero(~(out[:, 2] <= limit)):
            p = precise.transmission(float(spin[i]), float(x[i]), float(mu[i]), float(ell[i]),
                                     int(sign[i]), digits=18, check=False)
            out[i] = float(p.Gamma), float(p.Reflection), 1e-16, p.radius, -p.steps
    return Result(*(v.reshape(shape)[()] for v in out.T))
