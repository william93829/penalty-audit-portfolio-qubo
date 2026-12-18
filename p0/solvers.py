"""Solver wrappers (C annealing kernels, dwave-neal) and hit-rate metrics."""
import ctypes
import math
import os
import subprocess

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_SO = os.path.join(HERE, "libsa.so")
if not os.path.exists(_SO) or os.path.getmtime(_SO) < os.path.getmtime(os.path.join(HERE, "sa.c")):
    subprocess.check_call(["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-o", _SO,
                           os.path.join(HERE, "sa.c"), "-lm"])
_lib = ctypes.CDLL(_SO)
_D = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
_I32 = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
_P64 = ctypes.POINTER(ctypes.c_int64)
_lib.sa_flip.argtypes = [ctypes.c_int, _D, _D, ctypes.c_int, _D, ctypes.c_int, ctypes.c_uint64,
                         ctypes.c_int, _I32, _P64, _P64]
_lib.sa_swap.argtypes = [ctypes.c_int, _D, _D, ctypes.c_int, _D, ctypes.c_int, ctypes.c_uint64,
                         ctypes.c_int, ctypes.c_int, _I32, _P64, _P64]

LO_MULT = (0.1, 1.0, 10.0)
HI_MULT = (0.1, 1.0, 10.0, 100.0)
SCHED_GRID = [(lo, hi) for lo in LO_MULT for hi in HI_MULT]  # lo outer, hi inner (tie order)


def sym(b):
    return np.ascontiguousarray(b + b.T, dtype=np.float64)


def base_range(a, b):
    """B2 methods.default_beta_range with cold_factor = 1 (neal-like)."""
    B = b + b.T
    fields = np.abs(a) + np.abs(B).sum(axis=1)
    nz = np.abs(np.concatenate([a, B[np.triu_indices(len(a), 1)]]))
    nz = nz[nz > 0]
    return math.log(2) / fields.max(), math.log(100) / nz.min()


def betas_geom(lo, hi, L):
    return np.ascontiguousarray(np.geomspace(lo, hi, L), dtype=np.float64)


def run_flip(a, b, K, L, beta_lo, beta_hi, reads, seed, betas=None):
    n = len(a)
    bt = betas if betas is not None else betas_geom(beta_lo, beta_hi, L)
    out = np.zeros((reads, n), dtype=np.int32)
    acc, inf = ctypes.c_int64(0), ctypes.c_int64(0)
    _lib.sa_flip(n, np.ascontiguousarray(a, np.float64), sym(b), len(bt), bt, reads,
                 int(seed) & ((1 << 64) - 1), K, out, ctypes.byref(acc), ctypes.byref(inf))
    return out, dict(acc_rate=acc.value / (reads * len(bt) * n), infeas_frac=inf.value / (reads * len(bt)))


def run_swap(a, b, K, L, beta_lo, beta_hi, reads, seed, check=False, betas=None):
    n = len(a)
    bt = betas if betas is not None else betas_geom(beta_lo, beta_hi, L)
    out = np.zeros((reads, n), dtype=np.int32)
    acc, viol = ctypes.c_int64(0), ctypes.c_int64(0)
    _lib.sa_swap(n, np.ascontiguousarray(a, np.float64), sym(b), len(bt), bt, reads,
                 int(seed) & ((1 << 64) - 1), K, int(check), out, ctypes.byref(acc), ctypes.byref(viol))
    return out, dict(acc_rate=acc.value / (reads * len(bt) * n), violations=viol.value)


def run_neal_default(a, b, L, reads, seed):
    """S3: dwave-neal 0.6.0, only num_reads, num_sweeps, seed given (all other defaults)."""
    import neal
    n = len(a)
    Q = {(i, i): float(a[i]) for i in range(n)}
    for i in range(n):
        for j in range(i + 1, n):
            Q[(i, j)] = float(b[i, j])
    ss = neal.SimulatedAnnealingSampler().sample_qubo(Q, num_reads=reads, num_sweeps=L,
                                                      seed=int(seed) % (2 ** 31))
    order = [ss.variables.index(i) for i in range(n)]
    return ss.record.sample[:, order].astype(np.int32)


def run_neal_sched(a, b, L, beta_lo, beta_hi, reads, seed):
    """G5 cross-check only: neal with an explicit geometric beta_range."""
    import neal
    n = len(a)
    Q = {(i, i): float(a[i]) for i in range(n)}
    for i in range(n):
        for j in range(i + 1, n):
            Q[(i, j)] = float(b[i, j])
    ss = neal.SimulatedAnnealingSampler().sample_qubo(Q, num_reads=reads, num_sweeps=L, seed=int(seed) % (2 ** 31),
                                                      beta_range=(beta_lo, beta_hi), beta_schedule_type="geometric")
    order = [ss.variables.index(i) for i in range(n)]
    return ss.record.sample[:, order].astype(np.int32)


def run_sb(a, b, c0, reads, seed):
    """S4: simulated-bifurcation 2.0.0 minimize, binary, agents=reads, other defaults (descriptive)."""
    import torch
    import simulated_bifurcation as sb
    torch.manual_seed(int(seed) % (2 ** 31))
    M = torch.tensor(np.asarray(b, float), dtype=torch.float32)
    v = torch.tensor(np.asarray(a, float), dtype=torch.float32)
    X, _ = sb.minimize(M, v, float(c0), domain="binary", agents=reads, best_only=False, verbose=False,
                       dtype=torch.float32)
    return np.atleast_2d(X.cpu().numpy()).astype(np.int32)


# ---------------- metrics (section 7 + Addendum A1)
def idx_of(X):
    return X.astype(np.int64) @ (1 << np.arange(X.shape[1], dtype=np.int64))


def hit_rate(X, opt, K):
    idx = idx_of(X)
    p = float(np.isin(idx, np.asarray(opt, dtype=np.int64)).mean())
    feas = float((X.sum(axis=1) == K).mean())
    return p, feas


def S95(p, reads=200):
    """Addendum A1: p clipped to [0.5/reads, 1 - 0.5/reads]; result floored at 1 read."""
    pc = min(max(p, 0.5 / reads), 1.0 - 0.5 / reads)
    return max(1.0, math.log(0.05) / math.log(1.0 - pc))


def wilson(p, n, z=1.96):
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def cell_seed(i, K, method, setting, rep):
    """Addendum A1 item 4."""
    import hashlib
    h = hashlib.sha256(f"P0|{i}|{K}|{method}|{setting}|{rep}".encode()).digest()
    return int.from_bytes(h[:8], "little") >> 1
