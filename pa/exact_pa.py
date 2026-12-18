"""PA exact computations with two independent methods (C Gray code; numpy chunked)."""
import ctypes
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_lib = ctypes.CDLL(os.path.join(HERE, "libenum.so"))
_D = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
_I64 = np.ctypeslib.ndpointer(np.int64, flags="C_CONTIGUOUS")
_lib.enum_all.argtypes = [ctypes.c_int, _D, _D, ctypes.c_int, _D, _D, _I64]
_lib.enum_all.restype = ctypes.c_int64


def method1(a, b, K):
    n = len(a)
    B = np.ascontiguousarray(b + b.T)
    nf = math.comb(n, K)
    minc = np.empty(n + 1)
    fe = np.empty(nf)
    fc = np.empty(nf, dtype=np.int64)
    got = _lib.enum_all(n, np.ascontiguousarray(a, float), B, K, minc, fe, fc)
    assert got == nf
    return finish(a, b, K, minc, fe, fc)


def method2(a, b, K, chunk=1 << 18):
    n = len(a)
    minc = np.full(n + 1, np.inf)
    fe, fc = [], []
    for s in range(0, 1 << n, chunk):
        k = np.arange(s, min(s + chunk, 1 << n), dtype=np.int64)
        X = ((k[:, None] >> np.arange(n)) & 1).astype(np.float64)
        E = X @ a + ((X @ b) * X).sum(1)
        c = X.sum(1).astype(int)
        np.minimum.at(minc, c, E)
        m = c == K
        fe.append(E[m])
        fc.append(k[m])
    return finish(a, b, K, minc, np.concatenate(fe), np.concatenate(fc))


def finish(a, b, K, minc, fe, fc):
    """Exact re-evaluation of the best feasible candidates removes any accumulated drift."""
    n = len(a)
    order = np.argsort(fe)[:64]

    def ex(code):
        x = ((code >> np.arange(n)) & 1).astype(float)
        return float(x @ a + x @ b @ x)

    cand = sorted((ex(int(fc[j])), int(fc[j])) for j in order)
    fstar = cand[0][0]
    tol = 1e-12 * max(1.0, abs(fstar))
    opt = sorted(c for v, c in cand if v <= fstar + tol)
    amin = max((fstar - minc[c]) / (c - K) ** 2 for c in range(n + 1) if c != K)
    return dict(fstar=fstar, opt=opt, amin=float(amin), feasE=np.sort(fe), minc=np.asarray(minc, float).tolist())
