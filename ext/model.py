"""QUBO, exact solution and the stock-selection strategies of the extension backtest.

Re-uses (read only) the paper's code: pa/common.py (QUBO helpers, penalty rules H1/H10), pa/exact_pa.py
(exhaustive enumeration, two independent methods) and p0/solvers.py (C annealers, neal wrapper).
"""
import os
import sys

import numpy as np
from scipy.optimize import minimize

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "pa"))
sys.path.insert(0, os.path.join(ROOT, "p0"))
import common as C  # noqa: E402
import exact_pa as X  # noqa: E402
import solvers as S  # noqa: E402

K = 5
L_SA = 512          # sweeps for tuned SA (G) and exchange SA (S2), as in the paper
L_NEAL = 1000       # sweeps for neal default (P1, P10, R): run length of 2602.14827
READS = 200
BEST_OF = (10, 200)
H6_START, H6_TARGET, H6_READS, H6_L = 0.01, 0.90, 100, 512
AMIN_FLOOR = 0.05   # G uses A = 1.1 * max(A_min, 0.05 sigma_F)
STOCH = ("G", "P1", "P10", "R", "S2", "RND")


def build_qubo(mu, Sigma, lam, A, K):
    """Course form (W10 p9): Q_ii = -mu_i + lam*Sigma_ii + A(1-2K); Q_ij = 2 lam Sigma_ij + 2A (i<j); offset A K^2."""
    n = len(mu)
    Q = np.triu(2.0 * lam * Sigma + 2.0 * A, k=1)
    Q[np.diag_indices(n)] = -mu + lam * np.diag(Sigma) + A * (1 - 2 * K)
    return Q, A * K * K


def problem(mu, Sigma, q):
    """Objective f(x) = q x'Sigma x - mu'x in the paper's (a, b) form, its exact solution and penalty settings."""
    a, b = C.objective_qubo(mu, Sigma, q)
    ex = X.method1(a, b, K)
    fe = ex["feasE"]
    p = dict(a=a, b=b, n=len(mu), K=K, q=q, fstar=ex["fstar"], opt=ex["opt"], amin=ex["amin"], feasE=fe,
             sigF=float(np.std(fe)), s=C.obj_scale(a, b))
    p["A_G"] = 1.1 * max(p["amin"], AMIN_FLOOR * p["sigF"])
    p["H1"] = C.h1(mu, Sigma, q, len(mu))
    p["H10"] = C.h10_qiskit(mu, Sigma, q)
    return p


def f_obj(p, Xb):
    Xb = np.atleast_2d(Xb).astype(float)
    return Xb @ p["a"] + ((Xb @ p["b"]) * Xb).sum(1)


def rank_of(p, idx):
    x = np.zeros(p["n"])
    x[idx] = 1
    return float(C.rank_pct(p, f_obj(p, x))[0])


def code_to_idx(code, n):
    return np.flatnonzero((int(code) >> np.arange(n)) & 1)


def repair(p, x):
    """Greedy repair to exactly K assets on the objective f (protocol 'no feasible sample' rule)."""
    x = x.astype(float).copy()
    while x.sum() > p["K"]:
        cands = np.flatnonzero(x)
        vals = [f_obj(p, np.where(np.arange(p["n"]) == i, 0, x))[0] for i in cands]
        x[cands[int(np.argmin(vals))]] = 0
    while x.sum() < p["K"]:
        cands = np.flatnonzero(x == 0)
        vals = [f_obj(p, np.where(np.arange(p["n"]) == i, 1, x))[0] for i in cands]
        x[cands[int(np.argmin(vals))]] = 1
    return np.flatnonzero(x)


def pick(p, Xr, A):
    """Best-of-R selection for R in BEST_OF: lowest objective among feasible reads; else repair the best
    penalised read. Returns {R: (idx, repaired)} plus the feasible share of all reads."""
    Xr = np.asarray(Xr)
    out = {}
    for R in BEST_OF:
        sub = Xr[:R]
        ok = sub.sum(1) == p["K"]
        if ok.any():
            f = f_obj(p, sub[ok])
            out[R] = (np.flatnonzero(sub[ok][int(np.argmin(f))]), False)
        else:
            pen = f_obj(p, sub) + A * (sub.sum(1) - p["K"]) ** 2
            out[R] = (repair(p, sub[int(np.argmin(pen))]), True)
    return out, float((Xr.sum(1) == p["K"]).mean())


def run_neal(p, A, L, reads, seed):
    a2, b2, _ = C.penalised(p["a"], p["b"], A, p["K"])
    return S.run_neal_default(a2, b2, L, reads, seed)


def run_sa(p, A, mult, L, reads, seed):
    a2, b2, _ = C.penalised(p["a"], p["b"], A, p["K"])
    lo, hi = S.base_range(a2, b2)
    return S.run_flip(a2, b2, p["K"], L, lo * mult[0], hi * mult[1], reads, seed)[0]


def run_swap(p, mult, L, reads, seed):
    lo, hi = S.base_range(p["a"], p["b"])
    return S.run_swap(p["a"], p["b"], p["K"], L, lo * mult[0], hi * mult[1], reads, seed)[0]


def h6(p, seed):
    """Practical rule: double A from 0.01*s until neal (defaults, 512 sweeps, 100 reads) is >= 90% feasible."""
    A = H6_START * p["s"]
    for k in range(80):
        Xr = run_neal(p, A, H6_L, H6_READS, seed + k)
        if (Xr.sum(1) == p["K"]).mean() >= H6_TARGET:
            return A, k + 1
        A *= 2.0
    return float("nan"), 80


def tune_key(p, Xr):
    hit, feas = S.hit_rate(Xr, p["opt"], p["K"])
    ok = Xr.sum(1) == p["K"]
    rk = float(np.median(C.rank_pct(p, f_obj(p, Xr[ok])))) if ok.any() else 1.0
    return (hit, feas, -rk)


def tune(dev_probs, seed):
    """Schedule multipliers for G (SA at A_G) and S2 (exchange SA), chosen on development problems only."""
    res = {}
    for name in ("G", "S2"):
        best = None
        for mult in S.SCHED_GRID:
            vals = []
            for j, p in enumerate(dev_probs):
                Xr = run_sa(p, p["A_G"], mult, L_SA, 100, seed + j) if name == "G" else run_swap(p, mult, L_SA, 100, seed + j)
                vals.append(tune_key(p, Xr))
            m = tuple(float(np.median([v[i] for v in vals])) for i in range(3))
            if best is None or m > best[0]:
                best = (m, mult)
        res[name] = dict(mult=best[1], key=best[0])
    return res


def min_var_weights(Sigma):
    n = len(Sigma)
    cons = ({"type": "eq", "fun": lambda w: w.sum() - 1.0},)
    r = minimize(lambda w: w @ Sigma @ w, np.full(n, 1.0 / n), bounds=[(0, 1)] * n, constraints=cons,
                 method="SLSQP", options=dict(ftol=1e-12, maxiter=500))
    w = np.clip(r.x, 0, None)
    return w / w.sum()


def select_all(p, Sigma, tuned, seed):
    """All strategies for one period and one seed. Returns {strategy: (weights over the n assets, diagnostics)}."""
    n = p["n"]
    out = {}

    def eq(idx):
        w = np.zeros(n)
        w[idx] = 1.0 / len(idx)
        return w

    for nm, A, runner in (("G", p["A_G"], lambda A, s: run_sa(p, A, tuned["G"]["mult"], L_SA, READS, s)),
                          ("P1", p["H1"], lambda A, s: run_neal(p, A, L_NEAL, READS, s)),
                          ("P10", p["H10"], lambda A, s: run_neal(p, A, L_NEAL, READS, s))):
        Xr = runner(A, seed + {"G": 11, "P1": 22, "P10": 33}[nm])
        sel, feas = pick(p, Xr, A)
        for R, (idx, rep) in sel.items():
            out[f"{nm}@{R}"] = (eq(idx), dict(A=A, A_over_amin=A / p["amin"] if p["amin"] > 0 else None,
                                             A_over_sigF=A / p["sigF"], feas=feas, repaired=rep, rank=rank_of(p, idx)))
    A6, it = h6(p, seed + 777)
    if A6 == A6:
        Xr = run_neal(p, A6, L_NEAL, READS, seed + 778)
        sel, feas = pick(p, Xr, A6)
        for R, (idx, rep) in sel.items():
            out[f"R@{R}"] = (eq(idx), dict(A=A6, A_over_amin=A6 / p["amin"] if p["amin"] > 0 else None,
                                          A_over_sigF=A6 / p["sigF"], feas=feas, repaired=rep, h6_iters=it,
                                          rank=rank_of(p, idx)))
    Xr = run_swap(p, tuned["S2"]["mult"], L_SA, READS, seed + 999)
    sel, feas = pick(p, Xr, 0.0)
    for R, (idx, rep) in sel.items():
        out[f"S2@{R}"] = (eq(idx), dict(feas=feas, repaired=rep, rank=rank_of(p, idx)))
    rng = np.random.default_rng(seed + 4242)
    idx = np.sort(rng.choice(n, size=p["K"], replace=False))
    out["RND"] = (eq(idx), dict(rank=rank_of(p, idx)))
    return out


def deterministic(p, Sigma):
    n = p["n"]
    idx = code_to_idx(p["opt"][0], n)  # ties: smallest bit code
    w = np.zeros(n)
    w[idx] = 1.0 / len(idx)
    return {"X": (w, dict(rank=0.0, n_opt=len(p["opt"]))),
            "EW": (np.full(n, 1.0 / n), {}),
            "MV": (min_var_weights(Sigma), {})}
