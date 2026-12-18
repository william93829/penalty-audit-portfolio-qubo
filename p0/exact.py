"""Base helpers: instances, QUBO, two independent exhaustive solvers, A_min and audit settings for N = 16."""
import itertools
import math
import numpy as np

from datagen import generate, window_stats, DEV_SEEDS, N_ASSETS

N = 16
KS = (4, 8)
WINDOW_ENDS = (120, 240, 360, 480, 600)
CAL = (0, 5, 10, 3)
SPARE = (14,)
CHECK = (1, 2, 4, 6, 7, 8, 9, 11, 12, 13)
GRID = (0.5, 1.1, 1.5, 2.0, 4.0, 8.0, 16.0, 64.0, 256.0)
VAR_R = (1.1, 1.5, 2.0, 4.0, 8.0, 16.0, 64.0)  # variation range (section 7)


def raw_instances():
    """15 (mu, Sigma) ordered by (seed, end)."""
    out = []
    for seed in DEV_SEEDS:
        R = generate(seed)
        for e in WINDOW_ENDS:
            mu, S = window_stats(R, e, N)
            out.append(dict(seed=seed, end=e, mu=mu, Sigma=S))
    assert len(out) == 15
    return out


def q_star(mu, S, K):
    n = len(mu)
    w = K / n
    return w * np.abs(mu).sum() / (w * w * S.sum())


def q_rule(insts, K):
    return float(np.median([q_star(insts[i]["mu"], insts[i]["Sigma"], K) for i in CAL]))


def objective_qubo(mu, S, q):
    a = q * np.diag(S) - mu
    b = np.triu(2.0 * q * S, k=1)
    return a.astype(float), b.astype(float)


def penalised(a, b, A, K):
    n = len(a)
    return a + A * (1.0 - 2.0 * K), b + np.triu(np.full((n, n), 2.0 * A), k=1), A * K * K


_BITS = None


def bits():
    global _BITS
    if _BITS is None:
        k = np.arange(2 ** N, dtype=np.int64)
        _BITS = ((k[:, None] >> np.arange(N)[None, :]) & 1).astype(np.float64)
    return _BITS


def energies(a, b, c0=0.0):
    X = bits()
    return X @ a + np.einsum("ki,ij,kj->k", X, b, X) + c0


# ---------------- solver (i): vectorised over all 2^N strings
def exact_full(a, b, K):
    X = bits()
    f = energies(a, b)
    cnt = X.sum(axis=1)
    feas = cnt == K
    fstar = f[feas].min()
    tol = 1e-12 * max(1.0, abs(fstar))
    opt = np.flatnonzero(feas & (f <= fstar + tol))
    d = cnt - K
    inf = ~feas
    amin = np.max((fstar - f[inf]) / d[inf] ** 2)
    return dict(fstar=float(fstar), opt=sorted(int(k) for k in opt), amin=float(amin))


# ---------------- solver (ii): grouped by cardinality with itertools.combinations
def exact_by_count(a, b, K):
    n = len(a)
    B = b + b.T
    best = {}
    argset = []
    for c in range(n + 1):
        m = math.inf
        for S in itertools.combinations(range(n), c):
            idx = list(S)
            v = a[idx].sum() + 0.5 * B[np.ix_(idx, idx)].sum()
            if c == K:
                argset.append((v, S))
            if v < m:
                m = v
        best[c] = m
    fstar = best[K]
    tol = 1e-12 * max(1.0, abs(fstar))
    opt = sorted(sum(1 << i for i in S) for v, S in argset if v <= fstar + tol)
    amin = max((fstar - best[c]) / (c - K) ** 2 for c in range(n + 1) if c != K)
    return dict(fstar=float(fstar), opt=opt, amin=float(amin))


def max_field(a, b):
    """F = max_i |a_i| + sum_j |B_ij| (H3)."""
    B = b + b.T
    return float(np.max(np.abs(a) + np.abs(B).sum(axis=1)))


def obj_scale(a, b):
    return float(max(np.max(np.abs(a)), np.max(np.abs(b))))


def h1(mu, S, q):
    maxcoeff = max(np.max(np.abs(mu)), np.max(np.abs(q * S)))
    return 2.5 * maxcoeff * N


def h4_c(units, K):
    """B2 rule: smallest c in {0.5,1,2,4,8,16,...} with c*s > A_min on every calibration problem."""
    c = 0.5
    while True:
        if all(c * u["s"] > u["amin"] for u in units):
            return c
        c *= 2.0


def build_problems():
    """Returns dict with q per K, and list of problem dicts (one per instance x K)."""
    insts = raw_instances()
    probs = []
    qs = {}
    for K in KS:
        q = q_rule(insts, K)
        qs[K] = q
        for i, ins in enumerate(insts):
            a, b = objective_qubo(ins["mu"], ins["Sigma"], q)
            ex = exact_full(a, b, K)
            s = obj_scale(a, b)
            unit = ex["amin"] if ex["amin"] > 0 else s
            probs.append(dict(i=i, K=K, q=q, seed=ins["seed"], end=ins["end"], a=a, b=b,
                              mu=ins["mu"], Sigma=ins["Sigma"], fstar=ex["fstar"], opt=ex["opt"],
                              amin=ex["amin"], amin_nonpos=ex["amin"] <= 0, unit=unit, s=s,
                              F=max_field(a, b), H1=h1(ins["mu"], ins["Sigma"], q)))
    for K in KS:
        cal = [p for p in probs if p["K"] == K and p["i"] in CAL]
        c = h4_c(cal, K)
        for p in probs:
            if p["K"] == K:
                p["c4"] = c
                p["H4"] = c * p["s"]
    for p in probs:
        p["H3"] = p["F"]
    return qs, probs


def settings_for(p):
    """All A settings for problem p: grid ('r', value) and audit ('H1','H3','H4')."""
    out = [(f"r{r:g}", r * p["unit"]) for r in GRID]
    out += [("H1", p["H1"]), ("H3", p["H3"]), ("H4", p["H4"])]
    return out
