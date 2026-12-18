"""PA common: instances (synthetic + Taiwan real data), QUBO, exact solutions, A settings.

Data guards: synthetic held-out seeds and real test windows are used only by the test phase of run_pa.py,
which requires PA_ALLOW_TEST=1.
"""
import hashlib
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "p0"))
import exact_pa as X  # noqa: E402

# ---------------------------------------------------------------- synthetic generator (p0/datagen.py, n parametrised)
T_DAYS = 624
SHOCK = (300, 362)
LOOKBACK = 120
WINDOW_ENDS = (120, 240, 360, 480, 600)
DEV_SEEDS = (31001, 31002, 31003)          # P0 development seeds (tuning / calibration)
TEST_SEEDS = (32001, 32002, 32003, 32004)  # reserved in P0; PA test set
CAL_IDX = (0, 5, 10, 3)                     # calibration instances among the 15 dev (seed, end) pairs (as P0)


def generate(seed, n):
    """Identical to p0/datagen.generate for n = 16 (regression-tested)."""
    rng = np.random.default_rng(seed)
    alpha = rng.normal(0.0003, 0.0003, size=n)
    B1 = rng.uniform(0.5, 1.5, size=n)
    B2 = rng.uniform(-0.5, 0.5, size=n)
    sig = rng.uniform(0.010, 0.020, size=n)
    R = np.empty((T_DAYS, n))
    for d in range(T_DAYS):
        shock = SHOCK[0] <= d <= SHOCK[1]
        F1 = rng.normal(-0.003, 0.030) if shock else rng.normal(0.0003, 0.010)
        F2 = rng.normal(0.0, 0.006)
        eps = rng.normal(0.0, 1.0, size=n) * sig * (1.5 if shock else 1.0)
        R[d] = alpha + B1 * F1 + B2 * F2 + eps
    return R


def synth_windows(seeds, n):
    out = []
    for s in seeds:
        R = generate(s, n)
        for e in WINDOW_ENDS:
            W = R[e - LOOKBACK:e]
            out.append(dict(src="synth", cluster=f"s{s}_e{e}", mu=W.mean(0), Sigma=np.cov(W, rowvar=False, ddof=1), R=W))
    return out


# ---------------------------------------------------------------- real data (NCCU AI QC Lab repo, commit pinned)
REAL_REPO = os.environ.get("PA_REAL_REPO", os.path.expanduser("~/qiqa_data/tw"))
REAL_COMMIT = "12bd06218069b6298a9e508d8f884ecf47f7e082"
REAL_START = "2019-01-01"
REAL_NWIN = 14
REAL_DEV = (0, 1, 2)                 # first 3 windows (time split)
REAL_TEST = tuple(range(3, 14))      # last 11 windows
_PRICES = None


def real_prices():
    global _PRICES
    if _PRICES is None:
        import glob
        import pandas as pd
        cols = {}
        for f in sorted(glob.glob(os.path.join(REAL_REPO, "data", "stocks", "*.feather"))):
            d = pd.read_feather(f)
            cols[os.path.basename(f)[:-8]] = d.set_index("date")["close"]
        P = pd.DataFrame(cols).sort_index()
        P = P[P.index >= REAL_START]
        _PRICES = P
    return _PRICES


def real_window_dates():
    """14 non-overlapping windows of 121 price days (120 returns) from REAL_START, on the union calendar."""
    P = real_prices()
    dates = list(P.index)
    out = []
    for w in range(REAL_NWIN):
        a, b = w * LOOKBACK, (w + 1) * LOOKBACK + 1
        out.append(dates[a:b])
    return out


def real_windows(idx, n):
    import pandas as pd  # noqa: F401
    P = real_prices()
    wins = real_window_dates()
    out = []
    for w in idx:
        D = wins[w]
        sub = P.loc[D]
        ok = sorted(c for c in sub.columns if sub[c].notna().all() and (sub[c] > 0).all())
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(f"PA|real|{w}|{n}".encode()).digest()[:8], "little"))
        pick = sorted(rng.choice(ok, size=n, replace=False).tolist())
        R = sub[pick].pct_change().iloc[1:].to_numpy()
        out.append(dict(src="real", cluster=f"w{w}", window=(str(D[0]), str(D[-1])), tickers=pick,
                        mu=R.mean(0), Sigma=np.cov(R, rowvar=False, ddof=1), R=R))
    return out


# ---------------------------------------------------------------- QUBO
def q_star(mu, S, K):
    n = len(mu)
    w = K / n
    return w * np.abs(mu).sum() / (w * w * S.sum())


def objective_qubo(mu, S, q):
    return (q * np.diag(S) - mu).astype(float), np.triu(2.0 * q * S, k=1).astype(float)


def penalised(a, b, A, K):
    n = len(a)
    return a + A * (1.0 - 2.0 * K), b + np.triu(np.full((n, n), 2.0 * A), k=1), A * K * K


def max_field(a, b):
    B = b + b.T
    return float(np.max(np.abs(a) + np.abs(B).sum(axis=1)))


def obj_scale(a, b):
    return float(max(np.max(np.abs(a)), np.max(np.abs(b))))


# ---------------------------------------------------------------- A settings
GRID = (0.5, 0.9, 1.02, 1.1, 1.2, 1.35, 1.5, 1.75, 2.0, 3.0, 4.0, 8.0, 16.0, 64.0, 256.0)
VAR_R = (1.02, 1.1, 1.2, 1.35, 1.5, 1.75, 2.0, 3.0, 4.0, 8.0, 16.0, 64.0)
H5_SAMPLES = 10000


def h1(mu, S, q, n):
    """2602.14827 Sec. IV.D.1: P = 2.5 * maxcoeff * N; maxcoeff = max |return and covariance contributions|."""
    return 2.5 * max(np.max(np.abs(mu)), np.max(np.abs(q * S))) * n


def h7(a, b):
    """2602.23976 Eq. (A3): Lambda = 2 max_i I_i, I_i = |q_i + Q_ii| + sum_{j!=i} |Q_ij| with f = x^T Q x + q^T x,
    Q symmetric. In our upper-triangular form the pair coefficient b_ij = 2 Q_ij, so I_i = |a_i| + 0.5 sum_j |B_ij|."""
    B = b + b.T
    return float(2.0 * np.max(np.abs(a) + 0.5 * np.abs(B).sum(axis=1)))


def h5(a, b, K, seed):
    """2410.05932 Algorithm 1 / Eq. (8) adapted to the cardinality constraint (PA protocol):
    H5_SAMPLES uniform random strings; x_from = lowest-objective string among those with minimal |d|;
    estimate = max over samples x_to with f(x_to) < f(x_from) and d_to^2 > d_from^2 of
    (f(x_from) - f(x_to)) / (d_to^2 - d_from^2)."""
    n = len(a)
    rng = np.random.default_rng(seed)
    Xs = rng.integers(0, 2, size=(H5_SAMPLES, n)).astype(float)
    f = Xs @ a + ((Xs @ b) * Xs).sum(1)
    d2 = (Xs.sum(1) - K) ** 2
    m = d2 == d2.min()
    j = np.flatnonzero(m)[np.argmin(f[m])]
    sel = (f < f[j]) & (d2 > d2[j])
    if not sel.any():
        return float("nan")
    return float(np.max((f[j] - f[sel]) / (d2[sel] - d2[j])))


def h8_vlm(a, b):
    """Verma & Lewis (Discrete Optim. 44, 2022), as written out in Ayodele 2022 (arXiv 2206.11040, Eqs. 14-15):
    W_i = max(-C_ii - sum_{j!=i} min(C_ij, 0), C_ii + sum_{j!=i} max(C_ij, 0)); alpha = max_i W_i.
    C is the cost QUBO; with our upper-triangular b the pair coefficient of x_i x_j is B_ij = (b + b^T)_ij,
    so W_i is the largest objective change from flipping bit i."""
    B = b + b.T
    up = a + np.where(B > 0, B, 0).sum(axis=1)
    dn = -(a + np.where(B < 0, B, 0).sum(axis=1))
    return float(np.max(np.maximum(up, dn)))


def h9_moc(a, b, K):
    """Ayodele 2022 MOC (Eq. 19): max over i of |W^c_i / W^g_i|, W^g_i the same quantity for the constraint QUBO
    (sum x - K)^2 (diagonal 1 - 2K, pair coefficient 2). The paper's floor max(1, .) assumes integer costs and is
    scale-dependent, so it is NOT applied here (protocol v2, section 5)."""
    n = len(a)
    B = b + b.T
    wc = np.maximum(a + np.where(B > 0, B, 0).sum(axis=1), -(a + np.where(B < 0, B, 0).sum(axis=1)))
    gd = 1.0 - 2.0 * K
    wg = max(-gd, gd + 2.0 * (n - 1))  # same for every i
    return float(np.max(np.abs(wc / wg)))


def h10_qiskit(mu, S, q):
    """qiskit-optimization LinearEqualityToPenalty._auto_define_penalty (main branch, read 2026-12-11): constraint
    coefficients are integers (all 1, rhs K) so penalty = 1 + (linear upper - lower bound) + (quadratic upper - lower),
    bounds over x in [0, 1]. Objective as built by qiskit-finance PortfolioOptimization: linear -mu, quadratic q*Sigma
    (stored upper-triangular: diagonal q*S_ii, pairs 2q*S_ij). The constant 1 is absolute (not scaled)."""
    n = len(mu)
    iu = np.triu_indices(n, 1)
    return float(1.0 + np.abs(mu).sum() + np.abs(q * np.diag(S)).sum() + np.abs(2.0 * q * S[iu]).sum())


def seed_of(*parts):
    return int.from_bytes(hashlib.sha256(("PA|" + "|".join(map(str, parts))).encode()).digest()[:8], "little") >> 1


def build_problem(inst, n, K, q):
    a, b = objective_qubo(inst["mu"], inst["Sigma"], q)
    ex = X.method1(a, b, K)
    s = obj_scale(a, b)
    unit = ex["amin"] if ex["amin"] > 0 else s
    p = dict(src=inst["src"], cluster=inst["cluster"], n=n, K=K, q=q, a=a, b=b, mu=inst["mu"], Sigma=inst["Sigma"],
             fstar=ex["fstar"], opt=ex["opt"], amin=ex["amin"], amin_nonpos=ex["amin"] <= 0, unit=unit, s=s,
             F=max_field(a, b), feasE=ex["feasE"])
    p["H1"] = h1(inst["mu"], inst["Sigma"], q, n)
    p["H3"] = p["F"]
    p["H3b"] = 0.1 * p["F"]
    p["H5"] = h5(a, b, K, seed_of("H5", inst["src"], inst["cluster"], n, K))
    p["H7"] = h7(a, b)
    p["H8"] = h8_vlm(a, b)
    p["H9"] = h9_moc(a, b, K)
    p["H10"] = h10_qiskit(inst["mu"], inst["Sigma"], q)
    fe = ex["feasE"]
    p["sigF"] = float(np.std(fe))                       # second ruler (protocol v2, 4)
    p["gapden"] = float(np.median(fe) - ex["fstar"])    # normalised-gap denominator
    p["gK"] = ex.get("minc")
    return p


def h4_c(cal_probs):
    c = 0.5
    while not all(c * u["s"] > u["amin"] for u in cal_probs):
        c *= 2.0
    return c


AUDIT = ("H1", "H3", "H3b", "H4", "H5", "H6", "H7", "H8", "H9", "H10")
ALL_NAMES = [f"r{r:g}" for r in GRID] + list(AUDIT) + ["H1x0.5", "H1x2", "H4x0.5", "H4x2"]


def settings_for(p, with_rq1b=True):
    out = [(f"r{r:g}", r * p["unit"]) for r in GRID]
    for h in AUDIT:
        if h in p and p[h] == p[h] and p[h] > 0:  # skip NaN / missing
            out.append((h, p[h]))
    if with_rq1b:
        for h in ("H1", "H4"):
            if h in p and p[h] > 0:
                out += [(f"{h}x0.5", 0.5 * p[h]), (f"{h}x2", 2.0 * p[h])]
    return out


def rank_pct(p, energies):
    """Fraction of feasible portfolios strictly better than each energy (0 = optimal)."""
    fe = p["feasE"]
    tol = 1e-12 * max(1.0, abs(p["fstar"]))
    return np.searchsorted(fe, np.asarray(energies) - tol, side="left") / len(fe)
