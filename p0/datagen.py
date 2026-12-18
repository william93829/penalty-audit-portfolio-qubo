"""Synthetic factor-model daily returns (base generator; pa/common.py generalises it to n assets).

16 assets, 2 factors (market, sector) + idiosyncratic noise, T = 624 days.
Shock: days 300..362 (63 days): market factor N(-0.003, 0.030^2), noise sd x1.5.
Seeds: DEV_SEEDS for development and tuning; HELDOUT_SEEDS are reserved for the test run.
"""
import numpy as np

DEV_SEEDS = (31001, 31002, 31003)
HELDOUT_SEEDS = tuple(range(32001, 32011))  # reserved for the test run
N_ASSETS = 16
T_DAYS = 624
SHOCK = (300, 362)  # inclusive
LOOKBACK = 120
STEPS = (5, 21, 63)


def generate(seed, allow_heldout=False):
    if seed in HELDOUT_SEEDS and not allow_heldout:
        raise RuntimeError(f"seed {seed} is a held-out test seed; not allowed in P0")
    rng = np.random.default_rng(seed)
    n = N_ASSETS
    # parameters (fixed draw order)
    alpha = rng.normal(0.0003, 0.0003, size=n)
    B1 = rng.uniform(0.5, 1.5, size=n)
    B2 = rng.uniform(-0.5, 0.5, size=n)
    sig = rng.uniform(0.010, 0.020, size=n)
    R = np.empty((T_DAYS, n))
    for d in range(T_DAYS):
        shock = SHOCK[0] <= d <= SHOCK[1]
        if shock:
            F1 = rng.normal(-0.003, 0.030)
        else:
            F1 = rng.normal(0.0003, 0.010)
        F2 = rng.normal(0.0, 0.006)
        eps = rng.normal(0.0, 1.0, size=n) * sig * (1.5 if shock else 1.0)
        R[d] = alpha + B1 * F1 + B2 * F2 + eps
    return R


def window_ends(step):
    return list(range(LOOKBACK, T_DAYS + 1, step))


def window_stats(R, e, n):
    W = R[e - LOOKBACK:e, :n]
    return W.mean(axis=0), np.cov(W, rowvar=False, ddof=1)
