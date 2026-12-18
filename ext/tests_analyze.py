"""Known-answer tests for analyze_main.py on synthetic data (no real results involved).
Planted effects: case 1 = G has a higher mean return (outcome 1); case 2 = equal returns, P1 trades more (outcome 2);
case 3 = nothing (outcome 3); case 4 = G worse (outcome 4)."""
import numpy as np
import pandas as pd

import analyze_main as A


def fake(case, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2011-01-03", periods=3000)
    test = {}
    for b in range(6):
        bt = {}
        start = 21 * (b % 3)
        d = dates[start:]
        trade_dates = d[::63]
        market = rng.normal(0.0003, 0.012, len(d))
        for nm in ("G@200", "P1@200", "RND", "X"):
            for s in (range(10) if nm != "X" else [None]):
                eps = rng.normal(0, 0.006, len(d))
                mu = 0.0
                if nm == "G@200" and case == 1:
                    mu = 0.0004
                if nm == "G@200" and case == 4:
                    mu = -0.0004
                r = market + eps + mu
                turns = [1.0] + list(rng.uniform(0.5, 0.7, len(trade_dates) - 1))
                if nm == "P1@200" and case == 2:
                    turns = [1.0] + list(rng.uniform(0.7, 0.9, len(trade_dates) - 1))
                diag = [dict(rank=float(rng.uniform()), feas=1.0, repaired=False) for _ in trade_dates]
                bt[f"{nm}|{s}"] = dict(trade_dates=[str(x.date()) for x in trade_dates], dates=[str(x.date()) for x in d],
                                       net=r.tolist(), gross=r.tolist(), turns=turns, hhi=[0.2] * len(trade_dates), diag=diag)
        test[f"t{b}"] = dict(bt=bt)
    return test


if __name__ == "__main__":
    A.N_BOOT = 300
    ok = True
    for case in (1, 2, 3, 4):
        c = A.confirmatory(fake(case))
        print(case, c["outcome"], round(c["mean"], 3), [round(x, 3) for x in c["ci95"]], c["n_positive"],
              round(c["turnover_diff_P1_minus_G"], 3), [round(x, 3) for x in c["turnover_ci95"]])
        ok &= c["outcome"] == str(case)
    t = fake(3)
    A.describe(t)
    e3 = A.rank_vs_return(t)
    print("E3 on noise:", e3)
    ok &= abs(e3["spearman"]) < 0.05
    print("ALL PASS" if ok else "FAIL")
    raise SystemExit(0 if ok else 1)
