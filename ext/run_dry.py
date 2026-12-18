"""Dry run on the backup data (61 stocks). Purpose: check that the whole pipeline runs.

Only pipeline-health figures are printed and written to results/dryrun_health.json. All performance figures
(returns, Sharpe, turnover, ranks, feasibility) go to results/dryrun_SEALED.json, whose SHA-256 is recorded; it is
not read or summarised before the protocol was committed (registration; see README).

Usage: python3 run_dry.py [--seeds 3] [--offsets 0,21,42] [--limit N]
"""
import argparse
import hashlib
import json
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

import backtest as B
import data as D
import model as M

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
LOOKBACK, STEP = 252, 63
TIER = (1, 20)
DEV = ("2007-01-01", "2010-12-31")
TEST_START = "2011-01-01"
BASE_SEED = 20261214


def decisions(cal, offset, start, end):
    first = max(LOOKBACK + 1, int(np.searchsorted(cal, pd.Timestamp(start))))
    idx = list(range(first + offset, len(cal) - 2, STEP))
    return [t for t in idx if cal[t] <= pd.Timestamp(end)]


def estimate(prices, cal, t, codes):
    """mu, Sigma of daily log returns from the 252 returns ending at t-1 (right-open window [t-252, t))."""
    P = prices.loc[cal[t - LOOKBACK - 1:t], codes].ffill()
    R = np.log(P / P.shift(1)).iloc[1:]
    assert P.index.max() < cal[t], "look-ahead in estimation window"
    R = R.fillna(0.0).to_numpy()
    return R.mean(0), np.cov(R, rowvar=False, ddof=1)


def period_problem(args):
    t, codes, mu, Sig, q = args
    return t, M.problem(mu, Sig, q)


def run_period(args):
    t, codes, mu, Sig, q, tuned, seeds = args
    p = M.problem(mu, Sig, q)
    res = {"det": {k: (dict(zip(codes, w)), d) for k, (w, d) in M.deterministic(p, Sig).items()}, "stoch": {}}
    for s in seeds:
        res["stoch"][s] = {k: (dict(zip(codes, w)), d) for k, (w, d) in M.select_all(p, Sig, tuned, s).items()}
    meta = dict(amin=p["amin"], amin_nonpos=bool(p["amin"] <= 0), sigF=p["sigF"], n_opt=len(p["opt"]))
    return t, res, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--offsets", default="0,21,42")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    raw, money = D.load_prices()
    prices, n_rep = D.clean_prices(raw)
    cal = D.load_calendar(prices)
    hold = D.load_holdings()
    health = dict(data_commit=D.DATA_COMMIT, n_stocks_with_price=int(prices.shape[1]), tier=TIER,
                  dev=DEV, test_start=TEST_START, seeds=a.seeds,
                  limit_moves_replaced=n_rep)

    # ---- development: q (lambda) and annealing schedules, offset 0 only
    dev_t = decisions(cal, 0, *DEV)
    dev = []
    for t in dev_t:
        codes, info = D.universe(t, cal, prices, hold, TIER, LOOKBACK)
        if len(codes) < TIER[1] - TIER[0] + 1:
            continue
        mu, Sig = estimate(prices, cal, t, codes)
        dev.append((t, codes, mu, Sig))
    q = float(np.median([M.C.q_star(mu, Sig, M.K) for _, _, mu, Sig in dev]))
    probs = [M.problem(mu, Sig, q) for _, _, mu, Sig in dev]
    sub = probs[::max(1, len(probs) // 8)][:8]
    tuned = M.tune(sub, BASE_SEED)
    health["dev"] = dict(n_periods=len(dev), q=q, tuned={k: dict(mult=v["mult"], key=v["key"]) for k, v in tuned.items()},
                         seconds=round(time.time() - t0, 1))
    print("dev done", json.dumps(health["dev"]), flush=True)

    # ---- test-period run (sealed)
    seeds = [BASE_SEED + 1000 * i for i in range(a.seeds)]
    sealed, hp = {}, {}
    for off in [int(x) for x in a.offsets.split(",")]:
        ts = decisions(cal, off, TEST_START, str(cal[-1].date()))
        if a.limit:
            ts = ts[:a.limit]
        jobs, cov, short = [], [], 0
        for t in ts:
            codes, info = D.universe(t, cal, prices, hold, TIER, LOOKBACK)
            cov.append(info.get("true_top_coverage"))
            if len(codes) < TIER[1] - TIER[0] + 1:
                short += 1
                continue
            mu, Sig = estimate(prices, cal, t, codes)
            jobs.append((t, codes, mu, Sig, q, tuned, seeds))
        t1 = time.time()
        with Pool(2) as pool:
            outs = sorted(pool.map(run_period, jobs), key=lambda o: o[0])
        end_idx = min(len(cal) - 1, outs[-1][0] + 1 + STEP)
        strat_names = list(outs[0][1]["det"]) + sorted({k for o in outs for s in o[1]["stoch"].values() for k in s})
        perf = {}
        for nm in strat_names:
            for s in ([None] if nm in outs[0][1]["det"] else seeds):
                trades, diag = [], []
                for t, res, _ in outs:
                    blk = res["det"] if s is None else res["stoch"][s]
                    if nm not in blk:
                        continue
                    w, d = blk[nm]
                    trades.append((t + 1, {c: v for c, v in w.items() if v > 0}))
                    diag.append(d)
                if not trades:
                    continue
                g, n, turns = B.simulate(cal, prices, trades, end_idx)
                hhi = [sum(v * v for v in w.values()) for _, w in trades]
                perf[f"{nm}|{s}"] = dict(gross=B.metrics(g.values, turns, hhi), net=B.metrics(n.values, turns, hhi),
                                         diag=diag, n_trades=len(trades))
        sealed[str(off)] = perf
        reps = {nm: sum(bool(d.get("repaired")) for k, v in perf.items() if k.startswith(nm + "|") for d in v["diag"])
                for nm in strat_names}
        hp[str(off)] = dict(n_decisions=len(ts), n_run=len(outs), short_universe=short,
                            coverage_min=float(np.nanmin(cov)), coverage_median=float(np.nanmedian(cov)),
                            amin_nonpos=int(sum(m["amin_nonpos"] for _, _, m in outs)),
                            multi_opt=int(sum(m["n_opt"] > 1 for _, _, m in outs)),
                            repaired_counts={k: v for k, v in reps.items() if v},
                            h6_failed=int(sum(1 for _, res, _ in outs for s in res["stoch"].values() if not any(k.startswith("R@") for k in s))),
                            nan_metrics=int(sum(1 for v in perf.values() for x in (v["gross"], v["net"])
                                                for y in x.values() if y is None or (isinstance(y, float) and not np.isfinite(y)))),
                            strategies=strat_names, seconds=round(time.time() - t1, 1),
                            first=str(cal[outs[0][0]].date()), last=str(cal[outs[-1][0]].date()))
        print("offset", off, json.dumps(hp[str(off)]), flush=True)
    health["test"] = hp
    blob = json.dumps(sealed, sort_keys=True, default=float).encode()
    with open(os.path.join(OUT, "dryrun_SEALED.json"), "wb") as f:
        f.write(blob)
    health["sealed_sha256"] = hashlib.sha256(blob).hexdigest()
    health["total_seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(OUT, "dryrun_health.json"), "w") as f:
        json.dump(health, f, indent=1, default=float)
    print("sealed sha256", health["sealed_sha256"], "total s", health["total_seconds"])


if __name__ == "__main__":
    main()
