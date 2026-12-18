"""Main run of the extension backtest (full data: backup 61 + FinMind 58; two universe tiers).

  python3 run_main.py dev            development period 2007-2010: lambda (q) and annealing schedules per tier
  python3 run_main.py test           test period 2011-01-01 .. common data end; LOCKED unless EXT_ALLOW_TEST=1
                                     (public copy: the original lock also required the committed protocol)
  python3 run_main.py robust         descriptive robustness variants (tier 1-20, offset 0, 3 seeds); same lock

Test output: results/test_main.json (daily net/gross returns per strategy, seed and backtest; diagnostics).
Analysis is done only by analyze_main.py, written and committed before the test run.
"""
import hashlib
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

import backtest as B
import data as D
import model as M
import run_dry as R

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
TIERS = ((1, 20), (21, 40))
OFFSETS = (0, 21, 42)
N_SEEDS = 10
BASE_SEED = 20261215


def load():
    raw, _ = D.load_all()
    prices, n_rep = D.clean_prices(raw)
    cal = D.load_calendar(prices)
    return prices, cal, D.load_holdings(), n_rep


def dev(prices, cal, hold):
    out = {}
    for tier in TIERS:
        t0 = time.time()
        items = []
        for t in R.decisions(cal, 0, *R.DEV):
            codes, _ = D.universe(t, cal, prices, hold, tier, R.LOOKBACK)
            if len(codes) == tier[1] - tier[0] + 1:
                mu, Sig = R.estimate(prices, cal, t, codes)
                items.append((mu, Sig))
        q = float(np.median([M.C.q_star(mu, Sig, M.K) for mu, Sig in items]))
        probs = [M.problem(mu, Sig, q) for mu, Sig in items]
        sub = probs[::max(1, len(probs) // 8)][:8]
        tuned = M.tune(sub, BASE_SEED + tier[0])
        out[f"{tier[0]}-{tier[1]}"] = dict(
            n_periods=len(items), q=q, tuned={k: dict(mult=list(v["mult"]), key=list(v["key"])) for k, v in tuned.items()},
            amin_nonpos=int(sum(p["amin"] <= 0 for p in probs)),
            A_G_over_sigF_median=float(np.median([p["A_G"] / p["sigF"] for p in probs])),
            H1_over_sigF_median=float(np.median([p["H1"] / p["sigF"] for p in probs])),
            H10_over_sigF_median=float(np.median([p["H10"] / p["sigF"] for p in probs])),
            seconds=round(time.time() - t0, 1))
        print(tier, json.dumps(out[f"{tier[0]}-{tier[1]}"]), flush=True)
    with open(os.path.join(OUT, "dev_main.json"), "w") as f:
        json.dump(out, f, indent=1)
    return out


def guard():
    if os.environ.get("EXT_ALLOW_TEST") != "1":
        raise SystemExit("test phase locked: set EXT_ALLOW_TEST=1 to use the test period "
                         "(2011-01-01 onward)")


def run_period(args):
    t, codes, mu, Sig, q, tuned, seeds = args
    p = M.problem(mu, Sig, q)
    res = {"det": {k: (dict(zip(codes, w)), d) for k, (w, d) in M.deterministic(p, Sig).items()}, "stoch": {}}
    for s in seeds:
        res["stoch"][s] = {k: (dict(zip(codes, w)), d) for k, (w, d) in M.select_all(p, Sig, tuned, s).items()}
    return t, res, dict(amin=p["amin"], sigF=p["sigF"], n_opt=len(p["opt"]))


def backtests(prices, cal, hold, tiers, offsets, seeds, qmult=1.0):
    devres = json.load(open(os.path.join(OUT, "dev_main.json")))
    out = {}
    for tier in tiers:
        key = f"{tier[0]}-{tier[1]}"
        q = devres[key]["q"] * qmult
        tuned = {k: dict(mult=tuple(v["mult"])) for k, v in devres[key]["tuned"].items()}
        for off in offsets:
            t0 = time.time()
            jobs = []
            for t in R.decisions(cal, off, R.TEST_START, str(cal[-1].date())):
                codes, _ = D.universe(t, cal, prices, hold, tier, R.LOOKBACK)
                if len(codes) == tier[1] - tier[0] + 1:
                    mu, Sig = R.estimate(prices, cal, t, codes)
                    jobs.append((t, codes, mu, Sig, q, tuned, seeds))
            with Pool(2) as pool:
                outs = sorted(pool.map(run_period, jobs), key=lambda o: o[0])
            end_idx = min(len(cal) - 1, outs[-1][0] + 1 + R.STEP)
            names = list(outs[0][1]["det"]) + sorted({k for o in outs for s in o[1]["stoch"].values() for k in s})
            bt = {}
            for nm in names:
                for s in ([None] if nm in outs[0][1]["det"] else seeds):
                    trades, diag = [], []
                    for t, res, _ in outs:
                        blk = res["det"] if s is None else res["stoch"][s]
                        if nm in blk:
                            w, d = blk[nm]
                            trades.append((t + 1, {c: v for c, v in w.items() if v > 0}))
                            diag.append(d)
                    g, n, turns = B.simulate(cal, prices, trades, end_idx)
                    bt[f"{nm}|{s}"] = dict(trade_dates=[str(cal[e].date()) for e, _ in trades],
                                           dates=[str(x.date()) for x in n.index], net=n.values.tolist(),
                                           gross=g.values.tolist(), turns=turns,
                                           hhi=[sum(v * v for v in w.values()) for _, w in trades], diag=diag)
            out[f"{key}|{off}"] = dict(n_periods=len(outs), first=str(cal[outs[0][0]].date()),
                                       last=str(cal[outs[-1][0]].date()), meta=[m for _, _, m in outs], bt=bt,
                                       seconds=round(time.time() - t0, 1))
            print(key, off, len(outs), out[f"{key}|{off}"]["seconds"], flush=True)
    return out


def save(obj, name):
    blob = json.dumps(obj, default=float).encode()
    with open(os.path.join(OUT, name), "wb") as f:
        f.write(blob)
    print(name, "sha256", hashlib.sha256(blob).hexdigest(), flush=True)


def test(prices, cal, hold):
    guard()
    seeds = [BASE_SEED + 1000 * i for i in range(N_SEEDS)]
    save(backtests(prices, cal, hold, TIERS, OFFSETS, seeds), "test_main.json")


ROBUST = ("placebo", "K8", "K10", "lookback120", "q_x0.5", "q_x2")


def robust(prices, cal, hold):
    """Descriptive robustness variants on tier 1-20, offset 0, 3 seeds (protocol section 7)."""
    guard()
    seeds = [BASE_SEED + 1000 * i for i in range(3)]
    out = {}
    for v in ROBUST:
        P, qm = prices, 1.0
        M.K, R.LOOKBACK = 5, 252
        if v == "placebo":
            P = D.placebo_prices(prices, seed=BASE_SEED)
        elif v in ("K8", "K10"):
            M.K = int(v[1:])
        elif v == "lookback120":
            R.LOOKBACK = 120
        else:
            qm = float(v.split("x")[1])
        t0 = time.time()
        out[v] = backtests(P, cal, hold, ((1, 20),), (0,), seeds, qmult=qm)
        print("variant", v, round(time.time() - t0, 1), flush=True)
    M.K, R.LOOKBACK = 5, 252
    save(out, "robust_main.json")


if __name__ == "__main__":
    phase = sys.argv[1] if len(sys.argv) > 1 else "dev"
    os.makedirs(OUT, exist_ok=True)
    P, cal, hold, n_rep = load()
    print("prices", P.shape, "limit moves replaced", n_rep, "calendar end", cal[-1].date(), flush=True)
    if phase == "dev":
        dev(P, cal, hold)
    elif phase == "test":
        test(P, cal, hold)
    elif phase == "robust":
        robust(P, cal, hold)
    else:
        raise SystemExit("phase must be dev, test or robust")
