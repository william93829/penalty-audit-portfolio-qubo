"""Backtest check, part 2: independent portfolio accounting for the extension backtest.

1. Re-runs the registered extension test (ext/run_main.backtests, unchanged; same seeds) only to capture the trade
   lists (execution index, target weights) that the registered engine received; the rerun's own daily series are
   compared with the registered test_main.json (reproduction check).
2. Recomputes daily gross/net returns and turnover from those trade lists and the cleaned price panel with a separate,
   value-based engine written here (holdings in money, not weights; no code from ext/backtest.py), and compares with the
   registered series.
3. Known-answer checks: single-stock buy-and-hold, equal-weight first period, zero-cost net == gross.

Usage: EXT_ALLOW_TEST=1 python3 b1_backtest.py <ext dir> <registered test_main.json> <out.json>
"""
import json
import sys
import time

import numpy as np

EXT, REG, OUTP = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, EXT)
import backtest as B  # noqa: E402  (only wrapped to capture inputs)
import run_main as RM  # noqa: E402

FEE, TAX = 0.001425, 0.003
CAPTURED = []
_orig = B.simulate


def _wrap(cal, prices, trades, end_idx):
    CAPTURED.append(([(int(e), dict(w)) for e, w in trades], int(end_idx)))
    return _orig(cal, prices, trades, end_idx)


B.simulate = _wrap


def engine(Pm, col, trades, end_idx, fee=FEE, tax=TAX):
    """Value-based: holdings vector h (money per stock). Pm: price matrix (days x stocks), forward-filled."""
    h = np.zeros(Pm.shape[1])
    gross, net, turns = [], [], []
    for k, (e, target) in enumerate(trades):
        stop = trades[k + 1][0] if k + 1 < len(trades) else end_idx
        V = h.sum() if h.sum() > 0 else 1.0
        cur = h / V if h.sum() > 0 else np.zeros_like(h)
        tgt = np.zeros_like(h)
        for c, w in target.items():
            tgt[col[c]] = w
        dw = tgt - cur
        buys, sells = dw[dw > 0].sum(), -dw[dw < 0].sum()
        cost = buys * fee + sells * (fee + tax)
        turns.append(0.5 * (buys + sells))
        h = tgt * V * (1.0 - cost)          # cost paid out of the portfolio at execution
        first = True
        for i in range(e + 1, stop + 1):
            p0, p1 = Pm[i - 1], Pm[i]
            rel = np.where(np.isfinite(p1 / p0), p1 / p0, 1.0)
            before = h.sum() / (1.0 - cost) if first else h.sum()   # value the day's gross return is measured from
            hn = h * rel
            gross.append(hn.sum() / (h.sum()) - 1.0)
            net.append(hn.sum() / before - 1.0)
            h = hn
            first = False
    return np.array(gross), np.array(net), turns


def main():
    t0 = time.time()
    prices, cal, hold, _ = RM.load()
    P = prices.ffill()
    Pm = P.reindex(cal).to_numpy(float)
    col = {c: j for j, c in enumerate(P.columns)}
    seeds = [RM.BASE_SEED + 1000 * i for i in range(RM.N_SEEDS)]
    RM.guard()
    rerun = RM.backtests(prices, cal, hold, RM.TIERS, RM.OFFSETS, seeds)
    reg = json.load(open(REG))
    keys = [(bk, sk) for bk in rerun for sk in rerun[bk]["bt"]]
    assert len(keys) == len(CAPTURED), (len(keys), len(CAPTURED))
    rep = dict(max_abs_net=0.0, max_abs_turn=0.0, n_series=len(keys))
    ind = dict(max_abs_net=0.0, max_abs_gross=0.0, max_abs_turn=0.0, worst=None)
    series = {}
    for (bk, sk), (trades, end_idx) in zip(keys, CAPTURED):
        a, r = rerun[bk]["bt"][sk], reg[bk]["bt"][sk]
        rep["max_abs_net"] = max(rep["max_abs_net"], float(np.max(np.abs(np.array(a["net"]) - np.array(r["net"])))))
        rep["max_abs_turn"] = max(rep["max_abs_turn"], float(np.max(np.abs(np.array(a["turns"]) - np.array(r["turns"])))))
        g, n, tu = engine(Pm, col, trades, end_idx)
        dn = float(np.max(np.abs(n - np.array(r["net"]))))
        dg = float(np.max(np.abs(g - np.array(r["gross"]))))
        dt = float(np.max(np.abs(np.array(tu) - np.array(r["turns"]))))
        if dn > ind["max_abs_net"]:
            ind["worst"] = [bk, sk]
        ind["max_abs_net"] = max(ind["max_abs_net"], dn)
        ind["max_abs_gross"] = max(ind["max_abs_gross"], dg)
        ind["max_abs_turn"] = max(ind["max_abs_turn"], dt)
        series.setdefault(bk, {"bt": {}})["bt"][sk] = dict(net=n.tolist(), gross=g.tolist(), turns=tu)
    # known-answer checks
    ka = {}
    c0 = next(iter(CAPTURED[0][0][0][1]))
    e0, e1 = CAPTURED[0][0][0][0], CAPTURED[0][0][1][0]
    g, n, _ = engine(Pm, col, [(e0, {c0: 1.0})], e1)
    ka["buy_and_hold"] = abs(float(np.prod(1 + g) - 1) - float(Pm[e1, col[c0]] / Pm[e0, col[c0]] - 1))
    ew_idx = [i for i, (bk, sk) in enumerate(keys) if sk.startswith("EW|")][0]
    (tr, _) = CAPTURED[ew_idx]
    g, n, _ = engine(Pm, col, tr[:1], tr[1][0])
    direct = np.mean([Pm[tr[1][0], col[c]] / Pm[tr[0][0], col[c]] - 1 for c in tr[0][1]])
    ka["equal_weight_first_period"] = abs(float(np.prod(1 + g) - 1) - float(direct))
    g, n, _ = engine(Pm, col, CAPTURED[3][0], CAPTURED[3][1], fee=0.0, tax=0.0)
    ka["zero_cost_net_equals_gross"] = float(np.max(np.abs(n - g)))
    out = dict(reproduction=rep, independent=ind, known_answer=ka, seconds=time.time() - t0)
    json.dump(out, open(OUTP, "w"), indent=1)
    json.dump(series, open(OUTP.replace(".json", "_series.json"), "w"))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
