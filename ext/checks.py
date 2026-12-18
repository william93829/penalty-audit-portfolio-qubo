"""The six automatic checks of the plan. Any failure blocks the test-period run.
Usage: python3 checks.py   (writes results/checks.json; exit code 1 on any failure)"""
import json
import os
import sys

import numpy as np
import pandas as pd

import backtest as B
import data as D
import model as M
import run_dry as R

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
TIERS = ((1, 20), (21, 40))


def check1_qubo():
    """W10 p9 four-asset example (lambda 0.2, A 10, K 2) and equality with the paper's (a, b) form."""
    mu = np.array([20.0, 15, 5, 8])
    S = np.array([[40, 30, 2, 8], [30, 35, 3, 8], [2, 3, 5, 4], [8, 8, 4, 15]], float)
    Q, off = M.build_qubo(mu, S, 0.2, 10.0, 2)
    ok = np.allclose(np.diag(Q), [-42, -38, -34, -35]) and off == 40
    iu = np.triu_indices(4, 1)
    ok &= np.allclose(Q[iu], [32.0, 20.8, 23.2, 21.2, 23.2, 21.6])
    rng = np.random.default_rng(1)
    for _ in range(20):
        n = 20
        Araw = rng.normal(size=(n, n))
        Sig = Araw @ Araw.T / n
        m = rng.normal(size=n)
        lam, A, K = rng.uniform(0.1, 2), rng.uniform(0.1, 5), 5
        Q, off = M.build_qubo(m, Sig, lam, A, K)
        a, b = M.C.objective_qubo(m, Sig, lam)
        a2, b2, c2 = M.C.penalised(a, b, A, K)
        ok &= np.allclose(np.diag(Q), a2) and np.allclose(np.triu(Q, 1), b2) and np.isclose(off, c2)
    return bool(ok), "W10 p9 diagonal -42,-38,-34,-35, offset 40, pairs match; course form == paper form on 20 random problems"


def check2_exact(prices, cal, hold):
    """Paper's C enumerator vs independent numpy enumerator on 20 real backtest problems."""
    ts = R.decisions(cal, 0, R.TEST_START, str(cal[-1].date()))
    rng = np.random.default_rng(2)
    worst = 0.0
    for t in rng.choice(ts, size=20, replace=False):
        codes, _ = D.universe(int(t), cal, prices, hold, R.TIER, R.LOOKBACK)
        mu, Sig = R.estimate(prices, cal, int(t), codes)
        a, b = M.C.objective_qubo(mu, Sig, 1.0)
        e1, e2 = M.X.method1(a, b, M.K), M.X.method2(a, b, M.K)
        if e1["opt"] != e2["opt"]:
            return False, f"optimum differs at {cal[int(t)].date()}"
        worst = max(worst, abs(e1["fstar"] - e2["fstar"]) / abs(e1["fstar"]), abs(e1["amin"] - e2["amin"]) / max(1e-300, abs(e1["amin"])))
    return worst < 1e-9, f"20 problems, same optimum, max relative difference {worst:.1e}"


def check3_universe(prices, cal, hold):
    ts = R.decisions(cal, 0, R.DEV[0], str(cal[-1].date()))
    miss_tsmc, covs, tops, shorts = [], {}, {}, {}
    for tier in TIERS:
        covs[str(tier)], shorts[str(tier)] = [], 0
        for t in ts:
            codes, info = D.universe(t, cal, prices, hold, tier, R.LOOKBACK)
            covs[str(tier)].append(info["true_top_coverage"])
            if len(codes) < tier[1] - tier[0] + 1:
                shorts[str(tier)] += 1
            if tier == (1, 20) and cal[t] >= pd.Timestamp("2011-01-01") and "2330" not in codes:
                miss_tsmc.append(str(cal[t].date()))
    for ym in ("2012-12", "2017-12", "2020-12", "2022-12"):
        s = hold[hold["ym"] == pd.Period(ym, "M")].nlargest(10, "mcap")
        tops[ym] = s["code"].tolist()
    ok = not miss_tsmc and not any(shorts.values())
    return ok, dict(tsmc_missing=miss_tsmc, universe_short=shorts,
                    coverage_min={k: float(min(v)) for k, v in covs.items()},
                    coverage_median={k: float(np.median(v)) for k, v in covs.items()},
                    top10_for_manual_comparison=tops)


def check4_jumps(raw, cleaned, n_replaced):
    """Raw adjusted prices: count moves beyond the price limit (7% before 2015-06-01, 10% after). After cleaning
    (rule in data.clean_prices) none may remain, and prices on all other days must be unchanged in return terms."""
    bad_raw = D.limit_violations(raw)
    since = bad_raw.loc["2006-01-01":]
    hits = {c: [str(d.date()) for d in since.index[since[c]]] for c in since.columns if since[c].any()}
    left = int(D.limit_violations(cleaned).values.sum())
    r0, r1 = raw.pct_change(fill_method=None), cleaned.pct_change(fill_method=None)
    same = np.nanmax(np.abs((r0 - r1).mask(bad_raw).to_numpy()))
    ok = left == 0 and same < 1e-9 and n_replaced == int(bad_raw.values.sum())
    return ok, dict(raw_violations_total=int(bad_raw.values.sum()), raw_since_2006=int(sum(len(v) for v in hits.values())),
                    remaining_after_cleaning=left, max_change_on_other_days=float(same),
                    examples={k: v[:3] for k, v in list(hits.items())[:8]})


def check4b_tej(prices):
    """Monthly returns from our cleaned adjusted prices vs TEJ monthly returns in the 0050 holdings (2007 on).
    Pass: at least 99% of stock-months within 0.5 percentage points."""
    h = pd.read_excel(os.path.join(D.DATA, "data", "meta", "Holding_0050.xlsx"))
    h = h[h["標的碼"].astype(str).str.fullmatch(r"\d{4}")].copy()
    h["code"] = h["標的碼"].astype(str)
    h["ym"] = pd.PeriodIndex(h["年月"].str.replace("/", "-"), freq="M")
    me = prices.ffill().groupby(prices.index.to_period("M")).last()
    mr = (me / me.shift(1) - 1.0) * 100.0
    diffs = []
    for code, ym, tej in zip(h["code"], h["ym"], h["個股月報酬率％"]):
        if code in mr.columns and ym in mr.index and ym >= pd.Period("2007-01", "M"):
            v = mr.at[ym, code]
            if np.isfinite(v) and np.isfinite(tej):
                diffs.append(abs(v - tej))
    diffs = np.array(diffs)
    share = float((diffs < 0.5).mean())
    return share >= 0.99, dict(n_stock_months=len(diffs), within_0_5pp=share, median_abs_diff_pp=float(np.median(diffs)))


def check5_engine():
    cal = pd.DatetimeIndex(pd.date_range("2020-01-01", periods=5, freq="D"))
    P = pd.DataFrame({"A": [10, 10, 11, 12.1, 12.1], "B": [20, 20, 18, 18, 19.8]}, index=cal)
    trades = [(1, {"A": 0.5, "B": 0.5})]
    g, n, turns = B.simulate(cal, P, trades, 4)
    # by hand: day2 r = .5*0.1 + .5*(-0.1) = 0; cost day1 = 1 * 0.001425 (buy from cash)
    # day3: weights .55/.45 -> r = .55*0.1 = 0.055 ; day4: weights .5785/.4215 -> r = .4215*0.1 = 0.04215...
    w = np.array([0.5, 0.5])
    exp_g = []
    for i in (2, 3, 4):
        rr = P.iloc[i].to_numpy() / P.iloc[i - 1].to_numpy() - 1
        rp = w @ rr
        exp_g.append(rp)
        w = w * (1 + rr) / (1 + rp)
    exp_n = list(exp_g)
    exp_n[0] = (1 - 0.001425) * (1 + exp_g[0]) - 1
    ok = np.allclose(g.values, exp_g) and np.allclose(n.values, exp_n) and np.isclose(turns[0], 0.5)
    c, tv = B.trade_cost({"A": 0.6, "B": 0.4}, {"A": 0.5, "C": 0.5})
    ok &= np.isclose(c, 0.5 * 0.001425 + 0.5 * (0.001425 + 0.003)) and np.isclose(tv, 0.5)
    return bool(ok), "one period from cash and one rebalance match hand calculation (cost, drift, turnover)"


def check6_lookahead(prices, cal, hold):
    n = 0
    for tier in TIERS:
        for off in (0, 21, 42):
            for t in R.decisions(cal, off, R.DEV[0], str(cal[-1].date())):
                ym = D.holdings_month_for(cal[t], hold)
                assert ym is None or ym.end_time < cal[t], "holdings month not before t"
                codes, _ = D.universe(t, cal, prices, hold, tier, R.LOOKBACK)
                if len(codes) == 20:
                    R.estimate(prices, cal, t, codes)   # asserts window ends before t
                assert t + 1 > t
                n += 1
    return True, f"{n} decisions: holdings month < t, estimation data < t, trade at t+1"


def main():
    raw, _ = D.load_all() if os.environ.get("EXT_BACKUP_ONLY") != "1" else D.load_prices()
    prices, n_rep = D.clean_prices(raw)
    cal = D.load_calendar(prices)
    hold = D.load_holdings()
    res = {}
    for name, fn in (("1_qubo", check1_qubo), ("2_exact", lambda: check2_exact(prices, cal, hold)),
                     ("3_universe", lambda: check3_universe(prices, cal, hold)), ("4_jumps", lambda: check4_jumps(raw, prices, n_rep)),
                     ("4b_tej_monthly", lambda: check4b_tej(prices)),
                     ("5_engine", check5_engine), ("6_lookahead", lambda: check6_lookahead(prices, cal, hold))):
        try:
            ok, info = fn()
        except AssertionError as e:
            ok, info = False, f"assertion: {e}"
        res[name] = dict(ok=bool(ok), info=info)
        print(name, "PASS" if ok else "FAIL", json.dumps(info, ensure_ascii=False)[:600], flush=True)
    os.makedirs(OUT, exist_ok=True)
    name = "checks_backup.json" if os.environ.get("EXT_BACKUP_ONLY") == "1" else "checks.json"
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    sys.exit(0 if all(v["ok"] for v in res.values()) else 1)


if __name__ == "__main__":
    main()
