"""Analysis of the registered extension test run (registered protocol, section 7; see README).
Written and committed BEFORE the test run; the decision rules below may not be changed afterwards.

  python3 analyze_main.py [results/test_main.json] [results/robust_main.json]
Writes results/analysis_main.json and prints a Chinese summary.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
PRIMARY = ("G@200", "P1@200")          # confirmatory pair: good A vs published setting, best of 200 reads
BLOCK_DAYS = 252                        # moving-block bootstrap, block = 4 quarters
BLOCK_TRADES = 4
N_BOOT = 2000
BOOT_SEED = 20261215


def sharpe(r):
    r = r[np.isfinite(r)]
    if len(r) < 20:
        return np.nan
    sd = r.std(ddof=1)
    return r.mean() * 252.0 / (sd * np.sqrt(252.0)) if sd > 0 else np.nan


def series(bt, name):
    """{seed: pd.Series of daily net returns} for a strategy name (seed None for deterministic ones)."""
    out = {}
    for k, v in bt.items():
        nm, s = k.split("|")
        if nm == name:
            out[s] = pd.Series(v["net"], index=pd.to_datetime(v["dates"]))
    return out


def turnover(bt, name):
    return {k.split("|")[1]: np.asarray(v["turns"][1:], float) for k, v in bt.items() if k.split("|")[0] == name}


def block_index(n, block, rng):
    starts = rng.integers(0, max(1, n - block + 1), size=int(np.ceil(n / block)))
    return np.concatenate([np.arange(s, min(s + block, n)) for s in starts])[:n]


def confirmatory(test):
    """Primary statistic: mean over the 6 backtests of mean over seeds of [Sharpe_net(G@200) - Sharpe_net(P1@200)],
    seeds paired by index. 95% CI by a moving-block bootstrap on a common calendar (blocks resampled jointly for all
    backtests, strategies and seeds). Turnover: mean over backtests of mean over seeds of [turnover(P1) -
    turnover(G)], blocks of 4 rebalances."""
    keys = sorted(test)
    dates = sorted(set().union(*[set(pd.to_datetime(test[b]["bt"][f"{PRIMARY[0]}|{s}"]["dates"]))
                                 for b in keys for s in [k.split("|")[1] for k in test[b]["bt"] if k.startswith(PRIMARY[0] + "|")]]))
    D = pd.DatetimeIndex(dates)
    arr = {}
    for b in keys:
        g, p = series(test[b]["bt"], PRIMARY[0]), series(test[b]["bt"], PRIMARY[1])
        seeds = sorted(set(g) & set(p))
        arr[b] = (np.vstack([g[s].reindex(D).to_numpy() for s in seeds]),
                  np.vstack([p[s].reindex(D).to_numpy() for s in seeds]))

    def stat(idx=None):
        diffs = []
        for b in keys:
            G, P = arr[b]
            if idx is not None:
                G, P = G[:, idx], P[:, idx]
            diffs.append(np.mean([sharpe(G[i]) - sharpe(P[i]) for i in range(len(G))]))
        return np.array(diffs)

    per_bt = stat()
    rng = np.random.default_rng(BOOT_SEED)
    boot = np.array([stat(block_index(len(D), BLOCK_DAYS, rng)).mean() for _ in range(N_BOOT)])
    ci = np.percentile(boot, [2.5, 97.5])

    tdiff, tboot = [], []
    tv = {b: (turnover(test[b]["bt"], PRIMARY[0]), turnover(test[b]["bt"], PRIMARY[1])) for b in keys}
    for b in keys:
        g, p = tv[b]
        tdiff.append(np.mean([p[s].mean() - g[s].mean() for s in sorted(set(g) & set(p))]))
    rng = np.random.default_rng(BOOT_SEED + 1)
    for _ in range(N_BOOT):
        vals = []
        for b in keys:
            g, p = tv[b]
            ss = sorted(set(g) & set(p))
            n = min(len(g[ss[0]]), len(p[ss[0]]))
            idx = block_index(n, BLOCK_TRADES, rng)
            vals.append(np.mean([p[s][:n][idx].mean() - g[s][:n][idx].mean() for s in ss]))
        tboot.append(np.mean(vals))
    tci = np.percentile(tboot, [2.5, 97.5])

    pos = int((per_bt > 0).sum())
    neg = int((per_bt < 0).sum())
    if ci[0] > 0 and pos >= 5:
        outcome = "1"   # 績效有差：好 A 較佳
    elif ci[1] < 0 and neg >= 5:
        outcome = "4"   # 反向：好 A 較差
    elif tci[0] > 0 or tci[1] < 0:
        outcome = "2"   # 只有換手率有差
    else:
        outcome = "3"   # 分不出來
    return dict(per_backtest={b: float(x) for b, x in zip(keys, per_bt)}, mean=float(per_bt.mean()),
                ci95=[float(ci[0]), float(ci[1])], n_positive=pos, n_negative=neg,
                turnover_diff_P1_minus_G=float(np.mean(tdiff)), turnover_ci95=[float(tci[0]), float(tci[1])],
                outcome=outcome)


def describe(test):
    """Descriptive table: every strategy, averaged over backtests and seeds."""
    names = sorted({k.split("|")[0] for b in test for k in test[b]["bt"]})
    rows = {}
    for nm in names:
        vals = {"sharpe_net": [], "sharpe_gross": [], "ann_ret_net": [], "mdd_net": [], "turnover": [], "hhi": [],
                "rank_median": [], "feas": [], "repaired": 0, "n_trades": 0}
        for b in test:
            for k, v in test[b]["bt"].items():
                if k.split("|")[0] != nm:
                    continue
                n = np.asarray(v["net"], float)
                vals["sharpe_net"].append(sharpe(n))
                vals["sharpe_gross"].append(sharpe(np.asarray(v["gross"], float)))
                eq = np.cumprod(1 + n)
                vals["ann_ret_net"].append(eq[-1] ** (252.0 / len(n)) - 1)
                vals["mdd_net"].append(float(np.min(eq / np.maximum.accumulate(eq) - 1)))
                vals["turnover"].append(float(np.mean(v["turns"][1:])))
                vals["hhi"].append(float(np.mean(v["hhi"])))
                rk = [d.get("rank") for d in v["diag"] if d.get("rank") is not None]
                if rk:
                    vals["rank_median"].append(float(np.median(rk)))
                fs = [d.get("feas") for d in v["diag"] if d.get("feas") is not None]
                if fs:
                    vals["feas"].append(float(np.mean(fs)))
                vals["repaired"] += sum(bool(d.get("repaired")) for d in v["diag"])
                vals["n_trades"] += len(v["diag"])
        rows[nm] = {k: (float(np.nanmean(x)) if isinstance(x, list) and x else (x if not isinstance(x, list) else None))
                    for k, x in vals.items()}
    return rows


def rank_vs_return(test):
    """E3: Spearman correlation between the in-model quality rank of a selection and its next-period net return,
    pooled over all stochastic selections, periods, seeds and backtests."""
    ranks, rets = [], []
    for b in test:
        for k, v in test[b]["bt"].items():
            if "@" not in k and not k.startswith("RND"):
                continue
            s = pd.Series(v["net"], index=pd.to_datetime(v["dates"]))
            td = pd.to_datetime(v["trade_dates"])
            for i, d in enumerate(v["diag"]):
                if d.get("rank") is None:
                    continue
                lo = td[i]
                hi = td[i + 1] if i + 1 < len(td) else s.index[-1] + pd.Timedelta(days=1)
                seg = s[(s.index > lo) & (s.index <= hi)]
                if len(seg):
                    ranks.append(d["rank"])
                    rets.append(float(np.prod(1 + seg.to_numpy()) - 1))
    rho, pval = spearmanr(ranks, rets) if len(ranks) > 10 else (np.nan, np.nan)
    return dict(n=len(ranks), spearman=float(rho), p_value=float(pval))


def robust_summary(rob):
    out = {}
    for v, res in rob.items():
        b = next(iter(res))
        g, p = series(res[b]["bt"], PRIMARY[0]), series(res[b]["bt"], PRIMARY[1])
        ss = sorted(set(g) & set(p))
        tg, tp = turnover(res[b]["bt"], PRIMARY[0]), turnover(res[b]["bt"], PRIMARY[1])
        out[v] = dict(sharpe_diff=float(np.mean([sharpe(g[s].to_numpy()) - sharpe(p[s].to_numpy()) for s in ss])),
                      turnover_diff=float(np.mean([tp[s].mean() - tg[s].mean() for s in ss])), seeds=len(ss))
    return out


LABEL = {"1": "① 績效有差（好的 A 較佳）", "2": "② 只有換手率有差", "3": "③ 分不出來", "4": "④ 反向（好的 A 較差）"}


def main():
    tp = sys.argv[1] if len(sys.argv) > 1 else os.path.join(OUT, "test_main.json")
    rp = sys.argv[2] if len(sys.argv) > 2 else os.path.join(OUT, "robust_main.json")
    test = json.load(open(tp))
    res = dict(confirmatory=confirmatory(test), descriptive=describe(test), E3_rank_vs_return=rank_vs_return(test))
    if os.path.exists(rp):
        res["robust"] = robust_summary(json.load(open(rp)))
    out = os.environ.get("EXT_ANALYSIS_OUT", os.path.join(OUT, "analysis_main.json"))
    with open(out, "w") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    c = res["confirmatory"]
    print("確認性檢定（G@200 − P1@200，扣成本 Sharpe）：平均 %.3f，95%% 區間 [%.3f, %.3f]，%d/6 條為正"
          % (c["mean"], c["ci95"][0], c["ci95"][1], c["n_positive"]))
    print("換手率差（P1 − G）：%.3f，95%% 區間 [%.3f, %.3f]" % (c["turnover_diff_P1_minus_G"], *c["turnover_ci95"]))
    print("判定：", LABEL[c["outcome"]])


if __name__ == "__main__":
    main()
