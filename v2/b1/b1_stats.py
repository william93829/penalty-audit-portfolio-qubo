"""Backtest check, part 1: recompute the extension's summary statistics from its stored daily
return series with independent code (does not import ext/analyze_main.py or ext/backtest.py).
Usage: python3 b1_stats.py /path/to/test_main.json /path/to/analysis_main.json
"""
import json, sys
import numpy as np

src, ref = sys.argv[1], sys.argv[2]
D = json.load(open(src)); R = json.load(open(ref))
BTS = list(D.keys())

def sharpe(r):
    r = np.asarray(r, float)
    return r.mean() * 252 / (r.std(ddof=1) * np.sqrt(252))

def mdd(r):
    w = np.cumprod(1 + np.asarray(r, float)); peak = np.maximum.accumulate(w)
    return float((w / peak - 1).min())

def strat_keys(bt, name):
    return [k for k in D[bt]["bt"] if k.split("|")[0] == name]

names = sorted({k.split("|")[0] for k in D[BTS[0]]["bt"]})
desc = {}
for nm in names:
    vals = {"sharpe_net": [], "sharpe_gross": [], "turnover": [], "mdd_net": [], "ann_ret_arith": [], "ann_ret_geo": []}
    for bt in BTS:
        per = {k: [] for k in vals}
        for key in strat_keys(bt, nm):
            s = D[bt]["bt"][key]
            per["sharpe_net"].append(sharpe(s["net"])); per["sharpe_gross"].append(sharpe(s["gross"]))
            per["turnover"].append(float(np.mean(s["turns"][1:])))
            per["mdd_net"].append(mdd(s["net"]))
            n = np.asarray(s["net"], float)
            per["ann_ret_arith"].append(n.mean() * 252)
            per["ann_ret_geo"].append(float(np.prod(1 + n) ** (252 / len(n)) - 1))
        for k in vals:
            vals[k].append(float(np.mean(per[k])))
    desc[nm] = {k: float(np.mean(v)) for k, v in vals.items()}

# confirmatory statistic
per_bt = {}
for bt in BTS:
    seeds = sorted({k.split("|")[1] for k in strat_keys(bt, "G@200")})
    per_bt[bt] = float(np.mean([sharpe(D[bt]["bt"][f"G@200|{s}"]["net"]) - sharpe(D[bt]["bt"][f"P1@200|{s}"]["net"]) for s in seeds]))
stat = float(np.mean(list(per_bt.values())))
tdiff = float(np.mean([np.mean([np.mean(D[bt]["bt"][f"P1@200|{s}"]["turns"][1:]) - np.mean(D[bt]["bt"][f"G@200|{s}"]["turns"][1:])
                                 for s in sorted({k.split("|")[1] for k in strat_keys(bt, "G@200")})]) for bt in BTS]))

# comparison with the registered analysis
cmp, worst = [], {"sharpe": 0.0, "turnover": 0.0, "ann_ret": 0.0}
for nm, d in desc.items():
    r = R["descriptive"].get(nm)
    if not r:
        continue
    ds = abs(d["sharpe_net"] - r["sharpe_net"]); dg = abs(d["sharpe_gross"] - r["sharpe_gross"])
    dt = abs(d["turnover"] - r["turnover"])
    da = min(abs(d["ann_ret_arith"] - r["ann_ret_net"]), abs(d["ann_ret_geo"] - r["ann_ret_net"]))
    dm = abs(d["mdd_net"] - r["mdd_net"])
    worst["sharpe"] = max(worst["sharpe"], ds, dg); worst["turnover"] = max(worst["turnover"], dt); worst["ann_ret"] = max(worst["ann_ret"], da)
    cmp.append(dict(strategy=nm, sharpe_net=[d["sharpe_net"], r["sharpe_net"]], turnover=[d["turnover"], r["turnover"]],
                    ann_ret=[d["ann_ret_arith"], d["ann_ret_geo"], r["ann_ret_net"]], mdd=[d["mdd_net"], r["mdd_net"], dm]))
rc = R["confirmatory"]
out = dict(per_backtest=per_bt, stat=stat, registered_stat=rc["mean"], turnover_diff=tdiff, registered_turnover_diff=rc["turnover_diff_P1_minus_G"],
           n_positive=sum(v > 0 for v in per_bt.values()), worst_abs_diff=worst, strategies=cmp,
           pass_rule=dict(sharpe=worst["sharpe"] <= 0.005, turnover=worst["turnover"] <= 0.002, ann_ret=worst["ann_ret"] <= 0.001,
                          stat=abs(stat - rc["mean"]) <= 0.005, tdiff=abs(tdiff - rc["turnover_diff_P1_minus_G"]) <= 0.002))
print(json.dumps(out, indent=1)[:4000])
json.dump(out, open("b1_stats.json", "w"), indent=1)
