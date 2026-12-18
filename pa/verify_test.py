"""Independent check of the registered test run (protocol v2.1: every result computed by two independent methods).

1. Exact values: rebuild every test instance from its seed / window and recompute f* and A_min with exhaustive
   method 2 (numpy), compared with the values stored by run_pa.py (method 1, C Gray code).
2. Confirmatory statistics: recompute C1, C1', C2, C3 point estimates and cluster-bootstrap intervals with code
   written separately from analyze_pa.py (own S95, own tie rule, own resampling loop, different RNG stream), and
   compare pass/fail and numbers with analyze_pa.py's output.
Usage: PA_ALLOW_TEST=1 python3 verify_test.py results/test_all.json results/test_all_analysis.json
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "p0"))
import common as C  # noqa: E402
import exact_pa as X  # noqa: E402

run = json.load(open(sys.argv[1]))
ana = json.load(open(sys.argv[2]))
out = {"exact": {}, "stats": {}}

# ---------------------------------------------------------------- 1. exact values by method 2
worst_f, worst_a, n_inst = 0.0, 0.0, 0
for g in run["groups"]:
    if g["kind"] != "sa":
        continue
    n, K, q = g["n"], g["K"], g["q"]
    insts = C.synth_windows(C.TEST_SEEDS, n) if g["src"] == "synth" else C.real_windows(C.REAL_TEST, n)
    by = {w["cluster"]: w for w in insts}
    for r in g["records"]:
        m = r["meta"]
        w = by[m["cluster"]]
        a, b = C.objective_qubo(w["mu"], w["Sigma"], q)
        e2 = X.method2(a, b, K)
        worst_f = max(worst_f, abs(e2["fstar"] - m["fstar"]) / max(1.0, abs(m["fstar"])))
        worst_a = max(worst_a, abs(e2["amin"] - m["amin"]) / max(1e-300, abs(m["amin"])))
        n_inst += 1
out["exact"] = dict(instances=n_inst, max_rel_diff_fstar=worst_f, max_rel_diff_amin=worst_a,
                    ok=bool(worst_f < 1e-9 and worst_a < 1e-6))
print("exact:", out["exact"], flush=True)


# ---------------------------------------------------------------- 2. confirmatory statistics, separate code
def s95(p, reads=200):
    p = min(max(p, 0.5 / reads), 1 - 0.5 / reads)
    return max(1.0, math.log(0.05) / math.log(1.0 - p))


rows = []
for g in run["groups"]:
    if g["kind"] != "sa" or g["src"] != "synth" or g["n"] not in (16, 20, 24):
        continue
    for r in g["records"]:
        m = r["meta"]
        c1 = s95(r["S3"]["H1@512"]["p"]) / s95(r["best"]["S3@512"]["repB"])
        c1p = s95(r["S1"]["H1@512"]["p"]) / s95(r["best"]["S1@512"]["repB"])
        feas = r["S3"]["H1@512"]["feas"]
        rank = r["S3"]["H1@512"].get("rank_med", float("nan"))
        peak = None
        if not m["amin_nonpos"]:
            best_p, best_x = -1.0, None
            for k, v in r["S1"].items():
                if k.startswith("r") and k.endswith("@512"):
                    x = float(k[1:-4])
                    if v["p"] > best_p or (v["p"] == best_p and x < best_x):
                        best_p, best_x = v["p"], x
            peak = 1.0 if 1.0 <= best_x <= 2.0 else 0.0
        rows.append(dict(cl=m["cluster"], c1=c1, c1p=c1p, feas=feas, rank=rank, peak=peak))

clusters = sorted({x["cl"] for x in rows})


def stat_of(sample, key, fn):
    v = [x[key] for x in sample if x[key] is not None and not (isinstance(x[key], float) and math.isnan(x[key]))]
    return fn(v)


def ci(key, fn, level=1 - 0.05 / 4, B=10000, seed=777):
    rng = np.random.default_rng(seed)
    byc = {c: [x for x in rows if x["cl"] == c] for c in clusters}
    vals = []
    for _ in range(B):
        pick = rng.choice(len(clusters), len(clusters), replace=True)
        sample = [x for i in pick for x in byc[clusters[i]]]
        vals.append(stat_of(sample, key, fn))
    lo, hi = np.quantile(vals, [(1 - level) / 2, 1 - (1 - level) / 2])
    return stat_of(rows, key, fn), float(lo), float(hi)


med = lambda v: float(np.median(v))
mean = lambda v: float(np.mean(v))
c1 = ci("c1", med)
c1p = ci("c1p", med)
fe = ci("feas", med)
rk = ci("rank", med)
pk = ci("peak", mean)
mine = dict(C1=dict(median=c1[0], ci=c1[1:], pass_=c1[0] >= 1.5 and c1[1] > 1.0),
            C1p=dict(median=c1p[0], ci=c1p[1:], pass_=c1p[0] >= 1.5 and c1p[1] > 1.0),
            C2=dict(feas_median=fe[0], rank_median=rk[0], rank_ci=rk[1:], pass_=fe[0] >= 0.90 and rk[0] >= 0.25 and rk[1] >= 0.15),
            C3=dict(prop=pk[0], ci=pk[1:], pass_=pk[0] >= 0.80 and pk[1] >= 0.60),
            n_units=len(rows), n_clusters=len(clusters))
theirs = ana["synthetic"]
agree = {}
for t in ("C1", "C1p", "C2", "C3"):
    k = "median" if t in ("C1", "C1p") else ("rank_median" if t == "C2" else "prop")
    agree[t] = dict(pass_same=mine[t]["pass_"] == theirs[t]["pass_"],
                    point_same=abs(mine[t][k] - theirs[t][k]) <= 1e-9 * max(1.0, abs(theirs[t][k])),
                    mine_point=mine[t][k], theirs_point=theirs[t][k],
                    mine_ci=mine[t].get("ci", mine[t].get("rank_ci")), theirs_ci=theirs[t].get("ci", theirs[t].get("rank_ci")))
out["stats"] = dict(mine=mine, agreement=agree,
                    ok=all(v["pass_same"] and v["point_same"] for v in agree.values()))
print(json.dumps(out["stats"]["agreement"], indent=1, default=float))
out["ok"] = out["exact"]["ok"] and out["stats"]["ok"]
print("ALL VERIFY:", "PASS" if out["ok"] else "FAIL")
json.dump(out, open(os.path.join(HERE, "results", "test_verify.json"), "w"), indent=1, default=float)
