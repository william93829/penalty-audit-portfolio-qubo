"""Random-sampling baseline for the best-of-k analysis: if a solver returned uniformly random feasible portfolios, what
would the rank and normalized gap of a single output and of the best of k outputs be?
Same test units, same rank and gap definitions as the registered protocol (section 4). Sampling with replacement.
For each k the distribution of the random best is computed exactly; we report its mean (rank_k*, ngap_k*) and its median
(rank_med_k*, ngap_med_k*). The median is the statistic comparable with the best of the 200 neal reads, which is a single
draw per unit. pct_rank_H1 is the probability that the random best of 200 is at least as good as the best H1 read.
Descriptive; output v2/results/random_baseline.json.
Run: PA_REAL_REPO=/path/to/nccu/repo python3 v2/random_baseline.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "pa"))
import common as C  # noqa: E402
import exact_pa as X  # noqa: E402

KS = (1, 10, 50, 200)
b2 = json.load(open(os.path.join(HERE, "results", "b2_bestofk.json")))
h1best = {(u["src"], u["n"], u["K"], u["cluster"]): u["settings"]["H1"]["k200"]["E_rank"]
          for g in b2["groups"] for u in g["units"] if "H1" in u["settings"]}
res = json.load(open(os.path.join(HERE, "..", "pa", "results", "test_all.json")))
groups = [g for g in res["groups"] if g["kind"] == "sa" and g["n"] >= 16]
rows = []
for g in groups:
    src, n, K, q = g["src"], g["n"], g["K"], g["q"]
    insts = C.synth_windows(C.TEST_SEEDS, n) if src == "synth" else C.real_windows(C.REAL_TEST, n)
    stored = {r["meta"]["cluster"]: r["meta"] for r in g["records"]}
    for inst in insts:
        m = stored[inst["cluster"]]
        if m["amin_nonpos"]:
            continue
        a, b = C.objective_qubo(inst["mu"], inst["Sigma"], q)
        ex = X.method1(a, b, K)
        e = np.sort(np.asarray(ex["feasE"], dtype=float))
        M = len(e)
        fstar = e[0]
        assert abs(fstar - m["fstar"]) <= 1e-9 * max(1.0, abs(fstar))
        tol = 1e-12 * max(1.0, abs(fstar))
        better = np.searchsorted(e, e - tol, side="left") / M          # share strictly better (protocol rank)
        gap = (e - fstar) / m["gapden"]                                 # normalized gap, 1 = median feasible value
        j = np.arange(M)
        out = dict(src=src, n=n, K=K, cluster=inst["cluster"], M=M, hit_per_read=float(np.mean(e <= fstar + tol)))
        for k in KS:
            surv = ((M - j) / M) ** k                                   # P(best index >= j)
            pmin = surv - np.append(surv[1:], 0.0)                      # P(best index == j)
            out[f"rank_k{k}"] = float(pmin @ better)
            out[f"ngap_k{k}"] = float(pmin @ gap)
            med = int(np.searchsorted(np.cumsum(pmin), 0.5))                 # median of the random best (sorted index)
            out[f"rank_med_k{k}"] = float(better[med])
            out[f"ngap_med_k{k}"] = float(gap[med])
        hb = h1best.get((src, n, K, inst["cluster"]))
        surv = ((M - j) / M) ** 200
        pmin = surv - np.append(surv[1:], 0.0)
        out["pct_rank_H1"] = None if hb is None else float(pmin[better <= hb + 1e-15].sum())
        out["S95_random"] = float(np.log(0.05) / np.log(1 - out["hit_per_read"]))
        rows.append(out)
    print(src, n, K, "done", flush=True)

summ = {}
for src in ("synth", "real"):
    R = [r for r in rows if r["src"] == src]
    summ[src] = {"units": len(R), **{f"{key}_median": float(np.median([r[key] for r in R]))
                                    for key in [f"rank_k{k}" for k in KS] + [f"ngap_k{k}" for k in KS] + ["S95_random"]
                                    + [f"rank_med_k{k}" for k in KS] + [f"ngap_med_k{k}" for k in KS]},
                 "pct_rank_H1_median": float(np.median([r["pct_rank_H1"] for r in R if r["pct_rank_H1"] is not None])),
                 "S95_random_by_group": {f"N{n}K{K}": float(np.median([r["S95_random"] for r in R if (r["n"], r["K"]) == (n, K)]))
                                         for (n, K) in sorted({(r["n"], r["K"]) for r in R})}}
json.dump({"rows": rows, "summary": summ}, open(os.path.join(HERE, "results", "random_baseline.json"), "w"), indent=1)
print(json.dumps(summ, indent=1))
