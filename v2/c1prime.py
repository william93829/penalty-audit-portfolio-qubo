"""The N = 10 instances of Mancilla et al.: at N = 10, K = 5 with H1 and neal (5,000 reads x 1,000 sweeps), is the best feasible sample
the exact optimum? Descriptive. Output: v2/results/c1prime.json
Run: PA_REAL_REPO=/path/to/nccu/repo python3 v2/c1prime.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "pa"))
import common as C  # noqa: E402
import exact_pa as X  # noqa: E402
import solvers as S  # noqa: E402

N, K, READS, SWEEPS = 10, 5, 5000, 1000
REAL_DEV_IDX = C.REAL_DEV


def q_rule(insts):
    return float(np.median([C.q_star(i["mu"], i["Sigma"], K) for i in insts]))


def f_of(p_a, p_b, x):
    return float(x @ p_a + (x @ p_b) @ x)


out = {"design": "N = 10 instances of Mancilla et al.", "rows": []}
for src in ("synth", "real"):
    tune = C.synth_windows(C.DEV_SEEDS, N) if src == "synth" else C.real_windows(REAL_DEV_IDX, N)
    test = C.synth_windows(C.TEST_SEEDS, N) if src == "synth" else C.real_windows(C.REAL_TEST, N)
    q = q_rule(tune)
    for inst in test:
        a, b = C.objective_qubo(inst["mu"], inst["Sigma"], q)
        e1, e2 = X.method1(a, b, K), X.method2(a, b, K)
        fstar = e1["fstar"]
        assert abs(e1["fstar"] - e2["fstar"]) <= 1e-9 * max(1.0, abs(fstar)), "method1/method2 disagree"
        feasE = np.sort(np.asarray(e1["feasE"]))
        tol = 1e-9 * max(1.0, abs(fstar))
        row = dict(src=src, cluster=inst["cluster"], q=q, fstar=fstar, amin=e1["amin"])
        settings = [("H1", C.h1(inst["mu"], inst["Sigma"], q, N))]
        if e1["amin"] > 0:
            settings.append(("r1.1", 1.1 * e1["amin"]))
        for name, A in settings:
            a2, b2, _ = C.penalised(a, b, A, K)
            Xs = S.run_neal_default(a2, b2, SWEEPS, READS, C.seed_of("C1p", src, inst["cluster"], name))
            Xs = np.asarray(Xs, dtype=float)
            ok = Xs.sum(1) == K
            res = dict(A=A, A_over_amin=(A / e1["amin"]) if e1["amin"] > 0 else None, feasible_share=float(ok.mean()))
            if ok.any():
                fv = np.array([f_of(a, b, x) for x in Xs[ok]])          # objective recomputed from bit strings
                best = float(fv.min())
                res.update(best_is_optimum=bool(best <= fstar + tol),
                           hit_rate=float(np.mean(fv <= fstar + tol) * ok.mean()),
                           best_rank=float(np.searchsorted(feasE, best - tol, side="left") / len(feasE)))
            else:
                res.update(best_is_optimum=False, hit_rate=0.0, best_rank=None)
            row[name] = res
        out["rows"].append(row)
        print(src, inst["cluster"], {k: row[k]["best_is_optimum"] for k in ("H1", "r1.1") if k in row}, flush=True)

summ = {}
for src in ("synth", "real"):
    R = [r for r in out["rows"] if r["src"] == src]
    d = dict(units=len(R), q=R[0]["q"])
    for name in ("H1", "r1.1"):
        rr = [r[name] for r in R if name in r]
        d[name] = dict(units=len(rr), share_best_is_optimum=float(np.mean([x["best_is_optimum"] for x in rr])),
                       no_feasible=int(sum(x["feasible_share"] == 0 for x in rr)),
                       hit_rate_median=float(np.median([x["hit_rate"] for x in rr])),
                       best_rank_median=float(np.median([x["best_rank"] for x in rr if x["best_rank"] is not None])),
                       A_over_amin_median=float(np.median([x["A_over_amin"] for x in rr if x["A_over_amin"] is not None])))
    summ[src] = d
low = min(summ["synth"]["H1"]["share_best_is_optimum"], summ["real"]["H1"]["share_best_is_optimum"])
summ["rule"] = dict(lower_share_H1=low, outcome=">= 0.95" if low >= 0.95 else "< 0.95")
out["summary"] = summ
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
json.dump(out, open(os.path.join(HERE, "results", "c1prime.json"), "w"), indent=1)
print(json.dumps(summ, indent=1))
