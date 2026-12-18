"""Best of k reads: quality of neal-default outputs on the registered PA test instances.

Re-runs S3 (dwave-neal 0.6.0 defaults, L = 512, 200 reads) with the exact seed tags of the registered test run, so the
samples are the same ones the paper summarised. Reproduction gate (1.3): p and feas identical and rank_med within 1e-9
of pa/results/test_all.json for H1@512 on every unit; otherwise the script stops before computing best-of-k.

Usage: PA_ALLOW_TEST=1 python3 v2/b2_bestofk.py
"""
import json
import os
import sys
import time
from math import comb
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "pa"))
import run_pa as R  # noqa: E402
import common as C  # noqa: E402

R.h6 = lambda p: (float("nan"), 0)   # H6 is not used by B2; skipping its search saves time and touches no other setting
SETTINGS = ["H1", "H10", "r1.02", "r2", "r8", "r32", "r256"]
KS = (1, 10, 50, 200)
L, READS = 512, R.READS
OUT = os.path.join(HERE, "results")


def best_of_k(rank, feasible, energy, k):
    """Exact expectation over k reads drawn without replacement from the observed reads (order-free)."""
    n = len(energy)
    e = np.where(feasible, energy, np.inf)
    order = np.argsort(e, kind="stable")
    tot = comb(n, k)
    probs = np.array([comb(n - (i + 1), k - 1) / tot for i in range(n)])   # P(best is the (i+1)-th smallest)
    fs = feasible[order]
    p_none = float(probs[~fs].sum())
    if p_none >= 1.0:
        return None, 1.0
    er = float((probs[fs] * rank[order][fs]).sum() / (1.0 - p_none))
    return er, p_none


def best_of_k_mc(rank, feasible, energy, k, rng, draws=20000):
    n = len(energy)
    e = np.where(feasible, energy, np.inf)
    vals = []
    for _ in range(draws):
        idx = rng.choice(n, size=k, replace=False)
        j = idx[np.argmin(e[idx])]
        if feasible[j]:
            vals.append(rank[j])
    return float(np.mean(vals)) if vals else None


def ngap(p, E):
    return (E - p["fstar"]) / p["gapden"] if p["gapden"] > 0 else np.full_like(E, np.nan)


def run_group(args):
    src, n, K = args
    t0 = time.time()
    q, c4, cal, mp = R.build_group(src, "test", n, K)
    rng = np.random.default_rng(C.seed_of("B2mc", src, n, K) % (2 ** 32))
    units = []
    for p in mp:
        st = dict(C.settings_for(p))
        u = dict(src=src, n=n, K=K, cluster=p["cluster"], fstar=p["fstar"], amin=p["amin"], settings={})
        for nm in SETTINGS:
            if nm not in st:
                continue
            X = R.s3(p, st[nm], L, READS, f"A{nm}{L}")
            summ = R.summarize(p, X)
            feas = X.sum(1) == K
            E = R.energies(p, X.astype(float))
            rk = np.full(len(E), np.nan)
            if feas.any():
                rk[feas] = C.rank_pct(p, E[feas])
            gp = np.full(len(E), np.nan)
            if feas.any():
                gp[feas] = ngap(p, E[feas])
            res = dict(summary=summ, A_over_amin=st[nm] / p["unit"])
            for k in KS:
                er, pn = best_of_k(np.nan_to_num(rk, nan=1.0), feas, E, k)
                eg, _ = best_of_k(np.nan_to_num(gp, nan=1e9), feas, E, k)
                mc = best_of_k_mc(np.nan_to_num(rk, nan=1.0), feas, E, k, rng, 20000 if nm in ("H1", "H10") else 2000)
                res[f"k{k}"] = dict(E_rank=er, E_ngap=eg, P_none=pn, mc_rank=mc)
            u["settings"][nm] = res
        units.append(u)
    return dict(src=src, n=n, K=K, q=q, units=units, seconds=time.time() - t0)


def gate(groups):
    ref = json.load(open(os.path.join(HERE, "..", "pa", "results", "test_all.json")))
    refmap = {}
    for g in ref["groups"]:
        if g["kind"] != "sa":
            continue
        for r in g["records"]:
            m = r["meta"]
            refmap[(m["src"], m["n"], m["K"], m["cluster"])] = r["S3"]
    bad, checked = [], 0
    for g in groups:
        for u in g["units"]:
            r = refmap[(u["src"], u["n"], u["K"], u["cluster"])]
            for nm in ("H1", "H10"):
                if nm not in u["settings"] or f"{nm}@512" not in r:
                    continue
                a, b = u["settings"][nm]["summary"], r[f"{nm}@512"]
                checked += 1
                ok = a["p"] == b["p"] and a["feas"] == b["feas"] and abs(a.get("rank_med", -1) - b.get("rank_med", -1)) <= 1e-9
                if not ok:
                    bad.append(dict(unit=[u["src"], u["n"], u["K"], u["cluster"], nm], new=a, registered=b))
    return checked, bad


def main():
    R.guard_test()
    os.makedirs(OUT, exist_ok=True)
    jobs = [(s, n, K) for s in ("synth", "real") for (n, K) in R.SA_GROUPS]
    t0 = time.time()
    with Pool(2) as pool:
        groups = pool.map(run_group, jobs)
    checked, bad = gate(groups)
    out = dict(analysis="best of k reads, neal default", neal="0.6.0", numpy=np.__version__, L=L, reads=READS,
               settings=SETTINGS, ks=KS, gate=dict(checked=checked, mismatches=len(bad), examples=bad[:5]),
               groups=groups if not bad else None, seconds=time.time() - t0)
    json.dump(out, open(os.path.join(OUT, "b2_bestofk.json"), "w"), indent=1)
    print(f"gate: {checked} unit-settings checked, {len(bad)} mismatches; {time.time() - t0:.0f} s")
    if bad:
        print(json.dumps(bad[:3], indent=1))
        raise SystemExit("reproduction gate failed: best-of-k not reported (addendum 1.3)")


if __name__ == "__main__":
    main()
