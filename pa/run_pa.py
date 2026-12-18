"""PA runner. Usage: python3 run_pa.py dev|test [sa|qaoa|all] [--groups N:K,...]

dev : tuning instances + development measurement instances only (synthetic dev seeds, real windows 0-2).
test: held-out synthetic seeds 32001-32004 and real windows 3-13. Requires PA_ALLOW_TEST=1 in the environment.
      (Public copy: the original lock also required the registered protocol file to be committed; see README.)
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "p0"))
import common as C  # noqa: E402
import solvers as S  # noqa: E402  (P0 C kernels + neal wrappers, gate-0 verified)
import qaoa_pa as Q  # noqa: E402

LS = (64, 512)
READS = 200
TUNE_READS = 100
SB_GRID = [("ballistic", False), ("ballistic", True), ("discrete", False), ("discrete", True)]
SA_GROUPS = [(16, 4), (16, 8), (20, 5), (20, 10), (24, 6), (24, 12)]
SA_SMALL = [(8, 2), (8, 4), (12, 3), (12, 6)]   # v2: annealing on the QAOA instances (same seeds / windows)
L_NEAL_REPRO = 1000   # v2: 2602.14827 ran neal with 1,000 sweeps (Sec. IV-D.1)
QMULT = float(os.environ.get("PA_QMULT", "1"))      # exploratory variants only (protocol v2, 7.4)
SHRINK = os.environ.get("PA_SHRINK", "") == "lw"
QAOA_GROUPS = [(8, 2), (8, 4), (12, 3), (12, 6)]
H6_START, H6_TARGET, H6_READS = 0.01, 0.90, 100


def guard_test():
    if os.environ.get("PA_ALLOW_TEST") != "1":
        raise SystemExit("test phase locked: set PA_ALLOW_TEST=1 to use the held-out test instances")


def instances(src, phase, n):
    if src == "synth":
        if phase == "test":
            return C.synth_windows(C.DEV_SEEDS, n), C.synth_windows(C.TEST_SEEDS, n)
        dev = C.synth_windows(C.DEV_SEEDS, n)
        return dev, [w for i, w in enumerate(dev) if i not in C.CAL_IDX]
    dev = C.real_windows(C.REAL_DEV, n)
    return dev, (C.real_windows(C.REAL_TEST, n) if phase == "test" else dev)


def cal_of(src, dev):
    return [dev[i] for i in C.CAL_IDX] if src == "synth" else dev


def energies(p, X):
    return X @ p["a"] + ((X @ p["b"]) * X).sum(1)


def summarize(p, X, extra=None):
    hit, feas = S.hit_rate(X, p["opt"], p["K"])
    ok = X.sum(1) == p["K"]
    r = dict(p=hit, feas=feas)
    if ok.any():
        E = energies(p, X[ok].astype(float))
        rp = C.rank_pct(p, E)
        r.update(rank_med=float(np.median(rp)), rank_mean=float(np.mean(rp)),
                 gap_med=float(np.median((E - p["fstar"]) / abs(p["fstar"]))),
                 ngap_med=float(np.median((E - p["fstar"]) / p["gapden"])) if p["gapden"] > 0 else None)
    if extra:
        r.update(extra)
    return r


def tune_key(p, X):
    """v2 tuning criterion (lexicographic): hit rate, then feasibility, then quality of feasible outputs
    (minus median rank; -1 when nothing is feasible). v1 used hit rate alone, so when every schedule had zero hits
    (large A) the first grid entry (hottest) was chosen and outputs were mostly infeasible."""
    hit, feas = S.hit_rate(X, p["opt"], p["K"])
    ok = X.sum(1) == p["K"]
    rk = float(np.median(C.rank_pct(p, energies(p, X[ok].astype(float))))) if ok.any() else 1.0
    return (hit, feas, -rk)


def s1(p, A, mult, L, reads, tag):
    a2, b2, _ = C.penalised(p["a"], p["b"], A, p["K"])
    lo, hi = S.base_range(a2, b2)
    X, d = S.run_flip(a2, b2, p["K"], L, lo * mult[0], hi * mult[1], reads, C.seed_of("S1", p["src"], p["cluster"], p["n"], p["K"], tag))
    return X, d


def s1fix(p, A, mult, L, reads, tag):
    """v2 temperature ablation: schedule FIXED at the tuned schedule of A = 1.1 A_min (objective-scale temperatures),
    applied unchanged at every A. Separates 'the schedule scales with A' from 'the wall'."""
    a2, b2, _ = C.penalised(p["a"], p["b"], A, p["K"])
    a0, b0, _ = C.penalised(p["a"], p["b"], 1.1 * p["unit"], p["K"])
    lo, hi = S.base_range(a0, b0)
    X, d = S.run_flip(a2, b2, p["K"], L, lo * mult[0], hi * mult[1], reads, C.seed_of("S1fix", p["src"], p["cluster"], p["n"], p["K"], tag))
    return X, d


def dual_range(p, A, mult):
    """Dual-aligned schedule (protocol v2.1). Hot end scales with A (base hot end of the QUBO penalised at A),
    cold end at objective scale (base cold end of the QUBO penalised at 1.1 A_min); both times the multipliers tuned
    at A = 1.1 A_min. At A = 1.1 A_min it equals the S1fix schedule exactly."""
    a2, b2, _ = C.penalised(p["a"], p["b"], A, p["K"])
    a0, b0, _ = C.penalised(p["a"], p["b"], 1.1 * p["unit"], p["K"])
    return S.base_range(a2, b2)[0] * mult[0], S.base_range(a0, b0)[1] * mult[1]


def s1dual(p, A, mult, L, reads, tag):
    a2, b2, _ = C.penalised(p["a"], p["b"], A, p["K"])
    lo, hi = dual_range(p, A, mult)
    X, d = S.run_flip(a2, b2, p["K"], L, lo, hi, reads, C.seed_of("S1dual", p["src"], p["cluster"], p["n"], p["K"], tag))
    return X, d


def s2(p, mult, L, reads, tag):
    lo, hi = S.base_range(p["a"], p["b"])
    X, d = S.run_swap(p["a"], p["b"], p["K"], L, lo * mult[0], hi * mult[1], reads, C.seed_of("S2", p["src"], p["cluster"], p["n"], p["K"], tag))
    return X, d


def s3(p, A, L, reads, tag):
    a2, b2, _ = C.penalised(p["a"], p["b"], A, p["K"])
    return S.run_neal_default(a2, b2, L, reads, C.seed_of("S3", p["src"], p["cluster"], p["n"], p["K"], tag))


def s4(p, A, cfg, agents, tag):
    import torch
    import simulated_bifurcation as sb
    torch.set_num_threads(1)
    a2, b2, c0 = C.penalised(p["a"], p["b"], A, p["K"])
    sc = C.obj_scale(a2, b2)  # v2: common positive rescaling (same minimiser) before SB
    a2, b2, c0 = a2 / sc, b2 / sc, c0 / sc
    torch.manual_seed(C.seed_of("S4", p["src"], p["cluster"], p["n"], p["K"], tag) % (2 ** 31))
    X, _ = sb.minimize(torch.tensor(b2, dtype=torch.float32), torch.tensor(a2, dtype=torch.float32), float(c0),
                       domain="binary", agents=agents, best_only=False, verbose=False, dtype=torch.float32,
                       mode=cfg[0], heated=cfg[1])
    return np.atleast_2d(X.numpy()).astype(np.int32)


def h6(p):
    """Double A from 0.01*s until neal (defaults, L=512, 100 reads) feasibility >= 0.90."""
    A = H6_START * p["s"]
    for k in range(80):
        X = s3(p, A, 512, H6_READS, f"H6_{k}")
        if (X.sum(1) == p["K"]).mean() >= H6_TARGET:
            return A, k + 1
        A *= 2.0
    return float("nan"), 80


def build_group(src, phase, n, K):
    dev, meas = instances(src, phase, n)
    cal_inst = cal_of(src, dev)
    if SHRINK:
        from sklearn.covariance import LedoitWolf
        for w in dev + meas:
            w["Sigma"] = LedoitWolf().fit(w["R"]).covariance_ * len(w["R"]) / (len(w["R"]) - 1)
    q = QMULT * float(np.median([C.q_star(w["mu"], w["Sigma"], K) for w in cal_inst]))
    cal = [C.build_problem(w, n, K, q) for w in cal_inst]
    mp = [C.build_problem(w, n, K, q) for w in meas]
    c4 = C.h4_c(cal)
    for p in cal + mp:
        p["H4"] = c4 * p["s"]
        p["H6"], p["H6_iters"] = h6(p)
    return q, c4, cal, mp


def strip(p):
    keys = ("src", "cluster", "n", "K", "q", "fstar", "amin", "amin_nonpos", "unit", "s", "F", "sigF", "gapden",
            "H6_iters", "gK") + C.AUDIT
    d = {k: (bool(p[k]) if k == "amin_nonpos" else p[k]) for k in keys}
    d["n_opt"] = len(p["opt"])
    d["n_feasible"] = int(len(p["feasE"]))
    for h in C.AUDIT:
        d[h + "_r"] = p[h] / p["unit"] if p[h] == p[h] else None
        d[h + "_sig"] = p[h] / p["sigF"] if p[h] == p[h] else None   # second ruler
    return d


def run_sa_group(args):
    src, phase, n, K = args
    t0 = time.time()
    q, c4, cal, mp = build_group(src, phase, n, K)
    names = list(C.ALL_NAMES)
    tune = {"S1": {}, "S2": {}, "S4": {}}
    for L in LS:
        for nm in names:
            best = None
            for mult in S.SCHED_GRID:
                vals = []
                for p in cal:
                    A = dict(C.settings_for(p)).get(nm)
                    if A is None:
                        continue
                    X, _ = s1(p, A, mult, L, TUNE_READS, f"tune{nm}{mult}{L}")
                    vals.append(tune_key(p, X))
                if not vals:  # setting undefined on every calibration problem: default schedule
                    best = (None, (1.0, 1.0))
                    break
                m = tuple(float(np.median([v[i] for v in vals])) for i in range(3))
                if best is None or m > best[0]:
                    best = (m, mult)
            tune["S1"][f"{nm}@{L}"] = dict(mult=best[1], median_p=None if best[0] is None else best[0][0],
                                           tie_key=best[0])
        best = None
        for mult in S.SCHED_GRID:
            m = float(np.median([S.hit_rate(s2(p, mult, L, TUNE_READS, f"tune{mult}{L}")[0], p["opt"], K)[0] for p in cal]))
            if best is None or m > best[0]:
                best = (m, mult)
        tune["S2"][str(L)] = dict(mult=best[1], median_p=best[0])
    for nm in names:
        best = None
        for cfg in SB_GRID:
            vals = [tune_key(p, s4(p, dict(C.settings_for(p))[nm], cfg, TUNE_READS, f"tune{nm}{cfg}"))
                    for p in cal if nm in dict(C.settings_for(p))]
            if not vals:
                best = (None, ("ballistic", False))
                break
            m = tuple(float(np.median([v[i] for v in vals])) for i in range(3))
            if best is None or m > best[0]:
                best = (m, cfg)
        tune["S4"][nm] = dict(cfg=best[1], median_p=None if best[0] is None else best[0][0], tie_key=best[0])
    t_tune = time.time() - t0
    recs = []
    for p in mp:
        st = C.settings_for(p)
        rec = dict(meta=strip(p), S1={}, S3={}, S4={}, S2={}, best={}, S1fix={}, S3r={}, S1dual={})
        for L in LS:
            for nm, A in st:
                X, d = s1(p, A, tune["S1"][f"{nm}@{L}"]["mult"], L, READS, f"A{nm}{L}")
                rec["S1"][f"{nm}@{L}"] = summarize(p, X, d)
                rec["S3"][f"{nm}@{L}"] = summarize(p, s3(p, A, L, READS, f"A{nm}{L}"))
            X, d = s2(p, tune["S2"][str(L)]["mult"], L, READS, f"A{L}")
            rec["S2"][str(L)] = summarize(p, X, d)
            grid = [nm for nm, _ in st if nm.startswith("r")]
            for reg in ("S1", "S3"):
                bn = min(grid, key=lambda g: (S.S95(rec[reg][f"{g}@{L}"]["p"]), float(g[1:])))
                A = dict(st)[bn]
                Xb = s1(p, A, tune["S1"][f"{bn}@{L}"]["mult"], L, READS, f"B{bn}{L}")[0] if reg == "S1" else s3(p, A, L, READS, f"B{bn}{L}")
                rec["best"][f"{reg}@{L}"] = dict(name=bn, repA=rec[reg][f"{bn}@{L}"]["p"], repB=S.hit_rate(Xb, p["opt"], K)[0])
        # v2 temperature ablation (L = 512): fixed objective-scale schedule at every A
        mfix = tune["S1"]["r1.1@512"]["mult"]
        for nm, A in st:
            X, d = s1fix(p, A, mfix, 512, READS, f"F{nm}")
            rec["S1fix"][nm] = summarize(p, X, d)
        grid = [nm for nm, _ in st if nm.startswith("r")]
        bn = min(grid, key=lambda g: (S.S95(rec["S1fix"][g]["p"]), float(g[1:])))
        rec["best"]["S1fix"] = dict(name=bn, repA=rec["S1fix"][bn]["p"],
                                    repB=S.hit_rate(s1fix(p, dict(st)[bn], mfix, 512, READS, f"G{bn}")[0], p["opt"], K)[0])
        # dual-aligned schedule (protocol v2.1; grid + H1 only, L = 512; descriptive)
        for nm, A in st:
            if nm.startswith("r") or nm == "H1":
                X, d = s1dual(p, A, mfix, 512, READS, f"D{nm}")
                rec["S1dual"][nm] = summarize(p, X, d)
        bn = min(grid, key=lambda g: (S.S95(rec["S1dual"][g]["p"]), float(g[1:])))
        rec["best"]["S1dual"] = dict(name=bn, repA=rec["S1dual"][bn]["p"],
                                     repB=S.hit_rate(s1dual(p, dict(st)[bn], mfix, 512, READS, f"E{bn}")[0], p["opt"], K)[0])
        # v2 replication of 2602.14827's neal run length (grid + H1 only)
        for nm, A in st:
            if nm.startswith("r") or nm == "H1":
                rec["S3r"][nm] = summarize(p, s3(p, A, L_NEAL_REPRO, READS, f"R{nm}"))
        bn = min(grid, key=lambda g: (S.S95(rec["S3r"][g]["p"]), float(g[1:])))
        rec["best"]["S3r"] = dict(name=bn, repA=rec["S3r"][bn]["p"],
                                  repB=S.hit_rate(s3(p, dict(st)[bn], L_NEAL_REPRO, READS, f"Q{bn}"), p["opt"], K)[0])
        for nm, A in st:
            rec["S4"][nm] = summarize(p, s4(p, A, tune["S4"][nm]["cfg"], READS, f"A{nm}"))
        grid = [nm for nm, _ in st if nm.startswith("r")]
        bn = min(grid, key=lambda g: (S.S95(rec["S4"][g]["p"]), float(g[1:])))
        rec["best"]["S4"] = dict(name=bn, repA=rec["S4"][bn]["p"],
                                 repB=S.hit_rate(s4(p, dict(st)[bn], tune["S4"][bn]["cfg"], READS, f"B{bn}"), p["opt"], K)[0])
        recs.append(rec)
    return dict(kind="sa", src=src, n=n, K=K, q=q, c4=c4, tune=tune, cal=[strip(p) for p in cal], records=recs,
                t_tune=t_tune, t_total=time.time() - t0)


def run_qaoa_group(args):
    src, phase, n, K = args
    t0 = time.time()
    q, c4, cal, mp = build_group(src, phase, n, K)
    names = list(C.ALL_NAMES)
    dgs, dbs = Q.slope_grid()
    tune = {}
    for pl in Q.P_LIST:
        for nm in names:
            Sm = []
            for p in cal:
                A = dict(C.settings_for(p)).get(nm)
                if A is None:
                    continue
                a2, b2, _ = C.penalised(p["a"], p["b"], A, K)
                cd, Xb = Q.cost_diag(a2, b2)
                P = Q.eval_grid(cd, pl, dgs, dbs)
                Sm.append(Q.S95(P[:, np.asarray(p["opt"])].sum(1)))
            if not Sm:  # undefined on all calibration problems: original LR default slopes
                tune[f"{nm}@p{pl}"] = dict(dg=0.6, db=0.3, median_S95=None)
                continue
            med = np.median(np.array(Sm), axis=0)
            j = int(np.argmin(med))
            tune[f"{nm}@p{pl}"] = dict(dg=float(dgs[j]), db=float(dbs[j]), median_S95=float(med[j]))
    recs = []
    for p in mp:
        st = C.settings_for(p)
        rec = dict(meta=strip(p), QAOA={})
        for pl in Q.P_LIST:
            for nm, A in st:
                a2, b2, _ = C.penalised(p["a"], p["b"], A, K)
                cd, Xb = Q.cost_diag(a2, b2)
                t = tune[f"{nm}@p{pl}"]
                g, b = Q.lr_angles(t["dg"], t["db"], pl)
                P = Q.qaoa_probs(cd, [g], [b])
                Eobj = Xb @ p["a"] + ((Xb @ p["b"]) * Xb).sum(1)
                po, pf, rk = Q.metrics_from_probs(P, p, Xb, Eobj)
                rec["QAOA"][f"{nm}@p{pl}"] = dict(p=float(po[0]), feas=float(pf[0]), rank_mean=float(rk[0]))
        recs.append(rec)
    return dict(kind="qaoa", src=src, n=n, K=K, q=q, c4=c4, tune=tune, cal=[strip(p) for p in cal], records=recs,
                t_total=time.time() - t0)


def main():
    phase = sys.argv[1]
    part = sys.argv[2] if len(sys.argv) > 2 else "all"
    if phase == "test":
        guard_test()
    jobs = []
    if part in ("sa", "all"):
        jobs += [(run_sa_group, (src, phase, n, K)) for src in ("synth", "real") for n, K in SA_GROUPS + SA_SMALL]
    if part in ("qaoa", "all"):
        jobs += [(run_qaoa_group, (src, phase, n, K)) for src in ("synth", "real") for n, K in QAOA_GROUPS]
    if "--groups" in sys.argv:
        want = {tuple(map(int, g.split(":"))) for g in sys.argv[sys.argv.index("--groups") + 1].split(",")}
        jobs = [j for j in jobs if (j[1][2], j[1][3]) in want]
    jobs.sort(key=lambda j: -j[1][2])  # largest N first
    t0 = time.time()
    out = []
    with Pool(2) as pool:
        for r in pool.imap_unordered(_call, jobs):
            out.append(r)
            print(f"[{time.time()-t0:7.1f}s] done {r['kind']} {r['src']} N={r['n']} K={r['K']} ({r['t_total']:.0f}s)", flush=True)
    tag = ("" if QMULT == 1 else f"_q{QMULT:g}") + ("_lw" if SHRINK else "")
    path = os.path.join(HERE, "results", f"{phase}_{part}{tag}.json")
    json.dump(dict(phase=phase, part=part, groups=out, elapsed=time.time() - t0), open(path, "w"), default=float)
    print("saved", path, f"{time.time()-t0:.0f}s")


def _call(j):
    return j[0](j[1])


if __name__ == "__main__":
    main()
