"""PA analysis (protocol section 7). Usage: python3 analyze_pa.py results/<phase>_all.json [out_prefix]

Confirmatory tests C1-C3 on synthetic units at L = 512 (98.75% bootstrap intervals, Bonferroni over four tests, clusters resampled);
real-data replication with 95% intervals; descriptive tables for RQ1b, RQ3, RQ4, RQ5; main figure.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "p0"))
import common as C  # noqa: E402
from solvers import S95  # noqa: E402

src_path = sys.argv[1]
prefix = sys.argv[2] if len(sys.argv) > 2 else src_path.replace(".json", "")
R = json.load(open(src_path))
SA = [g for g in R["groups"] if g["kind"] == "sa"]
QG = [g for g in R["groups"] if g["kind"] == "qaoa"]
B = 10000
LVL_CONF = 1 - 0.05 / 4   # v2: four confirmatory tests (C1, C1p, C2, C3)
MAIN_N = (16, 20, 24)      # confirmatory units: the six main groups only (N = 8, 12 are QAOA-matched extras)


def units(src, main=True):
    """list of (cluster, group_key, record)"""
    out = []
    for g in SA:
        if g["src"] != src or (main and g["n"] not in MAIN_N):
            continue
        for r in g["records"]:
            out.append((r["meta"]["cluster"], (g["n"], g["K"]), r))
    return out


def boot(vals_by_cluster, stat, level, seed=20261212):
    keys = sorted(vals_by_cluster)
    rng = np.random.default_rng(seed)
    point = stat(np.concatenate([vals_by_cluster[k] for k in keys]))
    bs = np.empty(B)
    for b in range(B):
        pick = rng.integers(0, len(keys), len(keys))
        bs[b] = stat(np.concatenate([vals_by_cluster[keys[i]] for i in pick]))
    a = (1 - level) / 2
    return float(point), float(np.nanquantile(bs, a)), float(np.nanquantile(bs, 1 - a))


def by_cluster(U, f):
    d = {}
    for cl, gk, r in U:
        v = f(r)
        if v is None or (isinstance(v, float) and np.isnan(v)):
            continue
        d.setdefault(cl, []).append(v)
    return {k: np.array(v, float) for k, v in d.items()}


def cost_ratio(r, H, reg="S3", L=512):
    if reg in ("S1fix", "S3r", "S1dual"):   # v2 / v2.1 arms: keyed by setting name only, best stored under the arm name
        if H not in r.get(reg, {}):
            return None
        return S95(r[reg][H]["p"]) / S95(r["best"][reg]["repB"])
    k = f"{H}@{L}"
    if k not in r[reg]:
        return None
    return S95(r[reg][k]["p"]) / S95(r["best"][f"{reg}@{L}"]["repB"])


def peak_in(r, lo=1.0, hi=2.0, L=512):
    if r["meta"]["amin_nonpos"]:
        return None  # A/A_min undefined (protocol 7: excluded from C3, counted)
    grid = [(float(k[1:].split("@")[0]), v["p"]) for k, v in r["S1"].items() if k.startswith("r") and k.endswith(f"@{L}")]
    best = max(grid, key=lambda t: (t[1], -t[0]))[0]
    return 1.0 if lo <= best <= hi else 0.0


def tests(src, level):
    U = units(src)
    out = {}
    out["C1"] = boot(by_cluster(U, lambda r: cost_ratio(r, "H1")), np.median, level)
    out["C1"] = dict(median=out["C1"][0], ci=out["C1"][1:], pass_=out["C1"][0] >= 1.5 and out["C1"][1] > 1.0)
    c1p = boot(by_cluster(U, lambda r: cost_ratio(r, "H1", "S1")), np.median, level)
    out["C1p"] = dict(median=c1p[0], ci=c1p[1:], pass_=c1p[0] >= 1.5 and c1p[1] > 1.0)
    out["censored"] = dict(S3_H1=int(sum(r["S3"]["H1@512"]["p"] == 0 for _, _, r in U)),
                           S1_H1=int(sum(r["S1"]["H1@512"]["p"] == 0 for _, _, r in U)))
    fe = boot(by_cluster(U, lambda r: r["S3"]["H1@512"]["feas"]), np.median, level)
    rk = boot(by_cluster(U, lambda r: r["S3"]["H1@512"].get("rank_med", np.nan)), np.nanmedian, level)
    out["C2"] = dict(feas_median=fe[0], rank_median=rk[0], rank_ci=rk[1:], pass_=fe[0] >= 0.90 and rk[0] >= 0.25 and rk[1] >= 0.15)
    pk = boot(by_cluster(U, peak_in), np.mean, level)
    out["C3"] = dict(prop=pk[0], ci=pk[1:], pass_=pk[0] >= 0.80 and pk[1] >= 0.60)
    out["n_units"] = len(U)
    out["n_clusters"] = len({u[0] for u in U})
    return out


res = dict(source=src_path, synthetic=tests("synth", LVL_CONF), real=tests("real", 0.95))


# ---- descriptive
def med(U, f):
    v = [f(r) for _, _, r in U]
    v = [x for x in v if x is not None and not (isinstance(x, float) and np.isnan(x))]
    return float(np.median(v)) if v else None


desc = {}
for src in ("synth", "real"):
    U = units(src)
    names = list(C.ALL_NAMES)
    d = {}
    for reg in ("S1", "S3"):
        g_ = lambda r, nm, key, reg=reg: r[reg].get(f"{nm}@512", {}).get(key, np.nan)
        d[reg] = {nm: dict(p=med(U, lambda r, nm=nm: g_(r, nm, "p")),
                           feas=med(U, lambda r, nm=nm: g_(r, nm, "feas")),
                           rank=med(U, lambda r, nm=nm: g_(r, nm, "rank_med")),
                           cost=med(U, lambda r, nm=nm: cost_ratio(r, nm, reg)) if not nm.startswith("r") else None)
                  for nm in names}
    d["S4"] = {nm: dict(p=med(U, lambda r, nm=nm: r["S4"].get(nm, {}).get("p", np.nan)), rank=med(U, lambda r, nm=nm: r["S4"].get(nm, {}).get("rank_med", np.nan)))
               for nm in names}
    d["S2"] = {L: med(U, lambda r, L=L: r["S2"][L]["p"]) for L in ("64", "512")}
    d["S1_best_repB"] = med(U, lambda r: r["best"]["S1@512"]["repB"])
    d["S3_best_repB"] = med(U, lambda r: r["best"]["S3@512"]["repB"])
    Uv = [u for u in U if not u[2]["meta"]["amin_nonpos"]]
    d["location"] = {h: dict(median=med(Uv, lambda r, h=h: r["meta"][h + "_r"]),
                             lo=float(np.nanmin([r["meta"][h + "_r"] or np.nan for _, _, r in Uv])),
                             hi=float(np.nanmax([r["meta"][h + "_r"] or np.nan for _, _, r in Uv])))
                     for h in C.AUDIT}
    d["rq1b_flatness"] = {}
    for reg in ("S1", "S3"):
        for h in ("H1", "H4"):
            d["rq1b_flatness"][f"{reg}:{h}"] = med(U, lambda r, h=h, reg=reg: abs(r[reg][f"{h}x2@512"]["p"] - r[reg][f"{h}x0.5@512"]["p"]) if f"{h}x2@512" in r[reg] else None)
    d["by_group_peak"] = {}
    for g in SA:
        if g["src"] != src:
            continue
        pk = []
        for r in g["records"]:
            if r["meta"]["amin_nonpos"]:
                continue
            grid = [(float(k[1:].split("@")[0]), v["p"]) for k, v in r["S1"].items() if k.startswith("r") and k.endswith("@512")]
            pk.append(max(grid, key=lambda t: (t[1], -t[0]))[0])
        d["by_group_peak"][f"N{g['n']}K{g['K']}"] = dict(median=float(np.median(pk)), values=pk)
    d["amin_nonpos"] = int(sum(r["meta"]["amin_nonpos"] for _, _, r in U))
    d["undefined"] = {h: int(sum(r["meta"][h + "_r"] is None for _, _, r in U)) for h in ("H5", "H6")}
    # ---- v2 additions
    d["ngap"] = {reg: {nm: med(U, lambda r, nm=nm, reg=reg: r[reg].get(f"{nm}@512", {}).get("ngap_med", np.nan)) for nm in names}
                 for reg in ("S1", "S3")}
    arms = {"S3 neal default": ("S3", lambda r, nm: r["S3"].get(f"{nm}@512")),
            "S1 tuned per A": ("S1", lambda r, nm: r["S1"].get(f"{nm}@512")),
            "S1fix objective-scale": ("S1fix", lambda r, nm: r["S1fix"].get(nm)),
            "S3 neal 1000 sweeps": ("S3r", lambda r, nm: r["S3r"].get(nm)),
            "S1dual dual-aligned": ("S1dual", lambda r, nm: r.get("S1dual", {}).get(nm))}
    two = {}
    for arm, (reg, get) in arms.items():
        bestkey = (lambda r, reg=reg: r["best"][reg if reg in ("S1fix", "S3r", "S1dual") else f"{reg}@512"]["name"])
        row = {}
        for col, pick in (("best", bestkey), ("H1", lambda r: "H1")):
            v = lambda r, key, pick=pick, get=get: (get(r, pick(r)) or {}).get(key, np.nan)
            row[col] = dict(p=med(U, lambda r: v(r, "p")), feas=med(U, lambda r: v(r, "feas")),
                            rank=med(U, lambda r: v(r, "rank_med")), ngap=med(U, lambda r: v(r, "ngap_med")))
        cr = by_cluster(U, lambda r, reg=reg: cost_ratio(r, "H1", reg))
        row["H1_cost"] = boot(cr, np.median, 0.95) if cr else None
        two[arm] = row
    d["temperature_2x2"] = two
    # second ruler: where the best grid A and each rule sit in units of sigma_F (std of feasible objective values)
    def best_r(r, reg="S1"):
        grid = [(float(k[1:].split("@")[0]), v["p"]) for k, v in r[reg].items() if k.startswith("r") and k.endswith("@512")]
        return max(grid, key=lambda t: (t[1], -t[0]))[0]
    lr_amin = [np.log10(best_r(r)) for _, _, r in Uv]
    lr_sig = [np.log10(best_r(r) * r["meta"]["unit"] / r["meta"]["sigF"]) for _, _, r in Uv]
    d["second_ruler"] = dict(best_over_amin_log10_med_iqr=[float(np.median(lr_amin)), float(np.subtract(*np.percentile(lr_amin, [75, 25])))],
                             best_over_sig_log10_med_iqr=[float(np.median(lr_sig)), float(np.subtract(*np.percentile(lr_sig, [75, 25])))],
                             rules_over_sig={h: med(U, lambda r, h=h: r["meta"].get(h + "_sig")) for h in C.AUDIT},
                             amin_over_sig=dict(median=med(Uv, lambda r: r["meta"]["amin"] / r["meta"]["sigF"]),
                                                min=float(min(r["meta"]["amin"] / r["meta"]["sigF"] for _, _, r in Uv))))
    # denominator check (is a large H1/A_min driven by tiny A_min?): H1/A_min median by tercile of A_min/sigma_F
    xs = np.array([r["meta"]["amin"] / r["meta"]["sigF"] for _, _, r in Uv])
    ys = np.array([r["meta"]["H1_r"] for _, _, r in Uv])
    zs = np.array([r["meta"]["H1_sig"] for _, _, r in Uv])
    cut = np.quantile(xs, [1 / 3, 2 / 3])
    terc = [(xs <= cut[0]), (xs > cut[0]) & (xs <= cut[1]), xs > cut[1]]
    d["denominator_check"] = dict(H1_over_amin_by_tercile=[float(np.median(ys[t])) for t in terc],
                                  H1_over_sig_by_tercile=[float(np.median(zs[t])) for t in terc],
                                  spearman_H1r_vs_amin_sig=float(np.corrcoef(np.argsort(np.argsort(xs)), np.argsort(np.argsort(ys)))[0, 1]))
    # RQ3: H6 total cost including its own search (iters x 100 reads at L = 512, neal)
    d["rq3_h6_total_cost"] = med(U, lambda r: (S95(r["S3"]["H6@512"]["p"]) + 100 * r["meta"]["H6_iters"]) / S95(r["best"]["S3@512"]["repB"]) if "H6@512" in r["S3"] else None)
    d["rq3_h6_iters"] = med(U, lambda r: r["meta"]["H6_iters"])
    desc[src] = d

qd = {}
for src in ("synth", "real"):
    for g in QG:
        if g["src"] != src:
            continue
        for pl in (3, 10):
            curve = {}
            for r in g["records"]:
                for k, v in r["QAOA"].items():
                    if k.endswith(f"@p{pl}"):
                        curve.setdefault(k.split("@")[0], []).append(v["p"])
            qd[f"{src}_N{g['n']}K{g['K']}_p{pl}"] = {k: float(np.median(v)) for k, v in curve.items()}
desc["qaoa"] = qd
# v2: QAOA best A vs annealing (S1) best A on the SAME instances (N = 8, 12)
match = {}
for src in ("synth", "real"):
    sa_best = {}
    for g in SA:
        if g["src"] == src and g["n"] in (8, 12):
            for r in g["records"]:
                if not r["meta"]["amin_nonpos"]:
                    grid = [(float(k[1:].split("@")[0]), v["p"]) for k, v in r["S1"].items() if k.startswith("r") and k.endswith("@512")]
                    sa_best[(g["n"], g["K"], r["meta"]["cluster"])] = max(grid, key=lambda t: (t[1], -t[0]))[0]
    for pl in (3, 10):
        pairs = []
        for g in QG:
            if g["src"] != src:
                continue
            for r in g["records"]:
                key = (g["n"], g["K"], r["meta"]["cluster"])
                if key in sa_best:
                    grid = [(float(k[1:].split("@")[0]), v["p"]) for k, v in r["QAOA"].items() if k.startswith("r") and k.endswith(f"@p{pl}")]
                    pairs.append((sa_best[key], max(grid, key=lambda t: (t[1], -t[0]))[0]))
        if pairs:
            pa_ = np.array(pairs)
            match[f"{src}_p{pl}"] = dict(n=len(pairs), sa_med=float(np.median(pa_[:, 0])), qaoa_med=float(np.median(pa_[:, 1])),
                                        both_in_1_2=float(np.mean((pa_[:, 0] >= 1) & (pa_[:, 0] <= 2) & (pa_[:, 1] >= 1) & (pa_[:, 1] <= 2))),
                                        qaoa_in_1_2=float(np.mean((pa_[:, 1] >= 1) & (pa_[:, 1] <= 2))))
desc["qaoa_vs_sa_same_instances"] = match
res["descriptive"] = desc
json.dump(res, open(prefix + "_analysis.json", "w"), indent=1, default=float)

# ---- print
for src in ("synthetic", "real"):
    t = res[src]
    print(f"== {src} ({t['n_units']} units, {t['n_clusters']} clusters)")
    print(f"  C1 cost H1xS3: median {t['C1']['median']:.1f} CI [{t['C1']['ci'][0]:.1f}, {t['C1']['ci'][1]:.1f}] -> {t['C1']['pass_']}")
    print(f"  C1p cost H1xS1(tuned): median {t['C1p']['median']:.1f} CI [{t['C1p']['ci'][0]:.1f}, {t['C1p']['ci'][1]:.1f}] -> {t['C1p']['pass_']}  censored {t['censored']}")
    print(f"  C2 feasible-but-poor: feas {t['C2']['feas_median']:.2f} rank {t['C2']['rank_median']:.3f} CI [{t['C2']['rank_ci'][0]:.3f}, {t['C2']['rank_ci'][1]:.3f}] -> {t['C2']['pass_']}")
    print(f"  C3 peak in [1,2]: {t['C3']['prop']:.2f} CI [{t['C3']['ci'][0]:.2f}, {t['C3']['ci'][1]:.2f}] -> {t['C3']['pass_']}")
for src in ("synth", "real"):
    d = desc[src]
    print(f"== {src} locations (A/A_min median [min,max]):", {h: (round(v['median'], 2), round(v['lo'], 2), round(v['hi'], 2)) for h, v in d["location"].items()})
    rd = lambda x, n=2: None if x is None else round(x, n)
    print("   S1 p:", {k: rd(v["p"]) for k, v in d["S1"].items()})
    print("   S3 p:", {k: rd(v["p"]) for k, v in d["S3"].items()})
    print("   S3 rank:", {k: (round(v["rank"], 3) if v["rank"] is not None else None) for k, v in d["S3"].items() if not k.startswith("r")})
    print("   S3 cost:", {k: round(v["cost"], 1) for k, v in d["S3"].items() if v["cost"] is not None})
    print("   S4 p:", {k: rd(v["p"]) for k, v in d["S4"].items()})
    print("   undefined estimator counts:", d["undefined"], " A_min<=0:", d["amin_nonpos"])
    print("   S2:", d["S2"], " S1 best:", d["S1_best_repB"], " S3 best:", d["S3_best_repB"])
    print("   peak by group:", {k: v["median"] for k, v in d["by_group_peak"].items()}, " RQ1b |p(2x)-p(0.5x)|:", d["rq1b_flatness"])
for src in ("synth", "real"):
    d = desc[src]
    print(f"== {src} v2: temperature 2x2:")
    for arm, row in d["temperature_2x2"].items():
        print("   ", arm, {c: {k: (round(x, 3) if isinstance(x, float) else x) for k, x in row[c].items()} for c in ("best", "H1")}, "H1 cost", None if row["H1_cost"] is None else [round(x, 1) for x in row["H1_cost"]])
    print("   second ruler:", json.dumps(d["second_ruler"], default=lambda x: round(x, 3)))
    print("   denominator check:", d["denominator_check"])
    print("   RQ3 H6 total cost (incl. search):", d["rq3_h6_total_cost"], "iters", d["rq3_h6_iters"])
    print("   ngap S3:", {k: round(v, 3) for k, v in d["ngap"]["S3"].items() if v is not None and not k.startswith("r")})
print("QAOA vs SA same instances:", desc["qaoa_vs_sa_same_instances"])
for k, v in qd.items():
    grid = {kk: round(vv, 3) for kk, vv in v.items() if kk.startswith("r")}
    best = max(grid, key=grid.get)
    print(f"QAOA {k}: peak {best} p={grid[best]}  H1={v.get('H1', float('nan')):.3f} H3b={v.get('H3b', float('nan')):.3f} H4={v.get('H4', float('nan')):.3f}")
