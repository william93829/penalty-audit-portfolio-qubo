"""Summaries of the best-of-k analysis: medians and IQR over units of E_rank(k), E_ngap(k); Monte Carlo check."""
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "results", "b2_bestofk.json")))
assert d["gate"]["mismatches"] == 0
out = {"gate": d["gate"], "by_src": {}, "mc_max_abs_diff": 0.0, "excluded_amin_nonpos": {}}
for src in ("synth", "real"):
    units = [u for g in d["groups"] if g["src"] == src for u in g["units"]]
    keep = [u for u in units if u["amin"] > 0]
    out["excluded_amin_nonpos"][src] = len(units) - len(keep)
    res = {}
    for nm in d["settings"]:
        row = {}
        for k in d["ks"]:
            er = [u["settings"][nm][f"k{k}"]["E_rank"] for u in keep if nm in u["settings"] and u["settings"][nm][f"k{k}"]["E_rank"] is not None]
            eg = [u["settings"][nm][f"k{k}"]["E_ngap"] for u in keep if nm in u["settings"] and u["settings"][nm][f"k{k}"]["E_ngap"] is not None]
            pn = [u["settings"][nm][f"k{k}"]["P_none"] for u in keep if nm in u["settings"]]
            for u in keep:
                if nm in u["settings"]:
                    s = u["settings"][nm][f"k{k}"]
                    if s["E_rank"] is not None and s["mc_rank"] is not None:
                        out["mc_max_abs_diff"] = max(out["mc_max_abs_diff"], abs(s["E_rank"] - s["mc_rank"]))
            q = lambda a: [float(np.percentile(a, 25)), float(np.median(a)), float(np.percentile(a, 75))] if a else None
            row[f"k{k}"] = dict(n=len(er), rank_q=q(er), ngap_q=q(eg), P_none_max=float(max(pn)) if pn else None)
        med1 = [u["settings"][nm]["summary"].get("rank_med") for u in keep if nm in u["settings"] and u["settings"][nm]["summary"].get("rank_med") is not None]
        row["single_rank_median_of_unit_medians"] = float(np.median(med1)) if med1 else None
        row["A_over_amin_median"] = float(np.median([u["settings"][nm]["A_over_amin"] for u in keep if nm in u["settings"]]))
        res[nm] = row
    out["by_src"][src] = res
def cls(v):
    return "a" if v >= 0.10 else ("b" if v > 0.01 else "c")
h1 = {s: out["by_src"][s]["H1"]["k200"]["rank_q"][1] for s in ("synth", "real")}
out["outcome_H1_k200"] = dict(values=h1, classes={s: cls(v) for s, v in h1.items()},
                              decision=max((cls(v) for v in h1.values()), key=lambda c: "abc".index(c)))
json.dump(out, open(os.path.join(HERE, "results", "b2_summary.json"), "w"), indent=1)
for src in ("synth", "real"):
    print("==", src, "excluded", out["excluded_amin_nonpos"][src])
    for nm, row in out["by_src"][src].items():
        print(f"{nm:6s} A/Amin={row['A_over_amin_median']:8.2f} single_med={row['single_rank_median_of_unit_medians']}",
              " | ".join(f"k{k}: rank {row[f'k{k}']['rank_q'][1]:.4f} ngap {row[f'k{k}']['ngap_q'][1]:.3f} Pnone {row[f'k{k}']['P_none_max']:.2g}" for k in d["ks"] if row[f'k{k}']['rank_q']))
print("MC max abs diff", out["mc_max_abs_diff"])
print("outcome", out["outcome_H1_k200"])
