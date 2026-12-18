import sys, time, numpy as np
sys.path.insert(0, "../p0")
import exact as E0, exact_pa as X
qs, probs = E0.build_problems()
bad = 0
for p in probs:
    r1 = X.method1(p["a"], p["b"], p["K"]); r2 = X.method2(p["a"], p["b"], p["K"])
    for r in (r1, r2):
        if r["opt"] != p["opt"] or abs(r["amin"] - p["amin"]) > 1e-9 * abs(p["amin"]) or abs(r["fstar"] - p["fstar"]) > 1e-12 * abs(p["fstar"]):
            bad += 1
print("N=16 regression vs P0 exact (30 problems x 2 methods): mismatches =", bad)
rng = np.random.default_rng(1); n = 24
S = np.cov(rng.normal(0, .01, (120, n)), rowvar=False); mu = rng.normal(3e-4, 3e-4, n)
a = 2.0 * np.diag(S) - mu; b = np.triu(4.0 * S, 1)
t = time.time(); r1 = X.method1(a, b, 12); t1 = time.time() - t
t = time.time(); r2 = X.method2(a, b, 12); t2 = time.time() - t
print(f"N=24 toy: method1 {t1:.1f}s method2 {t2:.1f}s  opt equal={r1['opt']==r2['opt']}  amin rel diff={abs(r1['amin']-r2['amin'])/abs(r2['amin']):.1e}  feasE max diff={np.max(np.abs(r1['feasE']-r2['feasE'])):.1e}")
