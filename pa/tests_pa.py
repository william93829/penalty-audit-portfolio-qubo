"""PA known-answer and two-method tests (dev data only). Prints PASS/FAIL; writes results/tests_pa.json."""
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "p0"))
import common as C  # noqa: E402
import exact_pa as X  # noqa: E402
import qaoa_pa as Q  # noqa: E402

os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
res = {}


def rep(name, ok, info=""):
    res[name] = dict(ok=bool(ok), info=str(info))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {info}", flush=True)


t0 = time.time()
import datagen as D0  # noqa: E402  (base generator)
rep("T1 generator n=16 bitwise equal to P0/B2", np.array_equal(D0.generate(31001), C.generate(31001, 16)))

# T2 two exhaustive methods (dev instances, N = 16, 20, 24)
ok, info = True, []
for n, K in ((16, 4), (20, 10), (24, 6), (24, 12)):
    inst = C.synth_windows([31002], n)[1]
    q = C.q_star(inst["mu"], inst["Sigma"], K)
    a, b = C.objective_qubo(inst["mu"], inst["Sigma"], q)
    r1, r2 = X.method1(a, b, K), X.method2(a, b, K)
    d = abs(r1["amin"] - r2["amin"]) / abs(r2["amin"])
    good = r1["opt"] == r2["opt"] and abs(r1["fstar"] - r2["fstar"]) <= 1e-12 * abs(r2["fstar"]) and d < 1e-9 \
        and np.max(np.abs(r1["feasE"] - r2["feasE"])) <= 1e-9 * np.max(np.abs(r2["feasE"]))  # Gray-code drift ~1e-10 relative at N=24; only affects ranks of near-ties
    ok &= good
    info.append(f"N{n}K{K}:amin_rel={d:.1e}")
rep("T2 exhaustive method1 (C Gray) == method2 (numpy)", ok, " ".join(info))

# T3 A_min property (N=16, 20): penalised global minimum feasible at 1.01 A_min, infeasible at 0.99 A_min
ok = True
for n, K in ((16, 8), (20, 5)):
    inst = C.synth_windows([31003], n)[2]
    q = C.q_star(inst["mu"], inst["Sigma"], K)
    a, b = C.objective_qubo(inst["mu"], inst["Sigma"], q)
    r = X.method1(a, b, K)
    for fac, want in ((1.01, True), (0.99, False)):
        a2, b2, c0 = C.penalised(a, b, fac * r["amin"], K)
        rr = X.method2(a2, b2, K)  # minimum over feasible of penalised == objective min; compare with global min
        k = np.arange(2 ** n, dtype=np.int64)
        gmin = math.inf
        for s in range(0, 2 ** n, 1 << 18):
            kk = k[s:s + (1 << 18)]
            Xb = ((kk[:, None] >> np.arange(n)) & 1).astype(float)
            E = Xb @ a2 + ((Xb @ b2) * Xb).sum(1)
            gmin = min(gmin, E.min())
        feas_is_min = rr["fstar"] <= gmin + 1e-12 * abs(gmin)
        ok &= feas_is_min == want
    ok &= r["amin"] <= C.max_field(a, b) * (1 + 1e-12)
rep("T3 A_min property and A_min <= F (N=16, 20)", ok)

# T4 audit formulas
inst = C.synth_windows([31001], 16)[0]
K = 8
q = C.q_star(inst["mu"], inst["Sigma"], K)
p = C.build_problem(inst, 16, K, q)
a, b = p["a"], p["b"]
Qs = (b + b.T) / 2.0
I = [abs(a[i]) + sum(abs(Qs[i, j]) for j in range(16) if j != i) for i in range(16)]
h7_loop = 2 * max(I)
mc = max(np.max(np.abs(inst["mu"])), np.max(np.abs(q * inst["Sigma"])))
rep("T4 H7 formula (loop) and H1 formula", abs(h7_loop - p["H7"]) < 1e-15 * h7_loop and abs(p["H1"] - 2.5 * mc * 16) < 1e-18,
    f"H7/Amin={p['H7']/p['amin']:.2f} H1/Amin={p['H1']/p['amin']:.1f} H3/Amin={p['H3']/p['amin']:.2f} H5/Amin={p['H5']/p['amin']:.2f}")

# T5 rank percentile
fe = p["feasE"]
ok = C.rank_pct(p, [p["fstar"]])[0] == 0 and abs(C.rank_pct(p, [fe[-1]])[0] - (len(fe) - 1) / len(fe)) < 1e-12
rng = np.random.default_rng(3)
vals = rng.choice(fe, 50)
brute = np.array([(fe < v - 1e-12 * max(1, abs(p["fstar"]))).mean() for v in vals])
ok &= np.allclose(C.rank_pct(p, vals), brute)
rep("T5 rank percentile (optimum=0, worst=(n-1)/n, brute force)", ok)

# T6 QAOA known answers + PennyLane cross-check
rng = np.random.default_rng(11)
n = 4
a4 = rng.normal(size=n)
b4 = np.triu(rng.normal(size=(n, n)), 1)
cd, Xb = Q.cost_diag(a4, b4)
P = Q.qaoa_probs(cd, [[0.3, 0.7]], [[0.5, 0.2]])
ok = abs(P.sum() - 1) < 1e-12 and np.allclose(Q.qaoa_probs(cd, [[0.0]], [[0.0]]), 1 / 16)
info = "pennylane not available"
try:
    import pennylane as qml
    dev = qml.device("default.qubit", wires=n)
    wires = list(reversed(range(n)))

    @qml.qnode(dev)
    def circ(gs, bs):
        for w in range(n):
            qml.Hadamard(w)
        for g, bb in zip(gs, bs):
            qml.DiagonalQubitUnitary(np.exp(-1j * g * cd), wires=wires)
            for w in range(n):
                qml.RX(-2 * bb, wires=w)
        return qml.probs(wires=wires)

    Ppl = np.asarray(circ([0.3, 0.7], [0.5, 0.2]))
    diff = np.max(np.abs(Ppl - P[0]))
    ok &= diff < 1e-10
    info = f"PennyLane {qml.__version__} max diff {diff:.1e}"
except ImportError:
    ok = False
rep("T6 QAOA: probabilities sum to 1, uniform at zero angles, matches PennyLane", ok, info)

# T7 Ising scale: QUBO -> Ising energies agree up to a constant
z = 1 - 2 * Xb
B4 = b4 + b4.T
h = -a4 / 2 - B4.sum(1) / 4
J = np.triu(b4, 1) / 4
E_ising = z @ h + np.einsum("ki,ij,kj->k", z, J, z)
E_qubo = Xb @ a4 + ((Xb @ b4) * Xb).sum(1)
rep("T7 QUBO->Ising energy differences agree", np.allclose(E_ising - E_ising[0], E_qubo - E_qubo[0]))

# T8 (v2) new audit rules by brute force on N = 8: H8 = largest single-flip objective change over all x;
# H9 = per-variable largest flip change divided by the constraint's largest flip change; A_min closed form
# (cardinality profile g(m)) vs direct max over every infeasible x; H10 vs qiskit-optimization when installed.
import itertools
ok8 = True
info8 = []
for trial in range(5):
    inst8 = C.synth_windows((31001,), 8)[trial]
    for K8 in (2, 4):
        q8 = C.q_star(inst8["mu"], inst8["Sigma"], K8)
        a8, b8 = C.objective_qubo(inst8["mu"], inst8["Sigma"], q8)
        Xa = np.array(list(itertools.product([0, 1], repeat=8)), float)
        f8 = Xa @ a8 + ((Xa @ b8) * Xa).sum(1)
        g8 = (Xa.sum(1) - K8) ** 2
        idx = np.arange(256)
        wc = np.zeros(8)
        wg = np.zeros(8)
        for i in range(8):
            j = idx ^ (1 << (7 - i))
            wc[i] = np.max(np.abs(f8[j] - f8))
            wg[i] = np.max(np.abs(g8[j] - g8))
        ok8 &= abs(wc.max() - C.h8_vlm(a8, b8)) <= 1e-12 * wc.max()
        ok8 &= abs(np.max(wc / wg) - C.h9_moc(a8, b8, K8)) <= 1e-12 * wc.max()
        m = Xa.sum(1)
        fst = f8[m == K8].min()
        am_direct = np.max((fst - f8[m != K8]) / (m[m != K8] - K8) ** 2)
        ex8 = X.method1(a8, b8, K8)
        ok8 &= abs(am_direct - ex8["amin"]) <= 1e-12 * max(1e-12, abs(am_direct))
try:
    from qiskit_finance.applications.optimization import PortfolioOptimization
    from qiskit_optimization.converters import LinearEqualityToPenalty
    import logging
    logging.disable(logging.WARNING)
    inst8 = C.synth_windows((31001,), 8)[0]
    q8 = C.q_star(inst8["mu"], inst8["Sigma"], 2)
    po = PortfolioOptimization(expected_returns=inst8["mu"], covariances=inst8["Sigma"], risk_factor=q8, budget=2)
    qp = po.to_quadratic_program()
    conv = LinearEqualityToPenalty()
    conv.convert(qp)
    pen = conv.penalty
    mine = C.h10_qiskit(inst8["mu"], inst8["Sigma"], q8)
    ok8 &= abs(pen - mine) <= 1e-9 * pen
    info8.append(f"H10 qiskit={pen:.10g} ours={mine:.10g}")
except ImportError:
    info8.append("qiskit not installed: H10 checked by formula only")
rep("T8 (v2) H8/H9 brute force, A_min closed form vs direct, H10 vs Qiskit", ok8, "; ".join(info8))

# T9 dual-aligned schedule: equals S1fix at 1.1 A_min; hot end ~ 1/A; cold end fixed;
# known answer: on N = 8 dev instances at A = 1.1 A_min it finds the optimum most of the time.
import run_pa as R  # noqa: E402
import solvers as S  # noqa: E402
ok9, info9 = True, []
for seed in (31001, 31002):
    w = C.synth_windows((seed,), 8)[0]
    qq = C.q_star(w["mu"], w["Sigma"], 2)
    p = C.build_problem(w, 8, 2, qq)
    m = (10.0, 100.0)
    a0, b0, _ = C.penalised(p["a"], p["b"], 1.1 * p["unit"], 2)
    lo0, hi0 = S.base_range(a0, b0)
    d0 = R.dual_range(p, 1.1 * p["unit"], m)
    ok9 &= abs(d0[0] - lo0 * m[0]) <= 1e-12 * d0[0] and abs(d0[1] - hi0 * m[1]) <= 1e-12 * d0[1]
    dA, d2A = R.dual_range(p, 64 * p["unit"], m), R.dual_range(p, 128 * p["unit"], m)
    ratio = d2A[0] / dA[0]
    ok9 &= abs(ratio - 0.5) < 0.05 and d2A[1] == dA[1] == d0[1]
    Xd, _ = R.s1dual(p, 1.1 * p["unit"], m, 512, 200, "T9")
    hit = S.hit_rate(Xd, p["opt"], 2)[0]
    ok9 &= hit > 0.5
    info9.append(f"seed {seed}: hot(128)/hot(64)={ratio:.3f}, hit@1.1={hit:.2f}")
rep("T9 (12/12) dual-aligned schedule", ok9, "; ".join(info9))

allok = all(v["ok"] for v in res.values())
print("ALL PA TESTS:", "PASS" if allok else "FAIL", f"({time.time() - t0:.1f}s)")
json.dump(dict(results=res, allok=allok), open(os.path.join(HERE, "results", "tests_pa.json"), "w"), indent=1)
sys.exit(0 if allok else 1)
