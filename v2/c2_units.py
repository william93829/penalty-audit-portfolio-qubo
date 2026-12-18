"""Express costs in financial / compute units (descriptive).
(a) Extra trading cost of H1 vs good A in the extension backtest, two ways: from the turnover difference with the
    Taiwan cost schedule, and directly from the stored gross-minus-net daily series.
(b) Wall-clock time of neal (0.6.0, L = 512) per read on this machine, times the registered sample-count ratio.
Usage: python3 c2_units.py <test_main.json> <b1_stats.json>
"""
import json, sys, time
import numpy as np

D = json.load(open(sys.argv[1])); S = json.load(open(sys.argv[2]))
FEE, TAX = 0.001425, 0.003
per_trade_rate = 2 * FEE + TAX               # cost per unit of one-way turnover when buys = sells
rebal_per_year = 252 / 63
tdiff = S["turnover_diff"]
a1 = tdiff * per_trade_rate * rebal_per_year
drag = {}
for nm in ("G@200", "P1@200", "EW", "MV"):
    v = []
    for bt in D:
        for k, s in D[bt]["bt"].items():
            if k.split("|")[0] == nm:
                v.append((np.mean(s["gross"]) - np.mean(s["net"])) * 252)
    drag[nm] = float(np.mean(v))
a2 = drag["P1@200"] - drag["G@200"]

import neal
rng = np.random.default_rng(0)
n = 24
Q = {(i, j): float(rng.normal()) for i in range(n) for j in range(i, n)}
s = neal.SimulatedAnnealingSampler()
s.sample_qubo(Q, num_reads=10, num_sweeps=512)
t = time.time(); s.sample_qubo(Q, num_reads=1000, num_sweeps=512, seed=1); sec_per_read = (time.time() - t) / 1000
hit_best = 0.29                                    # registered: neal default median hit rate at the best grid A (synthetic)
s95_best = np.log(0.05) / np.log(1 - hit_best)
out = dict(turnover_diff=tdiff, annual_cost_from_turnover=a1, cost_drag=drag, annual_cost_from_series=a2,
           neal_sec_per_read_N24_L512=sec_per_read, S95_best_reads=float(s95_best),
           S95_H1_reads_lower_bound=float(130 * s95_best), seconds_best=float(s95_best * sec_per_read),
           seconds_H1_lower_bound=float(130 * s95_best * sec_per_read))
print(json.dumps(out, indent=1))
json.dump(out, open("c2_units.json", "w"), indent=1)
