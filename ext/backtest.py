"""Rolling backtest engine: decide at the close of t, trade at the close of t+1, hold (weights drift) until the
next trade. Taiwan costs: 0.1425% commission on buys and sells, 0.3% securities transaction tax on sells."""
import numpy as np
import pandas as pd

FEE = 0.001425
TAX = 0.003


def trade_cost(w_old, w_new):
    """Cost as a fraction of portfolio value. w_old / w_new: dict code -> weight (cash = 1 - sum)."""
    codes = set(w_old) | set(w_new)
    buys = sum(max(w_new.get(c, 0.0) - w_old.get(c, 0.0), 0.0) for c in codes)
    sells = sum(max(w_old.get(c, 0.0) - w_new.get(c, 0.0), 0.0) for c in codes)
    return buys * FEE + sells * (FEE + TAX), 0.5 * (buys + sells)


def simulate(cal, prices, trades, end_idx):
    """trades: list of (exec_idx, {code: weight}) in time order. Returns daily gross and net returns (Series on cal
    dates after the first trade) and the per-trade turnover list."""
    P = prices.ffill()
    gross, net, turns = [], [], []
    w = {}            # current (drifted) weights
    for k, (e, target) in enumerate(trades):
        stop = trades[k + 1][0] if k + 1 < len(trades) else end_idx
        cost, turn = trade_cost(w, target)
        turns.append(turn)
        w = dict(target)
        for i in range(e + 1, stop + 1):
            d0, d1 = cal[i - 1], cal[i]
            r = {c: P.at[d1, c] / P.at[d0, c] - 1.0 for c in w}
            r = {c: (0.0 if not np.isfinite(v) else v) for c, v in r.items()}
            rp = sum(w[c] * r[c] for c in w)
            g = rp
            n = (1.0 - cost) * (1.0 + rp) - 1.0 if i == e + 1 else rp
            cost = 0.0 if i == e + 1 else cost
            gross.append((d1, g))
            net.append((d1, n))
            tot = 1.0 + rp
            w = {c: w[c] * (1.0 + r[c]) / tot for c in w}
    g = pd.Series(dict(gross))
    n = pd.Series(dict(net))
    return g, n, turns


def metrics(r, turns=None, hhi=None):
    r = np.asarray(r, float)
    if len(r) < 2:
        return {}
    eq = np.cumprod(1.0 + r)
    yrs = len(r) / 252.0
    ann = eq[-1] ** (1.0 / yrs) - 1.0
    vol = r.std(ddof=1) * np.sqrt(252.0)
    mdd = float(np.min(eq / np.maximum.accumulate(eq) - 1.0))
    out = dict(ann_return=float(ann), ann_vol=float(vol), sharpe=float(r.mean() * 252.0 / vol) if vol > 0 else None,
               mdd=mdd, calmar=float(ann / abs(mdd)) if mdd < 0 else None, days=len(r))
    if turns is not None:
        out["turnover_mean"] = float(np.mean(turns[1:])) if len(turns) > 1 else None   # first trade = build-up
    if hhi is not None:
        out["hhi_mean"] = float(np.mean(hhi))
    return out
