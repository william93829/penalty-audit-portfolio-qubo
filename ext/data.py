"""Data layer for the backtest.

Sources (dry run = backup data): NCCU AI QC Lab repo brianwen818/quantum-annealer-in-portfolio-optimization,
commit 12bd062 (MIT; data for academic use). Prices: FinMind TaiwanStockPriceAdj (adjusted close) for 61 stocks.
Universe: monthly holdings of the 0050 ETF (TEJ), from which market cap = amount held / (held / shares outstanding).
Path via env EXT_DATA (default ~/qiqa_data/tw). Raw data is never copied into this repo.
"""
import glob
import os

import numpy as np
import pandas as pd

DATA = os.environ.get("EXT_DATA", os.path.expanduser("~/qiqa_data/tw"))
DATA_COMMIT = "12bd06218069b6298a9e508d8f884ecf47f7e082"
# FinMind free-tier download (ext/download_finmind.py), unzipped; None = backup data only
EXTRA = os.environ.get("EXT_EXTRA", os.path.expanduser("~/qiqa_data/finmind_20261214"))


def load_prices():
    """Adjusted close and traded value (NT$), one column per stock, on the union of trading dates."""
    close, money = {}, {}
    for f in sorted(glob.glob(os.path.join(DATA, "data", "stocks", "*.feather"))):
        d = pd.read_feather(f)
        d["date"] = pd.to_datetime(d["date"])
        d = d.set_index("date")
        code = os.path.basename(f)[:-8]
        close[code] = d["close"].where(d["close"] > 0)
        money[code] = d["Trading_money"]
    return pd.DataFrame(close).sort_index(), pd.DataFrame(money).sort_index()


def _events(extra, code):
    """Value-neutral corporate events of one stock: (date, factor) with factor = reference price / last close,
    from ex-dividend/ex-rights results, capital reductions, and par-value changes / splits."""
    ev = []
    f = os.path.join(extra, f"divres_{code}.csv")
    if os.path.exists(f) and os.path.getsize(f) > 2:
        d = pd.read_csv(f)
        if len(d):
            ev += [(pd.Timestamp(r.date), r.after_price / r.before_price) for r in d.itertuples() if r.before_price > 0]
    f = os.path.join(extra, f"capred_{code}.csv")
    if os.path.exists(f) and os.path.getsize(f) > 2:
        d = pd.read_csv(f)
        if len(d):
            ev += [(pd.Timestamp(r.date), r.PostReductionReferencePrice / r.ClosingPriceonTheLastTradingDay)
                   for r in d.itertuples() if r.ClosingPriceonTheLastTradingDay > 0]
    for name in ("TaiwanStockParValueChange.csv", "TaiwanStockSplitPrice.csv"):
        f = os.path.join(extra, name)
        if os.path.exists(f):
            d = pd.read_csv(f, dtype={"stock_id": str})
            col = "before_close" if "before_close" in d else "before_price"
            aft = "after_ref_close" if "after_ref_close" in d else "after_price"
            d = d[d["stock_id"] == code]
            ev += [(pd.Timestamp(getattr(r, "date")), getattr(r, aft) / getattr(r, col)) for r in d.itertuples()
                   if getattr(r, col) > 0]
    # par-value change and split files overlap: keep one factor per date
    out = {}
    for t, fct in ev:
        out.setdefault(t, fct)
    return sorted(out.items())


def adjust_raw(close, events):
    """Total-return index from raw closes: on the first trading day on or after each event, the previous close is
    multiplied by the event factor before computing the return (dividends reinvested, splits neutral)."""
    close = close.dropna()
    if close.empty:
        return close
    idx = close.index
    fac = pd.Series(1.0, index=idx)
    for t, f in events:
        j = idx.searchsorted(t)
        if 0 < j < len(idx):
            fac.iloc[j] *= f
    r = close / (close.shift(1) * fac) - 1.0
    r.iloc[0] = 0.0
    return (1.0 + r).cumprod() * close.iloc[0]


def load_extra(extra=EXTRA):
    """Adjusted closes and traded value for the stocks downloaded with the Colab notebook."""
    close, money = {}, {}
    for f in sorted(glob.glob(os.path.join(extra, "price_*.csv"))):
        code = os.path.basename(f)[6:-4]
        d = pd.read_csv(f)
        if d.empty:
            continue
        d["date"] = pd.to_datetime(d["date"])
        d = d.set_index("date").sort_index()
        c = d["close"].where(d["close"] > 0)
        close[code] = adjust_raw(c, _events(extra, code))
        money[code] = d["Trading_money"]
    return pd.DataFrame(close), pd.DataFrame(money)


def load_all():
    """Backup prices (FinMind adjusted) plus the downloaded stocks (adjusted here); union of dates."""
    p, m = load_prices()
    if EXTRA and os.path.isdir(EXTRA):
        p2, m2 = load_extra(EXTRA)
        end = min(p.index.max(), p2.index.max())   # common end date of the two sources
        p2 = p2[[c for c in p2.columns if c not in p.columns]]
        p = p.join(p2, how="outer").sort_index().loc[:end]
        m = m.join(m2[p2.columns], how="outer").sort_index().loc[:end]
    return p, m


def limit_series(index):
    """TWSE daily price limit: 7% before 2015-06-01, 10% from then on."""
    return pd.Series(np.where(index < pd.Timestamp("2015-06-01"), 0.07, 0.10), index=index)


def limit_violations(prices, tol=0.005):
    """Boolean frame: daily move beyond the limit (+tol), excluding each stock's first quoted day."""
    r = prices.pct_change(fill_method=None)
    bad = r.abs().gt(limit_series(r.index) + tol, axis=0) & r.notna()
    return bad & ~(prices.notna() & prices.shift(1).isna())


def clean_prices(prices):
    """Rule decided 2026-12-15 in development (before any test-period result): a move beyond the price limit is a
    value-neutral corporate action the adjusted series missed (capital reduction, pre-listing emerging-market
    quote); its return is set to 0. Returns the rebuilt price index and the number of replaced returns."""
    bad = limit_violations(prices)
    r = prices.pct_change(fill_method=None).mask(bad, 0.0)
    out = prices.copy()
    for c in prices.columns:
        s = prices[c]
        first = s.first_valid_index()
        if first is None:
            continue
        rr = r[c].loc[first:].fillna(0.0)
        rr.iloc[0] = 0.0
        idx = (1.0 + rr).cumprod() * s.loc[first]
        out[c] = idx.where(s.loc[first:].notna()).reindex(s.index)
    return out, int(bad.values.sum())


def load_calendar(prices):
    """Trading calendar: FinMind trading dates, restricted to dates on which at least one stock has a price."""
    t = pd.to_datetime(pd.read_feather(os.path.join(DATA, "data", "meta", "trading_dates.feather"))["date"])
    t = t[t.isin(prices.index)]
    return pd.DatetimeIndex(sorted(t))


def load_holdings():
    """0050 monthly holdings -> rows (ym, code, mcap in NT$ thousand). Aggregate rows (non 4-digit codes) dropped."""
    h = pd.read_excel(os.path.join(DATA, "data", "meta", "Holding_0050.xlsx"))
    h = h[h["標的碼"].astype(str).str.fullmatch(r"\d{4}")].copy()
    h["code"] = h["標的碼"].astype(str)
    h["mcap"] = h["投資金額(千元)"] / (h["持股數/流通在外股數%"] / 100.0)
    h["ym"] = pd.PeriodIndex(h["年月"].str.replace("/", "-"), freq="M")
    return h[["ym", "code", "mcap"]].reset_index(drop=True)


FULL_LIST_MIN = 40   # months that list (nearly) all constituents; others list only the top 5 or 10


def holdings_month_for(t, holdings):
    """Latest FULL holdings month (quarter ends; >= FULL_LIST_MIN rows) strictly before the calendar month of t
    (publication lag >= 1 month). Months listing only the top 5 / 10 holdings are not usable for ranking."""
    m = pd.Period(t, freq="M") - 1
    n = holdings.groupby("ym").size()
    full = n.index[(n >= FULL_LIST_MIN) & (n.index <= m)]
    return None if len(full) == 0 else full.max()


def universe(t_idx, cal, prices, holdings, tier, lookback=252, max_missing=0.05):
    """Stocks of market-cap ranks tier=(lo, hi) (1-based, inclusive) at decision date cal[t_idx].

    Ranking uses the 0050 holdings of the month before t. Only stocks with a price history are eligible; a stock is
    dropped if it has more than max_missing missing prices in the lookback or no price on day t.
    Returns (codes, info) with info about coverage (share of ranked market cap that had to be skipped).
    """
    t = cal[t_idx]
    ym = holdings_month_for(t, holdings)
    if ym is None:
        return [], dict(ym=None)
    s = holdings[holdings["ym"] == ym].sort_values("mcap", ascending=False)
    win = cal[t_idx - lookback:t_idx + 1]
    ok, skipped = [], []
    for code in s["code"]:
        if code not in prices.columns:
            skipped.append((code, "no_price"))
            continue
        p = prices.loc[win, code]
        if p.isna().mean() > max_missing or np.isnan(p.iloc[-1]):
            skipped.append((code, "missing"))
            continue
        ok.append(code)
    lo, hi = tier
    pick = ok[lo - 1:hi]
    # coverage diagnostic: of the true top-hi by market cap, how many have usable prices
    true_top = list(s["code"][:hi])
    cov = float(np.mean([c in ok for c in true_top])) if true_top else float("nan")
    return pick, dict(ym=str(ym), n_ranked=len(s), skipped=len(skipped), true_top_coverage=cov)


def placebo_prices(prices, seed):
    """W7 placebo: each stock's daily returns shuffled independently (keeps each stock's return distribution,
    destroys cross-correlation and time structure). Missing days stay missing."""
    rng = np.random.default_rng(seed)
    out = prices.copy()
    for c in prices.columns:
        s = prices[c]
        ok = s.notna()
        if ok.sum() < 3:
            continue
        r = (s[ok] / s[ok].shift(1) - 1.0).iloc[1:].to_numpy()
        r = rng.permutation(r)
        v = np.concatenate([[s[ok].iloc[0]], s[ok].iloc[0] * np.cumprod(1.0 + r)])
        out.loc[ok[ok].index, c] = v
    return out
