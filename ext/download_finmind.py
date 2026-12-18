"""Download the FinMind data that the backtest needs and that the backup data set lacks.

The backup data (NCCU AI QC Lab repository, pinned commit, see README) covers 61 stocks. The backtest also needs the
58 other historical members of the 0050 ETF and the corporate-action records of all 119 members. FinMind's data may
not be redistributed, so this script downloads them from the FinMind API (free tier, no account needed).

Usage:  python3 ext/download_finmind.py [OUT_DIR]          (default ~/qiqa_data/finmind_20261214)
About 240 requests; the anonymous limit is 300 per hour, so the script waits when it hits the limit.
END is fixed at the date of the paper's download (2026-12-14); FinMind may still revise past records, so a new
download can differ slightly from the one used in the paper.
"""
import datetime as dt
import json
import os
import sys
import time

import pandas as pd
import requests

TOKEN = os.environ.get("FINMIND_TOKEN", "")  # optional: a free FinMind token raises the limit to 600 per hour
START, END = "2003-01-01", "2026-12-14"
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/qiqa_data/finmind_20261214")
URL = "https://api.finmindtrade.com/api/v4/data"
HEAD = {"Authorization": f"Bearer {TOKEN}"} if TOKEN else {}

# 58 historical 0050 members without prices in the backup data (derived by ext/data.py from the 0050 holdings)
MISSING = ['1102', '1326', '1402', '1476', '1590', '1605', '1722', '1802', '2105', '2201', '2204', '2227', '2311',
           '2323', '2324', '2325', '2337', '2347', '2349', '2352', '2353', '2354', '2356', '2371', '2377', '2388',
           '2401', '2409', '2448', '2474', '2475', '2492', '2498', '2610', '2618', '2633', '2801', '2823', '2888',
           '3009', '3012', '3443', '3474', '3481', '3673', '3697', '4958', '5854', '6004', '6116', '6239', '6415',
           '6770', '8046', '8078', '8454', '9904', '9910']
# all 119 historical members (capital-reduction records are downloaded for each)
ALL = ['1101', '1102', '1216', '1301', '1303', '1326', '1402', '1476', '1590', '1605', '1722', '1802', '2002', '2059',
       '2105', '2201', '2204', '2207', '2227', '2301', '2303', '2308', '2311', '2317', '2323', '2324', '2325', '2327',
       '2330', '2337', '2344', '2345', '2347', '2349', '2352', '2353', '2354', '2356', '2357', '2360', '2368', '2371',
       '2377', '2379', '2382', '2383', '2388', '2395', '2401', '2408', '2409', '2412', '2448', '2449', '2454', '2474',
       '2475', '2492', '2498', '2603', '2609', '2610', '2615', '2618', '2633', '2801', '2823', '2880', '2881', '2882',
       '2883', '2884', '2885', '2886', '2887', '2888', '2890', '2891', '2892', '2912', '3008', '3009', '3012', '3017',
       '3034', '3037', '3045', '3231', '3443', '3474', '3481', '3653', '3661', '3665', '3673', '3697', '3711', '4904',
       '4938', '4958', '5854', '5871', '5876', '5880', '6004', '6116', '6239', '6415', '6446', '6505', '6669', '6770',
       '6919', '7769', '8046', '8078', '8454', '9904', '9910']
LOG = []


def get(dataset, data_id=None):
    params = {"dataset": dataset, "start_date": START, "end_date": END}
    if data_id:
        params["data_id"] = data_id
    for _ in range(8):
        try:
            r = requests.get(URL, params=params, headers=HEAD, timeout=60)
        except requests.RequestException as e:
            print("  network error, retrying in 5 s:", e)
            time.sleep(5)
            continue
        LOG.append(dict(dataset=dataset, data_id=data_id, status=r.status_code, t=time.time()))
        if r.status_code == 200:
            return pd.DataFrame(r.json().get("data", []))
        if r.status_code == 402:  # hourly limit reached
            print("  hourly limit reached, waiting 10 minutes")
            time.sleep(600)
            continue
        print(f"  {dataset} {data_id}: HTTP {r.status_code} {r.text[:200]} (skipped)")
        return None
    return None


def save(df, name):
    if df is None:
        return "error"
    df.to_csv(os.path.join(OUT, name), index=False)
    return len(df)


def main():
    os.makedirs(OUT, exist_ok=True)
    summary = {}
    for ds in ["TaiwanStockInfo", "TaiwanStockDelisting", "TaiwanStockParValueChange", "TaiwanStockSplitPrice"]:
        summary[ds] = save(get(ds), f"{ds}.csv")
        print(ds, summary[ds])
    for i, c in enumerate(MISSING, 1):
        a = save(get("TaiwanStockPrice", c), f"price_{c}.csv")
        b = save(get("TaiwanStockDividendResult", c), f"divres_{c}.csv")
        summary[c] = dict(price=a, divres=b)
        print(f"[{i}/{len(MISSING)}] {c}: {a} price rows, {b} dividend rows")
    for i, c in enumerate(ALL, 1):
        summary.setdefault(c, {})["capred"] = save(get("TaiwanStockCapitalReductionReferencePrice", c), f"capred_{c}.csv")
    empty = [c for c in MISSING if summary[c]["price"] in (0, "error")]
    errors = [x for x in LOG if x["status"] != 200]
    print("stocks without prices:", empty or "none", "| non-200 responses:", len(errors))
    manifest = dict(start=START, end=END, created=dt.datetime.now().isoformat(), token_used=bool(TOKEN),
                    n_requests=len(LOG), n_errors=len(errors), empty_price=empty, summary=summary)
    with open(os.path.join(OUT, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)


if __name__ == "__main__":
    main()
