#!/usr/bin/env bash
# Rerun every experiment reported in the paper, then compare the new results with the ones committed in this repository.
# Usage (from the repository root, inside the Python environment):  bash reproduce/reproduce_all.sh
# Skip parts with SKIP, e.g.  SKIP="ext" bash reproduce/reproduce_all.sh   (parts: tests main v2 ext)
# The backtest (part "ext") needs the FinMind download first: python3 ext/download_finmind.py
set -euo pipefail
ROOT=$(git rev-parse --show-toplevel); cd "$ROOT"
OUT="$ROOT/reproduce/out"; mkdir -p "$OUT"
DATA="${DATA:-$HOME/qiqa_data}"
export PA_REAL_REPO="$DATA/tw" EXT_DATA="$DATA/tw" EXT_EXTRA="${EXT_EXTRA:-$DATA/finmind_20261214}"
SKIP="${SKIP:-}"
log(){ echo "[$(date '+%F %T')] $*" | tee -a "$OUT/steps.log"; }
skip(){ [[ " $SKIP " == *" $1 "* ]]; }
timed(){  # timed <name> <command...>: log, time, keep output; stop the whole run on failure
  local name=$1; shift; local t0; t0=$(date +%s); log "start $name: $*"
  set +e +o pipefail; "$@" 2>&1 | tee "$OUT/$name.log"; local rc=${PIPESTATUS[0]}; set -e -o pipefail
  local dt=$(( $(date +%s) - t0 )); log "end $name rc=$rc ${dt}s"; echo "$name $dt" >> "$OUT/timings.txt"
  [ "$rc" -eq 0 ] || { log "FAILED: $name (see reproduce/out/$name.log)"; exit "$rc"; }
}

# 0. the machine
python3 reproduce/env_record.py > "$OUT/env.json"; log "env recorded"

# 1. Taiwan price data: NCCU AI QC Lab repository at a pinned commit (cloned, not redistributed here)
if [ ! -d "$PA_REAL_REPO/.git" ]; then
  git clone https://github.com/brianwen818/quantum-annealer-in-portfolio-optimization "$PA_REAL_REPO"
fi
git -C "$PA_REAL_REPO" checkout -q 12bd06218069b6298a9e508d8f884ecf47f7e082

# 2. C kernels (p0/libsa.so is built on first import)
(cd pa && gcc -O3 -march=native -shared -fPIC -o libenum.so enum.c -lm)
rm -f p0/libsa.so

# 3. known-answer tests (must all PASS)
skip tests || timed tests_pa python3 pa/tests_pa.py

# 4. main test run: all solvers, penalty settings and test instances
if ! skip main; then
  timed run_test env PA_ALLOW_TEST=1 python3 pa/run_pa.py test all
  (cd pa && timed analyze python3 analyze_pa.py results/test_all.json)
  (cd pa && timed verify env PA_ALLOW_TEST=1 python3 verify_test.py results/test_all.json results/test_all_analysis.json)
  (cd pa && timed figs python3 make_figs_pa.py results/test_all_analysis.json results/figs_test)
fi

# 5. descriptive analyses (best of reads, random baseline, N = 10 instances)
if ! skip v2; then
  timed b2_bestofk env PA_ALLOW_TEST=1 python3 v2/b2_bestofk.py
  timed b2_analyze python3 v2/b2_analyze.py
  timed random_baseline python3 v2/random_baseline.py
  timed c1prime python3 v2/c1prime.py
fi

# 6. backtest on Taiwan stocks
if ! skip ext; then
  [ -d "$EXT_EXTRA" ] || { log "FinMind data not found in $EXT_EXTRA; run: python3 ext/download_finmind.py"; exit 1; }
  (cd ext && timed ext_checks python3 -W ignore checks.py)
  timed ext_test env EXT_ALLOW_TEST=1 python3 ext/run_main.py test
  timed ext_analyze python3 ext/analyze_main.py
  (cd v2/b1 && timed b1_stats python3 b1_stats.py "$ROOT/ext/results/test_main.json" "$ROOT/ext/results/analysis_main.json")
  (cd v2/b1 && timed b1_backtest env EXT_ALLOW_TEST=1 python3 b1_backtest.py "$ROOT/ext" "$ROOT/ext/results/test_main.json" b1_backtest.json)
  (cd v2 && timed c2_units python3 c2_units.py "$ROOT/ext/results/test_main.json" b1/b1_stats.json)
fi

# 7. compare with the results committed in this repository
python3 reproduce/compare.py HEAD | tee "$OUT/REPORT.md"
log "done; read reproduce/out/REPORT.md"
