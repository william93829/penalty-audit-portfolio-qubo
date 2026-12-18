"""Compare a rerun with the results committed in this repository.

Usage: python3 reproduce/compare.py [<commit>]      (default HEAD)
Committed results are read with `git show <commit>:<path>`; the rerun's results are the files in the working tree.
Timing and machine fields are ignored. Numbers are compared exactly; "tiny" means a relative difference <= 1e-9.
The report says whether every result is identical, whether every test decision is the same, and lists the first
differences per file. The C kernels are compiled with -march=native, and simulated bifurcation uses PyTorch, so
results on another CPU or another torch version can differ slightly in the simulated-bifurcation values.
"""
import json
import math
import os
import re
import subprocess
import sys

ROOT = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True).stdout.strip()
REF = sys.argv[1] if len(sys.argv) > 1 else "HEAD"
IGNORE = re.compile(r"(^t_|elapsed|seconds|^time|wall|sec_per|_sec|^date|^source$|machine|host|platform|log$)", re.I)


def git_json(ref, path):
    r = subprocess.run(["git", "show", f"{ref}:{path}"], cwd=ROOT, capture_output=True)
    if r.returncode != 0:
        return None
    return json.loads(r.stdout)


def load(path):
    p = path if os.path.isabs(path) else os.path.join(ROOT, path)
    return json.load(open(p)) if os.path.exists(p) else None


def walk(a, b, path, out):
    """Collect differences between two JSON trees; numbers compared exactly, tiny = relative <= 1e-9."""
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if IGNORE.search(str(k)):
                continue
            if k not in a or k not in b:
                out.append((f"{path}/{k}", "missing", a.get(k, "<absent>"), b.get(k, "<absent>")))
            else:
                walk(a[k], b[k], f"{path}/{k}", out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append((path, "length", len(a), len(b)))
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{path}[{i}]", out)
    elif isinstance(a, bool) or isinstance(b, bool) or not (isinstance(a, (int, float)) and isinstance(b, (int, float))):
        if a != b:
            out.append((path, "value", a, b))
    else:
        if a == b or (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b)):
            return
        rel = abs(a - b) / max(abs(a), abs(b), 1e-300)
        out.append((path, "tiny" if rel <= 1e-9 else "number", a, b))


def canon(d):
    """Put the main test run in a fixed order before comparing: groups by (kind, src, n, K), records by instance.
    Pool scheduling can store groups of the same size in a different order (seen on the author's PC for N = 12),
    which a positional comparison would report as thousands of differences."""
    if not (isinstance(d, dict) and isinstance(d.get("groups"), list)):
        return d
    d = dict(d)
    gs = []
    for g in d["groups"]:
        g = dict(g)
        if isinstance(g.get("records"), list):
            g["records"] = sorted(g["records"], key=lambda r: str(r.get("meta", {}).get("cluster")))
        gs.append(g)
    d["groups"] = sorted(gs, key=lambda g: (str(g.get("kind")), str(g.get("src")), g.get("n", 0), g.get("K", 0)))
    return d


FILES = [  # (label, new path, committed path)
    ("known-answer tests", "pa/results/tests_pa.json", "pa/results/tests_pa.json"),
    ("main test run (every record)", "pa/results/test_all.json", "pa/results/test_all.json"),
    ("analysis (C1-C3, tables, figures)", "pa/results/test_all_analysis.json", "pa/results/test_all_analysis.json"),
    ("independent verification", "pa/results/test_verify.json", "pa/results/test_verify.json"),
    ("best of reads", "v2/results/b2_bestofk.json", "v2/results/b2_bestofk.json"),
    ("best of reads summary", "v2/results/b2_summary.json", "v2/results/b2_summary.json"),
    ("random baseline", "v2/results/random_baseline.json", "v2/results/random_baseline.json"),
    ("N = 10 instances", "v2/results/c1prime.json", "v2/results/c1prime.json"),
    ("backtest statistics", "v2/b1/b1_stats.json", "v2/b1/b1_stats.json"),
    ("backtest accounting", "v2/b1/b1_backtest.json", "v2/b1/b1_backtest.json"),
    ("backtest costs", "v2/c2_units.json", "v2/c2_units.json"),
]


def decisions(an, ver, b2s, ext_an):
    d = {}
    if an:
        for k in ("C1", "C1p", "C2", "C3"):
            d[f"synthetic {k} pass"] = an["synthetic"][k]["pass_"]
        for k in ("C1", "C1p", "C2", "C3"):  # Taiwan: same thresholds, reported as consistent / inconsistent
            if k in an.get("real", {}):
                d[f"Taiwan {k} consistent"] = an["real"][k]["pass_"]
    if ver:
        d["verification: exact values ok"] = ver["exact"]["ok"]
        for k, v in ver["stats"].get("agreement", {}).items():
            d[f"verification: {k} pass flag same"] = v.get("pass_same")
    if b2s:
        d["best-of-reads reproduction gate mismatches"] = b2s["gate"]["mismatches"]
    if ext_an:
        d["backtest statistics reproduce the backtest analysis"] = ext_an.get("pass_rule")
    return d


def main():
    lines = [f"# Reproduction report\n\nCommitted results: `{REF}`. New results: this working tree.\n"]
    env = load("reproduce/out/env.json")
    if env:
        lines.append(f"Machine: {env.get('cpu')} ({env.get('logical_cpus')} logical CPUs, {env.get('mem_gb')} GB), "
                     f"{env.get('os')}, WSL={env.get('wsl')}, Python {env.get('python')}, {env.get('gcc')}\n")
    t = "reproduce/out/timings.txt"
    if os.path.exists(os.path.join(ROOT, t)):
        lines.append("Timings (s): " + ", ".join(l.strip() for l in open(os.path.join(ROOT, t))) + "\n")

    any_number = False
    lines.append("## Files\n\n| Result | Status | Exact-different numbers | Tiny differences (≤1e-9) | Other |\n|---|---|---|---|---|")
    detail = []
    for label, newp, regp in FILES:
        new, reg = canon(load(newp)), canon(git_json(REF, regp))
        if new is None or reg is None:
            lines.append(f"| {label} | not run or not committed | | | |")
            continue
        diffs = []
        walk(reg, new, "", diffs)
        n_num = sum(1 for d in diffs if d[1] == "number")
        n_tiny = sum(1 for d in diffs if d[1] == "tiny")
        n_other = len(diffs) - n_num - n_tiny
        any_number |= bool(diffs)
        lines.append(f"| {label} | {'identical' if not diffs else 'differs'} | {n_num} | {n_tiny} | {n_other} |")
        for d in diffs[:25]:
            detail.append(f"- {label} `{d[0]}` ({d[1]}): committed {d[2]!r} → new {d[3]!r}")
        if len(diffs) > 25:
            detail.append(f"- {label}: {len(diffs) - 25} more differences not listed")

    ext_an_new = load("v2/b1/b1_stats.json")
    ext_an_reg = git_json(REF, "v2/b1/b1_stats.json")
    dn = decisions(load("pa/results/test_all_analysis.json"), load("pa/results/test_verify.json"),
                   load("v2/results/b2_summary.json"), ext_an_new)
    dr = decisions(git_json(REF, "pa/results/test_all_analysis.json"), git_json(REF, "pa/results/test_verify.json"),
                   git_json(REF, "v2/results/b2_summary.json"), ext_an_reg)
    lines.append("\n## Decisions\n\n| Decision | Committed | New | Same |\n|---|---|---|---|")
    changed = []
    for k in sorted(set(dn) | set(dr)):
        same = dn.get(k) == dr.get(k)
        if not same:
            changed.append(k)
        lines.append(f"| {k} | {dr.get(k)} | {dn.get(k)} | {'yes' if same else '**NO**'} |")

    if changed:
        verdict = "**A test decision changed** (" + ", ".join(changed) + "); see the differences below."
    elif not any_number:
        verdict = "**Identical**: every committed result was reproduced."
    else:
        verdict = "**All test decisions identical; some numbers differ** (see the differences below)."
    lines.insert(1, f"\n{verdict}\n")
    if detail:
        lines.append("\n## Differences (first 25 per file)\n")
        lines.extend(detail)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
