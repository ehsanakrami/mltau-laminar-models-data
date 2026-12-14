"""Agreement of two runs of the regime map (same roster, two code states or two machines).

Usage: python3 compare_runs.py FIRST.jsonl SECOND.jsonl [--out DIR]
For every case present in both files and every arm: relative differences of e_u, e_p, e_div and H1; for the
calibrated arms also the differences of the pair (c_M, c_C) in log units and of the objective F. Arms that failed in
one run and converged in the other are listed. Writes agreement.json and agreement.md.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

QUANT = ("u", "p", "d", "H1")


def load(path):
    out = {}
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "arms" in r:
            out[json.dumps(r["key"]) if not isinstance(r["key"], str) else r["key"]] = r
    return out


def ok(a):
    return isinstance(a, dict) and all(q in a for q in QUANT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("first", type=Path)
    ap.add_argument("second", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    A, B = load(a.first), load(a.second)
    common = sorted(set(A) & set(B))
    rel = defaultdict(list)                     # (arm, quantity) -> relative differences
    pair = defaultdict(list)                    # arm -> |log pair difference| (2 numbers), F difference
    status = []
    worst = {}
    for k in common:
        for arm in sorted(set(A[k]["arms"]) | set(B[k]["arms"])):
            x, y = A[k]["arms"].get(arm), B[k]["arms"].get(arm)
            if ok(x) != ok(y):
                status.append(dict(key=k, arm=arm, first="ok" if ok(x) else "failed", second="ok" if ok(y) else "failed"))
                continue
            if not ok(x):
                continue
            for q in QUANT:
                d = abs(x[q] - y[q]) / max(abs(x[q]), abs(y[q]), 1e-300)
                rel[(arm, q)].append(d)
                if (arm, q) not in worst or d > worst[(arm, q)][0]:
                    worst[(arm, q)] = (d, k)
            if "pair" in x and "pair" in y:
                pair[arm].append([abs(np.log(x["pair"][0] / y["pair"][0])), abs(np.log(x["pair"][1] / y["pair"][1])),
                                  abs(x["F"] - y["F"])])
    S = dict(first=str(a.first), second=str(a.second), cases_first=len(A), cases_second=len(B), common=len(common),
             only_first=len(set(A) - set(B)), only_second=len(set(B) - set(A)), status_changes=status,
             relative_difference={f"{arm}/{q}": dict(n=len(v), max=float(np.max(v)), median=float(np.median(v)),
                                                     above_1e_6=int(np.sum(np.array(v) > 1e-6)),
                                                     worst_case=worst[(arm, q)][1])
                                  for (arm, q), v in sorted(rel.items())},
             pairs={arm: dict(n=len(v), max_log_cM=float(np.max(np.array(v)[:, 0])),
                              max_log_cC=float(np.max(np.array(v)[:, 1])), max_dF=float(np.max(np.array(v)[:, 2])),
                              median_dF=float(np.median(np.array(v)[:, 2])))
                    for arm, v in sorted(pair.items())})
    out = a.out or a.second.parent
    out.mkdir(parents=True, exist_ok=True)
    (out / "agreement.json").write_text(json.dumps(S, indent=1))
    L = ["# Agreement of two runs of the regime map", "",
         f"first: {a.first.name} ({len(A)} cases); second: {a.second.name} ({len(B)} cases); common: {len(common)}; "
         f"arms that converged in one run only: {len(status)}", "",
         "| arm/quantity | n | largest relative difference | median | above 1e-6 |", "|---|---|---|---|---|"]
    for k, v in S["relative_difference"].items():
        L.append(f"| {k} | {v['n']} | {v['max']:.2e} | {v['median']:.2e} | {v['above_1e_6']} |")
    L += ["", "| calibrated arm | n | largest abs. log c_M difference | largest abs. log c_C difference | largest F difference | median |",
          "|---|---|---|---|---|---|"]
    for k, v in S["pairs"].items():
        L.append(f"| {k} | {v['n']} | {v['max_log_cM']:.2e} | {v['max_log_cC']:.2e} | {v['max_dF']:.2e} | {v['median_dF']:.2e} |")
    if status:
        L += ["", "Arms that converged in one run only:"] + [f"- {s['key']} {s['arm']}: first {s['first']}, second {s['second']}" for s in status]
    (out / "agreement.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:12]))


if __name__ == "__main__":
    main()
