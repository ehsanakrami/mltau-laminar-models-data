#!/usr/bin/env python3
"""Recompute the fine-cohort pressure and lift comparisons from cycle summaries."""

import argparse
import hashlib
import json
import statistics
from pathlib import Path


METRICS = {
    "lift_amplitude": ("CL", "amplitude"),
    "pressure_minimum": ("dp", "min"),
    "pressure_maximum": ("dp", "max"),
}


def mean_cycle(record):
    cycles = record["quadrature"]["periodic"]["cycles"]
    if len(cycles) != 6:
        raise ValueError("the fine cohort requires six cycles per trajectory")
    return {name: statistics.mean(c[key][metric] for c in cycles)
            for name, (key, metric) in METRICS.items()}


def replay(results_path, official_path):
    results_bytes = results_path.read_bytes()
    official_bytes = official_path.read_bytes()
    data = json.loads(results_bytes)
    official = json.loads(official_bytes)
    if len(data) != 18 or any(not row["gate"]["passed"] or
                              not row["quadrature"]["periodic"]["qualified"] for row in data):
        raise ValueError("expected all 18 native and recurrence-qualified fine rows")

    selectors = [official["primary_comparator"], *official["sensitivity_comparators"]]
    reference = {(row["level"], row["time_tag"]): row for row in official["records"]}
    baseline = {row["case"]["dt"]: mean_cycle(row) for row in data if row["arm"] == "sh"}
    comparisons = []
    for selector in selectors:
        tag = selector["level"], selector["time_tag"]
        ref = reference[tag]["cycles"]
        for row in data:
            if not row["arm"].startswith(("rdeploy", "rsecant")):
                continue
            dt = row["case"]["dt"]
            values = mean_cycle(row)
            scores = {}
            for name, (key, metric) in METRICS.items():
                datum = ref[key][metric]
                scores[name] = abs(values[name]-datum)/abs(baseline[dt][name]-datum)
            comparisons.append({"arm": row["arm"], "dt": dt, "reference": list(tag), **scores})
    if len(comparisons) != 36:
        raise ValueError("expected 12 method–step pairs against each of three references")
    return {
        "scope": "archived six-cycle functional summaries; vector-Laplacian/do-nothing, 74250 cells",
        "native_rows": len(data),
        "source_sha256": {results_path.name: hashlib.sha256(results_bytes).hexdigest(),
                          official_path.name: hashlib.sha256(official_bytes).hexdigest()},
        "reference_probe_y": official["pressure_probe_y"],
        "solver_probe_y": official["our_pressure_probe_y"],
        "primary_reference": [selectors[0]["level"], selectors[0]["time_tag"]],
        "method_step_reference_rows": comparisons,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fine_results", type=Path)
    parser.add_argument("official_summary", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = replay(args.fine_results, args.official_summary)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
