#!/usr/bin/env python3
"""Reproduce the two-arm scorecard from archived Gauss-20 pressure-learning rows."""

import argparse
import hashlib
import json
import math
from pathlib import Path


MODELS = ("continuous_affine_ridge", "continuous_constant")
ERRORS = ("velocity_L2", "p_L2", "div_L2")


def error_norms(record):
    if record["passed"]:
        return tuple(record["quadrature"]["20"][name] for name in ERRORS)
    return None


def qualifies(errors, baseline):
    if errors is None or baseline is None:
        return False
    u, p, divergence = errors
    return u < baseline[0] and p < baseline[1] and divergence <= 1.2*baseline[2]


def replay(root):
    files = ("RESULTS.json", "heldout_accuracy/ROWS.json", "MODELS.json")
    payloads = {name: (root/name).read_bytes() for name in files}
    baseline, rows, models = (json.loads(payloads[name]) for name in files)
    digests = {name: hashlib.sha256(payloads[name]).hexdigest() for name in files}
    if baseline["models_sha256"] != digests["MODELS.json"]:
        raise ValueError("the model pack differs from the frozen evaluation")
    matched, = (m for m in models["models"] if m["name"] == MODELS[1] and m["kind"] == "constant")
    indexed = {(row["task"]["case"]["name"], row["task"]["model"]): row
               for row in rows if row["task"]["model"] in MODELS}
    scorecard = []
    for row in baseline["cases"]:
        case = row["case"]
        if case["split"] == "validation":
            continue
        left, right = (indexed[case["name"], model] for model in MODELS)
        ridge, constant = error_norms(left), error_norms(right)
        sh = row.get("SH_errors")
        ratio = ridge[1]/constant[1] if ridge is not None and constant is not None else None
        scorecard.append({
            "case": case["name"], "group": case["split"], "family": case["family"],
            "viscosity": case["nu"], "nx": case["nx"], "ny": case["ny"], "k": case.get("k"),
            "ridge_complete": left["passed"], "constant_complete": right["passed"],
            "ridge_strict_vs_sh": qualifies(ridge, sh), "constant_strict_vs_sh": qualifies(constant, sh),
            "ridge_errors": ridge, "constant_errors": constant, "SH_errors": sh,
            "pressure_to_matched_constant": ratio,
        })
    gmeans = {}
    for group in ("geometry_test", "pressure_test", "family_test"):
        ratios = [row["pressure_to_matched_constant"] for row in scorecard
                  if row["group"] == group and row["pressure_to_matched_constant"] is not None]
        gmeans[group] = {"n": len(ratios), "ratio": math.exp(sum(map(math.log, ratios))/len(ratios))}
    return {
        "source_sha256": digests,
        "matched_constant": math.exp(matched["parameters"][0]),
        "ridge_vs_SH": sum(row["ridge_strict_vs_sh"] for row in scorecard),
        "constant_vs_SH": sum(row["constant_strict_vs_sh"] for row in scorecard),
        "denominator": len(scorecard), "conditional_pressure_gm": gmeans, "rows": scorecard,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="pressure learning v10 run directory")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = replay(args.archive)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
