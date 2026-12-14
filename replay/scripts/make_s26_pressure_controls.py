"""Per-configuration mean-free pressure ratios to SH of every control and the range over the 18 R_D/R_S arms.

Usage: python3 scripts/make_s26_pressure_controls.py data/elev_20261213/feedback_safeguard_physical_analysis.json ROWS.tex
Input: feedback-safeguard physical analysis (12 new-family configurations, 24 arms), regenerated
from the archived release of the study. Output: LaTeX table body for new S26.
"""
import json, sys
src = sys.argv[1]; out = sys.argv[2]
d = json.load(open(src))
NAME = {"smooth_cavity": "Cavity", "split_outlet": "Split outlet"}
lines = []
allok = True
for g in d["groups"]:
    c = g["case"]
    r = {x["arm"]: x["ratios"]["sh"]["p_L2"] for x in g["comparisons"]}
    ctrl = [r["physical_mrss"], r["tuned_metric"], r["blind8_0"], r["blind8_1"], r["blind8_2"]]
    learned = [v for k, v in r.items() if k.startswith(("rdeploy_", "rsecant_"))]
    assert len(learned) == 18, len(learned)
    ok = max(ctrl) < min(learned); allok &= ok
    lines.append("%s & %.2f & %d & %s & %.3f & %.3f & %.3f & %.3f & %.3f & %.3f--%.3f\\\\" % (
        NAME[c["geometry"]], c["nu"], c["n"], "pass" if g["qualified"] else "not met",
        *ctrl, min(learned), max(learned)))
open(out, "w").write("\n".join(lines) + "\n")
print("controls below every learned arm in all configurations:", allok)
print("\n".join(lines))
