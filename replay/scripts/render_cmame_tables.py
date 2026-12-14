#!/usr/bin/env python3
"""Prepare editable LaTeX tables from the verification receipts."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "verification"
OUT = ROOT / "data" / "cmame_20261211"


def load(name):
    return json.loads((DATA / name).read_text())


def tex_table(file, headers, rows, layout=None):
    cols = layout or "r"*len(headers)
    lines = [r"\begin{tabular}{@{}" + cols + r"@{}}", r"\toprule",
             " & ".join(headers) + r" \\", r"\midrule"]
    lines.extend(" & ".join(map(str, row)) + r" \\" for row in rows)
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / file).write_text("\n".join(lines)+"\n")


def number(x):
    if x is None:
        return "--"
    if x == 0:
        return "0"
    mantissa, exponent = f"{x:.4e}".split("e")
    if -3 <= int(exponent) <= 3:
        return f"{x:.5g}"
    return "$" + rf'{mantissa}\times10^{{{int(exponent)}}}' + "$"


def main():
    OUT.mkdir(exist_ok=True)
    tgv = load("native_tgv_results.json")["cases"]
    errors = ("velocity_l2", "velocity_h1_seminorm", "pressure_l2", "pressure_gradient_l2")
    names = (r"$\|u_h-u\|_{L^2}$", r"$|u_h-u|_{H^1}$",
             r"$\|p_h-p\|_{L^2}$", r"$\|\nabla(p_h-p)\|_{L^2}$")
    spatial = [tgv[f"space_tm_{n}"] for n in (8, 16, 24, 32)]
    tex_table("tgv_spatial.tex", ["$n$", "Accepted", *names], [
        [r["n"], f'{r["accepted"]}/{r["expected_steps"]}', *[number(r.get(e)) for e in errors]]
        for r in spatial
    ])
    code = {"space": "Spatial", "time": "Temporal", "tolerance": "Tolerance", "long": "Decay"}
    tex_table("tgv_all.tex",
              ["Series", "Law", "$n$", r"$\Delta t$", "$T$", "Steps",
               r"$\|u_h-u\|_{L^2}$", "Work defect"],
              [[code[r["case"].split("_")[0]], r["model"].upper(), r["n"],
                f'{r["dt"]:g}', f'{r["end"]:g}', f'{r["accepted"]}/{r["expected_steps"]}',
                number(r.get("velocity_l2")), number(r.get("max_relative_work_defect"))]
               for r in sorted(tgv.values(), key=lambda row: (
                   list(code).index(row["case"].split("_")[0]), row["model"], row["n"], -row["dt"]))],
              layout="llrrrrrr")
    oo = load("oseen_q1_factorial_results.json")["cases"]
    tex_table("oseen_all.tex",
              ["$n$", "Strong residual", "$c$", names[0], names[1], names[2], "Divergence"],
              [[r["n"], r["residual"].title(), f'{r["multiplier"]:g}',
                *[number(r["cases"]["mms"][k]) for k in (*errors[:3], "divergence_l2")]]
               for r in oo], layout="rlrrrrr")
    cube = load("stokes_3d_mms_result.json")["cases"]
    tex_table("stokes_3d.tex", ["$n$", *names[:3], "Divergence", "Free residual"],
              [[r["n"], *[number(r[k]) for k in (*errors[:3], "divergence_l2", "max_free_residual")]]
               for r in cube])


if __name__ == "__main__":
    main()
