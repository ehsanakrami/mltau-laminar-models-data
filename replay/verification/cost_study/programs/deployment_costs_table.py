"""Table of the complete deployment cost of every learned model of the production solver (article, Section 7.1).

Usage (from work/paper):  python3 verification/cost_study/programs/deployment_costs_table.py
Writes data/elev_20261213/deployment_costs_table.tex.

Computed here from verification/cost_study/data/workprecision_pergrid.csv (median wall and CPU time per grid):
  Wall, CPU: ratio of median complete-solve times, learned over control, on every grid that both completed;
  geometric mean over those grids, per-grid range in parentheses; rows with several networks give the range of
  the geometric means over the networks of the row (warm / cold start). All grids are used, the four
  pressure-gradient grids of the pressure-ridge study included (29 grids); the equal-accuracy comparisons of
  Section S21 leave that family out because its exact velocity is zero, a same-grid cost comparison need not.
Not recomputable from the derived data (they come from per-call records retained by the authors) and therefore
copied here from the cost record of the study, which documents each derivation: the ML-S row (three repetitions, supplement S8), the linear-attempt ratios, the Newton counts of the
three-dimensional ridge and the marginal cost per node of the pressure ridge.
"""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]                       # work/paper
DATA = ROOT / "verification" / "cost_study" / "data"
OUT = ROOT / "data" / "elev_20261213" / "deployment_costs_table.tex"

R = list(csv.DictReader(open(DATA / "workprecision_pergrid.csv")))
IDX = {(r["study"], r["variant"], r["family"], r["n"], r["arm"]): r for r in R}


def ratios(study, arm, ctrl, variant=None):
    w, c = [], []
    for (s, v, f, n, a), r in IDX.items():
        if s != study or a != arm or r["complete"] != "1" or (variant is not None and v != variant):
            continue
        y = IDX.get((s, v, f, n, ctrl))
        if y and y["complete"] == "1":
            w.append(float(r["wall_s"]) / float(y["wall_s"]))
            c.append(float(r["cpu_s"]) / float(y["cpu_s"]))
    g = lambda x: float(np.exp(np.mean(np.log(x))))                 # noqa: E731
    return dict(n=len(w), w=g(w), wlo=min(w), whi=max(w), c=g(c), clo=min(c), chi=max(c))


f2 = lambda x: f"{x:.2f}"                                           # noqa: E731


def one(r):
    return f"{f2(r['w'])} ({f2(r['wlo'])}--{f2(r['whi'])})", f"{f2(r['c'])} ({f2(r['clo'])}--{f2(r['chi'])})"


def rng(vals):
    a, b = f2(min(vals)), f2(max(vals))
    return a if a == b else f"{a}--{b}"


def multi(study, arms, ctrl, ctl_of=None):
    out = {}
    for v in ("warm", "cold"):
        rs = [ratios(study, a, ctl_of(a) if ctl_of else ctrl, v) for a in arms]
        out[v] = rs
    w = f"{rng([r['w'] for r in out['warm']])} / {rng([r['w'] for r in out['cold']])}"
    c = f"{rng([r['c'] for r in out['warm']])} / {rng([r['c'] for r in out['cold']])}"
    return w, c, out


rows = []
# ML-S: supplement S8 (three repetitions); deployment_costs.csv, row "ML-S / validation constant c=1/16"
rows.append(("ML-S", "SH + 1--4", "$c=1/16$", "1.89 (0.94--3.86)$^{a}$", "2.12 (1.17--4.42)", "--"))
a = ratios("feedback_timing", "ML-C", "Tuned pair (physical time)")
rows.append(("Accepted-state net A", "0", "tuned pair", *one(a), "2.92 (2.20--5.75)"))          # linear attempts: deployment_costs.csv
b = ratios("feedback_timing", "ML-F", "Tuned pair (physical time)")
rows.append(("Accepted-state net B", "0", "tuned pair", *one(b), "2.91 (2.25--5.00)"))          # linear attempts: deployment_costs.csv
w, c, _ = multi("corpora_timing", ["ML-M(A)", "ML-M(B)", "ML-M(C)"], "Tuned pair")
rows.append(("Metric state nets (3)", "0", "tuned metric", w, c, "2.27--2.87 / 1.77--1.98"))
w, c, _ = multi("corpora_timing", ["Prior ML-M", "Prior ML-MF", "Prior ML-MW"], "Tuned pair")
rows.append(("Earlier metric nets (3)", "0", "tuned metric", w, c, "2.32--2.42 / 1.82--1.85"))
w, c, _ = multi("corpora_timing", ["ML-E(A)", "ML-E(B)", "ML-E(C)"], "Tuned pair")
rows.append(("Descriptor nets (3)", "0", "tuned metric", w, c, "0.97--1.00"))
nets = [f"{x}-{s}" for x in ("R_D", "R_S") for s in "ABC"]
w, c, _ = multi("matched_timing", nets, None, ctl_of=lambda a: "C-" + a[-1])
rows.append(("$R_D$, $R_S$ (6)", "0", "matched const.", w, c, "2.50 / 2.06$^{b}$"))
pw = ratios("pressure_optimized", "Pressure ridge (warm target)", "Matched constant")
pc = ratios("pressure_optimized", "Pressure ridge (cold target)", "Matched constant")
sw = ratios("pressure_initial", "Pressure ridge (warm target)", "Matched constant")
sc = ratios("pressure_initial", "Pressure ridge (cold target)", "Matched constant")
rows.append(("Pressure ridge", "SH", "matched const.", f"{f2(pw['w'])} / {f2(pc['w'])}$^{{c}}$",
             f"{f2(pw['c'])} / {f2(pc['c'])}", "--"))
# three-dimensional ridge: Newton updates from the main text (74 + 64 against 73), not timed
rows.append(("3D ridge R1$'$", "SH", "continuous pair", "--", "--", "Newton 1.89$^{d}$"))

body = "\n".join(" & ".join([r[0], "3" if r[0].startswith("3D ridge") else "2", *r[1:]]) + r"\\" for r in rows)
wl, wh = min(pw["wlo"], pc["wlo"]), max(pw["whi"], pc["whi"])
cl, ch = min(pw["clo"], pc["clo"]), max(pw["chi"], pc["chi"])
tex = rf"""% generated by verification/cost_study/programs/deployment_costs_table.py; do not edit
\begin{{table}}[!htbp]\centering\footnotesize
\setlength{{\tabcolsep}}{{2.5pt}}
\begin{{tabular}}{{@{{}}lllllll@{{}}}}
\toprule
Model & $d$ & Extra solves & Control & Wall & CPU & Linear attempts\\
\midrule
{body}
\bottomrule
\end{{tabular}}
\caption{{In geometric mean, every learned model costs more than its strongest one-solve control on the same grid,
except the descriptor networks, which predict one uniform pair per solve. Wall and CPU: ratio of median
complete-solve times, learned over control (geometric mean over commonly completed grids, per-grid range in
parentheses; two values: warm / cold start, with the range over the networks of each row; for the pressure ridge
warm / cold target start). Linear attempts: ratio of linear-solve attempts per accepted solve (geometric mean,
range). Extra solves: solves needed before the solve with the learned coefficients. Controls: the strongest
one-solve control timed in the same study (tuned pair: SH with the physical time scale, scaled by $(1/4,1/4)$;
tuned metric pair: the metric law with the physical time scale, scaled by $(2,1/2)$). Models, with the names of
the supplement: accepted-state nets A and B are the accepted-history networks ML-C (\supp{{sup:lm-mlc}}) and ML-F of
the same physical-time study; the metric state nets and the descriptor nets are the accepted-state networks $S$ and
the descriptor-informed networks $E$ of the matched study (\supp{{sup:matched-study}}), fitted on corpora A--C,
and the earlier metric nets three earlier fits of the state networks; $R_D$ and $R_S$ are the networks of that
study compared with their same-target constants. $^{{a}}$Three repetitions; part of these wall times do not measure
solver work. $^{{b}}$Steady ladder (ranges 1.67--5.20 warm, 1.43--5.50 cold); in the new-family feedback runs the
networks use 3.6--12.7 times and in the accepted canonical cavity runs 5.3--44.0 times the linear attempts of the
classical controls. $^{{c}}$Shared runtime, all {pw['n']} commonly completed grids, per-grid ranges
{f2(wl)}--{f2(wh)} (wall) and {f2(cl)}--{f2(ch)} (CPU); with separate start-ups {f2(sw['w'])} (warm) and
{f2(sc['w'])} (cold), CPU {f2(sw['c'])} and {f2(sc['c'])}; the marginal cost per node is 3.0--5.3 times that of the
constant on $8^2$--$24^2$ grids. $^{{d}}$Earlier implementation of the ridge: Newton updates, predictor plus corrected solve (74 + 64) against 73 for the
continuous pair $(0.607,1/128)$; not timed (the pipeline of R1$'$ in the open solver is timed in Section~\ref{{sec:price}}).}}
\label{{tab:prod-price-costs}}
\end{{table}}
"""
OUT.write_text(tex)
print(OUT)
for r in rows:
    print(r)
print("pressure ridge grids", pw["n"], pc["n"], sw["n"], sc["n"])
