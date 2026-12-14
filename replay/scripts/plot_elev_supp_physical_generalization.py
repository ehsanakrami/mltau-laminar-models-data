#!/usr/bin/env python3
"""Canonical feedback grid and steady-DFG pressure trade-off (supplement).

supp_canonical_feedback_grid.pdf
    Outcome of every one of the 252 canonical runs (six configurations x two
    pseudo-time horizons x 21 arms): accepted, nonstationary final tail or
    failure of the nonlinear solver, for SH, the metric law with the physical
    time scale ("metric (phys.)"; archive arm physical_mrss), the tuned pair and the three R_D and three R_S fits under
    unrelaxed (N), fixed-relaxation (F) and safeguarded-Aitken (A) feedback;
    the fits are labelled by their training corpus A-C (archive index 0-2).
supp_dfg_symmetric_pressure.pdf
    Steady DFG, symmetric-stress viscous form: raw-pressure discrepancy
    relative to SH on the three meshes, for the metric law with the physical
    time scale ("metric (phys.)"; archive arm mapped_mrss), the tuned pair
    and the fits B_8, R_D and R_S (corpus A with line and range bar;
    corpora B and C as small markers).  Markers: finest reference, quadrature order
    six; bars: range over the two reference meshes and quadrature orders four
    and six.

Data: verification/supp_figure_data/physical_generalization/ (unchanged
copies of the archived score and discrepancy records; README there;
``--extract --archive DIR`` re-copies them from the authors' archive).
Checks: the acceptance counts per policy and horizon equal the supplement
table (60 steps 10/26/29 accepted, 21/5/2 tails, 5/5/5 solver failures;
180 steps 14/31/30, 17/0/1, 5/5/5), the summed linear-solve attempts of the
learned runs at 60 steps equal 5475/4163/3559, and the finest-mesh pressure
ratios equal the values quoted in the text (R_D and R_S fits 3.05-3.30,
metric 3.93, tuned pair 3.16; the B_8 fits, 3.46-3.48, are not quoted).
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

import figstyle as fs
import elev_supp_linetools as lt
import elev_archive as ea

fs.use()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "verification" / "supp_figure_data" / "physical_generalization"
OUT = ROOT / "figures" / "elev_20261213"
#: authors' archive (read only; --extract only): path relative to the archive directory
ARCHIVE_SOURCES = {"study": "runs/2026-09-15_mltau_physical_generalization"}
FILES = ("scores.json", "blind_scores.json", "field_discrepancies.json", "blind_field_discrepancies.json")

POLICIES = ("none", "fixed", "aitken")
TABLE = {60: dict(accepted=(10, 26, 29), tail=(21, 5, 2), solver=(5, 5, 5)),
         180: dict(accepted=(14, 31, 30), tail=(17, 0, 1), solver=(5, 5, 5))}
LINEAR_60 = (5475, 4163, 3559)

# B_8 (descriptor-blind fit) is not in figstyle.METHODS: dark grey, open square
B8 = dict(color=fs.DARK_GREY, marker="s", ls=(0, (3, 1, 1, 1)), mfc="white", mec=fs.DARK_GREY)


def arm_style(name, **kw):
    if name == "B_8":
        out = dict(B8, ms=4.0, mew=0.8, lw=1.0)
        out.update(kw)
        return out
    return fs.line(name, ms=4.2, lw=1.0, **kw)


def extract(archive=None):
    sources = ea.Sources(ARCHIVE_SOURCES, DATA, archive)
    ARCH = sources["study"]
    DATA.mkdir(parents=True, exist_ok=True)
    lines = ["# Physical-generalization study: canonical runs and steady DFG discrepancies", ""]
    for name in FILES:
        shutil.copyfile(ARCH / name, DATA / name)
        lines.append(f"* `{name}`: unchanged copy of `{sources.relative('study')}/{name}` in the "
                     f"authors' archive (SHA-256 `{lt.sha256(ARCH / name)}`)")
    (DATA / "README.md").write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
def canonical(out, log):
    rows = json.loads((DATA / "scores.json").read_text()) + json.loads((DATA / "blind_scores.json").read_text())
    get = {(r["case"], r["arm"]): r for r in rows if r["label"] == "canonical_feedback_results"}
    assert len(get) == 252
    models = [f"{k}_{s}" for k in ("rdeploy", "rsecant") for s in range(3)]
    arms = ["sh", "physical_mrss", "tuned_metric"] + [m + "_" + p for m in models for p in POLICIES]
    confs = [("cavity", 100, 16), ("cavity", 100, 32), ("cavity", 400, 16), ("cavity", 400, 32),
             ("bfs", 100, 4), ("bfs", 100, 8)]
    cases = [f"{k}_Re{re}_n{n}_s{s}" for s in (60, 180) for k, re, n in confs]
    status = np.array([[2 if get[c, a]["accepted"] else (0 if get[c, a]["returncode"] else 1)
                        for a in arms] for c in cases])
    # checks against the supplement table and text
    for s in (60, 180):
        for j, p in enumerate(POLICIES):
            sel = [(c, a) for c in cases if c.endswith(f"_s{s}") for a in arms
                   if a.startswith(("rdeploy", "rsecant")) and a.endswith("_" + p)]
            assert len(sel) == 36
            acc = sum(get[k]["accepted"] for k in sel)
            sol = sum((not get[k]["accepted"]) and bool(get[k]["returncode"]) for k in sel)
            tail = 36 - acc - sol
            assert (acc, tail, sol) == (TABLE[s]["accepted"][j], TABLE[s]["tail"][j], TABLE[s]["solver"][j]), (s, p)
            log.append(f"canonical {s} steps, policy {p}: accepted {acc}, tail {tail}, solver {sol} (= table)")
            if s == 60:
                lin = sum(get[k]["work"]["linear-solve-attempts"] for k in sel)
                assert lin == LINEAR_60[j], (p, lin)
                log.append(f"canonical 60 steps, policy {p}: linear-solve attempts {lin} (= text)")
    ctrl = [get[c, a]["accepted"] for c in cases for a in arms[:3]]
    assert all(ctrl) and len(ctrl) == 36
    log.append("canonical: classical controls accepted in 36/36 runs")
    for i, c in enumerate(cases):
        log.append(f"canonical {c}: " + " ".join("SPT"[v] for v in status[i]))

    fig, ax = plt.subplots(figsize=fs.size(1.0, 4.1, supplement=True))
    fig.subplots_adjust(left=0.235, right=0.995, top=0.93, bottom=0.25)
    colours = ["#B8461B", "#F2C46D", "white"]       # solver failure, tail, accepted
    ax.imshow(status, cmap=ListedColormap(colours), vmin=0, vmax=2, aspect="auto",
              interpolation="nearest")
    for i in range(status.shape[0]):
        for j in range(status.shape[1]):
            v = status[i, j]
            if v == 2:
                ax.plot(j, i, marker="o", ms=1.6, color="#9A9A9A", ls="none")
            else:
                ax.text(j, i, "ST"[v], ha="center", va="center", fontsize=7.5,
                        color="white" if v == 0 else "black")
    # cell grid
    ax.set_xticks(np.arange(-0.5, status.shape[1]), minor=True)
    ax.set_yticks(np.arange(-0.5, status.shape[0]), minor=True)
    ax.grid(which="minor", color="#D0D0D0", lw=0.4)
    ax.tick_params(which="minor", length=0)
    for x in (2.5, 5.5, 8.5, 11.5, 14.5, 17.5):
        ax.axvline(x, color="black", lw=0.8)
    ax.axhline(5.5, color="black", lw=0.8)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.6)
    ax.set_xticks(range(len(arms)), ["SH", "metric (phys.)", "tuned pair"] + ["N", "F", "A"] * 6)
    ax.tick_params(axis="x", length=0, pad=2)
    for t in ax.get_xticklabels()[:3]:
        t.set_rotation(90)
        t.set_va("top")
    labels = []
    for s in (60, 180):
        for k, re, n in confs:
            if k == "cavity":
                labels.append(rf"cavity, Re ${re}$, ${n}^2$")
            else:
                labels.append(rf"step, $\mathrm{{Re}}_h$ ${re}$, ${n}/h$")
    ax.set_yticks(range(len(cases)), labels)
    ax.tick_params(axis="y", length=0, pad=3)
    top = ax.secondary_xaxis("top")
    top.set_xticks([1, 4, 7, 10, 13, 16, 19],
                   ["controls", r"$R_D$-A", r"$R_D$-B", r"$R_D$-C", r"$R_S$-A", r"$R_S$-B", r"$R_S$-C"])
    top.tick_params(length=0, pad=2)
    top.spines["top"].set_visible(False)
    for i, s in enumerate((60, 180)):
        ax.annotate(f"{s} steps", xy=(0, 1 - (i * 6 + 3) / 12), xycoords="axes fraction",
                    xytext=(-98, 0), textcoords="offset points", rotation=90, ha="center",
                    va="center", fontsize=fs.TICK_PT, color=fs.DARK_GREY)
    handles = [Line2D([], [], marker="o", ms=1.6, color="#9A9A9A", ls="none", label="accepted"),
               Patch(facecolor=colours[1], edgecolor="#D0D0D0", lw=0.4, label="T  nonstationary final tail"),
               Patch(facecolor=colours[0], edgecolor="#D0D0D0", lw=0.4, label="S  nonlinear solver failure")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.6, -0.005),
               columnspacing=1.8)
    fig.text(0.6, 0.072, "N unrelaxed, F fixed relaxation, A safeguarded Aitken feedback",
             ha="center", va="center", fontsize=fs.TICK_PT, color=fs.DARK_GREY)
    lt.save_subset(fig, out / "supp_canonical_feedback_grid.pdf")


# ---------------------------------------------------------------------------
TRADE_ARMS = (("mapped_mrss", "metric"), ("mapped_fixed", "tuned pair"), ("blind8_0", "B_8"),
              ("rdeploy_0_mapped", "R_D"), ("rsecant_0_mapped", "R_S"))
EXTRA = (("blind8_1", "B_8"), ("blind8_2", "B_8"), ("rdeploy_1_mapped", "R_D"),
         ("rdeploy_2_mapped", "R_D"), ("rsecant_1_mapped", "R_S"), ("rsecant_2_mapped", "R_S"))
LEVELS = ("coarse", "medium", "fine")
#: legend text where it differs from figstyle.METHODS (the metric arm uses the physical time scale)
LEGEND = {"metric": "metric (phys.)", "B_8": r"$B_8$"}


def tradeoff(out, log):
    errors = (json.loads((DATA / "field_discrepancies.json").read_text())
              + json.loads((DATA / "blind_field_discrepancies.json").read_text()))
    er = {(r["reference_level"], r["quadrature"], r["case"], r["arm"]): r for r in errors}
    key = "pressure_raw_L2"

    def ratio(lv, q, case, arm):
        return er[lv, q, case, arm][key] / er[lv, q, case, "sh"][key]

    fig, ax = plt.subplots(figsize=fs.size(0.78, 2.6, supplement=True))
    fig.subplots_adjust(left=0.13, right=0.98, top=0.95, bottom=0.36)
    fs.parity(ax, 1.0, "h")
    offs = np.linspace(-0.16, 0.16, len(TRADE_ARMS))
    fine = {}
    for (arm, name), off in zip(TRADE_ARMS, offs):
        c, lo, hi = [], [], []
        for lv in LEVELS:
            case = "dfg20_" + lv
            rs = [ratio(l, q, case, arm) for l in ("medium", "fine") for q in (4, 6)]
            c.append(ratio("fine", 6, case, arm))
            lo.append(min(rs))
            hi.append(max(rs))
            log.append(f"tradeoff {arm} ({name}) {lv}: ratio={c[-1]:.6f} range=[{min(rs):.6f}, {max(rs):.6f}]")
        x = np.arange(3) + off
        st = arm_style(name)
        ax.vlines(x, lo, hi, color=st["color"], lw=1.6, alpha=0.55, zorder=2)
        ax.plot(x, c, zorder=3, **st)
        fine[arm] = c[-1]
    for arm, name in EXTRA:
        off = offs[[n for _, n in TRADE_ARMS].index(name)]
        c = [ratio("fine", 6, "dfg20_" + lv, arm) for lv in LEVELS]
        st = arm_style(name)
        ax.plot(np.arange(3) + off, c, ls="none", marker=st["marker"], ms=2.6, mfc=st["mfc"],
                mec=st["mec"], mew=0.6, zorder=2.5)
        for lv, v in zip(LEVELS, c):
            log.append(f"tradeoff {arm} ({name}) {lv}: ratio={v:.6f}")
        fine[arm] = c[-1]
    fits = [v for a, v in fine.items() if a.startswith(("rdeploy", "rsecant"))]
    b8 = [v for a, v in fine.items() if a.startswith("blind8")]
    log.append(f"tradeoff finest mesh: R_D/R_S fits {min(fits):.4f}-{max(fits):.4f} (text 3.05-3.30), "
               f"B_8 fits {min(b8):.4f}-{max(b8):.4f} (not quoted in the text), metric "
               f"{fine['mapped_mrss']:.4f} (text 3.93), tuned pair {fine['mapped_fixed']:.4f} (text 3.16)")
    assert (round(min(fits), 2), round(max(fits), 2)) == (3.05, 3.30)
    assert round(fine["mapped_mrss"], 2) == 3.93 and round(fine["mapped_fixed"], 2) == 3.16
    ax.set_yscale("log")
    ax.set_ylim(0.3, 7)
    ax.set_yticks([0.3, 0.5, 1, 2, 3, 5], ["0.3", "0.5", "1", "2", "3", "5"])
    ax.minorticks_off()
    ax.set_xlim(-0.4, 2.4)
    ax.set_xticks(range(3), [r"$2160$", r"$8250$", r"$33\,000$"])
    ax.set_xlabel(r"$Q_1$ cells")
    ax.set_ylabel(r"raw-pressure discrepancy / SH")
    handles = [Line2D([], [], label=LEGEND.get(n, fs.METHODS.get(n, {}).get("tex"))
                      + ("-A" if n in ("B_8", "R_D", "R_S") else ""), **arm_style(n))
               for _, n in TRADE_ARMS]
    handles.append(Line2D([], [], ls="none", marker="o", ms=2.6, mfc="white", mec="black", mew=0.6,
                          label="corpora B, C"))
    handles.append(Line2D([], [], color="black", lw=1.6, alpha=0.55, label="reference/order range"))
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.55, -0.01),
               columnspacing=1.2)
    lt.save_subset(fig, out / "supp_dfg_symmetric_pressure.pdf")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extract", action="store_true",
                    help="rebuild the stored data from the authors' archive")
    ea.add_option(ap)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--log", type=Path, default=None, help="write the value log here (default: stdout)")
    args = ap.parse_args()
    if args.extract:
        extract(args.archive)
    log = lt.Log([f"font backend: {fs.BACKEND}"])
    canonical(args.out, log)
    tradeoff(args.out, log)
    log.write(args.log)


if __name__ == "__main__":
    main()
