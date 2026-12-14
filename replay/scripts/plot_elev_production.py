#!/usr/bin/env python3
"""Production-solver evidence figures in the common style.

production_scorecard.pdf
    (a) pressure ridge / same-target constant pressure-error ratios by test
        group with geometric means (values of the former pressure-ridge
        figure); (b) scale test: geometric-mean pressure error relative to
        the same-target constant at the base scale, doubled velocity and
        doubled length for the ridge, its casewise-uniform replacement, the
        ten-input refit (values of the former similarity figure) and the
        post hoc 16-input dimensionless refit; (c) network / matched-control
        wall-time ratios with 95% percentile intervals (values of the former
        deployment-cost figure).

cylinder.pdf
    Signed errors (%) of the six-cycle mean lift amplitude and front-to-rear
    pressure-difference extrema against the primary computed FEATFLOW
    reference, per arm and time step, on 74 250 cells, with the change to
    the 33 000-cell result drawn as a bar (refinement discrepancy).  The
    script checks that the error ratios it implies equal the archived
    ratios of the former cylinder figure.

Data: verification/ (pressure-ridge, similarity and deployment records) and
verification/supp_figure_data/production/ (README there): the replay of the
16-input refit (rep16.json) and the per-cycle lift and pressure-difference
values of the periodic cylinder runs and of the computed references
(cylinder_cycles.json).  ``--extract --archive DIR`` (or the environment
variable ELEV_ARCHIVE) rebuilds the latter two from the authors' archive and
checks their SHA-256.

Every plotted value is checked against the archived record it comes from;
the script stops if a check fails.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np

import figstyle as fs
import elev_archive as ea

fs.use()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
VER = ROOT / "verification"
DATA = VER / "supp_figure_data" / "production"
OUT = ROOT / "figures" / "elev_20261213"
REFIT16 = DATA / "rep16.json"
CYCLES = DATA / "cylinder_cycles.json"

#: authors' archive (read only; --extract only): paths relative to the archive directory; the
#: entries without a path are listed in archive_sources.json next to the stored data
ARCHIVE_SOURCES = {
    "dfg_finer": None,          # spatial_results.json: periodic runs on 74 250 cells
    "dfg_ladder": None,         # periodic_results.json: periodic mesh ladder (33 000 cells used)
    "dfg_reference": "runs/2026-09-15_mltau_pressure_periodic/reference/official_periodic_summary.json",
    "refit16_replay": None,     # rep16.json: replay of the post hoc 16-input refit
}
SHA_LADDER = "6b933c22c694a295e73ee092dd4deadff39c1dfe8b953e4123b1ae8780ec7d28"
SHA_REFIT16 = "33e09c6f063776e2061e3f1cdd63b821687de5ad4dc493243c74924a0de511ec"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def gm(values) -> float:
    return float(np.exp(np.mean(np.log(np.asarray(values, dtype=float)))))


# ---------------------------------------------------------------------------
# (a) pressure ridge
# ---------------------------------------------------------------------------
GROUPS = (("geometry_test", "mesh and aspect"),
          ("pressure_test", "pressure wavenumber"),
          ("family_test", "gradient load"))


def panel_ridge(ax, log):
    rep = json.loads((VER / "pressure_ridge_plot_data.json").read_text())
    fs.parity(ax, 1.0, "v")
    style = fs.scatter("pressure ridge", s=15, zorder=3)
    labels = []
    for i, (group, name) in enumerate(GROUPS):
        rows = [r for r in rep["rows"] if r["group"] == group]
        vals = [r["pressure_to_matched_constant"] for r in rows
                if r["pressure_to_matched_constant"] is not None]
        g = gm(vals)
        stored = rep["conditional_pressure_gm"][group]
        assert len(vals) == stored["n"], group
        assert abs(g - stored["ratio"]) < 1e-12, (group, g, stored["ratio"])
        # one marker per distinct problem: rotated copies whose ratio agrees
        # to 1e-12 are drawn once, with a ring
        distinct, double = [], []
        for v in sorted(vals):
            if distinct and abs(v - distinct[-1]) < 1e-12:
                double.append(distinct[-1])
            else:
                distinct.append(v)
        offsets = np.resize([-.13, .13, -.25, .25, 0.0], len(distinct))
        ax.scatter(distinct, i + offsets, **style)
        for v in double:
            j = distinct.index(v)
            ax.scatter([v], [i + offsets[j]], marker="o", s=62, facecolors="none",
                       edgecolors=fs.METHODS["pressure ridge"]["color"], linewidths=0.6,
                       zorder=2)
        fs.gm_marker(ax, g, i, color="black", size=13, mew=1.8)
        if group == "family_test":      # bar sits inside the cluster: label to the right
            fs.annotate(ax, g, i, f"{g:.3f}", dx_pt=9, ha="left", va="center", color="black")
        else:
            fs.annotate(ax, g, i + 0.33, f"{g:.3f}", dx_pt=0, ha="center", va="top",
                        color="black")
        log.append(f"(a) {group}: n={len(vals)} distinct markers={len(distinct)} "
                   f"rotated duplicates={len(double)} GM={g:.13f} stored={stored['ratio']:.13f}; "
                   f"min={min(vals):.6f} max={max(vals):.6f}")
        n_planned = sum(r["group"] == group for r in rep["rows"])
        labels.append(f"{name}\n{len(vals)} of {n_planned}")
    ax.set_yticks(range(3), labels)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(2.62, -0.42)
    ax.set_xlim(0.56, 1.22)
    ax.set_xticks([0.6, 0.8, 1.0, 1.2])
    ax.set_xlabel("pressure error / same-target constant")
    return [fs.handle("pressure ridge"),
            Line2D([], [], marker="o", ms=7.6, mfc="none", ls="none", mew=0.6,
                   mec=fs.METHODS["pressure ridge"]["color"], label="two rotated grids"),
            fs.gm_handle("geometric mean")]


# ---------------------------------------------------------------------------
# (b) scale test
# ---------------------------------------------------------------------------
SCALES = ((1, 1), (2, 1), (1, 2))
XPOS = {(1, 1): 0.0, (2, 1): -1.0, (1, 2): 1.0}


def panel_similarity(ax, log):
    score = json.loads((VER / "similarity" / "score.json").read_text())["scales"]
    results = json.loads((VER / "similarity" / "results.json").read_text())
    src16 = REFIT16
    assert sha256(src16) == SHA_REFIT16
    rep16 = json.loads(src16.read_text())
    series = {}
    for key, name in (("ridge", "pressure ridge"), ("uniform", "casewise-uniform"),
                      ("reduced", "ten-input refit")):
        vals = []
        for (U, L), sc in zip(SCALES, score):
            assert (sc["U"], sc["L"]) == (U, L)
            v = sc[key]["vs_constant"][1]          # pressure entry, as in the former figure
            rows = [r for r in results if r["U"] == U and r["L"] == L]
            again = gm([r["arms"][key]["p_L2"] / r["arms"]["constant"]["p_L2"] for r in rows])
            assert len(rows) == 8 and abs(again - v) < 1e-12
            vals.append(v)
        series[name] = vals
    vals16 = []
    for U, L in SCALES:
        rows = [r for r in rep16 if r["U"] == U and r["L"] == L]
        assert len(rows) == 8
        # the replay reproduces the archived arms exactly
        for key in ("ridge", "uniform", "reduced"):
            arch = [r for r in results if r["U"] == U and r["L"] == L]
            a = gm([r["arms"][key]["p_L2"] / r["arms"]["constant"]["p_L2"] for r in rows])
            b = gm([r["arms"][key]["p_L2"] / r["arms"]["constant"]["p_L2"] for r in arch])
            assert abs(a - b) < 1e-12
        vals16.append(gm([r["arms"]["dimless16"]["p_L2"] / r["arms"]["constant"]["p_L2"]
                          for r in rows]))
    series["dimensionless refit"] = vals16
    fs.parity(ax, 1.0, "h")
    base = XPOS[(1, 1)]
    for name, vals in series.items():
        y = dict(zip(SCALES, vals))
        kw = fs.line(name, ms=4.4)
        lab = fs.METHODS[name]["tex"]
        if name == "pressure ridge":
            lab = "pressure ridge"
        if name == "dimensionless refit":
            lab = "dimensionless refit (post hoc)"
        for k, other in enumerate(((2, 1), (1, 2))):
            ax.plot([XPOS[other], base], [y[other], y[(1, 1)]], label=lab if k == 0 else None, **kw)
        log.append(f"(b) {name}: base={vals[0]:.13f} 2U={vals[1]:.13f} 2L={vals[2]:.13f}")
    ax.set_xticks([-1, 0, 1], [r"$2U$", "base", r"$2L$"])
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(0.90, 1.09)        # the top tick label must not sit in the corner of the panel label
    ax.set_yticks([0.92, 0.96, 1.00, 1.04, 1.08])
    ax.set_ylabel("pressure error /\nsame-target constant")
    ax.set_xlabel("scale at fixed Reynolds number")
    handles, _ = ax.get_legend_handles_labels()
    return src16, handles


# ---------------------------------------------------------------------------
# (c) deployment cost
# ---------------------------------------------------------------------------
NETS = ("R_D-A", "R_S-A", "R_D-B", "R_S-B", "R_D-C", "R_S-C")
COMPARATORS = (("matched constant", "same-target constant", -0.15),
               ("descriptor ridge", "descriptor ridge", 0.15))


def panel_cost(axes, log):
    with (VER / "deployment_plot_data.csv").open(newline="") as stream:
        rows = list(csv.DictReader(line for line in stream if not line.startswith("#")))
    assert len(rows) == 24
    for ax, start in zip(axes, ("warm", "cold")):
        fs.parity(ax, 1.0, "v")
        for comp, name, off in COMPARATORS:
            for i, net in enumerate(NETS):
                (r,) = [r for r in rows if r["start"] == start and r["comparator"] == comp
                        and r["row_label"] == net]
                v = float(r["gm_wall_ratio_point"])
                lo, hi = float(r["ci95_lower_q0025"]), float(r["ci95_upper_q0975"])
                kw = fs.marker(name, ms=4.4)
                ax.errorbar([v], [i + off], xerr=[[v - lo], [hi - v]], capsize=1.6,
                            elinewidth=0.8, capthick=0.8, ecolor=kw["color"], **kw)
                log.append(f"(c) {start} {net} vs {comp}: {v:.13f} [{lo:.13f}, {hi:.13f}] "
                           f"grids {r['common_completed_grids']}/{r['grids_registered']}")
        ax.set_xlim(0.995, 1.16)
        ax.set_xticks([1.0, 1.05, 1.10, 1.15], ["1.00", "1.05", "1.10", "1.15"])
        ax.set_ylim(5.55, -0.75)
        ax.text(0.98, 0.99, f"{start} start", transform=ax.transAxes, ha="right", va="top",
                fontsize=fs.TICK_PT, color=fs.DARK_GREY)
        ax.set_xlabel("wall time, network / control")
    labels = [r"$R_D$-A", r"$R_S$-A", r"$R_D$-B", r"$R_S$-B", r"$R_D$-C", r"$R_S$-C"]
    axes[0].set_yticks(range(6), labels)
    axes[1].set_yticks(range(6), labels)
    axes[1].tick_params(axis="y", labelleft=False)
    handles = [fs.handle("same-target constant"),
               fs.handle("descriptor ridge"),
               Line2D([], [], color=fs.DARK_GREY, lw=0.8, marker="|", ms=4, mew=0.8,
                      label="95\\% interval" if fs.BACKEND == "usetex" else "95% interval")]
    return handles


def production(out: Path, log: list[str]):
    W, H = fs.size(1.0, 4.75)
    fig = plt.figure(figsize=(W, H))
    left, right = 0.175, 0.985
    a = fig.add_axes([0.195, 0.615, 0.385, 0.35])
    b = fig.add_axes([0.715, 0.615, right - 0.715, 0.35])
    c1 = fig.add_axes([0.10, 0.13, 0.415, 0.285])
    c2 = fig.add_axes([0.10 + 0.415 + 0.055, 0.13, 0.415, 0.285])
    ha = panel_ridge(a, log)
    src16, hb = panel_similarity(b, log)
    hc = panel_cost((c1, c2), log)
    top = hb + ha[1:]
    fig.legend(handles=top, loc="center", bbox_to_anchor=(0.55, 0.507), ncol=3,
               handlelength=2.6, columnspacing=1.2)
    fig.legend(handles=hc, loc="center", bbox_to_anchor=(0.55, 0.022), ncol=3,
               columnspacing=1.6)
    for ax, letter in ((a, "a"), (b, "b"), (c1, "c")):
        fs.panel_label(ax, letter)
    fs.save(fig, out / "production_scorecard.pdf")
    return src16


# ---------------------------------------------------------------------------
# cylinder
# ---------------------------------------------------------------------------
FUNCTIONALS = (("lift_amplitude", "CL", "amplitude", "lift amplitude"),
               ("pressure_minimum", "dp", "min", r"minimum $\Delta p$"),
               ("pressure_maximum", "dp", "max", r"maximum $\Delta p$"))
ARMS = (("sh", "SH"), ("mrss", "metric"), ("fixed", "tuned pair"),
        ("rdeploy_0", "R_D"), ("rdeploy_1", "R_D"), ("rdeploy_2", "R_D"),
        ("rsecant_0", "R_S"), ("rsecant_1", "R_S"), ("rsecant_2", "R_S"))
YARM = [0, 1, 2, 3.3, 4.1, 4.9, 6.2, 7.0, 7.8]
# Fit k (arm suffix _0, _1, _2) was trained on corpus k; the supplement names corpora 0, 1, 2 A, B, C
# (the model files used in these runs carry "corpus": k and have the SHA-256 of the fits of that study).
YLAB = ["SH", "metric", "tuned pair", r"$R_D$-A", r"$R_D$-B", r"$R_D$-C",
        r"$R_S$-A", r"$R_S$-B", r"$R_S$-C"]
DT_OFF = {0.005: -0.17, 0.0025: 0.17}


def _keep(cycles):
    """The per-cycle values the figure uses (lift amplitude, pressure-difference extrema)."""
    out = {}
    for _, k, q, _ in FUNCTIONALS:
        out.setdefault(k, {})[q] = cycles[k][q]
    return out


def extract(archive=None):
    """Store the per-cycle values of the periodic cylinder runs and references, and the refit replay."""
    import shutil
    summary = json.loads((VER / "dfg_summary_results.json").read_text())
    shas = summary["source_sha256"]
    src = ea.Sources(ARCHIVE_SOURCES, DATA, archive)
    finer_p, ladder_p, ref_p, rep_p = (src["dfg_finer"], src["dfg_ladder"], src["dfg_reference"],
                                       src["refit16_replay"])
    assert sha256(finer_p) == shas["spatial_results.json"]
    assert sha256(ref_p) == shas["official_periodic_summary.json"]
    assert sha256(ladder_p) == SHA_LADDER
    assert sha256(rep_p) == SHA_REFIT16
    finer = json.loads(finer_p.read_text())
    ladder = json.loads(ladder_p.read_text())
    official = json.loads(ref_p.read_text())

    def run(r):
        cycles = r["quadrature"]["periodic"]["cycles"]
        return dict(arm=r["arm"], dt=r["case"]["dt"], level=r["case"]["level"], order=r["case"]["order"],
                    gate_passed=r["gate"]["passed"], qualified=r["quadrature"]["periodic"]["qualified"],
                    cycles=[_keep(c) for c in cycles])

    used = [r for r in ladder if r["case"]["level"] == "fine" and r["case"]["order"] == 1]

    out = dict(note="per-cycle lift amplitude and front-to-rear pressure-difference extrema of the "
                    "periodic cylinder runs (Q1; finer: 74 250 cells; ladder: its 33 000-cell runs) and of "
                    "the computed FEATFLOW references; unchanged values of the archived records",
               source_sha256={"spatial_results.json": sha256(finer_p),
                              "periodic_results.json": sha256(ladder_p),
                              "official_periodic_summary.json": sha256(ref_p)},
               finer=[run(r) for r in finer],
               ladder=[run(r) for r in used],
               references=[dict(level=r["level"], time_tag=r["time_tag"], cycles=_keep(r["cycles"]))
                           for r in official["records"]])
    DATA.mkdir(parents=True, exist_ok=True)
    CYCLES.write_text(json.dumps(out, indent=1) + "\n")
    shutil.copyfile(rep_p, REFIT16)
    (DATA / "README.md").write_text("\n".join([
        "# Production-solver figures: stored inputs from the authors' archive", "",
        "* `cylinder_cycles.json`: per-cycle values used by `cylinder.pdf`, taken unchanged from "
        f"`spatial_results.json` (SHA-256 `{sha256(finer_p)}`), `periodic_results.json` (SHA-256 "
        f"`{sha256(ladder_p)}`) and `{src.relative('dfg_reference')}` (SHA-256 `{sha256(ref_p)}`).",
        f"* `rep16.json`: unchanged copy of the replay of the post hoc 16-input refit (SHA-256 "
        f"`{sha256(rep_p)}`), produced by `verification/similarity/posthoc/`.", ""]))


def cycle_mean(record):
    cycles = record["cycles"]
    assert len(cycles) == 6
    return {m: statistics.mean(c[k][q] for c in cycles) for m, k, q, _ in FUNCTIONALS}


def cylinder(out: Path, args, log: list[str]):
    summary = json.loads((VER / "dfg_summary_results.json").read_text())
    shas = summary["source_sha256"]
    stored = json.loads(CYCLES.read_text())
    assert stored["source_sha256"]["spatial_results.json"] == shas["spatial_results.json"]
    assert stored["source_sha256"]["official_periodic_summary.json"] == shas["official_periodic_summary.json"]
    assert stored["source_sha256"]["periodic_results.json"] == SHA_LADDER
    finer, ladder = stored["finer"], stored["ladder"]
    refs = {(r["level"], r["time_tag"]): r["cycles"] for r in stored["references"]}
    assert len(finer) == 18 and all(r["gate_passed"] and r["qualified"] for r in finer)
    fine = {(r["arm"], r["dt"]): cycle_mean(r) for r in finer}
    coarse = {(r["arm"], r["dt"]): cycle_mean(r) for r in ladder
              if r["level"] == "fine" and r["order"] == 1}
    assert set(coarse) == set(fine)

    # implied ratios must equal the archived ratios of the former figure
    nchk = 0
    for row in summary["method_step_reference_rows"]:
        ref = refs[tuple(row["reference"])]
        for m, k, q, _ in FUNCTIONALS:
            e = abs(fine[row["arm"], row["dt"]][m] - ref[k][q])
            e0 = abs(fine["sh", row["dt"]][m] - ref[k][q])
            assert abs(e / e0 - row[m]) < 1e-12, (row, m)
            nchk += 1
    log.append(f"cylinder: {nchk} implied ratios equal dfg_summary_results.json (|diff| < 1e-12)")

    primary = refs[tuple(summary["primary_reference"])]
    fig, axes = plt.subplots(1, 3, figsize=fs.size(1.0, 2.55), sharey=True)
    fig.subplots_adjust(left=0.105, right=0.99, top=0.845, bottom=0.17, wspace=0.10)
    pct = "\\%" if fs.BACKEND == "usetex" else "%"
    for ax, (m, k, q, label), letter in zip(axes, FUNCTIONALS, "abc"):
        datum = primary[k][q]
        fs.parity(ax, 0.0, "v")
        for yrow, (arm, name) in zip(YARM, ARMS):
            for dt, off in DT_OFF.items():
                y = yrow + off
                e = 100 * (fine[arm, dt][m] - datum) / datum
                e0 = 100 * (coarse[arm, dt][m] - datum) / datum
                ax.add_patch(Rectangle((min(e, e0), y - 0.11), abs(e - e0), 0.22,
                                       color=fs.LIGHT_GREY, lw=0, zorder=1))
                ax.plot([e0, e0], [y - 0.13, y + 0.13], color=fs.DARK_GREY, lw=0.9, zorder=1.5)
                kw = fs.marker(name, ms=4.2, zorder=3)
                kw.update(mfc="white" if dt == 0.005 else fs.METHODS[name]["color"])
                ax.plot([e], [y], **kw)
                log.append(f"cylinder {m} {arm} dt={dt}: 74250 cells {e:+.4f}% ; "
                           f"33000 cells {e0:+.4f}%")
        ax.set_xlabel(f"error in {label} ({pct})")
        fs.panel_label(ax, letter)
    for ax in axes:                      # one scale for the three functionals
        ax.set_xlim(-1.2, 0.06)
        ax.set_xticks([-1.2, -0.9, -0.6, -0.3, 0.0])
    for ax in axes:
        if fs.BACKEND == "usetex":
            ax.set_xticklabels([("$-$" if t < 0 else "") + f"{abs(t):g}" for t in ax.get_xticks()])
    axes[0].set_yticks(YARM, YLAB)
    axes[0].set_ylim(max(YARM) + 0.5, min(YARM) - 0.5)
    for ax in axes:
        ax.tick_params(axis="y", length=0)
    handles = [Line2D([], [], marker="o", ms=4.2, ls="none", mfc="white", mec="black", mew=0.8,
                      label=r"$\Delta t=0.005$"),
               Line2D([], [], marker="o", ms=4.2, ls="none", mfc="black", mec="black", mew=0.8,
                      label=r"$\Delta t=0.0025$"),
               Line2D([], [], marker="|", ms=7, mew=0.9, ls="none", color=fs.DARK_GREY,
                      label="33\\,000 cells" if fs.BACKEND == "usetex" else "33 000 cells"),
               Rectangle((0, 0), 1, 1, color=fs.LIGHT_GREY, lw=0,
                         label="change from 33\\,000 to 74\\,250 cells" if fs.BACKEND == "usetex"
                         else "change from 33 000 to 74 250 cells")]
    fs.top_legend(fig, handles, x=0.55, columnspacing=1.6)   # one row above the panels, as in every figure
    fs.save(fig, out / "cylinder.pdf")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extract", action="store_true",
                    help="rebuild the stored cylinder and refit data from the authors' archive")
    ea.add_option(ap)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--log", type=Path, default=None, help="write the plotted values here")
    args = ap.parse_args()
    if args.extract:
        extract(args.archive)
    log: list[str] = [f"font backend: {fs.BACKEND}"]
    src16 = production(args.out, log)
    log.append(f"16-input refit source: {src16.relative_to(ROOT)}")
    cylinder(args.out, args, log)
    text = "\n".join(log) + "\n"
    if args.log:
        args.log.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
