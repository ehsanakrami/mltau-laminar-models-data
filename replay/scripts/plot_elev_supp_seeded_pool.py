#!/usr/bin/env python3
"""SH-seeded searches on three training cases: uniform pool and spatial endpoints.

supp_seeded_pool.pdf
    Velocity-error ratio (x) and mean-free pressure-error ratio (y), both
    relative to SH, of every captured uniform-multiplier trial of the two
    SH-seeded searches (objectives E_V and E_VP, pooled) and of the selected
    points: best feasible uniform trial in pressure, the uniform multipliers
    selected for E_V and E_VP, and the spatial endpoints of the E_V and E_VP
    searches.  Trials are classed as feasible (velocity and pressure not
    above SH, divergence at most 1.2 SH, accepted tail), failing the
    divergence limit, or failing another condition.  The three panels share
    linear limits; trials beyond them are drawn as arrow heads on the frame
    and counted.  A dotted line marks the pressure ratio of the best feasible
    uniform trial.

Data: verification/supp_figure_data/seeded_pool/ -- seeded_pool_points.json
(the plotted model, produced by ``--extract --archive DIR`` from the authors'
archive with the archived pure data
model of the original figure) and the two archived input records it was
computed from (unchanged copies; README there).  The script recomputes every
plotted ratio from the input records and stops on any difference.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
from pathlib import Path

import figstyle as fs
import elev_supp_linetools as lt
import elev_archive as ea

fs.use()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "verification" / "supp_figure_data" / "seeded_pool"
OUT = ROOT / "figures" / "elev_20261213"
#: authors' archive (read only; --extract only): paths relative to the archive directory
ARCHIVE_SOURCES = {"audit": "runs/2026-10-10_mltau_research_audit",
                   "model": "runs/2026-10-10_mltau_research_audit/code_data/"
                            "pressure_velocity_candidate_map_v1/candidate_map.py"}
POOL = "FULL_UNIFORM_PRESSURE_POOL_ACTUAL_STANDALONE_FE_V2.json"
PRIMARY = "ORIGINAL_ENDPOINT_INDEPENDENT_FE_ACTUAL_5326789_V1.json"
PINS = {POOL: "63352bc0fad9294b09e9012a28871230084c5e0066f80bad690d6625218642f8",
        PRIMARY: "05546e17da0a9e7f80df1d0ee669312dca3e34dfc573fa272ddaea54edb936e5"}
# footer values of the original figure (U/SH | P/SH, four decimals)
OLD = {0: {"Pmin": (0.7554, 0.8530), "V": (0.4414, 0.9910), "VP": (0.3748, 0.2978)},
       1: {"Pmin": (0.6919, 0.5501), "V": (0.4404, 0.8821), "VP": (0.5208, 0.5454)},
       2: {"Pmin": (0.4837, 0.4630), "V": (0.4837, 0.4630), "VP": (0.4837, 0.4630)}}
XLIM, YLIM = (0.0, 1.12), (0.0, 1.12)

BLUE, ORANGE = fs.OKABE_ITO["blue"], fs.OKABE_ITO["orange"]
HSTYLE = {  # selected points
    "Pmin": dict(marker="*", ms=8.0, mfc="black", mec="black", label="best feasible uniform"),
    "cV": dict(marker="^", ms=5.2, mfc="white", mec=ORANGE, label=r"uniform, selected for $E_V$"),
    "cVP": dict(marker="D", ms=4.6, mfc="white", mec=ORANGE, label=r"uniform, selected for $E_{VP}$"),
    "V": dict(marker="^", ms=5.2, mfc=BLUE, mec=BLUE, label=r"spatial endpoint, $E_V$"),
    "VP": dict(marker="D", ms=4.6, mfc=BLUE, mec=BLUE, label=r"spatial endpoint, $E_{VP}$"),
}
CSTYLE = {  # pool classes
    "E": dict(marker="o", ms=3.2, mfc="white", mec="#4D4D4D", mew=0.6, label="uniform, feasible"),
    "D": dict(marker="x", ms=3.6, mfc="none", mec=fs.OKABE_ITO["vermilion"], mew=0.8,
              label="uniform, divergence limit fails"),
    "O": dict(marker="+", ms=4.0, mfc="none", mec="#5A5A5A", mew=0.7,
              label="uniform, other condition fails"),
}


def extract(archive=None):
    sources = ea.Sources(ARCHIVE_SOURCES, DATA, archive)
    ARCH, MODEL_SRC = sources["audit"], sources["model"]
    DATA.mkdir(parents=True, exist_ok=True)
    lines = ["# SH-seeded searches: uniform pool and spatial endpoints", ""]
    for name, pin in PINS.items():
        digest = lt.sha256(ARCH / name)
        assert digest == pin, name
        shutil.copyfile(ARCH / name, DATA / name)
        lines.append(f"* `{name}`: unchanged copy of `{sources.relative('audit')}/{name}` in the "
                     f"authors' archive (SHA-256 `{digest}`)")
    spec = importlib.util.spec_from_file_location("candidate_map", MODEL_SRC)
    cm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cm)
    model = cm.data_model(cm.strict_json((DATA / POOL).read_text()),
                          cm.strict_json((DATA / PRIMARY).read_text()))
    keep = []
    for c in model["cases"]:
        pts = [dict(x=p["x"], y=p["y"], arm=p["arm"], coefficient=p["coefficient"],
                    cls="E" if p["eligible"] else ("D" if "div_L2" in p["ineligibility_reasons"] else "O"),
                    reasons=p["ineligibility_reasons"]) for p in c["points"]]
        hl = {k: dict(x=v["x"], y=v["y"], arm=v["arm"], eligible=v["eligible"],
                      coefficient=v.get("coefficient")) for k, v in c["highlights"].items()}
        keep.append(dict(case=c["case"], captured=c["captured_count"], plotted=c["plotted_count"],
                         unplotted=c["failed_norm_count"], points=pts, highlights=hl,
                         coincident=c["coincident_highlights"]))
    (DATA / "seeded_pool_points.json").write_text(json.dumps(dict(
        note="plotted model of the seeded-pool figure; ratios relative to SH, quadrature order 20",
        cases=keep), indent=1) + "\n")
    lines += ["* `seeded_pool_points.json`: the plotted model, computed from the two records by the",
              f"  archived pure data model `{sources.relative('model')}` (SHA-256 "
              f"`{lt.sha256(MODEL_SRC)}`)."]
    (DATA / "README.md").write_text("\n".join(lines) + "\n")


def check(model, log):
    """Recompute every plotted ratio from the copied records."""
    pool = json.loads((DATA / POOL).read_text())
    prim = json.loads((DATA / PRIMARY).read_text())
    n = 0
    for c, item, wit in zip(model["cases"], pool["cases"], prim["cases"]):
        sh = item["SH"]["metrics"]["20"]
        fresh = {e["candidate"]["arm"]: e["fresh_FE"]["metrics"]["20"] for e in item["candidates"]
                 if e["fresh_FE"] is not None and e["original_objective_gate"]}
        assert len(fresh) == len(c["points"])
        for p in c["points"]:
            m = fresh[p["arm"]]
            assert abs(m["velocity_L2"] / sh["velocity_L2"] - p["x"]) < 1e-14
            assert abs(m["p_L2"] / sh["p_L2"] - p["y"]) < 1e-14
            n += 1
        for role, lab in zip(("scalar_V", "scalar_VP", "spatial_V", "spatial_VP"), ("cV", "cVP", "V", "VP")):
            m = wit["primary"][role]["independent_FE"]["metrics"]["20"]
            assert abs(m["velocity_L2"] / sh["velocity_L2"] - c["highlights"][lab]["x"]) < 1e-14
            assert abs(m["p_L2"] / sh["p_L2"] - c["highlights"][lab]["y"]) < 1e-14
            n += 1
        best = min((p for p in c["points"] if p["cls"] == "E"), key=lambda p: p["y"])
        assert best["arm"] == c["highlights"]["Pmin"]["arm"]
    log.append(f"check: {n} plotted ratios recomputed from the copied records (|diff| < 1e-14)")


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
    model = json.loads((DATA / "seeded_pool_points.json").read_text())
    check(model, log)
    fig, axes = plt.subplots(1, 3, figsize=fs.size(1.0, 2.95, supplement=True), sharey=True)
    fig.subplots_adjust(left=0.085, right=0.99, top=0.92, bottom=0.37, wspace=0.20)
    desc = []
    for i, (ax, c) in enumerate(zip(axes, model["cases"])):
        case = c["case"]
        name = "Kovasznay" if case["family"] == "kov" else "MMS"
        desc.append(rf"{name}, ${case['nx']}\times{case['ny']}$, $\nu={case['nu']:g}$")
        fs.parity(ax, 1.0, "h")
        fs.parity(ax, 1.0, "v")
        pmin = c["highlights"]["Pmin"]
        ax.axhline(pmin["y"], color=fs.DARK_GREY, lw=0.6, ls=(0, (1, 1.2)), zorder=1)
        outside = 0
        counts = {"E": 0, "D": 0, "O": 0}
        for p in c["points"]:
            counts[p["cls"]] += 1
            x, y = p["x"], p["y"]
            if x > XLIM[1] or y > YLIM[1]:
                outside += 1
                xc, yc = min(x, XLIM[1] - 0.006), min(y, YLIM[1] - 0.006)
                mk = ">" if x > XLIM[1] and y <= YLIM[1] else ("^" if y > YLIM[1] and x <= XLIM[1] else "^")
                ax.plot([xc], [yc], marker=mk, ms=3.0, ls="none", mfc=CSTYLE[p["cls"]]["mec"],
                        mec=CSTYLE[p["cls"]]["mec"], mew=0.4, clip_on=False, zorder=2)
                continue
            st = {k: v for k, v in CSTYLE[p["cls"]].items() if k != "label"}
            ax.plot([x], [y], ls="none", zorder=2, **st)
        for k in ("cV", "cVP", "Pmin", "V", "VP"):
            h = c["highlights"][k]
            st = {kk: v for kk, v in HSTYLE[k].items() if kk != "label"}
            ax.plot([h["x"]], [h["y"]], ls="none", mew=0.9, zorder=4 if k != "Pmin" else 3, **st)
            o = OLD[i].get(k)
            if o:
                assert round(h["x"], 4) == o[0] and round(h["y"], 4) == o[1], (i, k, h)
        ax.plot([1.0], [1.0], **fs.marker("SH", ms=5.4, zorder=4))
        if c["coincident"]:
            fs.annotate(ax, pmin["x"], pmin["y"], "all five\ncoincide", dx_pt=7, dy_pt=-8,
                        ha="left", va="top", color="black", linespacing=1.0)
        if outside:
            ax.text(0.97, 0.03, f"{outside} beyond the axes", transform=ax.transAxes, ha="right",
                    va="bottom", fontsize=fs.TICK_PT, color=fs.DARK_GREY)
        ax.set_xlim(*XLIM)
        ax.set_ylim(*YLIM)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
        ax.set_xlabel(r"$e_u/e_u^{\mathrm{SH}}$")
        ax.text(1.0, 1.0, desc[-1], transform=ax.transAxes, ha="right", va="bottom",
                fontsize=fs.TICK_PT, color=fs.DARK_GREY)
        fs.panel_label(ax, "abc"[i])
        hl = c["highlights"]
        log.append(f"({'abc'[i]}) {c['case']['name']}: captured {c['captured']}, plotted {c['plotted']}, "
                   f"no accepted norm {c['unplotted']}; feasible {counts['E']}, divergence fails "
                   f"{counts['D']}, other fails {counts['O']}; beyond axes {outside}")
        for k in ("Pmin", "cV", "cVP", "V", "VP"):
            log.append(f"    {k}: e_u/SH={hl[k]['x']:.6f} e_p/SH={hl[k]['y']:.6f}"
                       + (f" c={hl[k]['coefficient']:.6g}" if hl[k].get("coefficient") else ""))
        for p in c["points"]:
            log.append(f"    trial {p['arm']}: c={p['coefficient']:.6g} x={p['x']:.6f} y={p['y']:.6f} "
                       f"class={p['cls']}")
    axes[0].set_ylabel(r"$e_p/e_p^{\mathrm{SH}}$")
    handles = [Line2D([], [], ls="none", **{k: v for k, v in CSTYLE[c].items()}) for c in "EDO"]
    handles += [Line2D([], [], ls="none", mew=0.9, **HSTYLE[k]) for k in ("Pmin", "cV", "cVP", "V", "VP")]
    handles.append(fs.handle("SH"))
    handles.append(Line2D([], [], color=fs.DARK_GREY, lw=0.6, ls=(0, (1, 1.2)),
                          label="its pressure ratio"))
    order = [0, 1, 2, 8, 3, 9, 4, 5, 6, 7]
    handles = [handles[i] for i in order]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.54, -0.01),
               columnspacing=1.3, handletextpad=0.3)
    lt.save_subset(fig, args.out / "supp_seeded_pool.pdf")
    log.write(args.log)


if __name__ == "__main__":
    main()
