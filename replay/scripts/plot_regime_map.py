"""Figure of Section 5: what calibration recovers (regime map of the open study, two and three dimensions).

Data: the regime-map records read by make_calibration_tex (same files, same rule: a later record replaces an earlier
one with the same key, and a level (dimension, n) is used only if every case of its roster is on record).
Top row two dimensions, bottom row three dimensions:
  (a), (d) pressure error relative to the default SH against viscosity: geometric mean over the cases of each
           viscosity on which every plotted arm converged (3D: n <= 12, where the per-case pair was computed);
  (b), (e) momentum multiplier of the per-case pair on SH against cells per side, one line per viscosity: geometric
           mean over the flows that have a pair on every mesh of that viscosity; line c_M = 1/3;
  (c), (f) pressure error over the best-approximation error against cells per side at the largest viscosity,
           geometric mean over the flows on which the arm converged on every mesh (the same flows at every mesh).
Usage: python3 scripts/plot_regime_map.py [--png preview.png]
Output: figures/elev_20261213/regime_map.pdf and a value log verification/headroom/results/regime_map_values.json
"""
import json
import pathlib
import sys
from collections import defaultdict

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import figstyle as fs  # noqa: E402

fs.use()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ARMS = ["SH", "ST", "metric", "coth", "cal_SH"]
NAME = {"SH": "SH", "ST": "ST", "metric": "metric", "coth": "coth", "cal_SH": "per-case pair"}
OUT = ROOT / "figures" / "elev_20261213" / "regime_map.pdf"


def load(path):
    recs = []
    if not path.exists():
        return recs
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "arms" in r:
            recs.append(r)
    return recs


def ok(r, arm):
    a = r["arms"].get(arm)
    return isinstance(a, dict) and "p" in a and "u" in a


def gm(v):
    return float(np.exp(np.mean(np.log(v))))


def coth_ratio(P):
    """tau_coth / tau_SH at cell Peclet number P: (xi(P)/P) sqrt(1 + P^2), xi = coth P - 1/P."""
    P = np.asarray(P, float)
    small = P < 1e-3
    xi_over_P = np.where(small, 1 / 3 - P ** 2 / 45, (1 / np.tanh(np.where(small, 1, P)) - 1 / np.where(small, 1, P)) / np.where(small, 1, P))
    return xi_over_P * np.sqrt(1 + P ** 2)


def plain_ticks(ax, values, axis="y"):
    """Ticks at the given values of a logarithmic axis, labelled without exponents, limited to the data range."""
    lo, hi = ax.get_ylim() if axis == "y" else ax.get_xlim()
    lo, hi = min(lo, hi), max(lo, hi)
    vals = [v for v in values if lo <= v <= hi]
    lab = [f"{v:g}" for v in vals]
    if axis == "y":
        ax.set_yticks(vals)
        ax.set_yticklabels(lab)
    else:
        ax.set_xticks(vals)
        ax.set_xticklabels(lab)
    ax.minorticks_off()


CTL_EDGE = "#000000"          # post hoc arms: open marker of the law, black edge (fs.POSTHOC_EDGE convention)
DIFF = 0.02                   # control drawn where it differs from the registered value by more than 2 percent


def ctl_marker(ax, x, y, name, y_reg):
    """Open, black-edged marker of the law at the control value, joined to the registered value by a thin line."""
    m = fs.METHODS[name]["marker"]
    ax.plot([x, x], [y_reg, y], color=fs.DARK_GREY, lw=0.6, ls=(0, (1, 1)), zorder=4)
    ax.plot([x], [y], ls="none", marker=m, ms=4.4, mfc="white", mec=CTL_EDGE, mew=0.9, zorder=5)


def panels(recs, axs, log, tag, ctl=None):
    a, b, c = axs
    arms = [x for x in ARMS if any(ok(r, x) for r in recs)]
    # ---- (a) pressure error relative to SH against viscosity, common set of the plotted arms
    by_nu = defaultdict(list)
    for r in recs:
        if all(ok(r, x) for x in arms):
            by_nu[r["nu"]].append(r)
    nus = sorted(by_nu, reverse=True)
    log[tag + "_a"] = {"meshes": sorted({r["grid"][0] for v in by_nu.values() for r in v})}
    ally = []
    for arm in arms:
        if arm == "SH":
            continue
        y = [gm([r["arms"][arm]["p"] / r["arms"]["SH"]["p"] for r in by_nu[nu]]) for nu in nus]
        ally += y
        a.plot(nus, y, **fs.line(NAME[arm]))
        log[tag + "_a"][arm] = dict(nu=nus, ratio=y, cases=[len(by_nu[nu]) for nu in nus])
        if ctl:
            cb = defaultdict(list)
            for r in ctl:
                if all(ok(r, x) for x in arms):
                    cb[r["nu"]].append(r)
            for nu, yr in zip(nus, y):
                if cb.get(nu):
                    yc = gm([r["arms"][arm]["p"] / r["arms"]["SH"]["p"] for r in cb[nu]])
                    if abs(yc / yr - 1) > DIFF:
                        ctl_marker(a, nu, yc, NAME[arm], yr)
                        ally.append(yc)
                        log[tag + "_a"].setdefault("control", []).append(dict(arm=arm, nu=nu, registered=yr, control=yc,
                                                                               cases=len(cb[nu])))
    fs.parity(a, 1.0, "h")
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_ylim(min(ally + [1]) / 1.25, max(ally + [1]) * 1.25)
    a.invert_xaxis()
    a.set_xticks(nus)
    a.set_xticklabels([f"{nu:g}" if i % 2 == 0 else "" for i, nu in enumerate(nus)])
    a.minorticks_off()
    a.set_xlabel(r"viscosity $\nu$")
    a.set_ylabel(r"$e_p/e_p^{\mathrm{SH}}$")
    fs.log_ticks(a, [0.05, 0.1, 0.2, 0.3, 0.5, 1, 2], max_labels=6)
    # ---- (b) per-case momentum multiplier against cells per side, one line per viscosity
    pr = [r for r in recs if ok(r, "cal_SH") and "pair" in r["arms"]["cal_SH"]]
    pnus = sorted({r["nu"] for r in pr}, reverse=True)
    norm = LogNorm(vmin=min(pnus) / 1.6, vmax=max(pnus) * 1.15)
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(plt.get_cmap(fs.SEQUENTIAL)(np.linspace(0.0, 0.82, 256)))   # no near-white yellow
    log[tag + "_b"] = {}
    ally = []
    pmesh = sorted({r["grid"][0] for r in pr})
    for j, nu in enumerate(pnus):
        S = [r for r in pr if r["nu"] == nu]
        ns = sorted({r["grid"][0] for r in S})
        flows = defaultdict(dict)
        for r in S:
            flows[json.dumps(r["flow"])][r["grid"][0]] = r["arms"]["cal_SH"]["pair"][0]
        keep = [f for f, d in flows.items() if all(m in d for m in ns)]
        y = [gm([flows[f][m] for f in keep]) for m in ns]
        ally += y
        col = cmap(norm(nu))
        off = 2 ** ((j - (len(pnus) - 1) / 2) * 0.025)
        b.plot([m * off for m in ns], y, color=col, lw=1.1, marker=fs.METHODS["per-case pair"]["marker"], ms=3.6,
               mfc="white", mec=col, mew=0.9, zorder=3)
        if ctl:
            cfl = defaultdict(dict)
            for r in ctl:
                if r["nu"] == nu and ok(r, "cal_SH") and "pair" in r["arms"]["cal_SH"]:
                    cfl[json.dumps(r["flow"])][r["grid"][0]] = r["arms"]["cal_SH"]["pair"][0]
            for m, yr in zip(ns, y):
                if all(f in cfl and m in cfl[f] for f in keep):
                    yc = gm([cfl[f][m] for f in keep])
                    if abs(yc / yr - 1) > DIFF:
                        b.plot([m * off, m * off], [yr, yc], color=col, lw=0.6, ls=(0, (1, 1)), zorder=4)
                        b.plot([m * off], [yc], ls="none", marker=fs.METHODS["per-case pair"]["marker"], ms=3.8,
                               mfc="white", mec=CTL_EDGE, mew=0.9, zorder=5)
                        ally.append(yc)
                        log[tag + "_b"].setdefault("control", []).append(dict(nu=nu, n=m, registered=yr, control=yc))
        log[tag + "_b"][f"{nu:g}"] = dict(n=ns, gm_cM=y, flows=len(keep), flows_with_any_pair=len(flows),
                                          range=[[min(flows[f][m] for f in flows if m in flows[f]),
                                                  max(flows[f][m] for f in flows if m in flows[f])] for m in ns])
    b.axhline(1 / 3, zorder=1, **fs.CONSISTENT)
    b.set_xscale("log", base=2)
    b.set_yscale("log")
    b.set_xticks(pmesh)
    b.set_xticklabels([str(m) for m in pmesh])
    b.set_xlim(pmesh[0] / 1.25, pmesh[-1] * 1.25)
    b.set_ylim(min(ally + [1 / 3]) / 1.3, max(ally + [1 / 3]) * 1.3)
    b.minorticks_off()
    b.set_xlabel(r"cells per side $n$")
    b.set_ylabel(r"per-case $c_M$ on SH")
    fs.log_ticks(b, [0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 1])
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = plt.colorbar(sm, ax=b, pad=0.03, aspect=22, ticks=pnus)
    cb.ax.set_yticklabels([f"{v:g}" for v in pnus])          # every viscosity labelled (lines identified by shade)
    cb.ax.tick_params(labelsize=7, length=2)
    cb.ax.minorticks_off()
    cb.outline.set_linewidth(0.5)
    cb.ax.set_title(r"$\nu$", fontsize=8, pad=3)
    # ---- (c) pressure error over the best-approximation error at the largest viscosity
    top = max(r["nu"] for r in recs)
    sel = [r for r in recs if r["nu"] == top]
    ns = sorted({r["grid"][0] for r in sel})
    log[tag + "_c"] = dict(viscosity=top)
    ally = []
    for arm in arms:
        lad = defaultdict(dict)
        for r in sel:
            if arm in r["arms"]:
                lad[json.dumps(r["flow"])][r["grid"][0]] = r
        keep = [f for f, L in lad.items() if all(ok(q, arm) for q in L.values())]
        xs = sorted({m for f in keep for m in lad[f]})
        keep = [f for f in keep if all(m in lad[f] for m in xs)]
        ys = [gm([lad[f][m]["arms"][arm]["p"] / lad[f][m]["floors"]["p"] for f in keep]) for m in xs]
        ally += ys
        c.plot(xs, ys, **fs.line(NAME[arm]))
        log[tag + "_c"][arm] = dict(n=xs, ratio=ys, flows=len(keep))
        if ctl:
            cl = {(json.dumps(r["flow"]), r["grid"][0]): r for r in ctl if r["nu"] == top}
            for m, yr in zip(xs, ys):
                q = [cl.get((f, m)) for f in keep]
                if all(x is not None and ok(x, arm) for x in q):
                    yc = gm([x["arms"][arm]["p"] / x["floors"]["p"] for x in q])
                    if abs(yc / yr - 1) > DIFF:
                        ctl_marker(c, m, yc, NAME[arm], yr)
                        ally.append(yc)
                        log[tag + "_c"].setdefault("control", []).append(dict(arm=arm, n=m, registered=yr, control=yc))
    c.set_xscale("log", base=2)
    c.set_yscale("log")
    c.set_xticks(ns)
    c.set_xticklabels([str(m) for m in ns])
    c.set_ylim(min(ally) / 1.25, max(ally) * 1.25)
    c.minorticks_off()
    c.set_xlabel(r"cells per side $n$")
    c.set_ylabel(r"$e_p/\underline{e}_p$")
    fs.log_ticks(c, [1.5, 2, 3, 5, 7, 10, 20, 30, 50, 100], max_labels=6)
    return arms


def main():
    png = sys.argv[sys.argv.index("--png") + 1] if "--png" in sys.argv else None
    import make_calibration_tex as mc
    res = pathlib.Path(sys.argv[sys.argv.index("--res") + 1]) if "--res" in sys.argv else mc.H / "results"
    r2, _ = mc.levels(mc.load(mc.find_files(res, mc.CANDIDATES["x1_2d"]))[0], "2d")
    r3, _ = mc.levels(mc.load(mc.find_files(res, mc.CANDIDATES["x1_3d"]))[0], "3d")
    r2 = [r for r in r2 if "arms" in r]
    r3 = [r for r in r3 if "arms" in r]
    # post hoc start control: levels complete in the control; the registered curves are not restricted
    c2, L2 = mc.levels(mc.load(mc.find_files(res, mc.CTL["x1_2d"]))[0], "2d")
    c3, L3 = mc.levels(mc.load(mc.find_files(res, mc.CTL["x1_3d"]))[0], "3d")
    fig, axs = plt.subplots(2, 3, figsize=(fs.FULL, 4.55))
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.105, top=0.905, wspace=0.46, hspace=0.6)
    log = dict(cases_2d=len(r2), cases_3d=len(r3))
    arms = panels(r2, axs[0], log, "2d", c2 or None)
    panels(r3, axs[1], log, "3d", c3 or None)
    log["control_levels"] = {"2d": sorted({r["grid"][0] for r in c2}), "3d": sorted({r["grid"][0] for r in c3})}
    for ax, lab in zip(axs.ravel(), "abcdef"):
        fs.panel_label(ax, lab)
    for ax, text in ((axs[0, 0], "square cells"), (axs[1, 0], "cubic cells")):
        fs.tag(ax, text)                               # row identifier inside the panel, not a title
    hs = [fs.handle(NAME[x], with_line=True) for x in arms]
    hs.append(Line2D([], [], label=r"$c_M=\tfrac13$ ($\alpha=\tfrac1{12}$)", **fs.CONSISTENT))
    hs.append(Line2D([], [], ls="none", marker=fs.METHODS["per-case pair"]["marker"], ms=4.4, mfc="white",
                     mec=CTL_EDGE, mew=0.9, label="start control (post hoc)"))
    fig.legend(handles=hs, loc="upper center", ncol=len(hs), frameon=False, bbox_to_anchor=(0.53, 1.005),
               columnspacing=0.9, handlelength=2.0, handletextpad=0.4)
    fs.save(fig, OUT)
    (mc.H / "results" / "regime_map_values.json").write_text(json.dumps(log, indent=1))
    if png:
        import subprocess
        subprocess.run(["pdftoppm", "-png", "-r", "160", "-singlefile", str(OUT), str(pathlib.Path(png).with_suffix(""))], check=True)
    print(json.dumps(log, indent=1)[:3000])


if __name__ == "__main__":
    main()
