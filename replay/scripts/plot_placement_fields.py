"""Figure of Section 6.1: where the per-cell field differs from the per-case pair, and what it removes.

Case: chosen by a rule fixed before the figure was drawn: among the two-dimensional ceiling cases with a per-cell
ceiling on record (both starts) on the test flows of the rules (groups i, ii) at n = 32, the case whose ratio of the
pressure error of the per-cell field to that of the per-case pair is closest to the median over those cases (not the
most favourable one); if no n = 32 case is on record yet, the same rule over the n = 16 cases, then over any mesh.
Fields (all from the records, recomputed here by four solves of the same discrete problem):
  (a)-(c) momentum multiplier c_M of the per-case pair (uniform), of the deployed affine rule R3 (evaluated on the SH
          solution of the case, as deployed) and of the per-cell field (log multipliers stored with the ceiling), on
          one logarithmic colour scale; the continuity multipliers are summarized in the value log;
  (d)-(g) root-mean-square mean-free pressure error of each cell relative to the norm of the exact pressure, for SH,
          the per-case pair, R3 and the per-cell field, on one logarithmic colour scale.
Value log: verification/headroom/results/placement_fields_values.json (read by make_placement_tex.py).
Usage: python3 scripts/plot_placement_fields.py [--res DIR] [--png preview.png]
Output: figures/elev_20261213/placement_fields.pdf
"""
import argparse
import json
import math
import pathlib
import subprocess
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
HDIR = ROOT / "verification" / "headroom"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HDIR))
import figstyle as fs  # noqa: E402
import make_placement_tex as mp  # noqa: E402

fs.use()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

OUT = ROOT / "figures" / "elev_20261213" / "placement_fields.pdf"
FLOWS = [json.dumps(f) for f in mp.X3FLOWS]


def select(res):
    recs, _ = mp.read_jsonl(res / "x3" / "2d.jsonl")
    A = {}
    for r in recs:
        if r["item"] == "a":
            A.setdefault(json.dumps([r["flow"], r["nu"], r["grid"]]), {})[r["start"]] = r
    cand = []
    for k, d in A.items():
        if not {"pair", "SH"} <= set(d):
            continue
        good = [r for r in d.values() if "failure" not in r and mp.okd(mp.entries(r, "end")[0]["scores"])]
        if not good:
            continue
        best = min(good, key=lambda r: mp.entries(r, "end")[0]["scores"]["F"])
        e = mp.entries(best, "end")[0]
        f, nu, g = json.loads(k)
        if json.dumps(f) not in FLOWS:
            continue
        cand.append(dict(key=k, flow=f, nu=nu, grid=g, rec=best, case=e["case"],
                         ratio=e["scores"]["p"] / e["case"]["pair_scores"]["p"]))
    for n, why in ((32, "$n=32$"), (16, "$n=16$"), (None, "any mesh (no case with $n=32$ or $16$ on record)")):
        S = [c for c in cand if n is None or c["grid"][0] == n]
        if S:
            med = float(np.median([c["ratio"] for c in S]))
            pick = min(S, key=lambda c: (abs(math.log(c["ratio"] / med)), c["key"]))
            return pick, len(S), med, why
    return None, 0, None, None


def cell_error(prob, z, norm_p):
    w, N, D, e, ge, dv, r = prob.fields(z)
    area = float(np.prod(prob.hx))
    p2 = (r ** 2 * w).sum(1)
    idx = np.rint(prob.lo / prob.hx).astype(int)
    img = np.zeros(prob.grid[::-1])
    img[idx[:, 1], idx[:, 0]] = np.sqrt(p2 / area) / norm_p
    g = np.array(prob.grid)
    wall = np.any((idx < 2) | (idx >= g - 2), axis=1)
    return img, float(p2[wall].sum() / p2.sum()), idx


def to_img(prob, v, idx):
    img = np.zeros(prob.grid[::-1])
    img[idx[:, 1], idx[:, 0]] = v
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=pathlib.Path, default=HDIR / "results")
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    ap.add_argument("--values", type=pathlib.Path, default=HDIR / "results" / "placement_fields_values.json")
    ap.add_argument("--png", type=pathlib.Path)
    a = ap.parse_args()
    pick, ncand, med, why = select(a.res)
    if pick is None:
        raise SystemExit("no per-cell ceiling on record yet")
    import study
    from run_x3 import problem
    from run_x4 import field_of, load_rules
    flow, nu, grid = pick["flow"], pick["nu"], pick["grid"]
    prob = problem(flow, nu, grid)
    norm_p = pick["case"]["floors"]["norm_p"]
    ones = np.ones((prob.ne, 2))
    zSH, sSH = study.evaluate(prob, ones)
    pair = np.array(pick["case"]["pair"])
    zP, sP = study.evaluate(prob, ones * pair)
    rules, _ = load_rules(a.res / "x4" / "2d", "2d")
    kind, par, _ = rules["R3"]
    mR = field_of(kind, par, study.cell_features(prob, zSH))
    zR, sR = study.evaluate(prob, mR)
    logm = np.load(a.res / "x3" / "arrays_2d" / pick["rec"]["npz"])["logm"]
    mC = np.exp(logm)
    zC, sC = study.evaluate(prob, mC)
    imgs, shares = {}, {}
    for nm, z in (("SH", zSH), ("Pair", zP), ("Rule", zR), ("Cell", zC)):
        imgs[nm], shares[nm], idx = cell_error(prob, z, norm_p)
    # checks against the records
    rec_p = mp.entries(pick["rec"], "end")[0]["scores"]["p"]
    check = dict(percell_p_rel_diff=abs(sC["p"] / rec_p - 1), pair_p_rel_diff=abs(sP["p"] / pick["case"]["pair_scores"]["p"] - 1),
                 SH_p_rel_diff=abs(sSH["p"] / pick["case"]["SH"]["p"] - 1))
    g = np.array(grid)
    wall1 = np.any((idx < 1) | (idx >= g - 1), axis=1)
    vals = dict(case=dict(flow=flow, nu=nu, grid=grid), case_tex=f"{mp.flow_tex(flow)}, $\\nu={nu:g}$, $n={grid[0]}$",
                why=(f"the median of the pressure ratio of the per-cell field to the per-case pair over the {ncand} cases "
                     f"at {why}"), candidates=ncand, median_ratio=med,
                wall_share={"SH": shares["SH"], "Pair": shares["Pair"], "Rule": shares["Rule"], "Cell": shares["Cell"]},
                ratios={"SH": sSH["p"] / sP["p"], "Rule": sR["p"] / sP["p"], "Cell": sC["p"] / sP["p"]},
                ratios_u={"SH": sSH["u"] / sP["u"], "Rule": sR["u"] / sP["u"], "Cell": sC["u"] / sP["u"]},
                pair=pair.tolist(), rule_cM_ratio=float(mR[:, 0].max() / mR[:, 0].min()),
                rule_cM_logstd=float(np.log(mR[:, 0]).std()), rule_cM_gm=float(np.exp(np.log(mR[:, 0]).mean())),
                cell_cM_wall1=float(np.exp(np.log(mC[wall1, 0]).mean())), cell_cM_int=float(np.exp(np.log(mC[~wall1, 0]).mean())),
                rule_cM_wall1=float(np.exp(np.log(mR[wall1, 0]).mean())), rule_cM_int=float(np.exp(np.log(mR[~wall1, 0]).mean())),
                cell_cC_on_bound=float(np.mean(logm[:, 1] <= math.log(1 / 128) + 1e-9)),
                rule_cC_on_bound=float(np.mean(np.log(mR[:, 1]) <= math.log(1 / 128) + 1e-9)), checks=check)
    a.values.write_text(json.dumps(vals, indent=1))
    # ---- figure: two aligned rows of four maps, one colour bar per row
    from matplotlib.ticker import FuncFormatter
    fig = plt.figure(figsize=fs.size(1.0, 3.75))
    geo = dict(left=0.035, right=0.865, wspace=0.13)
    top = fig.add_gridspec(1, 4, bottom=0.565, top=0.945, **geo)
    bot = fig.add_gridspec(1, 4, bottom=0.075, top=0.455, **geo)
    mimgs = [(r"per-case pair, $c_M$", to_img(prob, np.full(prob.ne, pair[0]), idx)),
             (r"R3, $c_M$", to_img(prob, mR[:, 0], idx)),
             (r"per-cell field, $c_M$", to_img(prob, mC[:, 0], idx)),
             (r"per-cell field, $c_C$", to_img(prob, mC[:, 1], idx))]
    mn = LogNorm(vmin=1 / 128, vmax=4.0)
    fmt = FuncFormatter(lambda v, _: f"{v:g}" if v >= 0.01 else r"$1/128$" if abs(v - 1 / 128) < 1e-9 else f"{v:g}")

    def frame(ax, lab):
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(0.6)
        ax.text(0.5, -0.03, lab, transform=ax.transAxes, ha="center", va="top", fontsize=8)
    axs = []
    for i, (lab, img) in enumerate(mimgs):
        ax = fig.add_subplot(top[0, i])
        im1 = ax.imshow(img, origin="lower", extent=(0, 1, 0, 1), cmap=fs.SEQUENTIAL, norm=mn, interpolation="nearest",
                        rasterized=True)
        frame(ax, lab)
        axs.append(ax)
    cax = fig.add_axes([0.88, 0.565, 0.012, 0.38])
    cb = fig.colorbar(im1, cax=cax, ticks=[1 / 128, 0.03, 0.1, 0.3, 1, 4])
    cb.ax.yaxis.set_major_formatter(fmt)
    cb.ax.tick_params(labelsize=7)
    cb.set_label("multiplier", labelpad=2)
    pmax = max(v.max() for v in imgs.values())
    pmin = max(min(v[v > 0].min() for v in imgs.values()), pmax / 1e3)
    pn = LogNorm(vmin=pmin, vmax=pmax)
    for i, (nm, lab) in enumerate((("SH", "SH"), ("Pair", "per-case pair"), ("Rule", "R3"), ("Cell", "per-cell field"))):
        ax = fig.add_subplot(bot[0, i])
        im2 = ax.imshow(np.clip(imgs[nm], pmin, None), origin="lower", extent=(0, 1, 0, 1), cmap=fs.SEQUENTIAL, norm=pn,
                        interpolation="nearest", rasterized=True)
        frame(ax, lab)
        axs.append(ax)
    cax2 = fig.add_axes([0.88, 0.075, 0.012, 0.38])
    cb2 = fig.colorbar(im2, cax=cax2, extend="min")
    cb2.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    cb2.ax.tick_params(labelsize=7)
    cb2.set_label(r"$(p_h-p^\star)/\lVert p^\star\rVert$, cell rms", labelpad=2)
    for ax, let in zip(axs, "abcdefgh"):
        fs.panel_label(ax, let)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fs.save(fig, a.out)
    if a.png:
        subprocess.run(["pdftoppm", "-png", "-r", "200", "-singlefile", str(a.out), str(a.png.with_suffix(""))],
                       check=True)
    print(json.dumps({k: v for k, v in vals.items() if k != "why"}, indent=0)[:1500])


if __name__ == "__main__":
    main()
