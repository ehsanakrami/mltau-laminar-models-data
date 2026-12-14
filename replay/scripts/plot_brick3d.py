"""Rebuild the post-calibration figure and supplement tables from the 3D records."""
import argparse
import json
import sys
from pathlib import Path
from matplotlib.lines import Line2D
from plot_cmame_verification import plt, np, STYLE, BLUE, ORANGE, GRAY, DATA, panel, save

ROOT = DATA/"brick3d"
sys.path.insert(0,str(ROOT))
from analyze import analyze

def draw(out,results):
    keys = ("SH","constant","grid","optimized")
    labels = ("SH","Same-target\nconstant","36-pair\nsearch","Continuous\nfit")
    titles = ("(a) Velocity error","(b) Pressure error","(c) Divergence")
    ranges = ((.645,1.065),(.315,1.486),(.86,1.43))
    ticks = ([.7,.8,.9,1],[.4,.7,1,1.3],[.9,1.,1.2,1.4])
    fig,axes = plt.subplots(1,3,figsize=(6.55,3.05))
    fig.subplots_adjust(left=.169,right=.985,top=.9,bottom=.235,wspace=.115)
    for j,ax in enumerate(axes):
        panel(ax,titles[j])
        ax.grid(False)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y",length=0,pad=7)
        for i in range(3):
            ax.axhline(i+.5,color="#dce1e4",lw=.6)
        ax.axvline(1,lw=.85,c=GRAY,ls=":")
        if j==2:
            ax.axvline(1.2,lw=.85,c=GRAY,ls="--")
        ax.set_xlim(*ranges[j])
        ax.set_xticks(ticks[j])
        ax.set_yticks(range(4),labels if j==0 else [""]*4)
        ax.set_ylim(3.55,-.53)
        for i,k in enumerate(keys):
            for dy,mode,col,marker in [(-.185,"original",BLUE,"o"),(.185,"fine",ORANGE,"s")]:
                r = results[mode]["paired"][k]
                x = np.asarray(r["ratios"])[:,j]
                y = i+dy
                assert len(x)==12 and x.min()>ranges[j][0] and x.max()<ranges[j][1]
                ax.plot(x,y+np.tile([-.098,0,.098,.098,0,-.098],2),ls="",marker=marker,
                        mec=col,mfc="white",mew=.62,ms=2.85)
                ax.plot(r["gm"][j],y,"D",mfc=col,mec="white",mew=.4,ms=5.1,zorder=4)
    axes[1].set_xlabel("Learned rule / comparator")
    legend = [("o",3.5,"white",BLUE,"Original meshes"),("s",3.5,"white",ORANGE,"Doubled meshes"),
              ("D",4,GRAY,GRAY,"Geometric mean")]
    fig.legend(handles=[Line2D([],[],linestyle="",marker=m,markerfacecolor=face,markeredgecolor=col,
                              ms=ms,label=label) for m,ms,face,col,label in legend],
               ncols=3,loc="lower center",frameon=False,borderaxespad=.12,handletextpad=.3,columnspacing=1.5)
    save(fig,out/"brick3d.pdf")

def tables(out,results):
    names = dict(SH="SH",directional="Directional",constant="Same target",grid="36-pair search",
                 optimized="Continuous fit",uniform="Field means",permuted="Permutation",
                 learned="Original rule")
    for start,filename in [(("original","fine"),"brick_pairs.tex"),(("center_base","center_fine"),"brick_center.tex")]:
        lines = [r"\begin{tabular}{@{}llrrrrrrr@{}}",r"\toprule",
                 r"Mesh & Control & $e_u$ & $e_p$ & $D$ & $e_p$(S) & $e_p$(P) & Strict & 5\% \\",
                 r"\midrule"]
        for n,mode in enumerate(start):
            if n:
                lines.append(r"\midrule")
            for i,(k,d) in enumerate(results[mode]["paired"].items()):
                v = [*d["gm"],d["families"]["S"]["gm"][1],d["families"]["P"]["gm"][1]]
                parts = [("Base" if n==0 else "Double") if i==0 else "",names[k]]+[f"{x:.4f}" for x in v]
                for gate in ("strict","margin"):
                    a = d[gate]
                    assert a["missing"]==0 and sum(a.values())==12
                    parts.append(f"{a['learned']} / {a['control']}")
                lines.append(" & ".join(parts)+r" \\")
        lines.extend([r"\bottomrule",r"\end{tabular}"])
        (out/filename).write_text("\n".join(lines)+"\n")

if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--tables",type=Path,required=True)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    args.tables.mkdir(exist_ok=True,parents=True)
    result = analyze(ROOT)
    assert result==json.loads((ROOT/"score.json").read_text())
    with plt.rc_context(STYLE):
        draw(args.out,result)
    tables(args.tables,result)
