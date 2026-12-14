"""Show all paired pressure ratios and the spatial ablation under rescaling."""
import argparse, json
from plot_cmame_verification import plt, np, STYLE, BLUE, ORANGE, GRAY, DATA, panel, save, Path

def draw(out):
    rows = json.loads((DATA/'similarity/results.json').read_text())
    ag = json.loads((DATA/'similarity/score.json').read_text())['scales']
    pairs = np.array([r['arms']['ridge']['p_L2']/r['arms']['constant']['p_L2'] for r in rows]).reshape(-1,3)
    x = np.arange(3)
    fig, (a,b) = plt.subplots(1,2,figsize=(6.55,2.77),layout='constrained',gridspec_kw={'width_ratios':[1.1,1]})
    panel(a,'(a) Pressure error by grid and load')
    panel(b,'(b) Pressure error across eight cases')
    for ax in [a,b]:
        ax.axhline(1,ls=':',lw=1,c='#303030')
        ax.set_xticks(x,['Base',r'$2U$',r'$2L$'])
        ax.set_xlim(-.24,2.24)
    a.set_ylabel('Error / fitted constant')
    for i,r in enumerate(pairs):
        j = i%4//2
        a.plot(x,r,color=[BLUE,ORANGE][j],marker=['o','s'][j],lw=.95,ms=4,
               mfc='white' if i>=4 else [BLUE,ORANGE][j],label=[r'$k=1.25$',r'$k=2.75$'][j] if i in (0,2) else None)
    a.set_ylim(.48,1.59)
    a.legend(loc='upper left',ncol=2,frameon=False,bbox_to_anchor=(0,-.13),columnspacing=.9,handlelength=1.5)
    b.set_ylabel('Geometric mean ratio')
    for key,label,col,marker in [('ridge','Ridge',BLUE,'o'),('uniform','Uniform',ORANGE,'s'),('reduced','Refit',GRAY,'^')]:
        v = [g[key]['vs_constant'][1] for g in ag]
        b.plot(x,v,label=label,c=col,lw=1.25,marker=marker,ms=4)
    b.set_ylim(.903,1.08)
    b.set_yticks([.92,.96,1,1.04,1.08])
    b.legend(loc='upper center',bbox_to_anchor=(.5,-.13),frameon=False,ncol=3,handlelength=1.1,columnspacing=.85,handletextpad=.4)
    save(fig,out/'similarity.pdf')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    with plt.rc_context(STYLE):
        draw(p.parse_args().out)
