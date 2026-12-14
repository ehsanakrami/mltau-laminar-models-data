"""Same-grid wall and CPU ratios (learned / control) over common complete grids, per study, start and arm."""
import csv, sys, numpy as np, collections
R = [r for r in csv.DictReader(open(sys.argv[1] + '/workprecision_pergrid.csv')) if not r['family'].startswith('linke')]
idx = {(r['study'], r['variant'], r['family'], r['n'], r['arm']): r for r in R}
pairs = [('matched_timing', lambda a: a.startswith('R_'), lambda a: 'C-' + a[-1]),
         ('matched_timing', lambda a: a.startswith('R_'), lambda a: 'SH'),
         ('feedback_timing', lambda a: a in ('ML-F', 'ML-C'), lambda a: 'SH'),
         ('feedback_timing', lambda a: a in ('ML-F', 'ML-C'), lambda a: 'Tuned pair (physical time)'),
         ('corpora_timing', lambda a: 'ML-' in a, lambda a: 'SH'),
         ('corpora_timing', lambda a: 'ML-' in a, lambda a: 'Tuned pair'),
         ('mlc_cost', lambda a: a == 'ML-C', lambda a: 'SH'),
         ('mlc_cost', lambda a: a == 'ML-C', lambda a: 'Tuned pair (physical time)'),
         ('pressure_optimized', lambda a: 'ridge' in a, lambda a: 'Matched constant'),
         ('pressure_initial', lambda a: 'ridge' in a, lambda a: 'Matched constant')]
out = []
for st, isl, ctl in pairs:
    acc = collections.defaultdict(lambda: ([], []))
    for (s, v, f, n, a), r in idx.items():
        if s != st or not isl(a) or r['complete'] != '1': continue
        c = idx.get((s, v, f, n, ctl(a)))
        if not c or c['complete'] != '1': continue
        acc[(v, a, ctl(a))][0].append(float(r['wall_s']) / float(c['wall_s']))
        acc[(v, a, ctl(a))][1].append(float(r['cpu_s']) / float(c['cpu_s']))
    for (v, a, c), (w, p) in sorted(acc.items()):
        gm = lambda x: float(np.exp(np.mean(np.log(x))))
        out.append(dict(study=st, start=v, learned=a, control=c, grids=len(w), wall_gm=gm(w), wall_min=min(w), wall_max=max(w),
                        cpu_gm=gm(p), cpu_min=min(p), cpu_max=max(p)))
with open(sys.argv[1] + '/same_grid_overheads.csv', 'w', newline='') as f:
    wr = csv.DictWriter(f, fieldnames=list(out[0])); wr.writeheader(); wr.writerows(out)
for o in out:
    print(f"{o['study'][:16]:16s} {o['start']:4s} {o['learned']:30s} / {o['control'][:20]:20s} n={o['grids']:2d} wall {o['wall_gm']:.3f} [{o['wall_min']:.2f},{o['wall_max']:.2f}] cpu {o['cpu_gm']:.3f} [{o['cpu_min']:.2f},{o['cpu_max']:.2f}]")
