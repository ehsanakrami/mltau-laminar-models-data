"""Linear-solve attempts and Newton iterations per accepted call in the matched-timing study:
learned / matched constant on the same grid and start (median over accepted repetitions)."""
import json, sys, collections, numpy as np
R = json.load(open(sys.argv[1]))
g = collections.defaultdict(list)
for r in R:
    if r['gate']['passed'] and r.get('work'):
        g[(r['initialization'], r['case']['name'], r['arm'])].append(r['work'])
out = collections.defaultdict(list)
for (i, c, a), w in g.items():
    if not a.startswith(('state16', 'secant16')): continue
    k = (i, c, 'analytic_constant_' + a[-1])
    if k not in g: continue
    for key in ['linear-solve-attempts', 'newton-iterations']:
        out[(i, key)].append(np.median([x[key] for x in w]) / np.median([x[key] for x in g[k]]))
for k, v in sorted(out.items()):
    print(k, len(v), 'range %.2f-%.2f GM %.3f' % (min(v), max(v), np.exp(np.mean(np.log(v)))))
