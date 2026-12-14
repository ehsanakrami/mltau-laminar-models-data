"""Same-grid ML-S cost ratios from the extended cost-observation table of the supplement (3 repetitions)."""
import re, sys, numpy as np
s = open(sys.argv[1]).read()
s = s[s.index('label{tab:supp-extended-cost-observations}'):s.index('section{Complete cost-only matching}')]
g = {}
for line in s.split('\n'):
    m = re.match(r'(.+?) & (SH|OC|MRSS|DSAT|\$c=1/16\$|ML-S) & (.+?) & (.+?) & (.+?) & ([0-9.]+) & ([0-9.]+)\\\\', line.strip())
    if not m: continue
    case, arm = m.group(1).strip(), m.group(2)
    runs = [m.group(i) for i in (3, 4, 5)]
    cens = any('>' in r for r in runs)
    vals = [float(re.sub(r'[^0-9.]', '', r.replace('^{\\ast}', ''))) for r in runs]
    g[(case, arm)] = dict(wall=float(np.median(vals)), cpu=float(m.group(6)), censored=cens)
out = []
for (case, arm), v in g.items():
    if arm != 'ML-S': continue
    for ref in ['SH', '$c=1/16$']:
        r = g.get((case, ref))
        if r and not r['censored'] and not v['censored']:
            out.append((case, ref, v['wall'] / r['wall'], v['cpu'] / r['cpu']))
for ref in ['SH', '$c=1/16$']:
    w = [o[2] for o in out if o[1] == ref]; c = [o[3] for o in out if o[1] == ref]
    print(ref, 'n', len(w), 'wall %.2f-%.2f GM %.2f' % (min(w), max(w), np.exp(np.mean(np.log(w)))),
          'cpu %.2f-%.2f GM %.2f' % (min(c), max(c), np.exp(np.mean(np.log(c)))))
