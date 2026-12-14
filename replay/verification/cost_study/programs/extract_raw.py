"""Per-grid medians from raw per-call records (feedback-geometry and cost-corpora timing studies)."""
import json, sys, collections, numpy as np
def per_grid(records, init_key=None):
    g = collections.defaultdict(list)
    for r in records:
        g[(r.get(init_key, '') if init_key else '', r['case']['name'], r['arm'])].append(r)
    out = {}
    for k, rr in g.items():
        ok = all(r['gate']['passed'] and 'quadrature' in r and r['quadrature'] for r in rr)
        q = np.array([[r['quadrature']['20'][n] for n in ['velocity_L2', 'p_L2', 'div_L2']] for r in rr]) if ok else None
        out[k] = dict(case=rr[0]['case'], reps=len(rr), passed=sum(bool(r['gate']['passed']) for r in rr), complete=ok,
                      wall=float(np.median([r['wall_seconds'] for r in rr])) if ok else None,
                      cpu=float(np.median([r['cpu_seconds'] for r in rr])) if ok else None,
                      err=np.median(q, axis=0).tolist() if ok else None)
    return out
if __name__ == '__main__':
    f = per_grid(json.load(open('src/feedback_timing_results.json')))
    a = f[('', 'timing_mms_24', 'new_ml')]; b = f[('', 'timing_mms_16', 'sh')]
    print('ML-F check (0.206,0.206,0.692):', [x / y for x, y in zip(a['err'], b['err'])])
    a = f[('', 'timing_mms_32', 'new_ml')]; b = f[('', 'timing_mms_24', 'previous_ml')]
    print('ML-C comparator check (0.519,0.490,0.752):', [x / y for x, y in zip(a['err'], b['err'])])
    c = per_grid(json.load(open('src/corpora_timing_results.json')), 'initialization')
    for init in ['warm', 'cold']:
        arms = sorted(set(k[2] for k in c if k[0] == init))
        for arm in arms:
            rs = [c[(init, n, arm)]['wall'] / c[(init, n, 'sh')]['wall'] for (i, n, a) in c if i == init and a == arm
                  and c[(init, n, arm)]['complete'] and c[(init, n, 'sh')]['complete']]
            print(init, arm, 'GM wall/SH %.3f' % np.exp(np.mean(np.log(rs))), 'complete', sum(c[(init, n, a)]['complete'] for (i, n, a) in c if i == init and a == arm))
