"""Post hoc probe: pure pressure-gradient load (zero exact velocity) in the steady similarity solver.
Arms: SH, fitted constant c0, published pressure ridge, and the casewise uniform multiplier at the
ridge geometric mean. Usage: python3 gradient_probe.py .. gradient_probe.json"""
import sys, json, numpy as np
sys.path.insert(0, sys.argv[1])
import experiment as E
def exact(x, y, k, nu):
    p = x**3 + y**3 - 0.5
    z = np.zeros_like(x)
    return np.stack((z, z, p), -1), np.stack((3*x**2, 3*y**2), -1)
E.exact = exact
out = []
for nx, ny in [(12, 12), (24, 6)]:
    for nu in [0.006, 0.02, 0.06, 0.18]:
        r = E.run((nx, ny, 0, nu, 1, 1, 8))
        a = r['arms']; sh = a['SH']
        out.append(dict(nx=nx, ny=ny, nu=nu, **{m: dict(gm=a[m]['gm'], u=a[m]['velocity_L2']/sh['velocity_L2'], p=a[m]['p_L2']/sh['p_L2'], div=a[m]['div_L2']/sh['div_L2']) for m in ('constant', 'ridge', 'uniform')}))
        o = out[-1]; print(nx, ny, nu, ' '.join('%s gm=%.4f u=%.4f p=%.4f d=%.4f' % (m, o[m]['gm'], o[m]['u'], o[m]['p'], o[m]['div']) for m in ('constant', 'ridge', 'uniform')), flush=True)
g = lambda m, f: float(np.exp(np.mean([np.log(o[m][f]) for o in out])))
print(json.dumps({m: {f: g(m, f) for f in ('u', 'p', 'div')} for m in ('constant', 'ridge', 'uniform')}))
json.dump(out, open(sys.argv[2], 'w'), indent=1)
