"""Build the work-precision dataset of the two-dimensional cost studies and the
equal-time / equal-error comparisons along each method's own grid ladder.

Inputs (copied read-only into scratch/src):
  ANALYSIS.json                    matched-timing study (16 Oct 2026), results sha 76c243e8...
  pressure_initial_RESULTS.json    pressure-ridge pipeline, separate start-ups (18 Oct 2026)
  pressure_optimized_RESULTS.json  pressure-ridge pipeline, shared runtime, one Newton root
  mlc_cost_report.json             ML-C packed-node cost study (14 Sep 2026)

Outputs (OUT/data): workprecision_pergrid.csv, equal_time_ratios.csv, equal_time_summary.json,
                    cost_model_fits.csv
Method: for a learned arm X and a control Y of the same family/start, each complete control grid
n gives a time t_Y(n) and errors e_Y(n). Along X's own ladder, reduced to its Pareto front in
(time, error), log e is interpolated piecewise linearly in log t. If t_Y(n) lies inside X's time
range, the equal-time ratio is e_X(t_Y(n)) / e_Y(n) (below 1 favours X). The equal-error time
ratio is t_X(e_Y(n)) / t_Y(n), from the inverse interpolation, when e_Y(n) lies inside X's
error range. Nothing is extrapolated.
"""
import csv, json, math, os, sys
import numpy as np

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src')
OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
rows = []

# --- 1. matched-timing study -------------------------------------------------------------
d = json.load(open(os.path.join(SRC, 'ANALYSIS.json')))
assert d['results_sha256'].startswith('76c243e8')
lab = {'sh': 'SH', 'mrss': 'MRSS', 'physical_mrss': 'Physical MRSS', 'tuned_metric': 'Tuned pair'}
role = {k: 'classical' for k in lab}
for k, c in enumerate('ABC'):
    lab[f'state16_{k}'] = f'R_D-{c}'; role[f'state16_{k}'] = 'learned'
    lab[f'secant16_{k}'] = f'R_S-{c}'; role[f'secant16_{k}'] = 'learned'
    lab[f'analytic_constant_{k}'] = f'C-{c}'; role[f'analytic_constant_{k}'] = 'matched constant'
    lab[f'ridge_affine_{k}'] = f'L-{c}'; role[f'ridge_affine_{k}'] = 'descriptor ridge'
famname = {'mms': 'MMS', 'kov': 'Kovasznay', 'stretched': 'Stretched MMS'}
for start in ['warm', 'cold']:
    for r in d['outcomes'][start]['same_grid']:
        _, fam, n = r['case'].split('_'); n = int(n)
        nx, ny = (n, n) if fam != 'stretched' else (2 * n, n // 4)
        ok = bool(r['complete']); a = r['accuracy_median'] if ok else [None] * 3
        rows.append(dict(study='matched_timing', variant=start, family=famname[fam], n=n, nx=nx, ny=ny,
                         nodes=(nx + 1) * (ny + 1), arm=lab[r['arm']], role=role[r['arm']],
                         complete=int(ok), admitted=r['numerical_admitted'], repetitions=10,
                         wall_s=r['median_wall_seconds'] if ok else None,
                         cpu_s=r['median_cpu_seconds'] if ok else None,
                         e_u=a[0], e_p=a[1], e_div=a[2]))

# --- 2. pressure-ridge pipeline studies --------------------------------------------------
for tag, fn in [('pressure_initial', 'pressure_initial_RESULTS.json'),
                ('pressure_optimized', 'pressure_optimized_RESULTS.json')]:
    p = json.load(open(os.path.join(SRC, fn)))
    for g in p['groups']:
        c = g['case']; fam = c['name'].rsplit('_n', 1)[0]
        ok = bool(g['eligible']); e = g['errors'] if ok else [None] * 3
        arm = {'SH': 'SH', 'constant': 'Matched constant', 'ridge_cold': 'Pressure ridge (cold target)',
               'ridge_warm': 'Pressure ridge (warm target)'}[g['arm']]
        rows.append(dict(study=tag, variant='', family=fam, n=c['nx'], nx=c['nx'], ny=c['ny'],
                         nodes=(c['nx'] + 1) * (c['ny'] + 1), arm=arm,
                         role='learned' if g['arm'].startswith('ridge') else
                         ('matched constant' if g['arm'] == 'constant' else 'classical'),
                         complete=int(ok), admitted=g['passed'], repetitions=10,
                         wall_s=g['wall_median'] if ok else None, cpu_s=g['CPU_median'] if ok else None,
                         e_u=e[0], e_p=e[1], e_div=e[2]))

# --- 3. ML-C packed-node study -----------------------------------------------------------
m = json.load(open(os.path.join(SRC, 'mlc_cost_report.json')))
mlab = {'sh': 'SH', 'oc': 'OC', 'mrss': 'MRSS', 'dsat': 'DSAT', 'cm3_cc3': 'Physical-time control',
        'cm2_cc2': 'Tuned pair (physical time)', 'step_scalar2': 'Tuned scalar', 'ml': 'ML-C'}
for g in m['groups']:
    if g['arm'] not in mlab:
        continue
    c = g['case']; fam = {'mms': 'MMS', 'kov': 'Kovasznay', 'stretched': 'Stretched MMS'}[c['group']]
    ok = bool(g['complete']); nn = g.get('raw_norms') or {}
    rows.append(dict(study='mlc_cost', variant='', family=fam, n=c['level'], nx=c['nx'], ny=c['ny'],
                     nodes=(c['nx'] + 1) * (c['ny'] + 1), arm=mlab[g['arm']],
                     role='learned' if g['arm'] == 'ml' else 'classical', complete=int(ok),
                     admitted=g['completed'], repetitions=5,
                     wall_s=g['wall_quartiles'][1] if ok else None, cpu_s=g['cpu_quartiles'][1] if ok else None,
                     e_u=nn.get('velocity_L2') if ok else None, e_p=nn.get('p_L2') if ok else None,
                     e_div=nn.get('div_L2') if ok else None))


# --- 4. feedback-geometry (ML-F) and cost-corpora (ML-M/ML-E) timing studies, raw per-call records
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_raw import per_grid
FAM = {'mms': 'MMS', 'kov': 'Kovasznay', 'stretched': 'Stretched MMS'}
fb = per_grid(json.load(open(os.path.join(SRC, 'feedback_timing_results.json'))))
flab = {'sh': 'SH', 'dsat': 'DSAT', 'tuned_pair': 'Tuned pair (physical time)', 'previous_ml': 'ML-C', 'new_ml': 'ML-F'}
cp = per_grid(json.load(open(os.path.join(SRC, 'corpora_timing_results.json'))), 'initialization')
clab = {'sh': 'SH', 'mrss': 'MRSS', 'physical_mrss': 'Physical MRSS', 'tuned_metric': 'Tuned pair',
        'old_metric_parent': 'Prior ML-M', 'old_metric0_feedback': 'Prior ML-MF', 'old_metric1_feedback': 'Prior ML-MW'}
for k, c in enumerate('ABC'):
    clab[f'state_{k}'] = f'ML-M({c})'; clab[f'global_{k}'] = f'ML-E({c})'
for tag, G, L in [('feedback_timing', fb, flab), ('corpora_timing', cp, clab)]:
    for (init, name, arm), g in sorted(G.items()):
        c = g['case']; n = int(name.rsplit('_', 1)[1]); e = g['err'] or [None] * 3
        rows.append(dict(study=tag, variant=init, family=FAM[c['group']], n=n, nx=c['nx'], ny=c['ny'],
                         nodes=(c['nx'] + 1) * (c['ny'] + 1), arm=L[arm],
                         role='learned' if L[arm].startswith(('ML-', 'Prior')) else 'classical',
                         complete=int(g['complete']), admitted=g['passed'], repetitions=g['reps'],
                         wall_s=g['wall'], cpu_s=g['cpu'], e_u=e[0], e_p=e[1], e_div=e[2]))

fields = list(rows[0])
with open(os.path.join(OUT, 'workprecision_pergrid.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)


# --- interpolation helpers ---------------------------------------------------------------
def pareto(pts):
    """pts: list of (t, e). Return the Pareto front sorted by t (strictly decreasing e)."""
    pts = sorted(pts)
    front = []
    for t, e in pts:
        if not front or e < front[-1][1]:
            front.append((t, e))
    return front


def interp_loglog(x, xs, ys):
    lx, lxs, lys = math.log(x), np.log(xs), np.log(ys)
    if lx < lxs[0] - 1e-12 or lx > lxs[-1] + 1e-12:
        return None
    return float(np.exp(np.interp(lx, lxs, lys)))


def ladder(study, variant, family, arm, tkey):
    return [r for r in rows if r['study'] == study and r['variant'] == variant and r['family'] == family
            and r['arm'] == arm and r['complete']]


def compare(study, variant, family, X, Y, tkey='wall_s'):
    LX, LY = ladder(study, variant, family, X, tkey), ladder(study, variant, family, Y, tkey)
    out = []
    if len(LX) < 2:
        return out
    gX = {r['n']: r for r in LX}
    for comp in ['e_u', 'e_p']:
        fr = pareto([(r[tkey], r[comp]) for r in LX])
        ts, es = [p[0] for p in fr], [p[1] for p in fr]
        for ry in LY:
            ty, ey = ry[tkey], ry[comp]
            ex = interp_loglog(ty, ts, es) if len(fr) >= 2 else None
            # equal-error time: interpolate log t against log e on the front (e decreasing)
            tx = interp_loglog(ey, es[::-1], ts[::-1]) if len(fr) >= 2 else None
            same = gX.get(ry['n'])
            out.append(dict(study=study, variant=variant, family=family, learned=X, control=Y, timer=tkey,
                            component=comp, n=ry['n'], t_control=ty, e_control=ey,
                            same_grid_error_ratio=(same[comp] / ey) if same else None,
                            same_grid_time_ratio=(same[tkey] / ty) if same else None,
                            equal_time_error_ratio=(ex / ey) if ex else None,
                            equal_error_time_ratio=(tx / ty) if tx else None,
                            front_points=len(fr), ladder_points=len(LX)))
    return out


comps = []
for start in ['warm', 'cold']:
    for fam in famname.values():
        for k, c in enumerate('ABC'):
            for net in [f'R_D-{c}', f'R_S-{c}']:
                for ctrl in [f'C-{c}', f'L-{c}', 'SH', 'Tuned pair']:
                    for tk in ['wall_s', 'cpu_s']:
                        comps += compare('matched_timing', start, fam, net, ctrl, tk)
for tag in ['pressure_initial', 'pressure_optimized']:
    # the pressure-gradient family has zero exact velocity: diagnostic only, kept out of the comparisons
    fams = sorted(set(r['family'] for r in rows if r['study'] == tag and not r['family'].startswith('linke')))
    for fam in fams:
        for net in ['Pressure ridge (cold target)', 'Pressure ridge (warm target)']:
            for ctrl in ['Matched constant', 'SH']:
                for tk in ['wall_s', 'cpu_s']:
                    comps += compare(tag, '', fam, net, ctrl, tk)
for fam in ['MMS', 'Kovasznay', 'Stretched MMS']:
    for ctrl in ['SH', 'Physical-time control', 'Tuned pair (physical time)']:
        for tk in ['wall_s', 'cpu_s']:
            comps += compare('mlc_cost', '', fam, 'ML-C', ctrl, tk)

for fam in ['MMS', 'Kovasznay', 'Stretched MMS']:
    for net in ['ML-F', 'ML-C']:
        for ctrl in ['SH', 'DSAT', 'Tuned pair (physical time)']:
            for tk in ['wall_s', 'cpu_s']:
                comps += compare('feedback_timing', '', fam, net, ctrl, tk)
    for init in ['warm', 'cold']:
        for net in ['ML-M(A)', 'ML-M(B)', 'ML-M(C)', 'ML-E(A)', 'ML-E(B)', 'ML-E(C)', 'Prior ML-M', 'Prior ML-MF', 'Prior ML-MW']:
            for ctrl in ['SH', 'MRSS', 'Physical MRSS', 'Tuned pair']:
                for tk in ['wall_s', 'cpu_s']:
                    comps += compare('corpora_timing', init, fam, net, ctrl, tk)
with open(os.path.join(OUT, 'equal_time_ratios.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(comps[0])); w.writeheader(); w.writerows(comps)


# --- summaries -----------------------------------------------------------------------------
def rng(v):
    v = [x for x in v if x is not None]
    if not v:
        return None
    return dict(n=len(v), min=min(v), median=float(np.median(v)), max=max(v),
                gm=float(np.exp(np.mean(np.log(v)))))


summary = {}
groups = {}
for c in comps:
    key = (c['study'], c['control'] if c['study'] != 'matched_timing' else
           ('matched constant' if c['control'].startswith('C-') else
            'descriptor ridge' if c['control'].startswith('L-') else c['control']),
           c['timer'], c['component'])
    groups.setdefault(key, []).append(c)
    groups.setdefault(key + (c['family'],), []).append(c)
    if c['study'] in ('matched_timing', 'corpora_timing'):
        groups.setdefault(key + (c['variant'],), []).append(c)
    if c['study'] in ('feedback_timing', 'corpora_timing'):
        groups.setdefault(key + ('learned=' + c['learned'],), []).append(c)
for key, cs in sorted(groups.items()):
    summary[' | '.join(map(str, key))] = dict(
        same_grid_error_ratio=rng([c['same_grid_error_ratio'] for c in cs]),
        same_grid_time_ratio=rng([c['same_grid_time_ratio'] for c in cs]),
        equal_time_error_ratio=rng([c['equal_time_error_ratio'] for c in cs]),
        equal_error_time_ratio=rng([c['equal_error_time_ratio'] for c in cs]),
        contrasts=len(cs),
        interpolable=sum(c['equal_time_error_ratio'] is not None for c in cs))
json.dump(summary, open(os.path.join(OUT, 'equal_time_summary.json'), 'w'), indent=1)

# --- cost model per arm: t = a + b * nodes (least squares), and work-precision slope -------
fits = []
for (st, va, fa, arm) in sorted(set((r['study'], r['variant'], r['family'], r['arm']) for r in rows)):
    L = [r for r in rows if (r['study'], r['variant'], r['family'], r['arm']) == (st, va, fa, arm) and r['complete']]
    if len(L) < 3:
        continue
    N = np.array([r['nodes'] for r in L], float)
    for tk in ['wall_s', 'cpu_s']:
        t = np.array([r[tk] for r in L])
        A = np.vstack([np.ones_like(N), N]).T
        (a, b), *_ = np.linalg.lstsq(A, t, rcond=None)
        s_u = np.polyfit(np.log(t), np.log([r['e_u'] for r in L]), 1)[0]
        s_p = np.polyfit(np.log(t), np.log([r['e_p'] for r in L]), 1)[0]
        g = np.polyfit(np.log(N), np.log(t), 1)[0]
        fits.append(dict(study=st, variant=va, family=fa, arm=arm, timer=tk, points=len(L),
                         fixed_s=a, per_node_us=b * 1e6, loglog_time_vs_nodes_slope=g,
                         workprecision_slope_u=s_u, workprecision_slope_p=s_p))
with open(os.path.join(OUT, 'cost_model_fits.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(fits[0])); w.writeheader(); w.writerows(fits)
print('rows', len(rows), 'comparisons', len(comps), 'fits', len(fits))
