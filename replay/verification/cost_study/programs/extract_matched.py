"""Extract per-grid medians (wall, CPU, velocity/pressure/divergence L2 errors) from the
16 October 2026 matched-timing analysis record and check them against the published
budget table (warm R_D-A/C MMS 24->16: r_u 2.222, r_p 2.102, r_d 1.496)."""
import json, csv, sys
src, out = sys.argv[1], sys.argv[2]
d = json.load(open(src))
assert d['results_sha256'].startswith('76c243e8')
label = {'sh':'SH','mrss':'MRSS','physical_mrss':'Physical MRSS','tuned_metric':'Tuned pair'}
for k,c in enumerate('ABC'):
    label[f'state16_{k}'] = f'R_D-{c}'; label[f'secant16_{k}'] = f'R_S-{c}'
    label[f'analytic_constant_{k}'] = f'C-{c}'; label[f'ridge_affine_{k}'] = f'L-{c}'
rows = []
for start in ['warm','cold']:
    for r in d['outcomes'][start]['same_grid']:
        fam, n = r['case'].split('_')[1], int(r['case'].split('_')[2])
        nx, ny = (n, n) if fam in ('mms','kov') else (2*n, n//4)
        acc = r['accuracy_median'] or [None]*3
        rows.append(dict(start=start, family={'mms':'MMS','kov':'Kovasznay'}.get(fam,'Stretched MMS'),
            n=n, nx=nx, ny=ny, cells=nx*ny, nodes=(nx+1)*(ny+1), arm_internal=r['arm'], arm=label[r['arm']],
            admitted=r['numerical_admitted'], complete=int(r['complete']),
            median_wall_s=r['median_wall_seconds'] if r['complete'] else None,
            median_cpu_s=r['median_cpu_seconds'] if r['complete'] else None,
            err_u_L2=acc[0] if r['complete'] else None, err_p_L2=acc[1] if r['complete'] else None,
            err_div_L2=acc[2] if r['complete'] else None))
with open(out,'w',newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
fams = sorted(set(r['case'].split('_')[1] for r in d['outcomes']['warm']['same_grid']))
print('families', fams, 'rows', len(rows))
g = {(r['start'],r['family'],r['n'],r['arm']):r for r in rows}
a, b = g[('warm','MMS',16,'R_D-A')], g[('warm','MMS',24,'C-A')]
print('check r_u r_p r_d', a['err_u_L2']/b['err_u_L2'], a['err_p_L2']/b['err_p_L2'], a['err_div_L2']/b['err_div_L2'])
