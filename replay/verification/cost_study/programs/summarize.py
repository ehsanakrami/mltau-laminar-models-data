import json, sys
s = json.load(open(sys.argv[1]))
f = lambda x: '--' if x is None else f"{x['min']:.3f}-{x['max']:.3f} (med {x['median']:.3f})"
print('| study | control | timer | comp | group | same-grid e ratio | same-grid t ratio | equal-time e ratio | equal-error t ratio | interp/contrasts |')
print('|'+'---|'*10)
for k, v in s.items():
    p = k.split(' | ')
    if p[0] == 'matched_timing' and p[1] not in ('matched constant', 'descriptor ridge'): continue
    if p[0] == 'mlc_cost' and p[1] == 'Tuned pair (physical time)' : pass
    grp = p[4] if len(p) > 4 else 'all'
    print(f"| {p[0]} | {p[1]} | {p[2]} | {p[3]} | {grp} | {f(v['same_grid_error_ratio'])} | {f(v['same_grid_time_ratio'])} | {f(v['equal_time_error_ratio'])} | {f(v['equal_error_time_ratio'])} | {v['interpolable']}/{v['contrasts']} |")
