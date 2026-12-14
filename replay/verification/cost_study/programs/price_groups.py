"""Group summaries used in the text: equal-error time ratio and equal-time error ratio (wall and CPU)."""
import csv, sys, numpy as np
comps = list(csv.DictReader(open(sys.argv[1] + '/equal_time_ratios.csv')))
G = [("R_D,R_S / matched constant", "matched_timing", lambda c: c["control"].startswith("C-")),
     ("R_D,R_S / descriptor ridge", "matched_timing", lambda c: c["control"].startswith("L-")),
     ("R_D,R_S / tuned pair", "matched_timing", lambda c: c["control"] == "Tuned pair"),
     ("ML-F / tuned pair (physical time)", "feedback_timing", lambda c: c["learned"] == "ML-F" and c["control"].startswith("Tuned")),
     ("ML-C / tuned pair (physical time)", "feedback_timing", lambda c: c["learned"] == "ML-C" and c["control"].startswith("Tuned")),
     ("ML-M, prior ML-M/MF/MW / tuned pair", "corpora_timing", lambda c: "ML-M" in c["learned"] and c["control"] == "Tuned pair"),
     ("ML-E / tuned pair", "corpora_timing", lambda c: c["learned"].startswith("ML-E") and c["control"] == "Tuned pair"),
     ("Pressure ridge (shared runtime) / matched constant", "pressure_optimized", lambda c: c["control"] == "Matched constant"),
     ("Pressure ridge (separate start-ups) / matched constant", "pressure_initial", lambda c: c["control"] == "Matched constant"),
     ("ML-C (packed node) / tuned pair (physical time)", "mlc_cost", lambda c: c["control"].startswith("Tuned"))]
out = []
for lab, st, sel in G:
    for tk in ["wall_s", "cpu_s"]:
        for comp in ["e_u", "e_p"]:
            cs = [c for c in comps if c["study"] == st and c["timer"] == tk and c["component"] == comp and sel(c)]
            def s(key):
                v = [float(c[key]) for c in cs if c[key]]
                return (len(v), float(np.exp(np.mean(np.log(v)))), min(v), max(v)) if v else (0, None, None, None)
            a, b, g = s("equal_error_time_ratio"), s("equal_time_error_ratio"), s("same_grid_error_ratio")
            t = s("same_grid_time_ratio")
            out.append(dict(group=lab, timer=tk, component=comp, contrasts=len(cs),
                            same_grid_error_n=g[0], same_grid_error_gm=g[1], same_grid_error_min=g[2], same_grid_error_max=g[3],
                            same_grid_time_gm=t[1], same_grid_time_min=t[2], same_grid_time_max=t[3],
                            eq_error_time_n=a[0], eq_error_time_gm=a[1], eq_error_time_min=a[2], eq_error_time_max=a[3],
                            eq_time_error_n=b[0], eq_time_error_gm=b[1], eq_time_error_min=b[2], eq_time_error_max=b[3]))
with open(sys.argv[1] + '/price_groups.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
fmt = lambda x: '--' if x is None else f'{x:.3f}'
for r in out:
    print(f"{r['group'][:48]:48s} {r['timer'][:4]} {r['component']} | same e {fmt(r['same_grid_error_gm'])} [{fmt(r['same_grid_error_min'])},{fmt(r['same_grid_error_max'])}] t {fmt(r['same_grid_time_gm'])} | eqE-time n={r['eq_error_time_n']} {fmt(r['eq_error_time_gm'])} [{fmt(r['eq_error_time_min'])},{fmt(r['eq_error_time_max'])}] | eqT-err n={r['eq_time_error_n']} {fmt(r['eq_time_error_gm'])} [{fmt(r['eq_time_error_min'])},{fmt(r['eq_time_error_max'])}]")
