#!/usr/bin/env python3
"""Break-even same-mesh error ratio rho* = kappa**(-p/(gamma*d)) for a rule whose cost is kappa times
that of a one-solve method on the same mesh (error C h^p, cost K N^gamma, N ~ h^-d).
Writes breakeven_thresholds.csv and breakeven_table.tex (journal table body)."""
import csv, sys, itertools
out = sys.argv[1] if len(sys.argv) > 1 else '.'
D, P, G, KAP = (2, 3), (1, 1.5, 2), (1, 1.2, 1.5), (1.1, 1.5, 2)
rows = [dict(d=d, p=p, gamma=g, kappa=k, threshold=k ** (-p / (g * d)),
             time_to_accuracy_exponent=g * d / p)
        for d, p, g, k in itertools.product(D, P, G, KAP)]
with open(f'{out}/breakeven_thresholds.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
T = {(r['d'], r['p'], r['gamma'], r['kappa']): r['threshold'] for r in rows}
lines = [r'\begin{tabular}{ll' + 'ccc' * 3 + '}', r'\toprule',
         r' & & \multicolumn{3}{c}{$\gamma=1$} & \multicolumn{3}{c}{$\gamma=1.2$} & \multicolumn{3}{c}{$\gamma=1.5$}\\',
         r'\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}',
         r'$d$ & $p$ & ' + ' & '.join([r'$\kappa=1.1$', '1.5', '2'] * 3) + r'\\', r'\midrule']
for d in D:
    for p in P:
        cells = [f'{T[(d, p, g, k)]:.3f}' for g in G for k in KAP]
        lines.append(f'{d if p == P[0] else ""} & {p:g} & ' + ' & '.join(cells) + r'\\')
    if d == D[0]:
        lines.append(r'\addlinespace')
lines += [r'\bottomrule', r'\end{tabular}']
open(f'{out}/breakeven_table.tex', 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
