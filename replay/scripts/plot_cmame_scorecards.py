#!/usr/bin/env python3
"""Draw scorecards from the bound research records."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from plot_cmame_verification import BLUE, DATA, GRAY, ORANGE, ROOT, STYLE, panel, save


def ridge(input_dir, out):
    report = json.loads((input_dir / 'pressure_ridge_plot_data.json').read_text())
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.55, 2.85),
                              gridspec_kw={'width_ratios': [1.85, 1]}, layout='constrained')
    panel(a, '(a) Paired pressure errors')
    names = ('geometry_test', 'pressure_test', 'family_test')
    description = ('Mesh/aspect', 'Changed pressure', 'Pressure gradient')
    a.axvline(1, color=GRAY, ls=':', lw=.85)
    for i, group in enumerate(names):
        rows = [r for r in report['rows'] if r['group'] == group]
        scores = sorted(r['pressure_to_matched_constant'] for r in rows
                        if r['pressure_to_matched_constant'] is not None)
        jitter = np.resize([-.12, .12, -.22, .22, -.31, .31], len(scores))
        a.scatter(scores, i+jitter, s=12, color=BLUE, alpha=.72, label='Cases' if i == 0 else None)
        a.plot(report['conditional_pressure_gm'][group]['ratio'], i, 'D', color=ORANGE,
               ms=5, mfc='white', label='Paired GM' if i == 0 else None)
    a.set_yticks(range(3), [f'{name}\n({report["conditional_pressure_gm"][group]["n"]}/'
                           f'{sum(r["group"] == group for r in report["rows"])})'
                           for name, group in zip(description, names)])
    a.set_ylim(2.58, -.57)
    a.set_xlim(.56, 1.22)
    a.set_xticks([.6,.8,1,1.2])
    a.set_xlabel('Ridge / matched constant')
    a.legend(frameon=False, loc='upper left', bbox_to_anchor=(0, -.22), ncol=2)
    panel(b, '(b) Strict wins vs. SH')
    b.set_axisbelow(True)
    b.grid(False)
    n = report['denominator']
    totals = [report['ridge_vs_SH'], report['constant_vs_SH']]
    b.barh([0,1], [n,n], color='#e5e9ec', height=.32)
    b.barh([0,1], totals, color=[BLUE, ORANGE], height=.32)
    for i, k in enumerate(totals):
        b.text(k-.82, i, f'{k}/{n}', ha='right', va='center', color='white', fontsize=9)
    b.set_yticks([0,1], ['Ridge','Constant'])
    b.set_xticks([0,16,32])
    b.set_ylim(1.65,-.65)
    b.set_xlabel('Cases')
    save(fig,out)


def dfg(input_dir, out):
    report = json.loads((input_dir / 'dfg_summary_results.json').read_text())
    rows = report['method_step_reference_rows']
    fig, ax = plt.subplots(figsize=(6.55, 2.63), layout='constrained')
    ax.axvline(1, color=GRAY, ls=':', lw=.9, zorder=1)
    for i, (metric, color) in enumerate(zip(('lift_amplitude', 'pressure_minimum', 'pressure_maximum'),
                                             (BLUE, ORANGE, ORANGE))):
        for j, (ref, marker) in enumerate(zip(((6,4),(5,4),(6,2)), ('o','s','^'))):
            values = [r[metric] for r in rows if tuple(r['reference']) == ref]
            y = i + (j-1)*.21
            ax.hlines(y, min(values), max(values), color=color, lw=1.1)
            ax.plot(values, [y]*len(values), marker=marker, ls='', ms=3.1, mfc='white',
                    mew=.65, mec=color, label=f'Reference {ref[0]}/{ref[1]}' if i==0 else None)
    ax.set_yticks([0, 1, 2], ['Lift amplitude', 'Pressure minimum', 'Pressure maximum'])
    ax.set_ylim(2.48, -.51)
    ax.set_xticks([.4,.7,1.,1.3,1.6,1.9,2.2])
    ax.set_xlim(.31,2.26)
    ax.set_xlabel('Error of learned fit / error of SH')
    ax.grid(axis='y', color='#dce1e4')
    ax.legend(ncol=3, frameon=False, loc='upper center', bbox_to_anchor=(.5,-.28))
    save(fig,out)


def obstruction(witness, out):
    report = json.loads(witness.read_text())
    rho = float(report['certified_rho_lower_bound'])
    # Normalized coefficients of the pressure and gradient radii. These
    # are ||z|| ||y|| and ||A.T z|| ||B y|| divided by their sum, evaluated
    # from the pinned public matrices. The position is a display value.
    wp, wg = 0.9266148610379218, 0.07338513896207818
    fig, ax = plt.subplots(figsize=(4.5, 2.75), layout='constrained')
    ax.set_xlim(.96,1.10)
    ax.set_ylim(.69,1.37)
    p = np.linspace(*ax.get_xlim(), 300)
    g = (rho-wp*p)/wg
    ax.fill_between(p, ax.get_ylim()[0], np.clip(g,*ax.get_ylim()), color='#e7edf1')
    ax.plot(p,g,color=BLUE,lw=1.35)
    ax.plot(p,p,color=GRAY,lw=.9,ls=':')
    ax.plot(1,1,'x',color=ORANGE,mew=1.3,ms=6)
    ax.plot(rho,rho,'o',color=BLUE,mfc='white',ms=4.2)
    ax.annotate('Original budgets', (1,1), (.965,1.083), arrowprops={'arrowstyle':'-', 'lw':.7})
    ax.annotate(r'$r_p=r_g=1.01856$', (rho,rho), (1.043,1.15), arrowprops={'arrowstyle':'-', 'lw':.7})
    ax.text(.966,.76,'Excluded by witness',color=GRAY)
    ax.set_xlabel(r'Reduced pressure radius factor $r_p$')
    ax.set_ylabel(r'Reduced gradient radius factor $r_g$')
    save(fig,out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'figures' / 'cmame_20261211')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        ridge(DATA, args.out / 'pressure_ridge.pdf')
        dfg(DATA, args.out / 'dfg.pdf')
        obstruction(ROOT / 'data/rank_one_20261129/rank_one_certificate.json',
                    args.out / 'pressure_witness.pdf')


if __name__ == '__main__':
    main()
