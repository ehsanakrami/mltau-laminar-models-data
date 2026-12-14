# Agreement of two runs of the regime map

first: first_all.jsonl (150 cases); second: final_all.jsonl (180 cases); common: 150; arms that converged in one run only: 63

| arm/quantity | n | largest relative difference | median | above 1e-6 |
|---|---|---|---|---|
| SH/H1 | 137 | 0.00e+00 | 0.00e+00 | 0 |
| SH/d | 137 | 0.00e+00 | 0.00e+00 | 0 |
| SH/p | 137 | 0.00e+00 | 0.00e+00 | 0 |
| SH/u | 137 | 0.00e+00 | 0.00e+00 | 0 |
| ST/H1 | 140 | 0.00e+00 | 0.00e+00 | 0 |
| ST/d | 140 | 0.00e+00 | 0.00e+00 | 0 |
| ST/p | 140 | 0.00e+00 | 0.00e+00 | 0 |
| ST/u | 140 | 0.00e+00 | 0.00e+00 | 0 |
| cal_SH/H1 | 141 | 8.74e-11 | 0.00e+00 | 0 |
| cal_SH/d | 141 | 2.62e-09 | 0.00e+00 | 0 |
| cal_SH/p | 141 | 3.19e-10 | 0.00e+00 | 0 |
| cal_SH/u | 141 | 1.19e-09 | 0.00e+00 | 0 |
| cal_coth/H1 | 142 | 9.17e-01 | 1.64e-16 | 2 |
| cal_coth/d | 142 | 7.29e-01 | 3.43e-16 | 3 |
| cal_coth/p | 142 | 9.90e-01 | 2.47e-14 | 2 |
| cal_coth/u | 142 | 9.78e-01 | 6.73e-15 | 2 |
| coth/H1 | 136 | 3.05e-15 | 0.00e+00 | 0 |
| coth/d | 136 | 2.30e-15 | 1.78e-16 | 0 |
| coth/p | 136 | 4.97e-12 | 1.60e-14 | 0 |
| coth/u | 136 | 3.93e-12 | 2.68e-15 | 0 |
| metric/H1 | 140 | 0.00e+00 | 0.00e+00 | 0 |
| metric/d | 140 | 0.00e+00 | 0.00e+00 | 0 |
| metric/p | 140 | 0.00e+00 | 0.00e+00 | 0 |
| metric/u | 140 | 0.00e+00 | 0.00e+00 | 0 |

| calibrated arm | n | largest abs. log c_M difference | largest abs. log c_C difference | largest F difference | median |
|---|---|---|---|---|---|
| cal_SH | 141 | 3.45e-08 | 0.00e+00 | 1.19e-09 | 0.00e+00 |
| cal_coth | 142 | 3.43e+00 | 6.69e-01 | 8.71e+00 | 2.35e-14 |

Arms that converged in one run only:
- [["layer", 4.0, 1.5], 0.00625, [16, 16]] ST: first failed, second ok
- [["layer", 4.0, 1.5], 0.00625, [16, 16]] cal_SH: first failed, second ok
- [["layer", 4.0, 1.5], 0.00625, [16, 16]] cal_coth: first failed, second ok
- [["layer", 4.0, 1.5], 0.00625, [16, 16]] coth: first failed, second ok
- [["layer", 4.0, 1.5], 0.00625, [16, 16]] metric: first failed, second ok
- [["layer", 4.0, 1.5], 0.00625, [32, 32]] ST: first failed, second ok
- [["layer", 4.0, 1.5], 0.00625, [32, 32]] cal_coth: first failed, second ok
- [["layer", 4.0, 1.5], 0.00625, [32, 32]] coth: first failed, second ok
- [["layer", 4.0, 1.5], 0.00625, [32, 32]] metric: first failed, second ok
- [["layer", 4.0, 1.5], 0.00625, [64, 64]] SH: first failed, second ok
- [["layer", 4.0, 1.5], 0.00625, [64, 64]] cal_SH: first failed, second ok
- [["layer", 4.0, 1.5], 0.00625, [8, 8]] cal_SH: first failed, second ok
- [["layer", 4.0, 1.5], 0.00625, [8, 8]] cal_coth: first failed, second ok
- [["layer", 4.0, 1.5], 0.00625, [8, 8]] coth: first failed, second ok
- [["layer", 4.0, 1.5], 0.00625, [8, 8]] metric: first failed, second ok
- [["layer", 4.0, 1.5], 0.0125, [16, 16]] ST: first failed, second ok
- [["layer", 4.0, 1.5], 0.0125, [16, 16]] coth: first failed, second ok
- [["layer", 4.0, 1.5], 0.0125, [16, 16]] metric: first failed, second ok
- [["layer", 4.0, 1.5], 0.0125, [32, 32]] SH: first failed, second ok
- [["layer", 4.0, 1.5], 0.0125, [32, 32]] metric: first failed, second ok
- [["layer", 4.0, 1.5], 0.0125, [64, 64]] ST: first failed, second ok
- [["layer", 4.0, 1.5], 0.0125, [64, 64]] coth: first failed, second ok
- [["layer", 4.0, 1.5], 0.0125, [8, 8]] cal_coth: first failed, second ok
- [["layer", 4.0, 1.5], 0.0125, [8, 8]] coth: first failed, second ok
- [["layer", 8.0, 1.0], 0.00625, [16, 16]] SH: first failed, second ok
- [["layer", 8.0, 1.0], 0.00625, [16, 16]] ST: first failed, second ok
- [["layer", 8.0, 1.0], 0.00625, [16, 16]] cal_SH: first failed, second ok
- [["layer", 8.0, 1.0], 0.00625, [16, 16]] cal_coth: first failed, second ok
- [["layer", 8.0, 1.0], 0.00625, [16, 16]] coth: first failed, second ok
- [["layer", 8.0, 1.0], 0.00625, [16, 16]] metric: first failed, second ok
- [["layer", 8.0, 1.0], 0.00625, [32, 32]] SH: first failed, second ok
- [["layer", 8.0, 1.0], 0.00625, [32, 32]] ST: first failed, second ok
- [["layer", 8.0, 1.0], 0.00625, [32, 32]] cal_SH: first failed, second ok
- [["layer", 8.0, 1.0], 0.00625, [32, 32]] coth: first failed, second ok
- [["layer", 8.0, 1.0], 0.00625, [64, 64]] SH: first failed, second ok
- [["layer", 8.0, 1.0], 0.00625, [64, 64]] cal_SH: first failed, second ok
- [["layer", 8.0, 1.0], 0.00625, [8, 8]] cal_SH: first failed, second ok
- [["layer", 8.0, 1.0], 0.0125, [16, 16]] ST: first failed, second ok
- [["layer", 8.0, 1.0], 0.0125, [16, 16]] coth: first failed, second ok
- [["layer", 8.0, 1.0], 0.0125, [32, 32]] SH: first failed, second ok
- [["layer", 8.0, 1.0], 0.0125, [8, 8]] coth: first failed, second ok
- [["planar", "P", 1.1, 1.75], 0.00625, [16, 16]] cal_coth: first failed, second ok
- [["planar", "P", 1.1, 1.75], 0.00625, [16, 16]] coth: first failed, second ok
- [["planar", "P", 1.1, 1.75], 0.00625, [32, 32]] SH: first failed, second ok
- [["planar", "P", 1.6, 2.25], 0.00625, [16, 16]] cal_coth: first failed, second ok
- [["planar", "P", 1.6, 2.25], 0.00625, [16, 16]] coth: first failed, second ok
- [["planar", "P", 1.6, 2.25], 0.00625, [32, 32]] SH: first failed, second ok
- [["planar", "S", 1.1, 1.75], 0.00625, [16, 16]] ST: first failed, second ok
- [["planar", "S", 1.1, 1.75], 0.00625, [16, 16]] coth: first failed, second ok
- [["planar", "S", 1.1, 1.75], 0.00625, [32, 32]] SH: first failed, second ok
- [["planar", "S", 1.1, 1.75], 0.00625, [64, 64]] metric: first failed, second ok
- [["planar", "S", 1.1, 1.75], 0.00625, [8, 8]] metric: first failed, second ok
- [["planar", "S", 1.6, 2.25], 0.00625, [16, 16]] SH: first failed, second ok
- [["planar", "S", 1.6, 2.25], 0.00625, [16, 16]] ST: first failed, second ok
- [["planar", "S", 1.6, 2.25], 0.00625, [32, 32]] SH: first failed, second ok
- [["planar", "S", 1.6, 2.25], 0.00625, [32, 32]] cal_SH: first failed, second ok
- [["planar", "S", 1.6, 2.25], 0.00625, [32, 32]] metric: first failed, second ok
- [["planar", "S", 1.6, 2.25], 0.00625, [64, 64]] SH: first failed, second ok
- [["planar", "S", 1.6, 2.25], 0.00625, [64, 64]] ST: first failed, second ok
- [["planar", "S", 1.6, 2.25], 0.00625, [64, 64]] cal_SH: first failed, second ok
- [["planar", "S", 1.6, 2.25], 0.00625, [64, 64]] cal_coth: first failed, second ok
- [["planar", "S", 1.6, 2.25], 0.00625, [64, 64]] coth: first failed, second ok
- [["planar", "S", 1.6, 2.25], 0.00625, [64, 64]] metric: first failed, second ok
