# Post hoc controls of the steady similarity test

These two calculations were added after the similarity results of the parent directory had been
seen. They are post hoc and are reported as such in the supplementary section on the pressure ridge.
Both reuse, unchanged, the steady Q1/Q1 solver, the fit and the released model files of the parent
directory (`../experiment.py`, `../fit.py`, `../release/`).

1. Sixteen-input dimensionless refit (`fit16.py`, `experiment16.py`). Sixteen of the 24 inputs of the
   published pressure ridge are dimensionless (input columns 1-4, 10, 12-18 and 20-23, counted from
   zero). `fit16.py` first reproduces the published 25 coefficients from the 45 training teachers
   (5424 cells, family-equal weights) and then refits the ridge on those sixteen columns with the same
   standardization, penalty 1e-3, unpenalized intercept and clipping. `experiment16.py` is the
   parent experiment with this refit as a sixth arm (`dimless16`); the other five arms are unchanged
   and reproduce `../results.json` exactly.

2. Casewise-uniform control on a pure pressure-gradient load (`gradient_probe.py`). Zero exact
   velocity, p = x^3 + y^3 - 1/2, meshes 12x12 and 24x6, viscosities 0.006, 0.02, 0.06 and 0.18.
   Arms: SH, the fitted constant c0, the published ridge and the uniform multiplier equal to the
   geometric mean of the ridge field on each case.

Run from this directory, with NumPy and SciPy (the parent modules import netCDF4, which these
calculations do not use; a stub module is sufficient):

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 fit16.py > fit16.json
python3 experiment16.py > results16.json            # 24 configurations, six arms
python3 gradient_probe.py .. gradient_probe.json    # 8 configurations
```

Expected summaries. Sixteen-input refit against the fitted constant, paired geometric means over
the eight configurations: velocity 0.964, pressure 0.962, divergence 1.003, identical at the base,
doubled-velocity and doubled-length scales (relative drift below 1e-10); 8/8 strict passes against
SH and 4 joint wins, 0 losses against the constant at each scale. Pressure-gradient probe, geometric
means of ratios to SH over the eight cases: velocity 0.290 (constant), 0.128 (ridge), 0.100
(casewise uniform, lower than the ridge in 8 of 8); divergence 0.428, 0.281, 0.201; pressure
0.991-0.993.
