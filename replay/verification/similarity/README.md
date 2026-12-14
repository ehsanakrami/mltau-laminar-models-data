# Refit and steady similarity experiment

This is the separate S52 steady solver. The frozen [design](PROTOCOL.md)
precedes the new solves. Eight configurations at each of three physical
scales give 24 positions per method. Five methods give 120 solves per
quadrature order. Paired scales reuse the same problems.

The files in release/ are unmodified from the [MIT v0.1.1 model and
data archive](https://doi.org/10.5281/zenodo.24046881). The local copy
flattens the paths of data/pressure45/{planned_cases.json,qualified_teachers.npz},
models/pressure45/selected_ridge.json, src/mltau_models/inference.py and
six analysis/rectangular_features modules. The MIT notice is retained.
Use Python with NumPy, SciPy and netCDF4. From this directory run

```bash
sha256sum -c INPUTS.sha256
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 fit.py > refit.json
python3 experiment.py --pilot --workers 1 > pilot.json
python3 experiment.py > repeated.json
python3 experiment.py --order 12 > repeated12.json
python3 analyze.py > readback.json
```

The analysis reads results.json and higher.json. To analyze the new
outputs in isolation copy them into an empty directory under those two
names and run the following command from this directory, replacing DIR
with its path.

```bash
python3 -c 'from analyze import *; print(json.dumps(analyze(ROOT/"DIR"),indent=2))'
```

model.json records the reduced ridge weights, training-only standardization
and the recovery error against the published full fit. Both solve files
keep all rows. score.json holds the ratios, geometric means and checks.
The report concerns finite stationary solutions in a separate implementation.
No inference on costs, independent sample size or uniqueness follows.
