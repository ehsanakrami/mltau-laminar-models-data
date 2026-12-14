# Computational verification and evidence

The [verification protocol](PROTOCOL.md) identifies the registered cases,
control operators and tolerances. The supplementary scripts report
the terminal status of each case and independent field readbacks.

## Direct tests of spatial learning

[The 3D study](brick3d/README.md) includes the solver, teacher generation,
model fits, fixed and optimized uniform controls, matched-mean comparisons,
stored fields and a separate residual reconstruction. Follow its instructions
to reproduce S53 and the independent 2D neural pilot in S54. At the paper
or replay archive root, use `python3 scripts/plot_brick3d.py --out rebuilt-figures
--tables rebuilt-tables` to regenerate the vector plot and two tables.

Run `python3 verification/direct_comparisons.py` from the same root for the
paired 2D pressure-ridge comparison. Compare the output with
`verification/direct_results.json`. Both failed comparisons remain visible.

## Native periodic Taylor–Green

The admitted native driver has SHA-256
`c92a66711d3bf3fc9f558762e3c7471ac196c0f50c7e8ada79b98f1f75df9eb5`.
It was recovered from the pre-sync research checkout under
`<SOURCE>/PhD-local-research-20261202/mtfsi/02.src/build/tests/`.
The 92-library closure and one-rank execution use the archived OpenMPI 4
toolchain and VTK 9.1 compatibility bundle. The [curated metrics](native_tgv_results.json)
include both terminal status and the independently integrated quantities.

Run the registered cases with the native runtime already in the environment.
The output directory must be new. A nonzero exit can correspond to a retained
failed case, with its receipt in the output directory.

```bash
python verification/run_native_tgv.py --driver /path/to/mtfsi_ns_driver \
  --output /path/to/new/tgv-attempt --workers 4
OPENBLAS_NUM_THREADS=1 python verification/read_native_tgv.py \
  /path/to/new/tgv-attempt --out /path/to/derived.json
```

The raw archive is
`<DATA>/ML_TAU_LAMINAR_2026/verification_20261211/local_tgv`.
Its `FINAL_ARCHIVE.json` SHA-256 is
`2ab02e428370c0fe36fe28854ae8d02f6f841575dd22e1942b8329a33737dcf7`.
The manifest binds 107 files and 29,751,194 bytes, including logs, exact
configs, Exodus fields, loader digests, and the complete readback
`DERIVED_R2.json`. The curated long-time traces keep the first output,
every eighth step and the final output.

Nineteen of twenty trajectories reached the prescribed terminal time. The
$8^2$ spatial TM case stopped at step 17 after 16 accepted steps.
The accepted $16^2$, $24^2$ and $32^2$ grids gave adjacent velocity
$L^2$ rates of 2.120 and 2.105 and $H^1$ seminorm rates of 1.034 and 1.014.
At fixed mesh the TM adjacent time orders were 1.984 and 2.002.
The SH time-step clock gave increasing adjacent differences over the same
ladder. The TM law depends on the state and mesh and leaves the time-step
clock out of the stabilization parameters.

The reconstructed assembled balances closed within $1.017\times10^{-12}$
relative over the admitted cases. Both nonzero cell fluxes and pointwise
divergence coexist with small global flux and stabilized pressure moments.
At $t=1.6$, kinetic energies were 0.01808606 for TM and 0.01475625 for SH,
against 0.01998221 for the analytical solution. These are resolved work
diagnostics for the represented velocity and the registered cases.

The corrected local driver requires glibc 2.38. The MeluXina login reports
glibc 2.28 and its live queue included `AssocGrpGRESMinutes` holds.
The native verification therefore used the recovered local runtime.
The archive preserves those new local results and the historical HPC
evidence retains its own platform and conditions.

## Independent finite-element controls

The [Oseen factorial](oseen_q1_factorial.py) assembles the weak
symmetric-stress operator and holds the mesh, forcing, gauge and advection
fixed. It toggles the strong residual's \(\nu\nabla(\nabla\cdot u_h)\)
contribution and crosses this with two fixed coefficient levels. All 48
steady solutions reached a direct-solve residual below \(3.5\times10^{-16}\).
The representable pressure-gradient control gives velocity at roundoff.
At \(32^2\), changing the common scale from 1 to 0.249 raises the
manufactured pressure error from \(4.78386\times10^{-4}\) to
\(6.19898\times10^{-4}\) with the vector residual, and lowers it from
\(1.71372\times10^{-3}\) to \(3.79785\times10^{-4}\) with full strong
stress. The [complete table](oseen_q1_factorial_results.json) retains all
meshes and both pure-gradient loads. It is an attribution test for the
residual form with constant coefficients in the Oseen linearization.

The [classical cube control](stokes_3d_mms.py) uses scikit-fem 12.0.2.
Its [three-grid readback](stokes_3d_mms_result.json) records the errors
and coarse-to-fine rates. The pressure \(L^2\) rates are 2.004 and 2.046.
The \(8^3\) velocity \(L^2\) error is \(1.87150\times10^{-3}\), and
the largest free residual over all meshes is \(1.624\times10^{-15}\).
The velocity rates differ across the two grid pairs. This exercise
qualifies the stated Stokes setup and norm integration.

## Frozen ridge scorecard

[replay_pressure_ridge.py](replay_pressure_ridge.py) scores the two paired
Gauss-20 rows for the 32 cases in the recovered pressure-learning v10
archive. The [curated output](pressure_ridge_plot_data.json) binds the
archived results, rows and frozen model pack. It preserves the two missing
predictor cases and uses the constant fitted to the same teacher targets
for every paired pressure ratio.

## Periodic cylinder

[replay_dfg_summary.py](replay_dfg_summary.py) takes the archived
`spatial_results.json` of the 74,250-cell vector-Laplacian/do-nothing
cohort and the frozen `official_periodic_summary.json`. These inputs are
at `<DATA>/mltau_private_20260921/spatial_production_20260923/`
and in `2026-09-21_mltau_dfg_completion` under the recovered checkout's
`runs/` tree, respectively. Their digests are in the
[derived results](dfg_summary_results.json). The script compares the
means of six-cycle functionals with each of the three named reference
summaries. The underlying [FEATFLOW setup](https://wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/flow/dfg_benchmark2_re100.html)
uses its own probe coordinates and computed reference series.

The six learned fits, two steps and three references give 36 comparison
rows. All lift-amplitude ratios to SH are below one and both pressure
extrema ratios are above one throughout. The separate symmetric-traction
cohort's 0/86 qualification outcome and the earlier incomplete mesh pairs
remain in the paper's supplementary benchmark records.

## Exact pressure witness

Follow the [witness instructions](../data/rank_one_20261129/README.txt).
The public matrix bundle and the private original arrays have distinct,
pinned container digests and the same numerical matrices. The verifier
uses the local supplemental transform to emit all 57 exact load
coefficients when requested.

## Fixed-load bracket and the additional similarity experiment

The [independent steady experiment](similarity/README.md) includes the
teacher subset, both regression fits and the solver. The article reports
it separately from the native test roster. The numerical replay ZIP in
../submission_package_current/ contains the matrices for the additional
primal verification. From its extracted root run

```bash
python3 verification/primal.py rank_one/public-v0.1.1/verification/linear_pressure/pressure_certificate_data.npz
```

The default mode checks the 464 stored candidate coordinates exactly.
Adding --search instead generates a new trial by SVD, checks both bounds
and emits the trial. A new search can give different low bits. The two
rational endpoints apply only to the same fixed normalized load.
