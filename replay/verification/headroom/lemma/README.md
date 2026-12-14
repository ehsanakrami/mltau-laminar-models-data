# Wall-row consistency checks (Section 3 of the article, Section S6 of the supplement)

The scripts check the wall-row lemma for the continuity rows of equal-order Q1/Q1 SUPG/PSPG elements:

    rho(q0) = H h_n^2 [ (1/12) d_n^2 u_n - alpha (Lap u).n ](x0) + O(h^(d+3)),   alpha = tau nu / h_n^2,

with n the inward unit normal, and its consequences for the pressure error. They import the open solver
(`../fem.py`, `../fem_split.py`, `../flows.py`) by relative path and run from this directory with Python 3, NumPy,
SciPy and SymPy. Every script has a reduced mode (`--quick`: the two coarsest meshes, fewer multipliers) that runs in
seconds to a few minutes. Use one thread per process (`OPENBLAS_NUM_THREADS=1`).

| script | what it does | output | full run |
|---|---|---|---|
| `symbolic.py` | exact symbolic integration of the continuity row over the patch of a wall, edge or corner node with generic Taylor coefficients; prints the coefficient of each power of h and its difference from the leading term, the vanishing h^(d+2) term, the next term (no-slip), the unequal-width term and the grad-div residual form | stdout | seconds (2D), up to ten minutes (3D with convection) |
| `rows.py SET` | continuity rows of the nodal interpolant of exact solutions assembled by the solver against the leading term; SET = noslip2d, stretch2d, through2d, 3d | `records/rows_SET.jsonl` | minutes |
| `next_term.py` | next-order term at alpha = 1/12 on no-slip walls (2D) against the assembled rows | `records/next_term.jsonl` | seconds |
| `momentum_rows.py` | momentum rows next to the wall against interior momentum rows | `records/momentum_rows.jsonl` | seconds |
| `convergence.py SET` | pressure convergence against the momentum multiplier, SH law, grad-div off; SET = S2, P2 (square cells, nu = 0.2 and 0.01), 3d, A4, A16 (cells 4:1, 16:1; scalar and directional lengths, alpha = 1/12 in the first layer), T (through-flow and Kovasznay data), Tfix, Kfix (data corrected to zero discrete flux) | `records/convergence_SET.jsonl` | 10-60 min per set |
| `tensor.py SET` | diagonal momentum parameter of `fem_split.py`: SET = stretch (tau_ii = h_i^2/(12 nu) at zero speed, cells 1:1, 4:1, 16:1), through (tau_ii = alpha*_i h^2/nu, zero-flux through-flow data) | `records/tensor_SET.jsonl` | minutes |
| `through_flux.py` | discrete boundary flux of interpolated through-flow data, corner and wall-strip shares of the pressure error, effect of the zero-flux correction | `records/through_flux.jsonl` | minutes |
| `scaling.py` | fit of the wall-layer excess to K abs(1/12 - alpha) alpha^(-beta) nu h^(3/2) norm(d_n^2 u_n) for the S2 and P2 records | stdout, `records/collapse.jsonl` | seconds |
| `tables.py` | writes `wall_rows.tex`, `wall_orders.tex` and `wall_orders_main.tex` to `data/elev_20261213` of the manuscript tree | LaTeX tables | seconds |
| `common.py` | flows (S2, P2, S3, P3: no-slip families; T2: sinusoidal through-flow; K2: Kovasznay), exact derivatives, wall rows, wall-layer mask, multiplier fields, zero-flux correction | | |

The figure of Section 3 is drawn by `scripts/plot_wall_consistency.py` of the manuscript tree from
`records/convergence_S2.jsonl` and `records/collapse.jsonl`.

## Records

`records/` holds the outputs of every run reported in the article and the supplement. The sets S2 and P2 of
`convergence.py`, `rows.py noslip2d`, `next_term.py`, `momentum_rows.py` and `through_flux.py` were recomputed with
these scripts and agree to the last digit with the original computation; `tensor.py` was computed with these scripts
(it uses `fem_split.py`). The remaining sets (`convergence.py` 3d, A4, A16, T, Tfix, Kfix; `rows.py` stretch2d,
through2d, 3d) are the outputs of the original computation with the same job definitions; the reduced runs of these
sets reproduce the corresponding records (two coarsest meshes, first multipliers).

Full reproduction, in this order:

    for s in S2 P2 3d A4 A16 T Tfix Kfix; do python convergence.py $s --out records/convergence_$s.jsonl; done
    for s in noslip2d stretch2d through2d 3d; do python rows.py $s --out records/rows_$s.jsonl; done
    python tensor.py stretch --out records/tensor_stretch.jsonl
    python tensor.py through --out records/tensor_through.jsonl
    python next_term.py --out records/next_term.jsonl
    python momentum_rows.py --out records/momentum_rows.jsonl
    python through_flux.py --out records/through_flux.jsonl
    python scaling.py
    python tables.py
    python symbolic.py 2 5 conv noslip sym        # leading term, vanishing h^(d+2) term, next term (2D)
    python symbolic.py 2 4 conv                   # unequal tangential widths
    python symbolic.py 2 4 conv noslip sym gd     # residual with nu grad(div u_h): consistent value 1/24
    python symbolic.py 2 5 conv noslip walls=2    # corner (2D)
    python symbolic.py 3 5 conv sym               # leading term and vanishing h^(d+2) term (3D)
    python symbolic.py 3 6 noslip sym             # next term (3D, Stokes part)
    python symbolic.py 3 5 noslip walls=2         # edge (3D)
    python symbolic.py 3 6 noslip walls=3         # corner (3D)

## fields.py (panels d-f of the figure of Section 3)

`python3 fields.py [n]` (default n = 32; a few seconds) solves flow S at nu = 0.2 with the SH law, the grad-div term
off and the uniform momentum multipliers 1, 1/3, 0.1 and 2, and writes `records/fields_S2.npz`: the mean-free
pressure error at samples and at nodes, its root-mean-square value per cell and per cell layer (distance from the
nearest wall), all relative to the L2 norm of the mean-free exact pressure. The pressure errors of the run equal
those of `records/convergence_S2.jsonl` on the same mesh. `scripts/plot_wall_consistency.py` reads the file.
