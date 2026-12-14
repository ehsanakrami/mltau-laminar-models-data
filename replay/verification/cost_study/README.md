# Production-solver cost study: derived data behind Section 7.1 and Supplement S21

`data/` holds the per-grid dataset and the group statistics from which `scripts/make_price_tex.py` generates the
production-solver numbers of the price section (macros `PrProd...`):

| File | Content |
|---|---|
| `workprecision_pergrid.csv` | one row per study, start, family, grid and arm: completion, median wall and CPU time, median velocity, mean-free pressure and divergence errors |
| `equal_time_ratios.csv` | every learned/control contrast on every control grid: same-grid error and time ratios, equal-time error ratio, equal-error time ratio (wall and CPU timers; velocity and pressure) |
| `equal_time_summary.json`, `equal_time_summary.md` | summaries of the contrasts by study and control |
| `price_groups.csv` | the group statistics quoted in the text |
| `same_grid_overheads.csv` | same-grid time ratios of the cost table |
| `cost_model_fits.csv` | fits t = a + b N, cost exponents and work-precision slopes |
| `breakeven_thresholds.csv`, `breakeven_table.tex` | break-even ratios of the proposition for stated exponents |

`programs/` holds the programs that built these files from the per-call timing records and analysis records of the
production-solver studies (`build_dataset.py`, `price_groups.py`, `same_grid_overheads.py` and their helpers). Those
input records are retained by the authors (see the data and code section of the supplement); with them in a
directory `src/` next to the programs, `python3 build_dataset.py ../data && python3 price_groups.py ../data &&
python3 same_grid_overheads.py ../data` rebuilds `data/`.

Equal-time and equal-error ratios are point estimates from medians, interpolated along each method's own five-level
ladder without extrapolation; no timing interval is attached to them.
