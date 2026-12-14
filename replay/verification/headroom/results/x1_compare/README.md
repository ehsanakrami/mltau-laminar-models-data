# Agreement of the superseded first regime-map run with the final-code records

Written by `compare_runs.py` (one directory per set: `agreement.json`, `agreement.md`).
* `stretched`, `3d`: `x1_first_run/x1_<set>.jsonl` against `x1/x1_<set>.jsonl` (the level n = 24 was computed with
  the final code only).
* `2d`: `first_all.jsonl` is the concatenation of the first-run files `x1_first_run/x1_2d*.jsonl` (150 cases:
  n <= 64 and six cases with n = 128), `final_all.jsonl` that of `x1/x1_2d.jsonl` and `x1/x1_2d_n128_{a,b,c}.jsonl`
  (180 cases); later lines replace earlier lines with the same key.
