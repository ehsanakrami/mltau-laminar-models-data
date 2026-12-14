# DFG periodic summary replay

Run the command below with Python 3. The two input views retain the values required for this comparison from the archived six-cycle and reference summaries. The NPZ or Exodus time histories are held in the research archive.

    python replay_dfg_summary.py fine_cycle_summary.json official_cycle_summary.json --out replay.json

Compare the rows in method_step_reference_rows with expected_ratios.json. The source digests in the two output documents identify different input views. The archived full-summary digests appear in expected_ratios.json.
