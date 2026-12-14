#!/usr/bin/env python3
"""Run the frozen unit-square periodic Taylor–Green verification roster."""

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter


MODELS = {"tm": "tezduyar_mittal_1992", "sh": "shakib_hughes_1991"}
CONFIG = {
    "config/strict": "true",
    "problem/type": "taylor_green",
    "problem/pressure_pin": "true",
    "problem/attach_pressure_nullspace": "false",
    "mesh/elem_type": "QUAD4",
    "mesh/xmin": 0, "mesh/xmax": 1, "mesh/ymin": 0, "mesh/ymax": 1,
    "mesh/periodic_x": "true", "mesh/periodic_y": "true",
    "fe/velocity_order": 1, "fe/pressure_order": 1,
    "fluid/rho": 1, "fluid/nu": 0.01, "fluid/Re": 100,
    "fluid/viscous_form": "symmetric_gradient",
    "turbulence/enabled": "false",
    "stabilization/method": "supg_pspg_lsic",
    "stabilization/use_supg": "true", "stabilization/use_pspg": "true",
    "stabilization/use_lsic": "true",
    "stabilization/C_supg": 4, "stabilization/C_lsic": 1,
    "stabilization/compute_tau_derivatives": "true",
    "time/scheme": "bdf2", "time/steady_tol": 0,
    "time/backtracking/enabled": "false",
    "nonlinear/method": "newton", "nonlinear/max_iterations": 60,
    "nonlinear/delta_abs_tol": 0,
    "nonlinear/require_residual_convergence": "true",
    "nonlinear/stagnation_accept_residual": 0,
    "nonlinear/line_search": "true",
    "nonlinear/jacobian_method": "hand_coded",
    "linear/solver_type": "preonly", "linear/preconditioner": "lu",
    "linear/mat_solver_type": "mumps",
    "output/enabled": "true", "output/directory": ".",
    "output/basename": "solution", "output/format": "exodus",
    "output/interval": 999999, "output/accepted_step_interval": 1,
    "output/parallel_io": "true", "verbosity/level": 1,
}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def roster():
    cases = {f"space_tm_{n}": ("tm", n, 0.000625, 0.05, False)
             for n in (8, 16, 24, 32)}
    for model in MODELS:
        for i, dt in enumerate((0.01, 0.005, 0.0025, 0.00125, 0.0003125, 0.00015625)):
            cases[f"time_{model}_{i}"] = (model, 24, dt, 0.05, False)
        cases[f"tolerance_{model}"] = (model, 24, 0.00125, 0.05, True)
        cases[f"long_{model}"] = (model, 24, 0.01, 1.6, False)
    return cases


def run_case(driver, root, name, parameters, core, timeout):
    model, n, dt, end, tight = parameters
    expected_steps = round(end / dt)
    case = root / name
    case.mkdir()
    options = dict(CONFIG)
    options.update({
        "mesh/nx": n, "mesh/ny": n, "time/dt": dt, "time/t_final": end,
        "stabilization/tau_model": MODELS[model],
        "nonlinear/abs_tol": 1e-13 if tight else 1e-12,
        "nonlinear/rel_tol": 1e-12 if tight else 1e-11,
    })
    config = case / "config.conf"
    config.write_text("".join(f"{key} = {value}\n" for key, value in options.items()))
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", TMPDIR=str(case))
    command = ["taskset", "-c", str(core), str(driver), "--config", config.name]
    started = perf_counter()
    with (case / "solver.log").open("w") as log:
        try:
            result = subprocess.run(command, cwd=case, env=env, stdout=log,
                                    stderr=subprocess.STDOUT, timeout=timeout, check=False)
            code = result.returncode
        except subprocess.TimeoutExpired:
            code = 124
    elapsed = perf_counter() - started
    log = (case / "solver.log").read_text(errors="replace")
    stops = re.findall(r"^\[nonlinear-stop\] (.*)$", log, re.M)
    qualified = []
    for line in stops:
        fields = dict(re.findall(r"([a-z-]+)=([^\s]+)", line))
        if fields.get("nonlinear-accepted") != "yes" or fields.get("residual-qualified") != "yes":
            continue
        initial = float(fields["initial-residual"])
        final = float(fields["final-residual"])
        if not math.isfinite(initial) or not math.isfinite(final) or initial < 0 or final < 0:
            continue
        if (final <= options["nonlinear/abs_tol"]
                or (initial > 0 and final / initial <= options["nonlinear/rel_tol"])):
            qualified.append(int(fields["step"]))
    accepted = len(qualified)
    terminal = (qualified == list(range(1, expected_steps + 1))
                and len(stops) == expected_steps
                and f"accepted-steps={expected_steps} rejected-attempts=0" in log)
    field = case / "solution.e"
    receipt = {
        "case": name, "model": model, "n": n, "dt": dt, "end": end,
        "returncode": code, "expected_steps": expected_steps,
        "stop_records": len(stops), "accepted": accepted, "terminal": terminal,
        "wall_seconds": elapsed, "core": core,
        "config_sha256": sha256(config),
        "solution_sha256": sha256(field) if field.is_file() else None,
    }
    (case / "run.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cases = roster()
    parser.add_argument("--driver", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", action="append", choices=cases)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args()
    driver = args.driver.resolve(strict=True)
    root = args.output.resolve()
    root.mkdir(parents=True)
    affinity = sorted(os.sched_getaffinity(0))
    selected = args.case or list(cases)
    if not 1 <= args.workers <= len(affinity) or len(set(selected)) != len(selected):
        parser.error("workers must fit the CPU affinity and each case must be unique")
    linkage = subprocess.run(["ldd", "-r", str(driver)], text=True,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    (root / "linkage.txt").write_text(linkage.stdout)
    if linkage.returncode or "not found" in linkage.stdout or "undefined symbol:" in linkage.stdout:
        parser.exit(1, "native runtime linkage failed; see linkage.txt\n")
    (root / "identity.json").write_text(json.dumps({
        "driver": str(driver), "driver_sha256": sha256(driver),
        "roster": {name: cases[name] for name in selected},
    }, indent=2) + "\n")

    def run_group(offset):
        return [run_case(driver, root, name, cases[name], affinity[offset], args.timeout)
                for name in selected[offset::args.workers]]

    with ThreadPoolExecutor(args.workers) as pool:
        rows = [row for group in pool.map(run_group, range(args.workers)) for row in group]
    (root / "runs.json").write_text(json.dumps(rows, indent=2) + "\n")
    for row in rows:
        print(row["case"], row["returncode"], row["accepted"],
              row["expected_steps"], f'{row["wall_seconds"]:.3f}s')
    return int(any(row["returncode"] or not row["terminal"] or not row["solution_sha256"]
                   for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
