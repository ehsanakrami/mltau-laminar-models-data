#!/usr/bin/env python3
"""Reassemble periodic Q1 Taylor–Green observables from accepted Exodus states."""

import argparse
import json
from pathlib import Path

import netCDF4
import numpy as np

from run_native_tgv import sha256


KAPPA = 2 * np.pi
NU = 0.01


def exact(x, y, time):
    a = np.exp(-2 * KAPPA**2 * NU * time)
    sx, sy, cx, cy = np.sin(KAPPA*x), np.sin(KAPPA*y), np.cos(KAPPA*x), np.cos(KAPPA*y)
    values = np.stack((a*sx*cy, -a*cx*sy, a*a*(np.cos(2*KAPPA*x) + np.cos(2*KAPPA*y))/4), -1)
    gx = np.stack((a*KAPPA*cx*cy, a*KAPPA*sx*sy, -a*a*KAPPA*np.sin(2*KAPPA*x)/2), -1)
    gy = np.stack((-a*KAPPA*sx*sy, -a*KAPPA*cx*cy, -a*a*KAPPA*np.sin(2*KAPPA*y)/2), -1)
    return values, np.stack((gx, gy), -1)


def read_fields(path, receipt):
    if sha256(path) != receipt["solution_sha256"]:
        raise ValueError(f"{path}: solution digest change")
    with netCDF4.Dataset(path) as ds:
        ds.set_auto_mask(False)
        variables = ds.variables
        coords = np.column_stack((variables["coordx"][:], variables["coordy"][:]))
        connectivity = variables["connect1"][:] - 1
        times = np.asarray(variables["time_whole"][:])
        names = {row.tobytes().split(b"\0", 1)[0].decode("ascii").strip(): i
                 for i, row in enumerate(variables["name_nod_var"][:], 1)}
        states = np.stack([variables[f"vals_nod_var{names[name]}"][:] for name in ("u", "v", "p")], -1)
    if not all(np.isfinite(a).all() for a in (coords, times, states)):
        raise ValueError(f"{path}: nonfinite history")
    n = receipt["n"]
    if connectivity.shape != (n*n, 4) or np.any(connectivity < 0) or np.any(connectivity >= len(coords)):
        raise ValueError(f"{path}: unexpected QUAD4 connectivity")
    steps = receipt["expected_steps"]
    expected_times = receipt["dt"] * np.arange(1, steps + 1)
    if times.shape != expected_times.shape or np.max(np.abs(times - expected_times)) > 2e-12:
        raise ValueError(f"{path}: accepted-frame clock mismatch")
    grid = np.rint(coords * n).astype(int)
    if np.max(np.abs(coords - grid/n)) > 2e-13 or np.any(grid < 0) or np.any(grid > n):
        raise ValueError(f"{path}: unexpected uniform unit square")

    corners = grid[connectivity]
    offsets = corners - corners.min(axis=1, keepdims=True)
    order = np.argsort(offsets[..., 0] + 2 * offsets[..., 1], axis=1)
    connectivity = np.take_along_axis(connectivity, order, axis=1)
    expected_offsets = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
    if not np.all(grid[connectivity] - corners.min(axis=1, keepdims=True) == expected_offsets):
        raise ValueError(f"{path}: cell ordering or mapping")
    cell_origins = coords[connectivity[:, 0]]
    if len(np.unique(cell_origins, axis=0)) != n*n:
        raise ValueError(f"{path}: repeated or missing cells")

    periodic = grid % n
    dofs = periodic[:, 0] + n * periodic[:, 1]
    representative = np.empty(n*n, dtype=int)
    representative[dofs] = np.arange(len(dofs))
    seam_error = float(np.max(np.abs(states - states[:, representative[dofs], :])))
    initial = exact(coords[:, 0], coords[:, 1], 0)[0]
    return times, np.concatenate((initial[None, ...], states)), connectivity, cell_origins, dofs, seam_error


def quadrature(order, h):
    points, weights = np.polynomial.legendre.leggauss(order)
    x, y = np.meshgrid((points+1)/2, (points+1)/2)
    x, y = x.ravel(), y.ravel()
    N = np.stack(((1-x)*(1-y), x*(1-y), (1-x)*y, x*y), -1)
    dx = np.stack((-(1-y), 1-y, -y, y), -1) / h
    dy = np.stack((-(1-x), -x, 1-x, x), -1) / h
    return h*np.stack((x, y), -1), N, np.stack((dx, dy), -1), np.outer(weights, weights).ravel()*h*h/4


def interpolate(nodal, N, dN):
    return np.einsum("qa,eac->eqc", N, nodal), np.einsum("qad,eac->eqcd", dN, nodal)


def analyze_case(root, receipt):
    if not receipt["terminal"] or receipt["returncode"]:
        return {**receipt, "admitted": False}, None
    times, states, conn, origins, dofs, seam_error = read_fields(root/"solution.e", receipt)
    n, dt = receipt["n"], receipt["dt"]
    _, N, dN, w = quadrature(3, 1/n)

    def integral(values):
        return np.sum(values*w)

    previous, _ = interpolate(states[0, conn], N, dN)
    older = previous
    history = []
    for step, time in enumerate(times, 1):
        field, gradient = interpolate(states[step, conn], N, dN)
        u, u_old, u_older = field[..., :2], previous[..., :2], older[..., :2]
        du = (u - u_old)/dt if step <= 2 else (3*u - 4*u_old + u_older)/(2*dt)
        grad_u, grad_p = gradient[..., :2, :], gradient[..., 2, :]
        divergence = np.trace(grad_u, axis1=-2, axis2=-1)
        advective = np.einsum("eqcd,eqd->eqc", grad_u, u)
        g = advective + grad_p
        strong = du + g
        # On this uniform affine QUAD4 grid the native length is 1/n.
        clock = (2/dt)**2 if receipt["model"] == "sh" else 0
        tau_m = (clock + 4*n*n*np.sum(u*u, axis=-1) + (4*NU*n*n)**2)**(-0.5)
        tau_c = 1/(n*n*tau_m)
        strain = (grad_u + grad_u.swapaxes(-1, -2))/2
        terms = {
            "time": integral(np.sum(du*u, axis=-1)),
            "advection": integral(np.sum(advective*u, axis=-1)),
            "viscous": 2*NU*integral(np.sum(strain*strain, axis=(-1, -2))),
            "grad_div": integral(tau_c*divergence**2),
            "supg_pspg": integral(tau_m*np.sum(g*strong, axis=-1)),
        }
        energy = integral(np.sum(u*u, axis=-1))/2
        energy_old = integral(np.sum(u_old*u_old, axis=-1))/2
        if step <= 2:
            increment = energy - energy_old
            defect = integral(np.sum((u-u_old)**2, axis=-1))/2
        else:
            increment = (energy-energy_old)/2 + integral(
                np.sum((2*u-u_old)**2 - (2*u_old-u_older)**2, axis=-1))/4
            defect = integral(np.sum((u-2*u_old+u_older)**2, axis=-1))/4

        weak = np.einsum("q,qa,eq->ea", w, N, divergence)
        pspg = np.einsum("q,qad,eqd,eq->ea", w, dN, strong, tau_m)
        pressure_moment = np.bincount(dofs[conn].ravel(), weak.ravel(), minlength=n*n)
        stabilized_moment = np.bincount(dofs[conn].ravel(), (weak+pspg).ravel(), minlength=n*n)
        cell_flux = divergence@w
        history.append({
            "time": float(time), "bdf_order": 1 if step <= 2 else 2,
            "energy": float(energy), "exact_energy": float(np.exp(-4*KAPPA**2*NU*time)/4),
            "discrete_energy_increment": float(increment), "time_defect": float(defect),
            **{name+"_work": float(value) for name, value in terms.items()},
            "pressure_momentum_work": float(-integral(field[..., 2]*divergence)),
            "pressure_continuity_work": float(integral(field[..., 2]*divergence)),
            "discrete_work_defect": float(abs(sum(terms.values())) / sum(abs(v) for v in terms.values())),
            "time_identity_defect": float(abs(terms["time"] - (increment+defect)/dt)),
            "divergence_l2": float(np.sqrt(integral(divergence**2))),
            "net_flux": float(cell_flux.sum()), "max_cell_flux": float(np.max(np.abs(cell_flux))),
            "weak_moment_linf": float(np.max(np.abs(pressure_moment))),
            "stabilized_moment_linf": float(np.max(np.abs(stabilized_moment))),
        })
        older, previous = previous, field

    offsets, N_hi, dN_hi, w_hi = quadrature(8, 1/n)
    coords = origins[:, None, :] + offsets[None, ...]
    truth, truth_gradient = exact(coords[..., 0], coords[..., 1], times[-1])
    numerical, numerical_gradient = interpolate(states[-1, conn], N_hi, dN_hi)
    error, gradient_error = numerical-truth, numerical_gradient-truth_gradient
    mean_free_pressure = error[..., 2] - np.sum(w_hi*error[..., 2])
    admitted = seam_error < 2e-10
    summary = {
        **receipt, "admitted": admitted, "periodic_seam_linf": seam_error,
        "velocity_l2": float(np.sqrt(np.sum(w_hi*np.sum(error[..., :2]**2, axis=-1)))),
        "velocity_h1_seminorm": float(np.sqrt(np.sum(w_hi*np.sum(
            gradient_error[..., :2, :]**2, axis=(-1, -2))))),
        "pressure_l2": float(np.sqrt(np.sum(w_hi*mean_free_pressure**2))),
        "pressure_gradient_l2": float(np.sqrt(np.sum(w_hi*np.sum(gradient_error[..., 2, :]**2, axis=-1)))),
        "final": history[-1],
        "max_relative_work_defect": max(row["discrete_work_defect"] for row in history),
        "max_time_identity_defect": max(row["time_identity_defect"] for row in history),
        "max_net_flux": max(abs(row["net_flux"]) for row in history),
        "max_stabilized_moment": max(row["stabilized_moment_linf"] for row in history),
    }
    return summary, (states[-1, conn, :2].copy(), history)


def temporal_summary(model, results, nodal):
    rows = [results[f"time_{model}_{i}"] for i in range(6)]
    tight = results[f"tolerance_{model}"]
    if not all(row["admitted"] for row in [*rows, tight]):
        return {"resolved": False, "reason": "incomplete same-operator trajectory set"}
    _, N, _, weights = quadrature(3, 1/rows[0]["n"])

    def distance(first, second):
        diff = np.einsum("qa,eac->eqc", N, nodal[first["case"]] - nodal[second["case"]])
        return float(np.sqrt(np.sum(weights*np.sum(diff**2, axis=-1))))

    adjacent = [distance(a, b) for a, b in zip(rows[:3], rows[1:4])]
    minimum = min(adjacent)
    tolerance = distance(rows[3], tight)
    reference = distance(rows[-2], rows[-1])
    return {
        "adjacent_deltas": adjacent,
        "orders": [float(np.log2(a/b)) for a, b in zip(adjacent[:-1], adjacent[1:])],
        "finest_reference_delta": reference,
        "tolerance_delta": tolerance,
        "resolved": max(tolerance, reference) < 0.1*minimum,
        "same_spatial_operator": model == "tm",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory with runs.json and per-case Exodus files")
    parser.add_argument("--out", type=Path, required=True, help="JSON with derived metrics")
    args = parser.parse_args()
    rows = json.loads((args.root/"runs.json").read_text())
    results, nodal, histories = {}, {}, {}
    for row in rows:
        name = row["case"]
        try:
            results[name], payload = analyze_case(args.root/name, row)
        except (ValueError, KeyError) as error:
            results[name], payload = {**row, "admitted": False, "readback_error": str(error)}, None
        if payload is not None:
            nodal[name], histories[name] = payload
        print(name, results[name].get("max_relative_work_defect", results[name].get("readback_error")))
    models = (model for model in ("tm", "sh")
              if {f"tolerance_{model}", *(f"time_{model}_{i}" for i in range(6))} <= results.keys())
    space = [row for name, row in sorted(results.items(), key=lambda item: item[1]["n"])
             if name.startswith("space_tm_") and row["admitted"]]
    metrics = ("velocity_l2", "velocity_h1_seminorm", "pressure_l2", "pressure_gradient_l2")
    rates = {metric: [float(np.log(a[metric]/b[metric]) / np.log(b["n"]/a["n"]))
                      for a,b in zip(space[:-1], space[1:])]
             for metric in metrics}
    output = {
        "identity": json.loads((args.root/"identity.json").read_text()),
        "run_receipt_sha256": sha256(args.root/"runs.json"),
        "cases": results,
        "admitted_spatial_grids": [row["n"] for row in space],
        "spatial_rates": rates,
        "temporal": {model: temporal_summary(model, results, nodal) for model in models},
        "long": {name: history for name, history in histories.items() if name.startswith("long_")},
    }
    args.out.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    return int(any(not row["admitted"] for row in results.values()))


if __name__ == "__main__":
    raise SystemExit(main())
