#!/usr/bin/env python3
"""Verify the stored single-load pressure-space witness in exact arithmetic.

For a load with budget-normalized coordinates y and any pressure in the space, the normalized gradient error zeta
and L2 error E y + A zeta must satisfy |zeta| <= |B y| and |E y + A zeta| <= |y| for nonregression in both norms.
For any z,  z^T E y = z^T (E y + A zeta) - (A^T z)^T zeta <= |z||y| + |A^T z||B y|.  Hence
rho(z, y) = z^T E y / (|z||y| + |A^T z||B y|) > 1 proves that no pressure in the space, whatever closure produced
it, meets both budgets for the load y.

The float search only proposes (z, y).  The certificate is decided exactly: binary64 inputs are dyadic rationals,
all sums and products are done in Python integers, and  c > sqrt(a) + sqrt(b)  is decided as
c^2 - a - b > 0  and  (c^2 - a - b)^2 > 4ab  (no rounding anywhere).

The public matrix bundle uses E/A/B. The archived internal bundle uses
E/L/R for the same arrays. Use --check to verify the pinned witness and
--print-load to recover the exact coefficients of its load.
"""
import argparse
import hashlib
import io
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

# Every finite binary64 number is an integer multiple of 2**-1074.
SCALE = 1 << 1074
DATA = Path(__file__).resolve().parents[1] / "data" / "rank_one_20261129"


def load_matrices(path):
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
        schemas = (("E", "A", "B"), ("E", "L", "R"))
        keys = [schema for schema in schemas if set(schema) <= set(archive.files)]
        if len(keys) != 1:
            raise ValueError("expected exactly one matrix schema, E/A/B or E/L/R")
        E, A, B = (archive[key] for key in keys[0])

    if E.ndim != 2 or not all(E.shape):
        raise ValueError("E must be a nonempty two-dimensional array")
    rows, cols = E.shape
    if A.shape != (rows, rows) or B.shape != (cols, cols):
        raise ValueError("A and B must be square with the row and column dimensions of E")
    if any(array.dtype.kind != "f" or array.dtype.itemsize != 8
           or not np.isfinite(array).all() for array in (E, A, B)):
        raise ValueError("matrix entries must be finite binary64 values")
    return digest, E, A, B


def to_int(a):
    values = []
    for entry in a.flat:
        numerator, denominator = float(entry).as_integer_ratio()
        values.append(numerator * (SCALE // denominator))
    return np.array(values, dtype=object).reshape(a.shape)


def matvec(M, v):
    return [sum(M[i, j] * v[j] for j in range(M.shape[1]) if M[i, j] and v[j]) for i in range(M.shape[0])]


def search(E, A, B, starts=16, seed=20261129):
    from scipy.optimize import minimize

    m, n = E.shape

    def neg(x):
        zz, yy = x[:m], x[m:]
        nz, ny = np.linalg.norm(zz), np.linalg.norm(yy)
        Az, By = A.T @ zz, B @ yy
        nAz, nBy = np.linalg.norm(Az), np.linalg.norm(By)
        num, den = zz @ E @ yy, nz * ny + nAz * nBy
        r = num / den
        gz = (E @ yy - r * (zz / nz * ny + A @ (Az / nAz) * nBy)) / den
        gy = (E.T @ zz - r * (yy / ny * nz + B.T @ (By / nBy) * nAz)) / den
        return -r, -np.concatenate([gz, gy])

    rng = np.random.default_rng(seed)
    best, bx, vals = -np.inf, None, []
    for _ in range(starts):
        r = minimize(neg, rng.standard_normal(m + n), jac=True, method='L-BFGS-B',
                     options=dict(maxiter=20000, gtol=1e-13, ftol=1e-16))
        vals.append(float(-r.fun))
        if -r.fun > best:
            best, bx = float(-r.fun), r.x.copy()
    return bx[:m] / np.linalg.norm(bx[:m]), bx[m:] / np.linalg.norm(bx[m:]), sorted(vals, reverse=True)


def certify(E, A, B, z, y):
    m, n = E.shape
    if z.shape != (m,) or y.shape != (n,):
        raise ValueError("witness lengths must match E")
    if not np.isfinite(z).all() or not np.isfinite(y).all() or not np.any(z) or not np.any(y):
        raise ValueError("expected finite nonzero witness vectors")
    Ei, Ai, Bi, zi, yi = to_int(E), to_int(A), to_int(B), to_int(z), to_int(y)
    Ey = matvec(Ei, yi)
    num = Fraction(sum(zi[i] * Ey[i] for i in range(m)), SCALE ** 3)
    nz2 = Fraction(sum(v * v for v in zi), SCALE ** 2)
    ny2 = Fraction(sum(v * v for v in yi), SCALE ** 2)
    nAz2 = Fraction(sum(v * v for v in matvec(Ai.T, zi)), SCALE ** 4)
    nBy2 = Fraction(sum(v * v for v in matvec(Bi, yi)), SCALE ** 4)
    a, b = nz2 * ny2, nAz2 * nBy2

    def exceeds(c):
        lhs = c * c - a - b
        return c > 0 and lhs > 0 and lhs * lhs > 4 * a * b

    lo, hi = Fraction(1), Fraction(11, 10)
    if not exceeds(num / lo):
        return False, None
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if exceeds(num / mid) else (lo, mid)
    return True, lo


def trunc10(q):
    """Decimal string of a rational lower bound, truncated (never rounded up) to 10 places."""
    k = (q.numerator * 10 ** 10) // q.denominator
    return f'{k // 10 ** 10}.{k % 10 ** 10:010d}'


def recover_load(witness, y):
    payload = (DATA / "load_transform.json").read_bytes()
    if hashlib.sha256(payload).hexdigest() != witness["load_transform_sha256"]:
        raise ValueError("load transform SHA-256 differs from the witness record")
    transform = json.loads(payload)
    if transform["archived_matrices_sha256"] != witness["matrices_sha256"]:
        raise ValueError("load transform belongs to a different archived problem")
    T_P = np.array(transform["T_P"], dtype=np.float64)
    if T_P.shape != (y.size, y.size) or not np.isfinite(T_P).all():
        raise ValueError("load transform must be square and conform to y")
    coefficients = [Fraction(entry, SCALE ** 2)
                    for entry in matvec(to_int(T_P), to_int(y))]
    return {
        "basis": transform["basis"],
        "source_catalogue_sha256": transform["source_catalogue_sha256"],
        "source_coordinates_sha256": transform["source_coordinates_sha256"],
        "coefficients_exact": [str(coefficient) for coefficient in coefficients],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("matrices", type=Path, help="public E/A/B or archived E/L/R NPZ")
    parser.add_argument("--check", action="store_true", help="verify the pinned witness")
    parser.add_argument("--print-load", action="store_true", help="emit exact load coefficients")
    args = parser.parse_args()
    if args.print_load and not args.check:
        parser.error("--print-load requires --check")

    try:
        sha, E, A, B = load_matrices(args.matrices)
        if args.check:
            witness = json.loads((DATA / "rank_one_certificate.json").read_text())
            if sha not in (witness["matrices_sha256"], witness["public_matrices_sha256"]):
                raise ValueError(f"unrecognized matrix SHA-256: {sha}")
            z = np.array(witness["z"], dtype=np.float64)
            y = np.array(witness["y"], dtype=np.float64)
            values = None
        else:
            z, y, values = search(E, A, B)
        ok, lo = certify(E, A, B, z, y)
        lower = trunc10(lo) if ok else None
        if args.check and lower != witness["certified_rho_lower_bound"]:
            raise ValueError("recomputed bound differs from the pinned witness")
        result = {
            "matrices_sha256": sha,
            "certified_rho_gt_1": ok,
            "certified_rho_lower_bound": lower,
            "search_values": values,
        }
        if args.print_load:
            result["physical_load"] = recover_load(witness, y)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(json.dumps(result, indent=2))
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
