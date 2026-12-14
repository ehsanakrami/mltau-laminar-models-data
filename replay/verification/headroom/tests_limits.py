"""Table of limits of the parameter laws (article, Section 2) against the laws as implemented.

Evaluates fem.Problem.tau with study.law at limiting arguments in two and three dimensions (velocity along an axis
and along the diagonal; cubic cells and first-layer cells with tangential spacing a times the normal spacing,
a = 1, 4, 16) and compares with the closed forms of the table: diffusive and advective limits of tau_M and tau_C and
the wall coefficient alpha = tau_M nu / h_n^2 at zero speed. The open solver is steady, so the column of the table
for small time steps is covered by the symbolic check verify_limits.py only.

  python3 tests_limits.py        prints every comparison; exits non-zero if one differs by more than 1e-5 (relative)
"""
import sys, types
import numpy as np
from fem import Problem, SH
import study

TOL = 1.e-5
bad = []


def tau(lawname, hx, u, nu):
    d = len(hx)
    L = dict(SH, **study.law(lawname, d)) if lawname != "coth_dir" else dict(SH, tm="coth", tc="coth", directional=True)
    o = types.SimpleNamespace(law=L, hx=np.array(hx, float), h=float(np.prod(hx) ** (1 / d)), d=d, nu=nu)
    T, _, tc, _, _ = Problem.tau(o, np.array([u], float))
    return float(T[0]), float(tc[0])


def check(label, value, expected):
    ok = abs(value - expected) <= TOL * max(abs(expected), 1e-300) if expected else abs(value) < 1e-6
    print(f"{'OK  ' if ok else 'FAIL'} {label}: {value:.8g} (expected {expected:.8g})")
    if not ok:
        bad.append(label)


nu, h = 0.37, 0.11
for d in (2, 3):
    for name in ("SH", "ST", "metric", "coth"):
        for direction in ("axis", "diagonal"):
            e = np.zeros(d)
            if direction == "axis":
                e[0] = 1.
            else:
                e[:] = 1 / np.sqrt(d)
            Td, Cd = tau(name, [h] * d, 1e-9 * e, nu)
            U = 1.e7
            Ta, Ca = tau(name, [h] * d, U * e, nu)
            tm_d, tc_d, tc_a = {"SH": (h * h / (4 * nu), 4 * nu, 2 * U * h),
                                "ST": (h * h / (12 * nu), 3 * nu, U * h / 2),
                                "metric": (h * h / (24 * np.sqrt(d) * nu), 6 * nu / np.sqrt(d), U * h / (2 * d)),
                                "coth": (h * h / (12 * nu), 0., U * h)}[name]
            tag = f"d={d} {name} {direction}"
            check(tag + " tau_M diffusive", Td, tm_d)
            check(tag + " tau_C diffusive", Cd, tc_d)
            check(tag + " tau_M advective", Ta, h / (2 * U))
            check(tag + " tau_C advective", Ca, tc_a)
    for a in (1, 4, 16):                                   # first layer: h_n = h, tangential spacings a h
        hx = [a * h] * (d - 1) + [h]
        g = (1 + (d - 1) * a ** -4) ** -0.5
        for name, alpha in (("SH", a ** (2 * (d - 1) / d) / 4), ("ST", a ** (2 * (d - 1) / d) / 12),
                            ("metric", g / 24), ("coth", a ** (2 * (d - 1) / d) / 12),
                            ("coth_dir", np.sqrt(d) * g / 12)):
            T, _ = tau(name, hx, np.zeros(d), nu)
            check(f"d={d} a={a} {name} alpha", T * nu / h ** 2, alpha)
print(f"{len(bad)} failures")
sys.exit(1 if bad else 0)
