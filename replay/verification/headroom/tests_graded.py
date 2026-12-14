"""Checks of fem_graded.py before any X8 solve (PROTOCOL.md, X8 "Implementation").

(a) uniform spacing: GradedProblem against fem.Problem (residual, tangent, solution, scores, floors, Peclet numbers,
    adjoint gradients) for SH, ST, metric, coth and directional coth on 12 x 12 and 16 x 8;
(b) graded mesh (n = 12, beta = 2): central finite differences of the tangent and of the adjoint gradients of
    log e_u, log e_p, log d with respect to single log multipliers (full re-solves), all six laws; closed forms of WN
    and the zero-speed wall coefficients tau_M nu / h_n^2 of the six laws in the first layer at mid-wall;
(c) residual on a graded mesh (n = 6, beta = 1.5) against a plain-loop implementation written here (SH, WN);
(d) manufactured ladder, planar S(1.1, 1.75), nu = 0.05, beta = 1.5, n = 8..64, law WN: observed orders;
(e) floors against a dense weighted least-squares fit on a small graded mesh.

  python3 tests_graded.py OUT.json"""
import json
import sys
import time
import numpy as np
from fem import Problem
from fem_graded import GradedProblem, graded_coords, WN
from flows import planar, layer2d
from study import law

LAWS5 = ("SH", "ST", "metric", "coth", "coth_dir")
LAWS6 = LAWS5 + ("WN",)


def make_law(name):
    if name == "WN":
        return dict(WN)
    if name == "coth_dir":
        return dict(law("coth", 2), directional=True)
    return law(name, 2)


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(abs(a - b).max() / max(abs(b).max(), 1e-300))


# ============================================================================ (a)
def check_uniform(flow, grid, name, seed=0):
    rng = np.random.default_rng(seed)
    L = make_law(name)
    p0 = Problem(flow, flow.nu, grid, law=L)
    p1 = GradedProblem(flow, flow.nu, [np.arange(n + 1) / n for n in grid], law=L)
    out = {}
    out["nodes_abs"] = float(abs(p0.xn - p1.xn).max())
    m = np.exp(rng.uniform(-1.5, 1., (p0.ne, 2)))
    z = p0.z0.copy()
    z[p0.free] = .3 * rng.standard_normal(p0.nfree)
    r0, J0, M0, C0 = p0.assemble(z, m)
    r1, J1, M1, C1 = p1.assemble(z, m)
    out["residual_rel"] = rel(r1, r0)
    out["tangent_rel"] = float(abs(J1 - J0).max() / abs(J0).max())
    out["M_C_rel"] = max(rel(M1, M0), rel(C1, C0))
    ms = np.exp(rng.uniform(-1., .5, (p0.ne, 2)))
    z0 = p0.robust_solve(ms)
    z1 = p1.robust_solve(ms)
    out["solution_rel"] = rel(z1, z0)
    s0, s1 = p0.scores(z0), p1.scores(z1)
    out["scores_rel"] = max(abs(s1[k] / s0[k] - 1) for k in s0)
    f0, f1 = p0.floors(), p1.floors()
    out["floors_rel"] = max(abs(f1[k] / f0[k] - 1) for k in f0)
    pe0, pe1 = p0.peclet(), p1.peclet()
    out["peclet_rel"] = max(abs(pe1[k] / pe0[k] - 1) for k in ("rms", "max"))
    g0 = p0.gradients(z0, ms, keys=("u", "p", "d", "H1"))
    g1 = p1.gradients(z1, ms, keys=("u", "p", "d", "H1"))
    out["adjoint_rel"] = max(rel(g1[k], g0[k]) for k in g0)
    out["adjoint_abs"] = max(float(abs(g1[k] - g0[k]).max()) for k in g0)
    return out


# ============================================================================ (b)
def check_graded_fd(flow, n, beta, name, seed=1):
    rng = np.random.default_rng(seed)
    prob = GradedProblem.graded(flow, flow.nu, n, beta, law=make_law(name))
    out = dict(A_w=prob.mesh_data()["A_w"][0])
    m = np.exp(rng.uniform(-1.5, 1., (prob.ne, 2)))
    z = prob.z0.copy()
    z[prob.free] = .3 * rng.standard_normal(prob.nfree)
    _, J, _, _ = prob.assemble(z, m)
    v = rng.standard_normal(prob.nfree)
    Jv = J @ v
    tan = {}
    for eps in (1.e-4, 1.e-5, 1.e-6, 1.e-7):
        zp, zm = z.copy(), z.copy()
        zp[prob.free] += eps * v
        zm[prob.free] -= eps * v
        fd = (prob.assemble(zp, m, False) - prob.assemble(zm, m, False)) / (2 * eps)
        tan[f"{eps:g}"] = float(np.linalg.norm(fd - Jv) / np.linalg.norm(Jv))
    out["tangent_rel"] = tan
    out["tangent_best"] = min(tan.values())
    # adjoint: single cells (corner, mid-wall first layer, second layer, centre, two random) and both channels
    ms = np.exp(rng.uniform(-1., .5, (prob.ne, 2)))
    info = {}
    zs = prob.robust_solve(ms, info=info)
    out["start"] = info.get("start")
    g = prob.gradients(zs, ms, keys=("u", "p", "d"))
    ij = [(0, 0), (n // 2, 0), (n // 2, 1), (n // 2, n // 2)] + [tuple(rng.integers(0, n, 2)) for _ in range(2)]
    cells = [int(i * n + j) for i, j in ij]
    rows, worst = [], {}
    for c in cells:
        for ch in (0, 1):
            for eps in (1.e-3, 1.e-4):
                sc = []
                for s in (1, -1):
                    mm = ms.copy()
                    mm[c, ch] *= np.exp(s * eps)
                    sc.append(prob.scores(prob.solve(mm, start=zs)))
                for k in ("u", "p", "d"):
                    fd = (np.log(sc[0][k]) - np.log(sc[1][k])) / (2 * eps)
                    ad = float(g[k][c, ch])
                    err = abs(fd - ad)
                    rows.append(dict(cell=c, channel=ch, eps=eps, key=k, adjoint=ad, fd=float(fd), abs_err=float(err),
                                     rel_err=float(err / max(abs(ad), 1e-300))))
    for k in ("u", "p", "d"):
        sel = [r for r in rows if r["key"] == k]
        best = {}
        for r in sel:                                       # best step per (cell, channel)
            kk = (r["cell"], r["channel"])
            if kk not in best or r["abs_err"] < best[kk]["abs_err"]:
                best[kk] = r
        scale = max(abs(r["adjoint"]) for r in sel)
        big = [r for r in best.values() if abs(r["adjoint"]) > 1e-8 * scale]     # entries that are not zero to round-off
        worst[k] = dict(max_abs_err=max(r["abs_err"] for r in best.values()),
                        max_rel_err_vs_largest_entry=max(r["abs_err"] for r in best.values()) / scale,
                        max_rel_err_entrywise=max(r["rel_err"] for r in big),
                        entries=len(best), entries_zero_to_roundoff=len(best) - len(big),
                        largest_entry=scale)
    out["adjoint"] = worst
    out["adjoint_rows"] = rows
    return out


def check_wn_closed_form(seed=2):
    """tau_M and tau_C of WN against the closed forms at random velocities on a graded mesh."""
    rng = np.random.default_rng(seed)
    flow = planar("S", 1.1, 1.75, .05)
    prob = GradedProblem.graded(flow, .05, 12, 2., law=dict(WN))
    nu = prob.nu
    u = rng.standard_normal((prob.ne, 5, 2)) * np.exp(rng.uniform(-6, 2, (prob.ne, 5, 1)))
    u[:, 0] = 0.
    T, dT, tc, dtc, _ = prob.tau(u)
    hx, hmin = prob.hx[:, None, :], prob.hx.min(1)[:, None]
    T_ref = (4 * (u ** 2 / hx ** 2).sum(-1) + 9 * (4 * nu) ** 2 / hmin ** 4) ** -.5
    tc_ref = hmin ** 2 / (4 * T_ref)
    return dict(tau_M_rel=rel(T, T_ref), tau_C_rel=rel(tc, tc_ref),
                tau_M_nu_over_hmin2_at_zero_speed=[float((T[:, 0] * nu / hmin[:, 0] ** 2).min()),
                                                   float((T[:, 0] * nu / hmin[:, 0] ** 2).max())])


def check_wall_coefficients():
    """tau_M nu / h_n^2 at zero speed in the first layer at mid-wall (cell (n/2, 0)) against the protocol values."""
    flow = planar("S", 1.1, 1.75, .05)
    out = {}
    for beta in (1.5, 2.):
        for n in (16, 64):
            res = {}
            for name in LAWS6:
                prob = GradedProblem.graded(flow, .05, n, beta, law=make_law(name))
                c = (n // 2) * n
                hn, ht = prob.hx[c, 1], prob.hx[c, 0]
                A = ht / hn
                gam = (1 + A ** -4) ** -.5
                pred = dict(SH=A / 4, ST=A / 12, coth=A / 12, metric=gam / 24, coth_dir=np.sqrt(2) * gam / 12,
                            WN=1 / 12)[name]
                T = prob.tau(np.zeros((prob.ne, 1, 2)))[0][c, 0]
                val = T * prob.nu / hn ** 2
                res[name] = dict(value=float(val), predicted=float(pred), rel=float(abs(val / pred - 1)))
            out[f"beta={beta},n={n}"] = dict(A_first_layer=float(A), laws=res)
    return out


# ============================================================================ (c)
def loop_residual(flow, coords, z, m, which):
    """Global residual by explicit loops over cells and Gauss points (bilinear shape functions written out)."""
    nu = flow.nu
    xc, yc = coords
    nx, ny = len(xc) - 1, len(yc) - 1
    NN = (nx + 1) * (ny + 1)
    node = lambda i, j: i * (ny + 1) + j
    r, w = np.polynomial.legendre.leggauss(4)
    t, wt = (1 + r) / 2, w / 2
    R = np.zeros(3 * NN)
    cell = 0
    for i in range(nx):
        for j in range(ny):
            hx, hy = xc[i + 1] - xc[i], yc[j + 1] - yc[j]
            nodes = [node(i + a, j + b) for a in (0, 1) for b in (0, 1)]
            ab = [(a, b) for a in (0, 1) for b in (0, 1)]
            u1, u2, pp = z[nodes], z[[NN + k for k in nodes]], z[[2 * NN + k for k in nodes]]
            for qx in range(4):
                for qy in range(4):
                    xi, eta = t[qx], t[qy]
                    X = np.array([[xc[i] + xi * hx, yc[j] + eta * hy]])
                    f = flow(X, True)[3][0]
                    N = np.array([(xi if a else 1 - xi) * (eta if b else 1 - eta) for a, b in ab])
                    Nx = np.array([(2 * a - 1) * (eta if b else 1 - eta) / hx for a, b in ab])
                    Ny = np.array([(xi if a else 1 - xi) * (2 * b - 1) / hy for a, b in ab])
                    W = wt[qx] * wt[qy] * hx * hy
                    U = np.array([N @ u1, N @ u2])
                    Gu = np.array([[Nx @ u1, Ny @ u1], [Nx @ u2, Ny @ u2]])
                    Gp = np.array([Nx @ pp, Ny @ pp])
                    P = N @ pp
                    div = Gu[0, 0] + Gu[1, 1]
                    eps = .5 * (Gu + Gu.T)
                    conv = Gu @ U
                    rM = conv + Gp - f
                    if which == "SH":
                        h2 = hx * hy
                        tM = (4 * (U @ U) / h2 + (4 * nu / h2) ** 2) ** -.5
                        tC = h2 / tM
                    elif which == "WN":
                        hmin = min(hx, hy)
                        tM = (4 * (U[0] ** 2 / hx ** 2 + U[1] ** 2 / hy ** 2) + 9 * (4 * nu) ** 2 / hmin ** 4) ** -.5
                        tC = hmin ** 2 / (4 * tM)
                    tM *= m[cell, 0]
                    tC *= m[cell, 1]
                    for A in range(4):
                        dN = np.array([Nx[A], Ny[A]])
                        for c in range(2):
                            val = (2 * nu * (eps[c] @ dN) - P * dN[c] + N[A] * (conv[c] - f[c])
                                   + tM * (U @ dN) * rM[c] + tC * dN[c] * div)
                            R[c * NN + nodes[A]] += W * val
                        R[2 * NN + nodes[A]] += W * (N[A] * div + tM * (dN @ rM))
            cell += 1
    inner = [node(i, j) for i in range(1, nx) for j in range(1, ny)]
    free = inner + [NN + k for k in inner] + list(range(2 * NN + 1, 3 * NN))
    return R[free]


def check_loops(seed=3):
    rng = np.random.default_rng(seed)
    out = {}
    for fname, flow in (("S(1.1,1.75),nu=0.05", planar("S", 1.1, 1.75, .05)),
                        ("L(4nu,1.5),nu=0.0125", layer2d(4 * .0125, 1.5, .0125))):
        coords = [graded_coords(6, 1.5)] * 2
        for name in ("SH", "WN"):
            prob = GradedProblem(flow, flow.nu, coords, law=make_law(name))
            m = np.exp(rng.uniform(-1.5, 1., (prob.ne, 2)))
            z = prob.z0.copy()
            z[prob.free] = .3 * rng.standard_normal(prob.nfree)
            r_vec = prob.assemble(z, m, False)
            r_loop = loop_residual(flow, coords, z, m, name)
            out[f"{fname}/{name}"] = dict(rel=rel(r_vec, r_loop), abs=float(abs(r_vec - r_loop).max()),
                                         scale=float(abs(r_loop).max()))
    return out


# ============================================================================ (d)
def check_ladder():
    flow = planar("S", 1.1, 1.75, .05)
    rows = []
    for n in (8, 16, 32, 64):
        prob = GradedProblem.graded(flow, .05, n, 1.5, law=dict(WN))
        info = {}
        z = prob.robust_solve(np.ones((prob.ne, 2)), info=info)
        sc, fl = prob.scores(z), prob.floors()
        rows.append(dict(n=n, **{k: float(v) for k, v in sc.items()}, floor_u=fl["u"], floor_p=fl["p"],
                         A_w=prob.mesh_data()["A_w"][0], **info))
        log("ladder", rows[-1])
    for a, b in zip(rows, rows[1:]):
        for k in ("u", "p", "H1", "d", "floor_u", "floor_p"):
            b["order_" + k] = float(np.log(a[k] / b[k]) / np.log(b["n"] / a["n"]))
    return rows


# ============================================================================ (e)
def hat_basis(coords, X):
    """Values of all bilinear nodal functions (C order, last index fastest) at points X, from 1D hat functions."""
    cx, cy = coords
    Bx = np.column_stack([np.interp(X[:, 0], cx, np.eye(len(cx))[i]) for i in range(len(cx))])
    By = np.column_stack([np.interp(X[:, 1], cy, np.eye(len(cy))[j]) for j in range(len(cy))])
    return (Bx[:, :, None] * By[:, None, :]).reshape(len(X), -1)


def check_floors():
    out = {}
    cases = (("S(1.1,1.75),nu=0.05, 6x5 graded", planar("S", 1.1, 1.75, .05), [graded_coords(6, 1.5), graded_coords(5, 2.)]),
             ("L(4nu,1.5),nu=0.0125, 8x8 beta=2", layer2d(.05, 1.5, .0125), [graded_coords(8, 2.)] * 2))
    for label, flow, coords in cases:
        prob = GradedProblem(flow, flow.nu, coords)
        fl = prob.floors()
        w, N, D, u, grad, p = prob._ref(prob.error_order)
        # error points rebuilt independently: tensor Gauss rule of order 8 mapped to each cell
        r, wg = np.polynomial.legendre.leggauss(8)
        t, wt = (1 + r) / 2, wg / 2
        pts, wts = [], []
        cx, cy = coords
        for i in range(len(cx) - 1):
            for j in range(len(cy) - 1):
                hx, hy = cx[i + 1] - cx[i], cy[j + 1] - cy[j]
                for a in range(8):
                    for b in range(8):
                        pts.append([cx[i] + t[a] * hx, cy[j] + t[b] * hy])
                        wts.append(wt[a] * wt[b] * hx * hy)
        pts, wts = np.array(pts), np.array(wts)
        ue, _, pe = flow(pts, False)
        B = hat_basis(coords, pts)
        nx, ny = len(cx), len(cy)
        bmask = np.zeros((nx, ny), bool)
        bmask[[0, -1], :] = True
        bmask[:, [0, -1]] = True
        bmask = bmask.ravel()
        ub = flow(np.array([[cx[i], cy[j]] for i in range(nx) for j in range(ny)]), False)[0]
        sw = np.sqrt(wts)
        tot = 0.
        for c in range(2):
            lift = B[:, bmask] @ ub[bmask, c]
            res = ue[:, c] - lift
            coef = np.linalg.lstsq(sw[:, None] * B[:, ~bmask], sw * res, rcond=None)[0]
            tot += float(np.sum(wts * (res - B[:, ~bmask] @ coef) ** 2))
        pm = pe - np.sum(wts * pe) / wts.sum()
        coef = np.linalg.lstsq(sw[:, None] * B, sw * pm, rcond=None)[0]
        fp = float(np.sqrt(np.sum(wts * (pm - B @ coef) ** 2)))
        out[label] = dict(floor_u=fl["u"], dense_u=float(np.sqrt(tot)), floor_p=fl["p"], dense_p=fp,
                          rel_u=float(abs(fl["u"] / np.sqrt(tot) - 1)), rel_p=float(abs(fl["p"] / fp - 1)))
    return out


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "tests_graded.json"
    t0 = time.time()
    res = {}
    res["a_uniform"] = {}
    for mlabel, flow, grid in (("12x12 S(1.1,1.75) nu=0.05", planar("S", 1.1, 1.75, .05), (12, 12)),
                               ("16x8 L(4nu,1.5) nu=0.025", layer2d(.1, 1.5, .025), (16, 8))):
        for name in LAWS5:
            res["a_uniform"][f"{mlabel}/{name}"] = c = check_uniform(flow, grid, name)
            log("a", mlabel, name, c)
    res["b_wn_closed_form"] = check_wn_closed_form()
    log("b closed form", res["b_wn_closed_form"])
    res["b_wall_coefficients"] = check_wall_coefficients()
    log("b wall coefficients", json.dumps(res["b_wall_coefficients"]))
    res["b_graded_fd"] = {}
    for flabel, flow in (("L(4nu,1.5),nu=0.0125", layer2d(.05, 1.5, .0125)), ("P(1.6,2.25),nu=0.05", planar("P", 1.6, 2.25, .05))):
        for name in LAWS6:
            try:
                c = check_graded_fd(flow, 12, 2., name)
            except ArithmeticError as err:
                c = dict(failure=str(err))
            res["b_graded_fd"][f"{flabel}/{name}"] = c
            log("b", flabel, name, {k: v for k, v in c.items() if k != "adjoint_rows"})
    res["c_loops"] = check_loops()
    log("c", res["c_loops"])
    res["d_ladder"] = check_ladder()
    res["e_floors"] = check_floors()
    log("e", res["e_floors"])

    # pass/fail summary with fixed tolerances
    a = res["a_uniform"].values()
    worst_a = {k: max(c[k] for c in a) for k in ("residual_rel", "tangent_rel", "M_C_rel", "solution_rel", "scores_rel",
                                                 "floors_rel", "peclet_rel", "adjoint_rel")}
    b = [c for c in res["b_graded_fd"].values() if "failure" not in c]
    worst_b = dict(failures=len(res["b_graded_fd"]) - len(b), tangent_best=max(c["tangent_best"] for c in b),
                   adjoint_rel_vs_largest={k: max(c["adjoint"][k]["max_rel_err_vs_largest_entry"] for c in b)
                                           for k in ("u", "p", "d")})
    wc = max(l["rel"] for v in res["b_wall_coefficients"].values() for l in v["laws"].values())
    last = res["d_ladder"][-1]
    summary = dict(
        a=dict(worst=worst_a, passed=all(v < 1e-11 for v in worst_a.values())),
        b=dict(worst=worst_b, wn_closed_form=[res["b_wn_closed_form"]["tau_M_rel"], res["b_wn_closed_form"]["tau_C_rel"]],
               wall_coefficients_rel=wc,
               passed=bool(worst_b["failures"] == 0 and worst_b["tangent_best"] < 1e-7
                           and max(worst_b["adjoint_rel_vs_largest"].values()) < 1e-4
                           and max(res["b_wn_closed_form"]["tau_M_rel"], res["b_wn_closed_form"]["tau_C_rel"]) < 1e-13
                           and wc < 1e-12)),
        c=dict(worst=max(c["rel"] for c in res["c_loops"].values()),
               passed=max(c["rel"] for c in res["c_loops"].values()) < 1e-12),
        d=dict(orders_last={k: last["order_" + k] for k in ("u", "p", "H1")},
               passed=bool(1.8 < last["order_u"] < 2.2 and last["order_p"] > 1.4 and .9 < last["order_H1"] < 1.1)),
        e=dict(worst=max(max(c["rel_u"], c["rel_p"]) for c in res["e_floors"].values()),
               passed=max(max(c["rel_u"], c["rel_p"]) for c in res["e_floors"].values()) < 1e-8))
    summary["all_passed"] = all(v["passed"] for v in summary.values())
    res["summary"] = summary
    res["seconds"] = time.time() - t0
    with open(target, "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    log("summary", json.dumps(summary, indent=1, default=float))
