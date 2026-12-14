"""X7 of PROTOCOL.md: physical transfer to the regularised lid-driven cavity.

  python3 run_x7.py OUTDIR --stage verify|reference|test|test3d|all [--quick] [--workers N]
                    [--models DIR] [--models3d DIR] [--mem-gb G]

verify     checks of flows_cavity.py and of the Newton driver of this file (small meshes, seconds).
reference  2d: Q1/Q1 references with the untuned coth law and the ST law on 512^2 cells, continuation in the
           viscosity 1/100 -> 1/400 -> 1/1000 (each from the previous solution; a failed step is bisected in
           log nu, at most 4 levels). Before the full size, one Newton step (assembly + LU) is measured on 128^2 and
           256^2 in fresh processes; LU size, time and peak memory are extrapolated (see extrapolate) and a solve
           expected to exceed --mem-gb is refused; every solve runs in a fresh process under an address-space cap of
           --mem-gb + 1.5 GB (and, in 3d, a CPU limit of 30 min). Solution vectors go to reference/<law>_nu<k>.npz.
test       2d: every arm of the protocol on n = 16, 32, 64 for each viscosity, scored against both references;
           per viscosity also the difference of the two references in the same norms (unit "refdiff").
test3d     the cube: first measures whether one 32^3 reference solve fits (estimated and then actual: peak memory
           below --mem-gb and CPU time below 30 min); if not, records that and stops. Otherwise coth and ST
           references at nu = 1/100 and test meshes n = 8, 16 with the 3d arms of the protocol.

The rules R1-R4 and the family pair are read from --models (default: the confirmatory X4 directory
compute/x4/2d/models, with fit.jsonl one level up for the selected R4 seed); R3' from --models3d (default
compute/x4/3d/models). Missing files stop the test stage with a message. --quick (smoke only, OUTDIR of its own):
2d reference 128^2 (probes 32^2, 64^2), continuation 1/100 -> 1/400, test on nu = 1/400 and n = 16, 32, short
per-case pair fits; 3d reference 16^3 (probes 8^3, 12^3), test n = 4, 8.

Outputs (one JSON line per finished unit, flushed; reruns skip finished keys; failures are recorded):
OUTDIR/mode.json, OUTDIR/verify.json, OUTDIR/<2d|3d>/reference.jsonl + reference/*.npz,
OUTDIR/<2d|3d>/test.jsonl + test/*.npz. Observables and their formulas: see `observables` below and NOTES.md."""
import argparse, fcntl, hashlib, json, multiprocessing, os, resource, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from itertools import product
from pathlib import Path
import numpy as np
from scipy.sparse.linalg import splu

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fem import Problem                                                  # noqa: E402
from study import BOUNDS, law, calibrate, evaluate, cell_features, predict_ridge   # noqa: E402
from flows_cavity import cavity, reference, save_reference, load_reference  # noqa: E402

ROOT = Path(__file__).resolve().parent / "results"
MODELS2 = ROOT / "x4/2d/models"
MODELS3 = ROOT / "x4/3d/models"
S53_PAIR = (0.6068641230167042, 1 / 128)
REF_LAWS = ("coth", "ST")                     # first = primary reference, second = second reference
LAWS = ("SH", "ST", "metric", "coth")
GB = 1024 ** 3

FULL = dict(ref_n=512, probes=(128, 256), nus=(1 / 100, 1 / 400, 1 / 1000), test_nus=(1 / 100, 1 / 400, 1 / 1000),
            ns=(16, 32, 64), pair=40, ref3_n=32, probes3=(12, 16, 20), ns3=(8, 16), mem_gb=12., cpu3_min=30.)
QUICK = dict(ref_n=128, probes=(32, 64), nus=(1 / 100, 1 / 400), test_nus=(1 / 400,),
             ns=(16, 32), pair=8, ref3_n=16, probes3=(8, 12), ns3=(4, 8), mem_gb=3., cpu3_min=5.)
NU3 = 1 / 100


# ============================================================================= bookkeeping
def done_records(path):
    if not path.exists():
        return {}
    return {r["key"]: r for r in map(json.loads, filter(str.strip, path.read_text().splitlines()))}


def append(path, rec):
    """One JSON line, written under an exclusive lock (several processes may append to one file)."""
    with path.open("a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        fh.write(json.dumps(rec, default=_json) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
        fcntl.flock(fh, fcntl.LOCK_UN)


def _json(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def maxrss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def _limit_child(as_gb, cpu_s):
    """Initializer of measured child processes: address-space and CPU limits, first victim of the OOM killer."""
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    try:
        Path("/proc/self/oom_score_adj").write_text("1000")
    except OSError:
        pass
    if as_gb:
        b = int(as_gb * GB)
        resource.setrlimit(resource.RLIMIT_AS, (b, b))
    if cpu_s:
        resource.setrlimit(resource.RLIMIT_CPU, (int(cpu_s), int(cpu_s) + 30))


def child_pool(workers, as_gb, cpu_s=None):
    return ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"), initializer=_limit_child,
                               initargs=(as_gb, cpu_s), max_tasks_per_child=1)


# ============================================================================= Newton with a record
def nd_order(dims, leaf=16):
    """Nested-dissection order of the nodes of a Cartesian node grid (C order): bisect the longest direction, order
    the two halves recursively, the separating node plane last."""
    dims = tuple(int(m) for m in dims)
    out = []

    def box(lo, hi):
        ax = [np.arange(a, b) for a, b in zip(lo, hi)]
        return np.ravel_multi_index(tuple(g.ravel() for g in np.meshgrid(*ax, indexing="ij")), dims)

    def rec(lo, hi):
        size = [b - a for a, b in zip(lo, hi)]
        if min(size) <= 0:
            return
        if np.prod(size) <= leaf:
            out.append(box(lo, hi))
            return
        a = int(np.argmax(size))
        mid = (lo[a] + hi[a]) // 2
        rec(lo, hi[:a] + [mid] + hi[a + 1:])
        rec(lo[:a] + [mid + 1] + lo[a + 1:], hi)
        out.append(box(lo[:a] + [mid] + lo[a + 1:], hi[:a] + [mid + 1] + hi[a + 1:]))

    rec([0] * len(dims), list(dims))
    order = np.concatenate(out)
    assert len(order) == np.prod(dims) and len(np.unique(order)) == len(order)
    return order


def nd_permutation(prob):
    """Free unknowns in node-major nested-dissection order (all unknowns of a node together)."""
    if getattr(prob, "_x7_perm", None) is None:
        order = nd_order(prob.dims)
        dofs = np.stack([order + k * prob.n for k in range(prob.d + 1)], 1).ravel()
        perm = prob.pos[dofs]
        prob._x7_perm = perm[perm >= 0]
        assert len(prob._x7_perm) == prob.nfree
    return prob._x7_perm


ND_PIVOT = (0.1, 1.0)     # threshold partial pivoting; full partial pivoting if the solve is inaccurate


def newton(prob, m, z, maxit=40, hist=None, ordering="colamd"):
    """The iteration of fem.Problem.solve (same tolerance, step, backtracking and limits), recording residual, time
    and peak memory per iteration. The LU factors are released before the next assembly. ordering="colamd" is the
    linear solve of fem.Problem.solve (bitwise the same iterates); ordering="nd" factorises the same Jacobian with
    the unknowns permuted to node-major nested-dissection order and no further column permutation (SuperLU
    NATURAL, threshold partial pivoting 0.1; repeated with full partial pivoting if the relative residual of the
    linear solve exceeds 1e-8): same Newton step up to rounding, much less fill (used for the references)."""
    z = z.copy()
    hist = [] if hist is None else hist
    perm = nd_permutation(prob) if ordering == "nd" else None
    for it in range(maxit + 1):
        t0 = time.process_time()
        rhs, J, _, _ = prob.assemble(z, m)
        t1 = time.process_time()
        err = float(abs(rhs).max())
        rec = dict(it=it, residual=err, assemble_s=t1 - t0)
        hist.append(rec)
        if err < prob.tol:
            rec["maxrss_gb"] = maxrss_gb()
            return z
        if perm is None:
            lu = splu(J)
            step = lu.solve(-rhs)
        else:
            Jp = J[perm][:, perm].tocsc()
            del J
            b = -rhs[perm]
            for thresh in ND_PIVOT:
                lu = splu(Jp, permc_spec="NATURAL", diag_pivot_thresh=thresh)
                x = lu.solve(b)
                lres = float(abs(Jp @ x - b).max() / abs(b).max())
                if lres < 1e-8 or thresh == ND_PIVOT[-1]:
                    break
                del lu
            rec.update(pivot_threshold=thresh, linear_relres=lres)
            del Jp
            step = np.empty_like(rhs)
            step[perm] = x
        t2 = time.process_time()
        rec.update(lu_s=t2 - t1, lu_nnz=int(lu.L.nnz + lu.U.nnz))
        del lu
        r0 = np.linalg.norm(rhs)
        for i in range(14):
            trial = z.copy()
            trial[prob.free] += step * 2. ** (-i)
            if np.linalg.norm(prob.assemble(trial, m, False)) < r0:
                z = trial
                break
        else:
            raise ArithmeticError(f"line search failed at iteration {it}, residual {err}")
        rec.update(damping=i, step_s=time.process_time() - t1, maxrss_gb=maxrss_gb())
    raise ArithmeticError(f"iteration limit, residual {err}")


def problem(flow, nu, grid, lw="SH"):
    d = len(grid)
    return Problem(flow, nu, tuple(grid), law=law(lw, d), error_order=8 if max(grid) <= 16 or d == 2 else 6)


# ============================================================================= exact error integrals
def install_exact_rule(prob, ref_grid, q=2, key="exact"):
    """Composite Gauss rule of a coarse Problem whose error integrals against a nested piecewise-multilinear
    reference are exact: every coarse cell is split into its reference sub-cells and each gets a q^d Gauss rule
    (q = 2 integrates the squared difference of two multilinear fields on a sub-cell exactly, also for the
    gradient). The rule is placed in the problem's cache of error rules (Problem._refs[key], the tuple layout of
    Problem._ref), so that prob.scores(z, key), prob.fields(z, key) and prob.floors(key) use it; fem.py is unchanged."""
    d = prob.d
    r = np.array(ref_grid) // np.array(prob.grid)
    assert np.all(r * np.array(prob.grid) == np.array(ref_grid)), "reference mesh not nested"
    g, wg = np.polynomial.legendre.leggauss(q)
    g, wg = (1 + g) / 2, wg / 2
    axes = [((np.arange(r[i])[:, None] + g) / r[i]).ravel() for i in range(d)]
    wax = [np.tile(wg / r[i], r[i]) for i in range(d)]
    x = np.stack([a.ravel() for a in np.meshgrid(*axes, indexing="ij")], 1)          # local points in [0,1]^d
    w = np.prod(np.stack([a.ravel() for a in np.meshgrid(*wax, indexing="ij")], 1), 1)
    corners = np.array(list(product(range(2), repeat=d)))
    phi = np.where(corners[None, :, :], x[:, None, :], 1 - x[:, None, :])
    N = phi.prod(2)
    D = np.empty(phi.shape)
    for i in range(d):
        D[:, :, i] = (2 * corners[:, i] - 1) * np.delete(phi, i, axis=2).prod(2)
    pts = (prob.lo[:, None] + prob.hx * x).reshape(-1, d)
    u, gr, p = prob.exact(pts, False)[:3]
    nq = len(w)
    prob._refs[key] = (w * np.prod(prob.hx), N, D / prob.hx, u.reshape(prob.ne, nq, d),
                       gr.reshape(prob.ne, nq, d, d), p.reshape(prob.ne, nq))
    return key


# ============================================================================= observables
def nodal(prob, z):
    d, n = prob.d, prob.n
    dims = tuple(prob.dims)
    return z[:d * n].reshape((d,) + dims), z[d * n:].reshape(dims), prob.hx


def _lines(U, P, hx):
    """Centreline profiles and the bottom-wall pressure line of nodal arrays (d, *dims), (*dims).
    profile_a: u_1 along the last axis through the centre of the others (2d: u_x(0.5, y); 3d: u_x(0.5, 0.5, z));
    profile_b: u_d along the first axis through the centre of the others (2d: u_y(x, 0.5); 3d: u_z(x, 0.5, 0.5));
    wall_p:    p along the first axis on the bottom wall x_d = 0, centre of the middle axes (3d: p(x, 0.5, 0))."""
    d = U.shape[0]
    dims = U.shape[1:]
    assert all((m - 1) % 2 == 0 for m in dims), "observables need an even number of cells per direction"
    c = [(m - 1) // 2 for m in dims]
    coord = [np.arange(m) * hx[i] for i, m in enumerate(dims)]
    ia = tuple(c[:-1]) + (slice(None),)
    ib = (slice(None),) + tuple(c[1:])
    iw = (slice(None),) + tuple(c[1:-1]) + (0,)
    return dict(profile_a=(coord[-1], U[0][ia]), profile_b=(coord[0], U[d - 1][ib]), wall_p=(coord[0], P[iw]))


def lid_force(U, hx, nu):
    """nu * integral over the lid of d u_x / d x_d, exact for the multilinear field: in each top-layer cell d u_x/d x_d
    is multilinear in the lid coordinates and constant along x_d, so its integral is the face area times the mean of
    the 2^(d-1) vertical-edge differences (u_x(top) - u_x(below)) / h_d."""
    d = U.shape[0]
    D = (U[0][..., -1] - U[0][..., -2]) / hx[-1]                      # (*dims[:-1]) at the nodes of the lid
    acc = np.zeros(tuple(m - 1 for m in D.shape))
    for c in product(range(2), repeat=d - 1):
        acc += D[tuple(slice(ci, D.shape[i] - 1 + ci) for i, ci in enumerate(c))]
    return float(nu * acc.sum() / 2 ** (d - 1) * np.prod(hx[:-1]))


def observables(U, P, hx, nu):
    out = dict(lid_force=lid_force(U, hx, nu))
    for k, (x, v) in _lines(U, P, hx).items():
        out[k] = (x, v)
    return out


def _l2_line(x, v):
    """Exact L2 norm of the piecewise-linear function with nodal values v at x."""
    a, b, h = v[:-1], v[1:], np.diff(x)
    return float(np.sqrt(np.sum(h * (a * a + a * b + b * b) / 3)))


def _mean_line(x, v):
    return float(np.sum(np.diff(x) * (v[:-1] + v[1:]) / 2) / (x[-1] - x[0]))


def observable_errors(obs, ref):
    """Errors of the observables of a field against those of a reference on a nested (finer) line partition:
    lid force relative error; centreline profiles: L2(line) norm of the difference / L2(line) norm of the reference
    (each, and combined over both profiles); bottom-wall pressure: the same after removing each line's mean."""
    out = dict(lid_force=obs["lid_force"], lid_force_ref=ref["lid_force"],
               lid_force_rel=(obs["lid_force"] - ref["lid_force"]) / ref["lid_force"])
    num = den = 0.
    for k in ("profile_a", "profile_b", "wall_p"):
        (xc, vc), (xf, vf) = obs[k], ref[k]
        vi = np.interp(xf, xc, vc)
        if k == "wall_p":
            vi, vf = vi - _mean_line(xf, vi), vf - _mean_line(xf, vf)
        e, r = _l2_line(xf, vi - vf), _l2_line(xf, vf)
        out[k + "_rms_diff"], out[k + "_rel"] = e, e / r
        if k != "wall_p":
            num, den = num + e * e, den + r * r
    out["profiles_rel"] = float(np.sqrt(num / den))
    return out


def obs_summary(obs):
    return dict(lid_force=obs["lid_force"], **{k + "_rms": _l2_line(*obs[k]) for k in ("profile_a", "profile_b")},
                wall_p_rms=_l2_line(obs["wall_p"][0], obs["wall_p"][1] - _mean_line(*obs["wall_p"])))


# ============================================================================= wall share
def wall_share(prob, z, layers=2, order=None):
    """Share of the squared mean-free pressure error (and of the squared velocity error) in the cells of the `layers`
    cell layers next to the walls: all walls together, and each face (x0, x1, y0, y1[, z0, z1]) separately."""
    w, N, D, e, ge, dv, r = prob.fields(z, order)
    idx = np.rint(prob.lo / prob.hx).astype(int)
    grid = np.array(prob.grid)
    p2 = (r ** 2 * w).sum(1)
    u2 = (e ** 2 * w[None, :, None]).sum((1, 2))
    masks = {}
    for a, ax in enumerate("xyz"[:prob.d]):
        masks[ax + "0"] = idx[:, a] < layers
        masks[ax + "1"] = idx[:, a] >= grid[a] - layers
    masks["all"] = np.any(np.column_stack(list(masks.values())), 1)
    return dict(p={k: float(p2[m].sum() / p2.sum()) for k, m in masks.items()},
                u={k: float(u2[m].sum() / u2.sum()) for k, m in masks.items()},
                cells_fraction=float(masks["all"].mean()))


# ============================================================================= verify
def verify(out):
    """Checks of flows_cavity.py and of newton(); results to OUTDIR/verify.json."""
    res = {}
    nu = 1 / 100
    for d, nf, nc in ((2, 32, 8), (3, 8, 4)):
        cav = cavity(d, nu)
        fine = problem(cav, nu, (nf,) * d, "coth")
        hist = []
        z = newton(fine, np.ones((fine.ne, 2)), fine.z0, hist=hist)
        z_fem = fine.solve(np.ones((fine.ne, 2)))
        R = reference(fine, z)
        z_nd = newton(fine, np.ones((fine.ne, 2)), fine.z0, ordering="nd")
        r = dict(newton_vs_fem_solve_max_abs=float(abs(z - z_fem).max()), newton_iterations=len(hist) - 1,
                 newton_nd_vs_fem_rel=float(abs(z_nd - z_fem).max() / abs(z_fem).max()))
        # boundary data of the cavity object at the nodes
        lid_nodes = np.abs(fine.xn[:, d - 1] - 1) < 1e-12
        bnd = np.ones(fine.n, bool)
        bnd[fine.inner] = False
        ub = fine.z0[:d * fine.n].reshape(d, fine.n)
        r["cavity_lid_max_abs"] = float(abs(ub[0, lid_nodes] - cav.lid(fine.xn[lid_nodes])).max())
        r["cavity_other_boundary_max_abs"] = float(abs(ub[:, bnd & ~lid_nodes]).max())
        r["cavity_force_max_abs"] = float(abs(cav(fine.xn, True)[3]).max())
        # nodal values reproduced exactly on the fine nodes and on nested coarse nodes
        u, g, p = R(fine.xn, False)
        r["fine_nodes_u_max_abs"] = float(abs(u.T.ravel() - z[:d * fine.n]).max())
        r["fine_nodes_p_max_abs"] = float(abs(p - z[d * fine.n:]).max())
        coarse = problem(R, nu, (nc,) * d)
        cav_coarse = problem(cav, nu, (nc,) * d)
        r["coarse_z0_vs_cavity_z0_max_abs"] = float(abs(coarse.z0 - cav_coarse.z0).max())
        r["coarse_force_max_abs"] = float(abs(R(coarse.xn, True)[3]).max())
        Uf = z[:d * fine.n].reshape((d,) + tuple(fine.dims))
        Pf = z[d * fine.n:].reshape(tuple(fine.dims))
        k = nf // nc
        sl = (slice(None, None, k),) * d
        uc, _, pc = R(coarse.xn, False)
        r["nested_nodes_u_max_abs"] = float(abs(uc.T.reshape((d,) + tuple(coarse.dims)) - Uf[(slice(None),) + sl]).max())
        r["nested_nodes_p_max_abs"] = float(abs(pc.reshape(tuple(coarse.dims)) - Pf[sl]).max())
        # gradient and continuity inside cells: central differences at random interior points
        rng = np.random.default_rng(0)
        cells = rng.integers(0, nf, (200, d))
        X = (cells + rng.uniform(.1, .9, (200, d))) / nf
        _, g, _ = R(X, False)
        eps = 1e-6 / nf
        gfd = np.empty_like(g)
        for j in range(d):
            dx = np.zeros(d)
            dx[j] = eps
            gfd[:, :, j] = (R(X + dx, False)[0] - R(X - dx, False)[0]) / (2 * eps)
        r["grad_vs_fd_rel"] = float(abs(g - gfd).max() / abs(g).max())
        # points on the upper faces and corners belong to the last cell
        Xt = np.vstack([np.ones(d), np.r_[np.full(d - 1, .5), 1.]])
        r["upper_face_values_finite"] = bool(np.isfinite(np.hstack([a.reshape(2, -1) for a in R(Xt, True)])).all())
        r["lid_value_at_top_mid"] = float(R(Xt[1:], False)[0][0, 0])
        # floors and scores: the fine field against itself is zero; a coarse problem has finite floors
        same = problem(R, nu, (nf,) * d)
        sc = same.scores(z)
        fl = same.floors()
        r["self_scores"] = sc
        r["self_floors"] = dict(u=fl["u"], p=fl["p"], norm_u=fl["norm_u"], norm_p=fl["norm_p"])
        zc, info = evaluate(coarse, np.ones((coarse.ne, 2)))
        r["coarse_SH"] = info
        install_exact_rule(coarse, (nf,) * d, 2, "exact")
        install_exact_rule(coarse, (nf,) * d, 3, "exact3")
        e2, e3 = coarse.scores(zc, "exact"), coarse.scores(zc, "exact3")
        f2, f3 = coarse.floors("exact"), coarse.floors("exact3")
        r["coarse_SH_exact"], r["coarse_floors_exact"] = e2, f2
        r["composite_q2_vs_q3_rel"] = float(max(max(abs(e2[k] - e3[k]) / e3[k] for k in ("u", "p", "H1")),
                                                max(abs(f2[k] - f3[k]) / f3[k] for k in ("u", "p"))))
        r["coarse_floors"] = coarse.floors()
        r["coarse_wall_share"] = wall_share(coarse, zc)
        # observables: lid force formula against Gauss quadrature of the reference gradient on the lid
        U, P, hx = nodal(fine, z)
        F = lid_force(U, hx, nu)
        xg, wg = np.polynomial.legendre.leggauss(4)
        if d == 2:
            pts = ((np.arange(nf)[:, None] + (1 + xg) / 2) / nf).ravel()
            Xl = np.column_stack([pts, np.ones_like(pts)])
            Wl = np.tile(wg / 2 / nf, nf)
        else:
            t = ((np.arange(nf)[:, None] + (1 + xg) / 2) / nf).ravel()
            wt = np.tile(wg / 2 / nf, nf)
            A, B = np.meshgrid(t, t, indexing="ij")
            Xl = np.column_stack([A.ravel(), B.ravel(), np.ones(A.size)])
            Wl = np.outer(wt, wt).ravel()
        Fq = float(nu * (R(Xl, False)[1][:, 0, d - 1] * Wl).sum())
        r["lid_force_formula"], r["lid_force_quadrature"] = F, Fq
        ob = observables(U, P, hx, nu)
        e_self = observable_errors(ob, ob)
        r["observable_self_errors_max"] = float(max(abs(v) for k, v in e_self.items() if k.endswith(("_rel", "_diff"))))
        Uc, Pc, hc = nodal(coarse, zc)
        r["coarse_SH_observable_errors"] = observable_errors(observables(Uc, Pc, hc, nu), ob)
        # injected fine field on the coarse mesh: observable errors only from the coarse line partition
        zi = coarse.interpolant()
        r["injection_vs_reference_nodes_max_abs"] = float(abs(zi[:d * coarse.n] - uc.T.ravel()).max())
        res[f"{d}d"] = r
    # bilinear piecewise-line norm check
    x = np.linspace(0, 1, 5)
    v = x ** 1
    res["line_norm_linear"] = dict(value=_l2_line(x, v), exact=float(np.sqrt(1 / 3)))
    ok = []
    for dd in ("2d", "3d"):
        r = res[dd]
        ok += [r["newton_vs_fem_solve_max_abs"] == 0, r["newton_nd_vs_fem_rel"] < 1e-12, r["fine_nodes_u_max_abs"] == 0, r["fine_nodes_p_max_abs"] == 0,
               r["nested_nodes_u_max_abs"] == 0, r["nested_nodes_p_max_abs"] == 0,
               r["coarse_z0_vs_cavity_z0_max_abs"] == 0, r["grad_vs_fd_rel"] < 1e-7,
               r["self_scores"]["u"] < 1e-13 and r["self_scores"]["p"] < 1e-12 and r["self_scores"]["H1"] < 1e-11,
               r["self_floors"]["u"] < 1e-7 and r["self_floors"]["p"] < 1e-7,
               abs(r["lid_force_formula"] - r["lid_force_quadrature"]) < 1e-12 * max(1, abs(r["lid_force_formula"])),
               r["observable_self_errors_max"] == 0, r["upper_face_values_finite"],
               r["composite_q2_vs_q3_rel"] < 1e-10,
               abs(r["lid_value_at_top_mid"] - 1.) < 1e-14]                  # lid value 1 at the lid centre
    res["all_pass"] = bool(all(ok))
    res["checks"] = [bool(o) for o in ok]
    (out / "verify.json").write_text(json.dumps(res, indent=1, default=_json) + "\n")
    print("verify:", "PASS" if res["all_pass"] else "FAIL", res["checks"], flush=True)
    return res


# ============================================================================= reference stage
def probe(d, n, nu, lw, ordering):
    """One Newton step (assembly + LU + backtracking) from the zero start on n^d, in a fresh process."""
    t0 = time.process_time()
    base = maxrss_gb()                                     # interpreter + imports
    prob = problem(cavity(d, nu), nu, (n,) * d, lw)
    hist = []
    try:
        newton(prob, np.ones((prob.ne, 2)), prob.z0, maxit=0, hist=hist, ordering=ordering)
    except ArithmeticError:
        pass                                               # maxit = 0 always ends here after one step
    h = hist[0]
    return dict(d=d, n=n, nu=nu, law=lw, ordering=ordering, unknowns=prob.nfree, assemble_s=h["assemble_s"],
                lu_s=h.get("lu_s"), step_s=h.get("step_s"), lu_nnz=h.get("lu_nnz"), base_gb=base,
                maxrss_gb=maxrss_gb(), cpu_s=time.process_time() - t0)


MEM_SAFETY = 1.3     # chain peak / single-step peak above the baseline, measured 1.28 (2d 128^2) and 1.08 (3d 16^3)


def extrapolate(probes, target_unknowns):
    """Pre-screen of a reference solve from probes (one Newton step each, fresh processes). Power laws in the number
    of unknowns, fitted through the two largest probes, for the LU nonzeros and the CPU time per Newton iteration.
    Memory: base + B * nnz(target), with B = (peak - base) / nnz of the largest probe, an upper bound of the bytes
    per LU nonzero (it also carries the assembly arrays, which dominate the small 3d probes). A power law in the
    peak itself is not used: below 16^3 the per-chunk assembly temporaries of fem.Problem still grow and above they
    saturate, so it extrapolates wrongly. maxrss_gb_chain = base + MEM_SAFETY * B * nnz is used to decide whether
    two chains may run side by side. The admission test itself is the solve under an address-space cap."""
    ps = sorted(probes, key=lambda p: p["unknowns"])[-2:]
    N = np.log([p["unknowns"] for p in ps])
    base = max(p["base_gb"] for p in probes)
    out = dict(base_gb=base, fitted_on=[p["n"] for p in ps])
    for k in ("step_s", "lu_nnz", "assemble_s"):
        b, a = np.polyfit(N, np.log([p[k] for p in ps]), 1)
        out[k] = float(np.exp(a + b * np.log(target_unknowns)))
        out[k + "_exponent"] = float(b)
    big = ps[-1]
    B = (big["maxrss_gb"] - base) / big["lu_nnz"]
    out["bytes_per_nnz_upper"] = B * GB
    out["maxrss_gb"] = max(big["maxrss_gb"], base + B * out["lu_nnz"])
    out["maxrss_gb_chain"] = max(big["maxrss_gb"], base + MEM_SAFETY * B * out["lu_nnz"])
    out["iteration_s"] = out["step_s"] + out["assemble_s"]        # step (LU, solve, line search) + final assembly
    return out


def ref_name(lw, nu):
    return f"{lw}_nu{round(1 / nu)}"


def ref_chain(d, n, lw, nus, outdir, key_prefix, ordering):
    """Continuation in the viscosity for one law, in a fresh process; one JSON line and one npz per target."""
    jl = outdir / "reference.jsonl"
    done = done_records(jl)
    z_prev, nu_prev, recs = None, None, []
    t_all = time.process_time()

    def solve_at(nu, start, path):
        prob = problem(cavity(d, nu), nu, (n,) * d, lw)
        hist = []
        t = time.process_time()
        try:
            z = newton(prob, np.ones((prob.ne, 2)), prob.z0 if start is None else start, hist=hist,
                       ordering=ordering)
        except ArithmeticError as err:
            path.append(dict(nu=nu, status="failed", error=str(err), iterations=len(hist) - 1,
                             cpu_s=time.process_time() - t, residuals=[h["residual"] for h in hist]))
            raise
        path.append(dict(nu=nu, status="ok", iterations=len(hist) - 1, cpu_s=time.process_time() - t,
                         residuals=[h["residual"] for h in hist], history=hist))
        return prob, z

    def reach(nu, start, nu_from, path, depth=0):
        try:
            return solve_at(nu, start, path)
        except ArithmeticError:
            if depth >= 4:
                raise
            mid = 4 * nu if nu_from is None else float(np.sqrt(nu * nu_from))
            _, zm = reach(mid, start, nu_from, path, depth + 1)
            return reach(nu, zm, mid, path, depth + 1)

    for nu in nus:
        k = json.dumps([key_prefix, lw, nu, n])
        f = outdir / "reference" / f"{ref_name(lw, nu)}.npz"
        if k in done and done[k].get("status") == "ok" and f.exists():
            z_prev, nu_prev = np.load(f)["z"], nu
            continue
        path = []
        t = time.process_time()
        try:
            prob, z = reach(nu, z_prev, nu_prev, path)
        except Exception as err:
            rec = dict(key=k, kind="reference", law=lw, nu=nu, n=n, d=d, status="failed", error=repr(err),
                       trace=traceback.format_exc(), path=path, cpu_s=time.process_time() - t, maxrss_gb=maxrss_gb())
            append(jl, rec)
            recs.append(rec)
            break
        save_reference(f, prob, z, law=lw)
        last = path[-1]
        rec = dict(key=k, kind="reference", law=lw, nu=nu, n=n, d=d, status="ok", file=f.name, unknowns=prob.nfree,
                   ordering=ordering,
                   iterations=last["iterations"], residuals=last["residuals"], final_residual=last["residuals"][-1],
                   history=last["history"], continuation=[dict(nu=p["nu"], status=p["status"],
                                                                iterations=p["iterations"]) for p in path],
                   cpu_s=time.process_time() - t, maxrss_gb=maxrss_gb(), from_nu=nu_prev)
        append(jl, rec)
        recs.append(rec)
        z_prev, nu_prev = z, nu
        del prob
    return dict(law=lw, records=len(recs), cpu_s=time.process_time() - t_all, maxrss_gb=maxrss_gb())


def reference_stage(out, d, lim, workers, mem_gb, ordering, cpu_limit_min=None):
    """Probes, estimate, admission, references. Returns True if both references exist for every viscosity."""
    sub = out / f"{d}d"
    (sub / "reference").mkdir(parents=True, exist_ok=True)
    jl = sub / "reference.jsonl"
    done = done_records(jl)
    n = lim["ref_n"] if d == 2 else lim["ref3_n"]
    probes_n = lim["probes"] if d == 2 else lim["probes3"]
    nus = lim["nus"] if d == 2 else (NU3,)
    as_gb = mem_gb + 1.5                    # hard cap (address space) of every measured child

    def complete():
        dn = done_records(jl)
        return all(dn.get(json.dumps(["reference", lw, nu, n]), {}).get("status") == "ok" and
                   (sub / "reference" / f"{ref_name(lw, nu)}.npz").exists() for lw in REF_LAWS for nu in nus)
    if complete():
        print(f"{d}d references on {n}^{d} already complete", flush=True)
        return True
    probes = []
    for m in probes_n:
        k = json.dumps(["probe", d, m])
        if k not in done:
            with child_pool(1, as_gb) as pool:
                try:
                    r = dict(key=k, kind="probe", status="ok", **pool.submit(probe, d, m, nus[0], REF_LAWS[0],
                                                                                    ordering).result())
                except Exception as err:
                    r = dict(key=k, kind="probe", status="failed", error=repr(err), d=d, n=m)
            append(jl, r)
            done[k] = r
            print("probe", d, m, r.get("status"), r.get("maxrss_gb"), r.get("step_s"), flush=True)
        if done[k]["status"] == "ok":
            probes.append(done[k])
    unknowns = d * (n - 1) ** d + (n + 1) ** d - 1
    k = json.dumps(["estimate", d, n])
    if len(probes) < 2:
        est = dict(key=k, kind="estimate", status="failed", error="fewer than two probes")
    else:
        e = extrapolate(probes, unknowns)
        its = sum(len(nus) for _ in REF_LAWS) * 6                  # assumed 6 Newton iterations per target viscosity
        est = dict(key=k, kind="estimate", status="ok", d=d, n=n, unknowns=unknowns, mem_gb=mem_gb, ordering=ordering, **e,
                   assumed_iterations_total=its, cpu_h_estimate=e["iteration_s"] * its / 3600,
                   admitted=bool(e["maxrss_gb"] <= mem_gb),
                   probes=[dict(n=p["n"], unknowns=p["unknowns"], maxrss_gb=p["maxrss_gb"], step_s=p["step_s"])
                           for p in probes])
        if cpu_limit_min:
            est["cpu_min_per_solve_estimate"] = e["iteration_s"] * 6 / 60  # 6 Newton iterations from the zero start
            est["admitted"] = est["admitted"] and est["cpu_min_per_solve_estimate"] <= cpu_limit_min
    append(jl, dict(est, written=time.strftime("%Y-%m-%d %H:%M:%S")))
    print("estimate", json.dumps({x: est.get(x) for x in ("unknowns", "maxrss_gb", "step_s", "cpu_h_estimate",
                                                         "admitted")}), flush=True)
    if not est.get("admitted"):
        print(f"REFUSED: the {d}d reference on {n}^{d} is expected to exceed the limits", flush=True)
        return False
    cpu_s = cpu_limit_min * 60 if cpu_limit_min else None
    par = len(REF_LAWS) if (workers >= len(REF_LAWS) and len(REF_LAWS) * est["maxrss_gb_chain"] <= mem_gb) else 1
    print(f"reference chains: {par} at a time", flush=True)
    with child_pool(par, as_gb, cpu_s) as pool:
        futs = {pool.submit(ref_chain, d, n, lw, nus, sub, "reference", ordering): lw for lw in REF_LAWS}
        for f in as_completed(futs):
            lw = futs[f]
            try:
                print("reference chain", f.result(), flush=True)
            except (BrokenProcessPool, Exception) as err:                  # killed (memory / CPU limit) or crashed
                rec = dict(key=json.dumps(["chain_failure", lw, d, n, time.time()]), kind="chain_failure", law=lw,
                           d=d, n=n, status="failed", error=repr(err),
                           note="child process ended abnormally: address-space or CPU limit, or OOM")
                append(jl, rec)
                print("reference chain", lw, "FAILED", repr(err), flush=True)
    return complete()


# ============================================================================= models
def load_models_2d(mdir):
    mdir = Path(mdir)
    fitp = mdir.parent / "fit.jsonl"
    problems = []
    if not mdir.is_dir():
        problems.append(f"directory {mdir} absent")
    if not fitp.exists():
        problems.append(f"{fitp} absent (needed for the selected R4 seed)")
    if problems:
        raise SystemExit("X4 2d models unavailable: " + "; ".join(problems) +
                         ". Run run_x4.py --set 2d --stage fit first, or pass --models DIR.")
    fits = done_records(fitp)
    sel = fits.get("R4", {}).get("selected_seed")
    names = dict(family_pair="family_pair", R1="R1", R2="R2", R3="R3", R4=f"R4_s{sel}" if sel is not None else None)
    for k, f in names.items():
        if f is None:
            problems.append("R4 selected seed missing in fit.jsonl")
            continue
        if fits.get(f, {}).get("status") != "ok":
            problems.append(f"fit {f} not ok in fit.jsonl")
        if not (mdir / f"{f}.npz").exists():
            problems.append(f"{mdir / (f + '.npz')} absent")
    if problems:
        raise SystemExit("X4 2d models unavailable: " + "; ".join(problems))
    M = lambda f: dict(np.load(mdir / f"{f}.npz"))
    rules = dict(R1=("ridge", M("R1")), R2=("ridge", M("R2")), R3=("linear", M("R3")), R4=("net", M(names["R4"])))
    pair = np.array(M("family_pair")["pair"], float)
    prov = dict(dir=str(mdir), R4_seed=sel, sha256={k: sha(mdir / f"{f}.npz") for k, f in names.items()})
    return rules, pair, prov


def load_models_3d(mdir):
    mdir = Path(mdir)
    f = mdir / "R3p.npz"
    ridge = HERE.parent / "brick3d/results/model.json"
    if not f.exists():
        raise SystemExit(f"X4 3d model {f} absent. Run run_x4.py --set 3d --stage fit first, or pass --models3d DIR.")
    rules = dict(S53_ridge=("ridge", json.loads(ridge.read_text())), R3p=("linear", dict(np.load(f))))
    return rules, dict(dir=str(mdir), sha256=dict(R3p=sha(f), S53_ridge=sha(ridge)))


def field_of(kind, par, X):
    from run_x4 import field_of as f4                                     # the X4 implementation, unchanged
    return f4(kind, par, X)


# ============================================================================= test stage
def load_refs(sub, nu):
    refs = {}
    for lw in REF_LAWS:
        f = sub / "reference" / f"{ref_name(lw, nu)}.npz"
        if not f.exists():
            raise FileNotFoundError(f"reference {f} missing: run --stage reference")
        refs[lw], _ = load_reference(f)
    return refs


def score_all(probs, z, ref_obs, hx_c, nu):
    """Scores, wall shares and observable errors of a coarse solution against every reference."""
    out = {}
    U, P, hx = nodal(probs[REF_LAWS[0]], z)
    obs = observables(U, P, hx, nu)
    for lw, pr in probs.items():
        sc = pr.scores(z)                                   # protocol: Gauss points of the test mesh (order 8)
        out[lw] = dict(**sc, wall=wall_share(pr, z), obs=observable_errors(obs, ref_obs[lw]),
                       exact=dict(**pr.scores(z, "exact"), wall=wall_share(pr, z, order="exact")))
    return out, obs_summary(obs)


def run_arm(name, prob_solve, probs, m, ref_obs, nu, extra=None):
    t = time.process_time()
    info = {}
    try:
        z = prob_solve.robust_solve(m, None, info=info)
    except ArithmeticError as err:
        return None, dict(failure=str(err), cpu_s=time.process_time() - t, **(extra or {}))
    rec = dict(iterations=info.get("iterations"), residual=info.get("residual"), start=info.get("start"),
               cpu_s=time.process_time() - t, **(extra or {}))
    try:
        vs, obs = score_all(probs, z, ref_obs, prob_solve.hx, nu)
    except ArithmeticError as err:
        return z, dict(rec, failure="scores: " + str(err))
    rec.update(vs=vs, observables=obs)
    return z, rec


def test_case(c, sub, models, lim):
    """All arms of one (viscosity, mesh) case; c = dict(d, nu, n)."""
    d, nu, n = c["d"], c["nu"], c["n"]
    grid = (n,) * d
    refs = load_refs(sub, nu)
    probs = {lw: problem(R, nu, grid) for lw, R in refs.items()}
    for lw, pr in probs.items():
        install_exact_rule(pr, refs[lw].grid)
    cav = problem(cavity(d, nu), nu, grid)
    ref_obs = {lw: observables(*R.nodal(), R.hx, nu) for lw, R in refs.items()}
    pA = probs[REF_LAWS[0]]
    rec = dict(cells=pA.ne, unknowns=pA.nfree,
               boundary_data_max_abs=dict({lw: float(abs(p.z0 - cav.z0).max()) for lw, p in probs.items()}),
               floors={lw: p.floors() for lw, p in probs.items()},
               floors_exact={lw: p.floors("exact") for lw, p in probs.items()},
               peclet={lw: p.peclet() for lw, p in probs.items()},
               reference_observables={lw: obs_summary(o) for lw, o in ref_obs.items()}, arms={})
    arms = rec["arms"]
    arrays = {}
    ones = np.ones((pA.ne, 2))
    zs = {}
    for lw in LAWS:
        ps = pA if lw == "SH" else problem(refs[REF_LAWS[0]], nu, grid, lw)
        zs[lw], arms[lw] = run_arm(lw, ps, probs, ones, ref_obs, nu)
    zSH = zs["SH"]
    if zSH is not None and d == 2:                        # quadrature check of the error integrals (order 16)
        arms["SH"]["scores_order16"] = {lw: p.scores(zSH, 16) for lw, p in probs.items()}
    if d == 2:
        rules, pair, _ = models
        zs["family_pair"], arms["family_pair"] = run_arm("family_pair", pA, probs, ones * pair, ref_obs, nu,
                                                         dict(pair=pair.tolist()))
    else:
        rules, _ = models
        zs["S53_pair"], arms["S53_pair"] = run_arm("S53_pair", pA, probs, ones * np.array(S53_PAIR), ref_obs, nu,
                                                   dict(pair=list(S53_PAIR)))
    if zSH is None:
        for name in rules:
            arms[name] = dict(failure="missing SH predictor")
    else:
        X = cell_features(pA, zSH)
        arrays["X"] = X
        for name, (kind, par) in rules.items():
            m = field_of(kind, par, X)
            lm = np.log(m)
            arrays["m_" + name] = m
            stats = dict(gm=np.exp(lm.mean(0)).tolist(), log_std=lm.std(0).tolist(), min=m.min(0).tolist(),
                         max=m.max(0).tolist(),
                         at_bound=np.mean((lm <= BOUNDS[0] + 1e-9) | (lm >= BOUNDS[1] - 1e-9), 0).tolist())
            zs[name], arms[name] = run_arm(name, pA, probs, m, ref_obs, nu, stats)
            if d == 2:
                zs[name + "/gm"], arms[name + "/gm"] = run_arm(name, pA, probs, ones * np.exp(lm.mean(0)), ref_obs, nu)
    if d == 2:                                            # per-case pair fitted against each reference (ceiling)
        for lw, pr in probs.items():
            t = time.process_time()
            info = []
            try:
                pc, F = calibrate([pr], maxiter=lim["pair"], info=info)
                zs[f"percase_pair@{lw}"], arms[f"percase_pair@{lw}"] = run_arm(
                    "pc", pr, probs, ones * pc, ref_obs, nu, dict(pair=pc.tolist(), F_fit=F, fit=info,
                                                                  cpu_s_fit=time.process_time() - t))
            except ArithmeticError as err:
                arms[f"percase_pair@{lw}"] = dict(failure=str(err), fit=info)
    for k, z in zs.items():
        if z is not None:
            arrays["z_" + k.replace("/", "_")] = z
    return rec, arrays


def refdiff_case(c, sub):
    """Difference of the two references on the reference mesh in the norms of the study, and of their observables."""
    d, nu = c["d"], c["nu"]
    refs = load_refs(sub, nu)
    A, B = REF_LAWS
    zA = np.load(sub / "reference" / f"{ref_name(A, nu)}.npz")["z"]
    zB = np.load(sub / "reference" / f"{ref_name(B, nu)}.npz")["z"]
    grid = tuple(int(g) for g in refs[A].grid)
    pB = Problem(refs[B], nu, grid, error_order=3)                         # 3 points: exact for these products
    pA = Problem(refs[A], nu, grid, error_order=3)
    diff = pB.scores(zA, 3)
    norms = {lw: pr.scores(np.zeros_like(zA), 3) for lw, pr in ((A, pA), (B, pB))}   # |0 - ref| = norms of ref
    div = {A: pA.scores(zA, 3)["d"], B: pB.scores(zB, 3)["d"]}
    ddiff = pB.scores(zA - zB, 3)["d"]                   # L2 norm of div(ref A - ref B); the d entry ignores the exact
    obsA = observables(*refs[A].nodal(), refs[A].hx, nu)
    obsB = observables(*refs[B].nodal(), refs[B].hx, nu)
    return dict(diff=dict(u=diff["u"], p=diff["p"], H1=diff["H1"], d=ddiff),
                norms={lw: dict(u=v["u"], p=v["p"], H1=v["H1"]) for lw, v in norms.items()},
                rel={k: diff[k] / norms[A][k] for k in ("u", "p", "H1")},
                divergence=div, observables={A: obs_summary(obsA), B: obs_summary(obsB)},
                observable_diff=observable_errors(obsB, obsA)), None


def run_units(units, func, extra, sub, workers):
    path = sub / "test.jsonl"
    done = done_records(path)
    todo = [u for u in units if u["key"] not in done]
    todo.sort(key=lambda u: -u.get("n", 10 ** 6))
    print(f"test {sub.name}: {len(todo)} to run, {len(done)} done", flush=True)
    (sub / "test").mkdir(exist_ok=True)
    if not todo:
        return
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork")) as pool:
        futs = {pool.submit(_guard, func, u, *extra): u for u in todo}
        for i, f in enumerate(as_completed(futs)):
            try:
                rec, arrays = f.result()
            except Exception as err:
                u = futs[f]
                rec, arrays = dict(u, status="error", error=repr(err)), None
            if arrays:
                np.savez_compressed(sub / "test" / f"{rec['tag']}.npz", **arrays)
            append(path, rec)
            print("test", i + 1, len(todo), rec["key"], rec.get("status"), round(rec.get("cpu_s", 0), 1), flush=True)


def _guard(func, u, *extra):
    t0 = time.process_time()
    w0 = time.time()
    try:
        rec, arrays = func(u, *extra)
        rec = dict(u, status="ok", **rec)
    except Exception as err:
        rec, arrays = dict(u, status="error", error=repr(err), trace=traceback.format_exc()), None
    rec.update(cpu_s=time.process_time() - t0, wall_s=time.time() - w0, maxrss_gb=maxrss_gb())
    return rec, arrays


def test_units(d, lim):
    nus = lim["test_nus"] if d == 2 else (NU3,)
    ns = lim["ns"] if d == 2 else lim["ns3"]
    units = [dict(key=json.dumps(["refdiff", d, nu]), kind="refdiff", d=d, nu=nu, tag=f"refdiff_nu{round(1 / nu)}")
             for nu in nus]
    units += [dict(key=json.dumps(["case", d, nu, n]), kind="case", d=d, nu=nu, n=n,
                   tag=f"case_nu{round(1 / nu)}_n{n}") for nu in nus for n in ns]
    return units


def test_stage(out, d, lim, models, workers):
    sub = out / f"{d}d"
    units = test_units(d, lim)
    ref_n = lim["ref_n"] if d == 2 else lim["ref3_n"]
    for u in units:
        if u["kind"] == "case":
            assert ref_n % u["n"] == 0, "test meshes must be nested in the reference mesh"
    prov = models[-1]
    (sub / "models.json").write_text(json.dumps(prov, indent=1, default=_json) + "\n")
    run_units(units, _dispatch, (sub, models, lim), sub, workers)


def _dispatch(u, sub, models, lim):
    return refdiff_case(u, sub) if u["kind"] == "refdiff" else test_case(u, sub, models, lim)


# ============================================================================= main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--stage", required=True, choices=["verify", "reference", "test", "test3d", "all"])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--models", type=Path, default=MODELS2)
    ap.add_argument("--models3d", type=Path, default=MODELS3)
    ap.add_argument("--mem-gb", type=float, default=None, help="admission limit per reference solve (GB)")
    ap.add_argument("--ordering", choices=["nd", "colamd"], default="nd", help="LU ordering of the reference solves")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    mode = dict(quick=a.quick)
    mf = a.out / "mode.json"
    if mf.exists() and json.loads(mf.read_text()) != mode:
        raise SystemExit(f"{a.out} holds a run with {mf.read_text().strip()}; use another OUTDIR")
    mf.write_text(json.dumps(mode) + "\n")
    lim = QUICK if a.quick else FULL
    mem_gb = a.mem_gb or lim["mem_gb"]
    if a.stage in ("verify", "all"):
        verify(a.out)
    if a.stage in ("reference", "all"):
        ok = reference_stage(a.out, 2, lim, a.workers, mem_gb, a.ordering)
        print("2d references complete:", ok, flush=True)
    if a.stage in ("test", "all"):
        models = load_models_2d(a.models)
        test_stage(a.out, 2, lim, models, a.workers)
    if a.stage in ("test3d", "all"):
        models3 = load_models_3d(a.models3d)
        ok = reference_stage(a.out, 3, lim, a.workers, mem_gb, a.ordering, cpu_limit_min=lim["cpu3_min"])
        if not ok:
            print("3d cube skipped: the reference does not fit (see 3d/reference.jsonl)", flush=True)
            append(a.out / "3d" / "reference.jsonl", dict(key=json.dumps(["skip3d", time.time()]), kind="skip3d",
                                                          status="skipped", reason="reference does not fit or failed"))
        else:
            test_stage(a.out, 3, lim, models3, a.workers)


if __name__ == "__main__":
    main()
