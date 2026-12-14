"""E-items E1, E2 and E7 of PROTOCOL.md.

  python3 run_e.py OUTDIR --item e1|e2|e7|all [--workers N] [--quick]

E1  L2 norm of the divergence of the nodal interpolant of the exact velocity on every X1 mesh (run_x1.cases of the
    sets 2d, stretched, 3d; same flows, viscosities, meshes and error quadrature as X1); no solve. Also recorded:
    the other three norms of the interpolant error and the norms of the exact fields.
E2  uniform pair fitted (study.calibrate: starts (1, 1/128) and (1/4, 1/4), at most 40 L-BFGS-B iterations, bounds
    [1/128, 4]) on the four S53 validation cases (brick3d/experiment.VAL) for the weight of log d in the objective
    w = 0, 0.2, 0.5, 1; then, at the momentum multiplier of the w = 0.2 fit, the continuity multiplier
    c_C = 2^k, k = 2, 1, ..., -10 (down to 1/1024, beyond the lower bound 1/128), with all scores per case.
E7  SH law with (2/dt)^2 added under the root of tau_M (DtProblem below), steady equations, wall-layer flow
    L(4 nu, 1.5), nu = 0.05, n = 16, 32, 64, dt nu / h^2 = inf (plain SH), 1, 0.177, 0.05: errors (pressure first),
    floors, and the wall share of the squared pressure error (two cell layers; all walls and the layer wall y = 0).
    Unit "tangent": finite-difference checks of the residual tangent and of the adjoint gradient of DtProblem.

Outputs: OUTDIR/e1.jsonl, e2.jsonl, e7.jsonl (one JSON line per unit, flushed; reruns skip finished keys;
failures recorded). --quick (smoke): E1 2d n <= 32 at nu 0.2 and 0.00625, stretched first two, 3d n <= 8 at nu
0.16; E2 w = 0, 0.2 with 5 iterations and k = 0, -7, -10; E7 n = 16, 32."""
import argparse, json, multiprocessing, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fem import Problem                                           # noqa: E402
from study import law, calibrate, evaluate, objective             # noqa: E402
from run_x1 import cases as x1_cases, make_flow                   # noqa: E402
from run_x7 import wall_share, append, done_records, maxrss_gb    # noqa: E402

DT_FACTORS = (None, 1., .177, .05)          # dt nu / h^2; None = infinity (no time-step term)
E2_WEIGHTS = (0., .2, .5, 1.)
E2_K = tuple(range(2, -11, -1))


# ============================================================================= E7 law
class DtProblem(Problem):
    """fem.Problem with the SH law extended by a time-step term: tau_M = [(2/dt)^2 + 4 s + kv (4 nu)^2 q]^(-1/2)
    (s = |u|^2/h^2 for the scalar length), tau_C = kc / (gbar tau_M) from the same tau_M, as fem.Problem builds
    tau_C from the unscaled tau_M. The added term does not depend on the velocity, so d tau_M / d s = -2 tau_M^3 and
    d tau_C / d s = -tau_C / tau_M * d tau_M / d s keep their form. dt = None gives fem.Problem.tau unchanged."""

    def __init__(self, *args, dt=None, **kw):
        self.dt = dt
        super().__init__(*args, **kw)

    def tau(self, u, directional=None):
        if self.dt is None:
            return super().tau(u, directional)
        L = self.law
        assert L["tm"] == "alg" and L["tc"] == "inv", "the time-step term is defined for the algebraic SH form"
        directional = L["directional"] if directional is None else directional
        g = self.hx ** -2. if directional else np.full(self.d, self.h ** -2.)
        q, gbar = np.mean(g * g), np.mean(g)
        s = (u * u * g).sum(-1)
        T = 1 / np.sqrt((2 / self.dt) ** 2 + 4 * s + L["kv"] * (4 * self.nu) ** 2 * q)
        dT = -2 * T ** 3
        tc = L["kc"] / (gbar * T)
        dtc = -tc / T * dT
        return T, dT, tc, dtc, u * g


E7_FLOW = ("layer", 4., 1.5)
E7_NU = .05


@lru_cache(None)
def flow(spec, nu):
    return make_flow(spec, nu)


def e7_problem(n, factor, grid=None):
    grid = grid or (n, n)
    h = 1. / n
    dt = None if factor is None else factor * h * h / E7_NU
    return DtProblem(flow(E7_FLOW, E7_NU), E7_NU, grid, law=law("SH", 2), error_order=8, dt=dt)


def e7_unit(u):
    n, c = u["n"], u["factor"]
    prob = e7_problem(n, c)
    z, rec = evaluate(prob, np.ones((prob.ne, 2)))
    out = dict(SH=rec, dt=prob.dt, floors=prob.floors(), peclet=prob.peclet())
    if z is not None:
        out["wall"] = wall_share(prob, z)
        if c is not None:                                       # size of the added term relative to the steady law
            u_ = z[:2 * prob.n].reshape(2, -1).T
            g = prob.h ** -2.
            steady = 4 * (u_ ** 2).sum(1) * g + (4 * E7_NU) ** 2 * g * g
            out["dt_term_over_steady_nodes"] = dict(min=float(((2 / prob.dt) ** 2 / steady).min()),
                                                    max=float(((2 / prob.dt) ** 2 / steady).max()))
    return out, z


def e7_tangent(u):
    """Residual tangent of DtProblem against central differences; adjoint gradient against finite differences of
    the solve; dt = None against fem.Problem bit for bit."""
    rng = np.random.default_rng(7)
    out = {}
    base = Problem(flow(E7_FLOW, E7_NU), E7_NU, (6, 6), law=law("SH", 2))
    p0 = e7_problem(6, None)
    z = p0.interpolant() + 1e-2 * rng.standard_normal(p0.z0.shape)
    m = np.exp(rng.uniform(-.7, .7, (p0.ne, 2)))
    r1, J1, _, _ = base.assemble(z, m)
    r2, J2, _, _ = p0.assemble(z, m)
    out["dt_none_vs_fem"] = dict(residual=float(abs(r1 - r2).max()), tangent=float(abs((J1 - J2).toarray()).max()))
    for c in (1., .177, .05):
        p = e7_problem(6, c)
        r, J, _, _ = p.assemble(z, m)
        v = rng.standard_normal(p.nfree)
        errs = []
        for eps in (1e-5, 1e-6, 1e-7):
            zp, zm = z.copy(), z.copy()
            zp[p.free] += eps * v
            zm[p.free] -= eps * v
            fd = (p.assemble(zp, m, False) - p.assemble(zm, m, False)) / (2 * eps)
            errs.append(float(abs(fd - J @ v).max() / abs(J @ v).max()))
        rt, _, _, _ = base.assemble(z, m)
        # adjoint gradient of log e_p and log e_u with respect to a uniform log-multiplier shift, against FD
        zs = p.solve(m)
        gr = p.gradients(zs, m, keys=("u", "p"))
        fdg = {}
        for k in ("u", "p"):
            for ch in (0, 1):
                dlt = 1e-5
                sh = np.zeros(2)
                sh[ch] = dlt
                sp = np.log(p.scores(p.solve(m * np.exp(sh), zs))[k])
                sm = np.log(p.scores(p.solve(m * np.exp(-sh), zs))[k])
                fdg[f"{k}{ch}"] = dict(adjoint=float(gr[k][:, ch].sum()), fd=(sp - sm) / (2 * dlt))
        out[f"factor_{c}"] = dict(tangent_rel_err=errs, residual_change_vs_SH=float(abs(r - rt).max()),
                                  gradient=fdg,
                                  gradient_max_rel_err=max(abs(x["adjoint"] - x["fd"]) / abs(x["fd"]) for x in fdg.values()))
    out["pass"] = bool(out["dt_none_vs_fem"]["residual"] == 0 and out["dt_none_vs_fem"]["tangent"] == 0 and
                       all(min(out[f"factor_{c}"]["tangent_rel_err"]) < 1e-7 and
                           out[f"factor_{c}"]["gradient_max_rel_err"] < 1e-5 for c in (1., .177, .05)))
    return out, None


# ============================================================================= E1
def e1_unit(u):
    grid = tuple(u["grid"])
    d = len(grid)
    eo = 6 if (d == 3 and max(grid) > 16) else 8
    prob = Problem(flow(tuple(u["flow"]), u["nu"]), u["nu"], grid, error_order=eo)
    zi = prob.interpolant()
    sc = prob.scores(zi)
    ex = prob.scores(np.zeros_like(zi))                        # norms of the exact fields (error of the zero vector)
    return dict(interpolant=sc, exact_norms=dict(u=ex["u"], p=ex["p"], H1=ex["H1"]), error_order=eo,
                cells=prob.ne), None


def e1_units(quick):
    out = []
    for s in ("2d", "stretched", "3d"):
        cs = x1_cases(s)
        if quick:
            if s == "2d":
                cs = [c for c in cs if c["nu"] in (.2, .00625) and max(c["grid"]) <= 32]
            elif s == "stretched":
                cs = cs[:2]
            else:
                cs = [c for c in cs if c["nu"] == .16 and max(c["grid"]) <= 8]
        out += [dict(key=json.dumps(["e1", s, list(c["flow"]), c["nu"], list(c["grid"])]), set=s, flow=list(c["flow"]),
                     nu=c["nu"], grid=list(c["grid"])) for c in cs]
    return out


# ============================================================================= E2
def val_problems():
    sys.path.insert(0, str(HERE.parent / "brick3d"))
    from experiment import VAL
    return [(dict(flow=("brick",) + tuple(it[0][:3]), nu=it[0][3], grid=tuple(it[1])),
             Problem(flow(("brick",) + tuple(it[0][:3]), it[0][3]), it[0][3], tuple(it[1]), error_order=8))
            for it in VAL]


def e2_fit(u, maxiter):
    w = u["w"]
    weights = dict(u=1., p=1., d=w)
    vp = val_problems()
    info = []
    pair, F = calibrate([p for _, p in vp], weights=weights, maxiter=maxiter, info=info)
    per = []
    for c, p in vp:
        _, r = evaluate(p, np.tile(pair, (p.ne, 1)))
        per.append(dict(case=dict(c, grid=list(c["grid"])), **r))
    return dict(weights=weights, pair=pair.tolist(), objective=F, starts=info, cases=per,
                at_lower_bound=[bool(abs(np.log(x) - np.log(1 / 128)) < 1e-6) for x in pair]), None


def e2_scan(u, cM):
    cC = 2. ** u["k"]
    per = []
    for c, p in val_problems():
        _, r = evaluate(p, np.tile([cM, cC], (p.ne, 1)))
        per.append(dict(case=dict(c, grid=list(c["grid"])), **r))
    ok = all("u" in r for r in per)
    F = {str(w): (float(np.mean([objective(r, dict(u=1., p=1., d=w)) for r in per])) if ok else None)
         for w in E2_WEIGHTS}
    return dict(cM=cM, cC=cC, mean_F=F, cases=per), None


# ============================================================================= runner
def run_units(units, func, extra, path, workers):
    done = done_records(path)
    todo = [u for u in units if u["key"] not in done]
    print(f"{path.name}: {len(todo)} to run, {len(done)} done", flush=True)
    if not todo:
        return
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork")) as pool:
        futs = {pool.submit(_guard, func, u, *extra): u for u in todo}
        for i, f in enumerate(as_completed(futs)):
            try:
                rec = f.result()
            except Exception as err:
                rec = dict(futs[f], status="error", error=repr(err))
            append(path, rec)
            print(path.stem, i + 1, len(todo), rec["key"], rec.get("status"), round(rec.get("cpu_s", 0), 1), flush=True)


def _guard(func, u, *extra):
    t0, w0 = time.process_time(), time.time()
    try:
        rec, _ = func(u, *extra)
        rec = dict(u, status="ok", **rec)
    except Exception as err:
        rec = dict(u, status="error", error=repr(err), trace=traceback.format_exc())
    rec.update(cpu_s=time.process_time() - t0, wall_s=time.time() - w0, maxrss_gb=maxrss_gb())
    return rec


def e7_dispatch(u):
    if u["kind"] == "tangent":
        return e7_tangent(u)
    rec, _ = e7_unit(u)
    return rec, None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--item", required=True, choices=["e1", "e2", "e7", "all"])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    mf = a.out / "mode.json"
    mode = dict(quick=a.quick)
    if mf.exists() and json.loads(mf.read_text()) != mode:
        raise SystemExit(f"{a.out} holds a run with {mf.read_text().strip()}; use another OUTDIR")
    mf.write_text(json.dumps(mode) + "\n")
    if a.item in ("e7", "all"):
        ns = (16, 32) if a.quick else (16, 32, 64)
        units = [dict(key=json.dumps(["e7", "tangent"]), kind="tangent")]
        units += [dict(key=json.dumps(["e7", n, c]), kind="case", n=n, factor=c) for n in ns for c in DT_FACTORS]
        run_units(units, e7_dispatch, (), a.out / "e7.jsonl", a.workers)
    if a.item in ("e1", "all"):
        run_units(e1_units(a.quick), e1_unit, (), a.out / "e1.jsonl", a.workers)
    if a.item in ("e2", "all"):
        ws, ks, it = ((0., .2), (0, -7, -10), 5) if a.quick else (E2_WEIGHTS, E2_K, 40)
        path = a.out / "e2.jsonl"
        run_units([dict(key=json.dumps(["e2", "fit", w]), kind="fit", w=w) for w in ws], e2_fit, (it,), path,
                  a.workers)
        ref = done_records(path).get(json.dumps(["e2", "fit", .2]))
        if not ref or ref.get("status") != "ok":
            raise SystemExit("E2: the w = 0.2 fit is missing or failed; the scan needs its momentum multiplier")
        cM = ref["pair"][0]
        run_units([dict(key=json.dumps(["e2", "scan", k]), kind="scan", k=k) for k in ks], e2_scan, (cM,), path,
                  a.workers)


if __name__ == "__main__":
    main()
