"""Building blocks of the headroom study: laws, calibration of a uniform pair, oracle coefficient fields,
cell features and transfers between meshes. All optimisation is in the log multipliers with the bounds of S53."""
import pathlib
import sys
import numpy as np
from scipy.optimize import minimize
from fem import Problem, SH

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "brick3d"))   # rosters and frozen model of S53

BOUNDS = (np.log(1 / 128), np.log(4.))
WEIGHTS = dict(u=1., p=1., d=.2)             # the S53 objective F = log e_u + log e_p + 0.2 log d


def law(name, d):
    """Untuned parameter laws. 'SH' is the paper's default; the others are literature forms."""
    return dict(
        SH=dict(SH),                                                   # viscous factor 1, tau_C = h^2/tau_M
        ST=dict(SH, kv=9., kc=.25),                                    # factor 9, tau_C = h^2/(4 tau_M)
        metric=dict(SH, kv=36. * d, kc=1 / (4. * d), directional=True),  # C_I = 36, tau_C = 1/(tau_M tr G)
        coth=dict(SH, tm="coth", tc="coth"),                           # nodally exact 1D coefficient
    )[name]


def objective(scores, weights=WEIGHTS):
    return float(sum(w * np.log(scores[k]) for k, w in weights.items()))


def evaluate(prob, m, start=None):
    """Solve and score; returns (z, record) or (None, failure record)."""
    info = {}
    try:
        z = prob.robust_solve(m, start, info=info)
        sc = prob.scores(z)
        return z, dict(**sc, F=objective(sc), **info)
    except ArithmeticError as err:
        return None, dict(failure=str(err))


PENALTY = 1.e3            # objective returned when a trial point has no converged solve (the line search then backtracks)


def _fg(prob, m, weights, state):
    z = prob.robust_solve(m, state.get("z"))
    state["z"] = z
    sc = prob.scores(z)
    g = prob.gradients(z, m, keys=tuple(weights))
    state["scores"] = sc
    state["evals"] = state.get("evals", 0) + 1
    return objective(sc, weights), sum(weights[k] * g[k] for k in weights)


def calibrate(probs, weights=WEIGHTS, starts=((1., 1 / 128), (.25, .25)), maxiter=40, info=None):
    """Uniform pair minimising the mean objective over a list of problems (one problem: per-case optimum).
    A trial pair at which a solve fails gets the value PENALTY and a zero gradient; a start that itself fails is
    skipped. info, if given, receives one record per start."""
    probs = list(probs)
    states = [dict() for _ in probs]
    count = dict(failed=0)

    def fun(x):
        F, G = 0., np.zeros(2)
        try:
            for prob, st in zip(probs, states):
                f, g = _fg(prob, np.tile(np.exp(x), (prob.ne, 1)), weights, st)
                F += f / len(probs)
                G += g.sum(0) / len(probs)
        except ArithmeticError:
            count["failed"] += 1
            return PENALTY, np.zeros(2)
        return F, G

    best = None
    for s in starts:
        count["failed"] = 0
        r = minimize(fun, np.log(s), jac=True, method="L-BFGS-B", bounds=[BOUNDS] * 2,
                     options=dict(maxiter=maxiter, ftol=1.e-12, gtol=1.e-8))
        if info is not None:
            info.append(dict(start=list(s), pair=np.exp(r.x).tolist(), objective=float(r.fun), iterations=int(r.nit),
                             evaluations=int(r.nfev), failed_trials=count["failed"], message=str(r.message)))
        if r.fun >= PENALTY / 2:
            continue
        if best is None or r.fun < best.fun - 1.e-12:
            best = r
    if best is None:
        raise ArithmeticError("calibration failed from every start")
    return np.exp(best.x), float(best.fun)


def oracle(prob, pair, weights=WEIGHTS, maxiter=300, smooth=0., trace=None):
    """Cell field minimising the objective of one problem from a uniform start (bounded L-BFGS-B).
    smooth > 0 adds smooth/ne * sum over face neighbours of squared log differences, per channel."""
    ne = prob.ne
    state = {}
    nb = neighbours(prob) if smooth else None

    def fun(x):
        lm = x.reshape(ne, 2)
        try:
            f, g = _fg(prob, np.exp(lm), weights, state)
        except ArithmeticError:
            state["failed"] = state.get("failed", 0) + 1
            return PENALTY, np.zeros(2 * ne)
        if smooth:
            dlt = lm[nb[:, 0]] - lm[nb[:, 1]]
            f += smooth / ne * float((dlt ** 2).sum())
            pen = np.zeros_like(lm)
            np.add.at(pen, nb[:, 0], 2 * smooth / ne * dlt)
            np.add.at(pen, nb[:, 1], -2 * smooth / ne * dlt)
            g = g + pen
        if trace is not None:
            trace.append(dict(f=f, **{k: float(state["scores"][k]) for k in ("u", "p", "d", "H1")}))
        return f, g.ravel()

    x0 = np.tile(np.log(pair), (ne, 1)).ravel()
    r = minimize(fun, x0, jac=True, method="L-BFGS-B", bounds=[BOUNDS] * (2 * ne),
                 options=dict(maxiter=maxiter, maxfun=int(1.5 * maxiter) + 20, ftol=1.e-12, gtol=1.e-7))
    m = np.exp(r.x.reshape(ne, 2))
    z, rec = evaluate(prob, m, state.get("z"))
    rec.update(iterations_opt=int(r.nit), evaluations=int(r.nfev), message=str(r.message),
               failed_trials=int(state.get("failed", 0)),
               at_bound=[float(np.mean((np.log(m[:, c]) <= BOUNDS[0] + 1e-9) | (np.log(m[:, c]) >= BOUNDS[1] - 1e-9)))
                         for c in range(2)],
               log_mean=np.log(m).mean(0).tolist(), log_std=np.log(m).std(0).tolist())
    return m, z, rec


def neighbours(prob):
    """Pairs of face-adjacent cells."""
    idx = np.arange(prob.ne).reshape(prob.grid)
    pairs = []
    for ax in range(prob.d):
        a = np.take(idx, range(prob.grid[ax] - 1), axis=ax).ravel()
        b = np.take(idx, range(1, prob.grid[ax]), axis=ax).ravel()
        pairs.append(np.column_stack([a, b]))
    return np.vstack(pairs)


def prolong(field, grid, factor=2):
    """Piecewise-constant transfer of a cell field to a mesh refined by an integer factor per direction."""
    f = field.reshape(*grid, -1)
    for ax in range(len(grid)):
        f = np.repeat(f, factor, axis=ax)
    return f.reshape(-1, field.shape[-1])


def diagnostics(u, grad, gp, force, x, hx, nu, box):
    """The 22 dimensionless cell diagnostics of S53 for d = 2 or 3 (arcsinh-transformed). The cell length is
    h = (prod h_i)^(1/d); in three dimensions on the unit box this is brick3d/fields.features."""
    d = u.shape[1]
    h = np.prod(hx) ** (1 / d)
    v = h * u / nu
    B = h * h * grad / nu
    b, f = gp * h ** 3 / nu ** 2, force * h ** 3 / nu ** 2
    bv = np.einsum("eij,ej->ei", B, v)
    r = bv + b - f
    ell = hx / h
    s = np.minimum(x, box - x) / hx
    norm = lambda a: np.linalg.norm(a.reshape(len(v), -1), axis=1)
    dot = lambda a, c: (a * c).sum(1)
    t = B.trace(axis1=1, axis2=2)
    Bt = B.transpose(0, 2, 1)
    raw = np.column_stack([
        norm(v), norm(B), norm((B + Bt) / 2), norm((B - Bt) / 2),
        t, abs(t), norm(b), norm(f), norm(r), norm(bv), dot(v, b), dot(v, r), dot(b, r),
        dot(v / ell, v / ell), dot(v * ell, v * ell), np.full(len(v), ell.max() / ell.min()),
        s.min(1), np.exp(-s).sum(1), (s * ell).min(1), norm(B) / (1 + norm(v)),
        norm(r) / (1 + norm(b) + norm(f)), abs(t) / (1 + norm(B))])
    return np.arcsinh(raw)


def cell_features(prob, z):
    """The 22 diagnostics of the state z at the cell centres of a problem."""
    d, na = prob.d, prob.na
    from fem import rule
    _, _, N, D = rule(1, d)
    a = z[prob.loc].reshape(prob.ne, d + 1, na)
    grad = a @ (D[0] / prob.hx)                          # (e, d+1, d)
    x = prob.lo + .5 * prob.hx
    f = prob.exact(x, True)[3]
    return diagnostics(a[:, :d] @ N[0], grad[:, :d], grad[:, d], f, x, prob.hx, prob.nu, prob.box)


def stencil_inputs(prob, z):
    """Dimensionless cell-centre state for neighbourhood models: v = h u/nu, B = h^2 grad u/nu, b = h^3 grad p/nu^2,
    f0 = h^3 f/nu^2, relative edge lengths and wall distance in cells; shape (*grid, channels)."""
    d, na = prob.d, prob.na
    from fem import rule
    _, _, N, D = rule(1, d)
    a = z[prob.loc].reshape(prob.ne, d + 1, na)
    grad = a @ (D[0] / prob.hx)
    x = prob.lo + .5 * prob.hx
    f = prob.exact(x, True)[3]
    h, nu = prob.h, prob.nu
    cols = [h * (a[:, :d] @ N[0]) / nu, (h * h * grad[:, :d] / nu).reshape(prob.ne, -1), h ** 3 * grad[:, d] / nu ** 2,
            h ** 3 * f / nu ** 2, np.broadcast_to(prob.hx / h, (prob.ne, d)), np.minimum(x, prob.box - x) / prob.hx]
    return np.arcsinh(np.column_stack(cols)).reshape(*prob.grid, -1)


def fit_ridge(X, y, w, penalty=.01):
    """Weighted affine ridge of S53: standardised inputs, unpenalised intercept."""
    mu, intercept = w @ X, w @ y
    scale = np.sqrt(w @ ((X - mu) ** 2)).clip(1.e-8)
    A = (X - mu) / scale
    H = A.T * w
    coef = np.linalg.solve(H @ A + penalty * np.eye(X.shape[1]), H @ (y - intercept))
    return dict(mean=mu, scale=scale, intercept=intercept, coef=coef)


def predict_ridge(model, X):
    A = (X - np.asarray(model["mean"])) / np.asarray(model["scale"])
    return np.exp(np.clip(A @ np.asarray(model["coef"]) + np.asarray(model["intercept"]), *BOUNDS))
