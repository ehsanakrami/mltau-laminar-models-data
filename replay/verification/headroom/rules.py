"""Coefficient rules optimised on the solver objective itself (through the discrete adjoint).

A linear rule gives the log multipliers of a problem as clip(A theta), where A is the design matrix of that
problem (cells x p) and theta has one column per channel. Three choices of A cover the ceilings of PROTOCOL.md:

  identity                       unrestricted per-cell field (study.oracle is the single-problem special case)
  lattice(prob, K)               mesh-independent field: multilinear interpolation of values on a K^d lattice
  design(X, stats)               affine rule of the 22 standardised cell diagnostics (intercept in column 0)

mlp_* implement a two-hidden-layer tanh network on the same diagnostics.
The objective of a set of problems is the mean of their S53 objectives F; all cases have equal weight.

Conventions shared by the two trainers:
* clipping: the derivative of clip is taken one-sided on a bound. A cell whose unclipped output lies on a bound
  (to 1e-12) contributes its gradient when the objective decreases towards the interior; a cell strictly outside
  the bounds contributes nothing (the exact derivative of the clipped rule).
* failed solves: a parameter vector for which any case has no converged solve gets the value study.PENALTY and
  a zero gradient, so that the line search backtracks; the number of such trial points is reported.
* warm starts are kept in the calling process and sent with every job, so that pooled and serial runs evaluate
  the same sequence of solves."""
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import numpy as np
from scipy.optimize import minimize
from study import BOUNDS, PENALTY, WEIGHTS, objective

_P = {}                                              # per-process problems
_D = {}                                              # per-process design matrices
EDGE = 1.e-12


def lattice(prob, K):
    """Multilinear interpolation matrix from a K^d lattice on the box to the cell centres."""
    d = prob.d
    x = (prob.lo + .5 * prob.hx) / prob.box * (K - 1)
    i0 = np.clip(np.floor(x).astype(int), 0, K - 2)
    t = x - i0
    A = np.zeros((prob.ne, K ** d))
    rows = np.arange(prob.ne)
    for c in product(range(2), repeat=d):
        w = np.prod(np.where(np.array(c), t, 1 - t), axis=1)
        A[rows, np.ravel_multi_index((i0 + np.array(c)).T, (K,) * d)] += w
    return A


def standardise(Xs, weights=None):
    """Case-balanced mean and scale of stacked cell diagnostics (the S53 convention)."""
    w = np.concatenate([np.full(len(X), 1 / (len(Xs) * len(X))) for X in Xs]) if weights is None else weights
    X = np.vstack(Xs)
    mu = w @ X
    return mu, np.sqrt(w @ ((X - mu) ** 2)).clip(1.e-8)


def design(X, stats):
    mu, scale = stats
    return np.column_stack([np.ones(len(X)), (X - mu) / scale])


def active(out, g):
    """One-sided derivative mask of clip(out) for the gradient g with respect to the clipped values."""
    lo, hi = BOUNDS
    inside = (out > lo + EDGE) & (out < hi - EDGE)
    return inside | ((np.abs(out - lo) <= EDGE) & (g < 0)) | ((np.abs(out - hi) <= EDGE) & (g > 0))


def _init(builders):
    for k, b in builders.items():
        prob, A = b()
        _P[k] = prob
        _D[k] = A


def _design_of(key):
    return key, _D[key]


def _case(job):
    """Objective and gradient with respect to the log multipliers of one problem; returns the state as well."""
    key, logm, weights, want_grad, warm = job
    prob = _P[key]
    m = np.exp(logm)
    try:
        z = prob.robust_solve(m, warm)
    except ArithmeticError as err:
        return key, None, None, dict(failure=str(err)), None
    sc = prob.scores(z)
    g = None
    if want_grad:
        gr = prob.gradients(z, m, keys=tuple(weights))
        g = sum(weights[k] * gr[k] for k in weights)
    return key, objective(sc, weights), g, sc, z


class Trainer:
    """Mean objective of a set of problems as a function of the parameters of a linear rule."""

    def __init__(self, builders, workers=1, weights=WEIGHTS):
        """builders: dict key -> zero-argument callable returning (Problem, design matrix). With workers > 1 the
        problems are built once in forked worker processes (the builders may be closures)."""
        self.keys, self.weights, self.workers = list(builders), weights, workers
        self.pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork"),
                                        initializer=_init, initargs=(builders,)) if workers > 1 else None
        if self.pool is None:
            _init(builders)
            self.A = {k: _D[k] for k in self.keys}
        else:
            self.A = dict(self.pool.map(_design_of, self.keys))
        self.last, self.warm, self.failed_trials = {}, {}, 0

    def outputs(self, par):
        """Unclipped log multipliers per case, and whatever the backward pass needs."""
        return {k: (self.A[k] @ par, None) for k in self.keys}

    def fields(self, par):
        """Clipped log multipliers per case."""
        return {k: np.clip(out, *BOUNDS) for k, (out, _) in self.outputs(par).items()}

    def backward(self, par, key, cache, gout):
        return self.A[key].T @ gout

    def zero(self, par):
        return np.zeros_like(par)

    def __call__(self, par, grad=True):
        fwd = self.outputs(par)
        jobs = [(k, np.clip(fwd[k][0], *BOUNDS), self.weights, grad, self.warm.get(k)) for k in self.keys]
        res = list(self.pool.map(_case, jobs)) if self.pool else [_case(j) for j in jobs]
        F, G = 0., self.zero(par)
        for k, f, g, sc, z in res:
            self.last[k] = sc
            if f is None:
                raise ArithmeticError(f"{k}: {sc['failure']}")
        for k, f, g, sc, z in res:
            self.warm[k] = z
            F += f / len(self.keys)
            if grad:
                out, cache = fwd[k]
                G = G + self.backward(par, k, cache, g * active(out, g) / len(self.keys))
        return (F, G) if grad else F

    def _pack(self, par):
        return par.ravel()

    def _unpack(self, x, like):
        return x.reshape(like.shape)

    def fit(self, par0, maxiter=200, trace=None):
        """L-BFGS-B from par0. Trial points without a converged solve are penalised (see the module docstring)."""
        best = dict(F=np.inf, x=None)
        self.failed_trials = 0

        def fun(x):
            try:
                F, G = self(self._unpack(x, par0))
            except ArithmeticError:
                self.failed_trials += 1
                return PENALTY, np.zeros_like(x)
            if trace is not None:
                trace.append(F)
            if F < best["F"]:
                best.update(F=F, x=x.copy())
            return F, self._pack(G)

        r = minimize(fun, self._pack(par0), jac=True, method="L-BFGS-B",
                     options=dict(maxiter=maxiter, maxfun=int(1.5 * maxiter) + 20, ftol=1.e-11, gtol=1.e-7))
        if best["x"] is None:
            raise ArithmeticError("no converged solve at the start of the rule optimisation")
        return self._unpack(best["x"], par0), dict(objective=float(best["F"]), iterations=int(r.nit),
                                                   evaluations=int(r.nfev), failed_trials=self.failed_trials,
                                                   message=str(r.message))

    def close(self):
        if self.pool:
            self.pool.shutdown()


# ----------------------------------------------------------------------------- small tanh network
def mlp_init(n_in, width, rng, intercept):
    s = lambda a, b: rng.standard_normal((a, b)) / np.sqrt(a)
    return [s(n_in, width), np.zeros(width), s(width, width), np.zeros(width), np.zeros((width, 2)), np.array(intercept, float)]


def mlp_forward(par, X):
    W1, b1, W2, b2, W3, b3 = par
    h1 = np.tanh(X @ W1 + b1)
    h2 = np.tanh(h1 @ W2 + b2)
    return h2 @ W3 + b3, (X, h1, h2)


def mlp_backward(par, cache, gout):
    W1, b1, W2, b2, W3, b3 = par
    X, h1, h2 = cache
    g2 = (gout @ W3.T) * (1 - h2 ** 2)
    g1 = (g2 @ W2.T) * (1 - h1 ** 2)
    return [X.T @ g1, g1.sum(0), h1.T @ g2, g2.sum(0), h2.T @ gout, gout.sum(0)]


def pack(par):
    return np.concatenate([p.ravel() for p in par])


def unpack(x, like):
    out, i = [], 0
    for p in like:
        out.append(x[i:i + p.size].reshape(p.shape))
        i += p.size
    return out


def apply_linear(A, theta):
    """Multiplier field of a linear rule."""
    return np.exp(np.clip(A @ theta, *BOUNDS))


def apply_net(par, X):
    """Multiplier field of the network rule; X are standardised diagnostics (no intercept column)."""
    return np.exp(np.clip(mlp_forward(par, X)[0], *BOUNDS))


class NetTrainer(Trainer):
    """Trainer for the tanh network. The builders return (Problem, standardised diagnostics without intercept).
    Parameters are a list of arrays (mlp_init); __call__ also accepts the packed vector and then returns the
    packed gradient."""

    def __init__(self, builders, like, workers=1, weights=WEIGHTS):
        super().__init__(builders, workers, weights)
        self.like = like

    def outputs(self, par):
        return {k: mlp_forward(par, self.A[k]) for k in self.keys}

    def backward(self, par, key, cache, gout):
        return pack(mlp_backward(par, cache, gout))

    def zero(self, par):
        return np.zeros(sum(p.size for p in par))

    def __call__(self, par, grad=True):
        packed = isinstance(par, np.ndarray)
        res = super().__call__(unpack(np.asarray(par, float), self.like) if packed else par, grad)
        return res

    def _pack(self, par):
        return par if isinstance(par, np.ndarray) else pack(par)

    def _unpack(self, x, like):
        return unpack(x, self.like)

    def fit(self, par0, maxiter=500, trace=None):
        return super().fit(par0, maxiter, trace)
