"""Steady equal-order Q1/Q1 Navier-Stokes with SUPG/PSPG/LSIC on Cartesian boxes, d = 2 or 3.

Dimension-generic extension of the three-dimensional solver of the paper's S53 study
(verification/brick3d/solver.py), with the same weak form and unknown ordering:

  Galerkin:  (q, div u) - (p, div v) + 2 nu (eps(u), eps(v)) + (v, (grad u) u - f)
  SUPG/PSPG: sum_K  c_M,K (tau_M ((u.grad) v + grad q), r_M),   r_M = (grad u) u + grad p - f  [- visc]
  LSIC:      sum_K  c_C,K (tau_C div v, div u)

On affine Q1 cells the element Laplacian of u_h vanishes, so r_M has no viscous term. The optional
array `visc` (nu * Laplacian of a given field at the assembly points) is subtracted from r_M only; it is
used for the consistency diagnostics and is zero by default.

Parameter laws (pointwise, s = sum_i u_i^2 g_i, g_i = h^-2 (scalar length) or h_i^-2 (directional),
q = mean_i g_i^2, gbar = mean_i g_i):

  tau_M 'alg':  [4 s + kv (4 nu)^2 q]^(-1/2)      kv = 1 (the paper's SH), 9 (Shakib/Tezduyar factor),
                                                  36 d (metric form with C_I = 36)
  tau_M 'coth': xi(P) / (2 sqrt(s)),  P = sqrt(s/q)/(2 nu),  xi(P) = coth P - 1/P
  tau_C 'inv':  kc / (gbar tau_M)                 kc = 1 (SH), 1/4, 1/(4 d) (metric form)
  tau_C 'coth': sqrt(s/q) xi(P)
  tau_C 'none': 0

Cell multipliers m[:,0] (momentum) and m[:,1] (continuity) scale tau_M and tau_C; as in the paper's
solver the continuity parameter is built from the unscaled tau_M.

Unknown vector: components u_1..u_d then p, each over all nodes in C order (last index fastest).
Velocity is prescribed on the whole boundary, the first pressure node is fixed.
"""
from functools import lru_cache
from itertools import product
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

SH = dict(tm="alg", kv=1., tc="inv", kc=1., directional=False)


@lru_cache(None)
def rule(order, d):
    r, w = np.polynomial.legendre.leggauss(order)
    idx = np.array(list(product(range(order), repeat=d)))
    x = (1 + r[idx]) / 2
    corners = np.array(list(product(range(2), repeat=d)))
    phi = np.where(corners[None, :, :], x[:, None, :], 1 - x[:, None, :])     # (q, a, i)
    N = phi.prod(2)
    D = np.empty(phi.shape)
    for i in range(d):
        D[:, :, i] = (2 * corners[:, i] - 1) * np.delete(phi, i, axis=2).prod(2)
    return x, w[idx].prod(1) / 2 ** d, N, D


_SWITCH = .2      # below this Peclet number the series are used (truncation below 1e-15, no cancellation)


def _series(P, c):
    """sum_k c[k] P^(2k)."""
    P2, out = P * P, np.zeros_like(P)
    for a in c[::-1]:
        out = out * P2 + a
    return out


_R = (1 / 3, -1 / 45, 2 / 945, -1 / 4725, 2 / 93555, -1382 / 638512875)          # xi(P)/P
_DR = (-2 / 45, 8 / 945, -6 / 4725, 16 / 93555, -13820 / 638512875)              # (d/dP)(xi/P) / P
_DXI = (1 / 3, -1 / 15, 2 / 189, -1 / 675, 2 / 10395, -1382 / 58046625)          # xi'(P)


def xi_ratio(P):
    """xi(P)/P, [d(xi/P)/dP]/P and xi(P)/P + xi'(P) for xi(P) = coth P - 1/P, accurate for all P >= 0."""
    P = np.asarray(P, float)
    small = P < _SWITCH
    Ps = np.where(small, 1., P)
    xi = 1 / np.tanh(Ps) - 1 / Ps
    dxi = 1 / Ps ** 2 - 1 / np.sinh(np.minimum(Ps, 300.)) ** 2
    Pm = np.where(small, P, 0.)
    r = np.where(small, _series(Pm, _R), xi / Ps)
    dr = np.where(small, _series(Pm, _DR), (dxi - xi / Ps) / Ps ** 2)
    sm = np.where(small, _series(Pm, _R) + _series(Pm, _DXI), xi / Ps + dxi)
    return r, dr, sm


def xi_and_slope(P):
    """xi(P) = coth P - 1/P and xi'(P)."""
    P = np.asarray(P, float)
    r, dr, sm = xi_ratio(P)
    return r * P, sm - r


class Problem:
    def __init__(self, exact, nu, grid, law=None, order=4, error_order=8, tol=1.e-11,
                 consistent=False, chunk=4096, box=None):
        """exact(X, forcing) -> (u, grad u, p[, f]) at points X (n, d), grad[:, i, j] = d u_i / d x_j;
        exact.visc(X) -> nu * Laplacian(u), used only when consistent=True."""
        self.exact, self.nu, self.grid, self.tol = exact, float(nu), tuple(grid), tol
        self.law = dict(SH, **(law or {}))
        self.d = d = len(self.grid)
        self.na = na = 2 ** d
        self.nd = nd = (d + 1) * na
        self.order, self.error_order, self.chunk, self.consistent = order, error_order, chunk, consistent
        self.box = np.ones(d) if box is None else np.asarray(box, float)
        self.hx = hx = self.box / np.array(self.grid)
        self.h = float(np.prod(hx) ** (1 / d))
        corners = np.array(list(product(range(2), repeat=d)))
        idx = np.array(list(product(*(range(n) for n in self.grid))))
        self.lo = idx * hx
        dims = np.array(self.grid) + 1
        self.dims = dims
        self.n = n = int(np.prod(dims))
        self.conn = C = np.ravel_multi_index((idx[:, None] + corners).transpose(2, 0, 1), dims)
        self.ne = len(C)
        self.loc = np.hstack([C + i * n for i in range(d + 1)])
        nodes = np.arange(n).reshape(dims)
        inner = nodes[(slice(1, -1),) * d].ravel()
        self.inner = inner
        self.free = np.concatenate([inner + i * n for i in range(d)] + [np.arange(d * n + 1, (d + 1) * n)])
        self.nfree = len(self.free)
        self.pos = -np.ones((d + 1) * n, int)
        self.pos[self.free] = np.arange(self.nfree)
        self.xn = np.stack(np.unravel_index(np.arange(n), dims), 1) * hx          # node coordinates
        x, w, N, D = rule(order, d)
        self.xq, self.w = x, w * np.prod(hx)
        nq = len(w)
        V = self.V = np.zeros((nq, nd, d))
        G = self.G = np.zeros((nq, nd, d, d))
        P = self.P = np.zeros((nq, nd, d))
        Q = np.zeros((nq, nd))
        for i in range(d):
            V[:, na * i:na * (i + 1), i] = N
            G[:, na * i:na * (i + 1), i] = D / hx
        P[:, d * na:] = D / hx
        Q[:, d * na:] = N
        self.div = G.trace(axis1=2, axis2=3)
        E = .5 * (G + G.transpose(0, 1, 3, 2))
        A = Q.T @ (self.w[:, None] * self.div)
        self.K0 = A - A.T + 2 * self.nu * np.einsum("q,qvij,qbij->vb", self.w, E, E)
        # boundary data and start vector
        self.z0 = np.zeros((d + 1) * n)
        ub = exact(self.xn, False)[0]
        mask = np.ones(n, bool)
        mask[inner] = False
        for i in range(d):
            self.z0[i * n + np.flatnonzero(mask)] = ub[mask, i]
        self._force = None
        self._idx = None
        self._refs = {}

    # ------------------------------------------------------------------ data at assembly points
    def _points(self, sl):
        return (self.lo[sl, None] + self.hx * self.xq).reshape(-1, self.d)

    def _data(self, sl):
        if self._force is None:
            nq = len(self.w)
            self._force = np.empty((self.ne, nq, self.d))
            self._visc = np.empty((self.ne, nq, self.d)) if self.consistent else None
            for start in range(0, self.ne, self.chunk):
                c = slice(start, min(self.ne, start + self.chunk))
                out = self.exact(self._points(c), True)
                self._force[c] = out[3].reshape(-1, nq, self.d)
                if self.consistent:
                    self._visc[c] = self.exact.visc(self._points(c)).reshape(-1, nq, self.d)
        return self._force[sl], (self._visc[sl] if self.consistent else None)

    def tau(self, u, directional=None):
        """tau_M, d tau_M/ds, tau_C, d tau_C/ds and u*g at the points; u has shape (..., d)."""
        L = self.law
        directional = L["directional"] if directional is None else directional
        g = self.hx ** -2. if directional else np.full(self.d, self.h ** -2.)
        q, gbar = np.mean(g * g), np.mean(g)
        s = (u * u * g).sum(-1)
        nu = self.nu
        if L["tm"] == "alg":
            T = 1 / np.sqrt(4 * s + L["kv"] * (4 * nu) ** 2 * q)
            dT = -2 * T ** 3
        elif L["tm"] == "coth":
            P = np.sqrt(s / q) / (2 * nu)
            ratio, dratio, _ = xi_ratio(P)
            c0 = 1 / (4 * nu * np.sqrt(q))                       # tau = c0 * xi(P)/P
            T = c0 * ratio
            dT = c0 * dratio / (8 * nu * nu * q)                 # dP/ds = 1/(8 nu^2 q P)
        else:
            raise ValueError(L["tm"])
        if L["tc"] == "inv":
            tc = L["kc"] / (gbar * T)
            dtc = -tc / T * dT
        elif L["tc"] == "coth":
            P = np.sqrt(s / q) / (2 * nu)
            ratio, _, slope = xi_ratio(P)
            tc = 2 * nu * P * P * ratio                           # sqrt(s/q) xi(P)
            dtc = 2 * nu * slope / (8 * nu * nu * q)
        elif L["tc"] == "none":
            tc = np.zeros_like(s)
            dtc = np.zeros_like(s)
        else:
            raise ValueError(L["tc"])
        return T, dT, tc, dtc, u * g

    # ------------------------------------------------------------------ residual and tangent
    def assemble(self, z, m, jac=True):
        d, nd, ne = self.d, self.nd, self.ne
        V, G, P, w = self.V, self.G, self.P, self.w
        Rl = np.empty((ne, nd))
        Ml = np.empty((ne, nd))
        Cl = np.empty((ne, nd))
        Kl = np.empty((ne, nd, nd)) if jac else None
        for start in range(0, ne, self.chunk):
            sl = slice(start, min(ne, start + self.chunk))
            a = z[self.loc[sl]]
            f, visc = self._data(sl)
            u = np.einsum("qvi,ev->eqi", V, a)
            du = np.einsum("qvij,ev->eqij", G, a)
            adv = np.einsum("eqij,eqj->eqi", du, u) - f
            strong = adv + np.einsum("qvi,ev->eqi", P, a)
            if visc is not None:
                strong = strong - visc
            test = np.einsum("qvij,eqj->eqvi", G, u) + P
            dv = a @ self.div.T
            T, dT, tc, dtc, ug = self.tau(u)
            mm = m[sl]
            tm = w * mm[:, 0, None] * T
            tcw = w * mm[:, 1, None] * tc
            M = np.einsum("eqvi,eqi->ev", test, tm[:, :, None] * strong)
            C = (tcw * dv) @ self.div
            Rl[sl] = a @ self.K0.T + np.einsum("qvi,eqi->ev", V, w[:, None] * adv) + M + C
            Ml[sl], Cl[sl] = M, C
            if not jac:
                continue
            ds = test + np.einsum("eqij,qvj->eqvi", du, V)
            ugV = 2 * np.einsum("eqi,qvi->eqv", ug, V)                        # d s / d a
            dtm = (w * mm[:, 0, None] * dT)[:, :, None] * ugV
            dtcw = (w * mm[:, 1, None] * dtc)[:, :, None] * ugV
            K = self.K0 + np.einsum("qvi,eqbi->evb", V, w[:, None, None] * (ds - P), optimize=True)
            K += self.div.T @ (tcw[:, :, None] * self.div + dv[:, :, None] * dtcw)
            dflux = tm[:, :, None, None] * ds + strong[:, :, None, :] * dtm[:, :, :, None]
            n_e = len(a)
            K += test.transpose(0, 2, 1, 3).reshape(n_e, nd, -1) @ \
                dflux.transpose(0, 2, 1, 3).reshape(n_e, nd, -1).transpose(0, 2, 1)
            K += np.einsum("qvij,eqi,qbj->evb", G, tm[:, :, None] * strong, V, optimize=True)
            Kl[sl] = K
        rhs = self.gather(Rl)
        if not jac:
            return rhs
        if self._idx is None:
            pl = self.pos[self.loc]
            pr, pc = np.broadcast_to(pl[:, :, None], Kl.shape), np.broadcast_to(pl[:, None, :], Kl.shape)
            keep = (pr >= 0) & (pc >= 0)
            self._idx = keep, pr[keep].astype(np.int32), pc[keep].astype(np.int32)
        keep, rows, cols = self._idx
        J = coo_matrix((Kl[keep], (rows, cols)), shape=(self.nfree, self.nfree)).tocsc()
        return rhs, J, Ml, Cl

    def gather(self, local):
        return np.bincount(self.loc.ravel(), local.ravel(), minlength=(self.d + 1) * self.n)[self.free]

    def solve(self, m, start=None, maxit=40, info=None):
        z = self.z0.copy() if start is None else start.copy()
        for it in range(maxit + 1):
            rhs, J, _, _ = self.assemble(z, m)
            err = float(abs(rhs).max())
            if err < self.tol:
                if info is not None:
                    info.update(iterations=it, residual=err)
                return z
            lu = splu(J)
            step = lu.solve(-rhs)
            r0 = np.linalg.norm(rhs)
            for i in range(14):
                trial = z.copy()
                trial[self.free] += step * 2. ** (-i)
                if np.linalg.norm(self.assemble(trial, m, False)) < r0:
                    z = trial
                    break
            else:
                raise ArithmeticError(f"line search failed at iteration {it}, residual {err}")
        raise ArithmeticError(f"iteration limit, residual {err}")

    def interpolant(self):
        """Nodal values of the exact solution in the unknown ordering; the pressure vanishes at the pinned node."""
        u, _, p = self.exact(self.xn, False)[:3]
        return np.concatenate([u.T.ravel(), p - p[0]])

    def robust_solve(self, m, start=None, info=None):
        """Newton from the given start; on failure from the nodal interpolant of the exact solution; on failure,
        continuation in the log multipliers from the uniform pair (1, 1). The discrete problem is the same in
        every branch; info["start"] records which branch converged."""
        for name, s in (("given", start), ("interpolant", self.interpolant())):
            try:
                z = self.solve(m, s, info=info)
                if info is not None:
                    info["start"] = name
                return z
            except ArithmeticError:
                pass
        ones = np.ones((self.ne, 2))
        for steps in (4, 16):
            try:
                try:
                    z = self.solve(ones)
                except ArithmeticError:
                    z = self.solve(ones, self.interpolant())
                for k in range(1, steps + 1):
                    z = self.solve(np.exp(np.log(m) * k / steps), z, info=info)
                if info is not None:
                    info["start"] = f"continuation{steps}"
                return z
            except ArithmeticError as err:
                last = err
        raise ArithmeticError(f"continuation failed: {last}")

    # ------------------------------------------------------------------ norms, floors, gradients
    def _ref(self, order):
        """Exact fields at the error points, cached on the instance (freed with it)."""
        if order not in self._refs:
            x, w, N, D = rule(order, self.d)
            pts = (self.lo[:, None] + self.hx * x).reshape(-1, self.d)
            u, g, p = self.exact(pts, False)[:3]
            nq = len(w)
            self._refs[order] = (w * np.prod(self.hx), N, D / self.hx, u.reshape(self.ne, nq, self.d),
                                 g.reshape(self.ne, nq, self.d, self.d), p.reshape(self.ne, nq))
        return self._refs[order]

    def fields(self, z, order=None):
        """errors at the error points: e (e,q,d), grad error (e,q,d,d), divergence (e,q), mean-free p error (e,q)."""
        w, N, D, u, grad, p = self._ref(order or self.error_order)
        d, na = self.d, self.na
        a = z[self.loc].reshape(self.ne, d + 1, na)
        e = np.einsum("qa,eia->eqi", N, a[:, :d]) - u
        g = np.einsum("qaj,eia->eqij", D, a[:, :d])
        dv = g.trace(axis1=2, axis2=3)
        r = a[:, d] @ N.T - p
        r = r - np.sum(r * w) / (w.sum() * self.ne)
        return w, N, D, e, g - grad, dv, r

    def scores(self, z, order=None):
        w, N, D, e, ge, dv, r = self.fields(z, order)
        sq = lambda t: float(np.sum(t.reshape(self.ne, len(w), -1) ** 2 * w[:, None]))
        out = dict(u=np.sqrt(sq(e)), p=np.sqrt(sq(r)), d=np.sqrt(sq(dv)), H1=np.sqrt(sq(ge)))
        if not np.isfinite(list(out.values())).all():
            raise ArithmeticError("invalid norms")
        return out

    def score_gradients(self, z):
        """d log(e_u), d log(e_p), d log(d), d log(H1) with respect to the free unknowns."""
        w, N, D, e, ge, dv, r = self.fields(z)
        d, na, ne = self.d, self.na, self.ne
        sq = lambda t: float(np.sum(t.reshape(ne, len(w), -1) ** 2 * w[:, None]))
        zero_u, zero_p = np.zeros((ne, d * na)), np.zeros((ne, na))
        out = {}
        gu = np.einsum("eqi,q,qa->eia", e, w, N).reshape(ne, -1) / sq(e)
        out["u"] = self.gather(np.hstack([gu, zero_p]))
        gp = (r * w) @ N / sq(r)
        out["p"] = self.gather(np.hstack([zero_u, gp]))
        gd = np.einsum("eq,qai->eia", dv * w, D).reshape(ne, -1) / sq(dv)
        out["d"] = self.gather(np.hstack([gd, zero_p]))
        gh = np.einsum("eqij,q,qaj->eia", ge, w, D).reshape(ne, -1) / sq(ge)
        out["H1"] = self.gather(np.hstack([gh, zero_p]))
        return out

    def gradients(self, z, m, keys=("u", "p", "d")):
        """Gradients of log scores with respect to the log multipliers, shape (ne, 2) per key."""
        _, J, M, C = self.assemble(z, m)
        lu = splu(J)
        b = self.score_gradients(z)
        out = {}
        for k in keys:
            lam = np.zeros_like(z)
            lam[self.free] = lu.solve(b[k], trans="T")
            ll = lam[self.loc]
            out[k] = -np.column_stack([(ll * M).sum(1), (ll * C).sum(1)])
        return out

    def floors(self, order=None):
        """Best-approximation errors in the discrete spaces: velocity L2 (boundary values fixed) and mean-free pressure L2."""
        w, N, D, u, grad, p = self._ref(order or self.error_order)
        d, na, ne, n = self.d, self.na, self.ne, self.n
        C = self.conn
        Me = (N.T * w) @ N
        rows, cols = np.repeat(C, na, axis=1).ravel(), np.tile(C, (1, na)).ravel()
        M = coo_matrix((np.tile(Me.ravel(), ne), (rows, cols)), shape=(n, n)).tocsc()
        lift = self.z0[:d * n].reshape(d, n)
        ul = np.einsum("qa,eia->eqi", N, lift[:, C].transpose(1, 0, 2))
        res = u - ul
        Mi = splu(M[self.inner][:, self.inner].tocsc())
        tot = float(np.sum(res ** 2 * w[None, :, None]))
        for i in range(d):
            b = np.bincount(C.ravel(), ((res[:, :, i] * w) @ N).ravel(), minlength=n)[self.inner]
            tot -= b @ Mi.solve(b)
        pm = p - np.sum(p * w) / (w.sum() * ne)
        bp = np.bincount(C.ravel(), ((pm * w) @ N).ravel(), minlength=n)
        fp = float(np.sum(pm ** 2 * w)) - bp @ splu(M).solve(bp)
        return dict(u=np.sqrt(max(tot, 0.)), p=np.sqrt(max(fp, 0.)),
                    norm_u=float(np.sqrt(np.sum(u ** 2 * w[None, :, None]))), norm_p=float(np.sqrt(np.sum(pm ** 2 * w))))

    def peclet(self):
        """Cell Peclet numbers |u| h / (2 nu) of the exact velocity at the error points: rms and max."""
        w, N, D, u, grad, p = self._ref(self.error_order)
        speed2 = (u ** 2).sum(2)
        return dict(rms=float(np.sqrt((speed2 * w).sum() / (w.sum() * self.ne)) * self.h / (2 * self.nu)),
                    max=float(np.sqrt(speed2.max()) * self.h / (2 * self.nu)))
