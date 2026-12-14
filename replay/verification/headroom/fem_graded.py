"""Steady equal-order Q1/Q1 Navier-Stokes with SUPG/PSPG/LSIC on tensor-product graded meshes (X8 of PROTOCOL.md).

Same weak form, unknown ordering, boundary treatment, pinned pressure node, quadrature, Newton iteration,
fallbacks, scores, floors and adjoint gradients as fem.Problem; the only difference is that every cell K has its
own edge lengths h_i(K). On each cell

  gradients of the shape functions scale with 1/h_i(K), quadrature weights with |K| = prod_i h_i(K),

and the parameter laws use per-cell metric data:

  scalar length       g_i = h(K)^-2 for every i, h(K) = (prod_i h_i(K))^(1/d)
  directional         g_i = h_i(K)^-2
  norm = "mean"       q = mean_i g_i^2,   gbar = mean_i g_i            (as fem.Problem)
  norm = "max"        q = (max_i g_i)^2,  gbar = max_i g_i

With s = sum_i u_i^2 g_i the laws are those of fem.Problem.tau with these q and gbar. The law WN of X8,

  WN = dict(tm="alg", kv=9., tc="inv", kc=0.25, directional=True, norm="max"),

gives tau_M = [4 sum_i u_i^2 / h_i^2 + 9 (4 nu)^2 / h_min^4]^(-1/2) and tau_C = h_min^2 / (4 tau_M).

Node coordinates are given per direction (1D arrays starting at 0); graded_coords(n, beta) returns the
distribution x_i = g(i/n), g(s) = 1/2 + tanh(beta (2 s - 1)) / (2 tanh beta), beta = 0 meaning uniform.
Attributes hx (cells x d), h (cells), lo (cells x d) are per cell here, not scalars as in fem.Problem.
"""
from itertools import product
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from fem import Problem, SH, rule, xi_ratio

WN = dict(tm="alg", kv=9., tc="inv", kc=.25, directional=True, norm="max")


def graded_coords(n, beta):
    """Node coordinates x_i = g(i/n), i = 0..n, of the wall-graded distribution on [0, 1]."""
    s = np.arange(n + 1) / n
    if beta == 0:
        return s
    x = .5 + np.tanh(beta * (2 * s - 1)) / (2 * np.tanh(beta))
    x[0], x[-1] = 0., 1.
    return x


def spacing_ratio(coords):
    """A_w: largest over smallest spacing of a 1D node distribution."""
    h = np.diff(np.asarray(coords, float))
    return float(h.max() / h.min())


class GradedProblem(Problem):
    def __init__(self, exact, nu, coords, law=None, order=4, error_order=8, tol=1.e-11,
                 consistent=False, chunk=4096):
        """coords: one increasing 1D array of node coordinates per direction (first entry 0)."""
        self.exact, self.nu, self.tol = exact, float(nu), tol
        self.coords = [np.asarray(c, float) for c in coords]
        self.grid = tuple(len(c) - 1 for c in self.coords)
        self.law = dict(SH, **(law or {}))
        self.law.setdefault("norm", "mean")
        self.d = d = len(self.grid)
        self.na = na = 2 ** d
        self.nd = (d + 1) * na
        self.order, self.error_order, self.chunk, self.consistent = order, error_order, chunk, consistent
        self.box = np.array([c[-1] for c in self.coords])
        corners = np.array(list(product(range(2), repeat=d)))
        idx = np.array(list(product(*(range(n) for n in self.grid))))
        self.cell_index = idx
        self.lo = np.column_stack([self.coords[i][idx[:, i]] for i in range(d)])
        self.hx = np.column_stack([np.diff(self.coords[i])[idx[:, i]] for i in range(d)])
        self.area = np.prod(self.hx, 1)
        self.h = self.area ** (1 / d)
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
        nidx = np.stack(np.unravel_index(np.arange(n), dims), 1)
        self.xn = np.column_stack([self.coords[i][nidx[:, i]] for i in range(d)])
        # reference-cell arrays (unit cell); per-cell factors are applied in the chunks
        x, w, N, D = rule(order, d)
        self.xq, self.wr = x, w
        nq = len(w)
        V = self.V = np.zeros((nq, self.nd, d))
        Gr = self.Gr = np.zeros((nq, self.nd, d, d))         # d/d(reference coordinate j)
        Pr = self.Pr = np.zeros((nq, self.nd, d))
        Q = self.Q = np.zeros((nq, self.nd))
        for i in range(d):
            V[:, na * i:na * (i + 1), i] = N
            Gr[:, na * i:na * (i + 1), i] = D
        Pr[:, d * na:] = D
        Q[:, d * na:] = N
        # per-cell metric data of the laws
        directional, norm = self.law["directional"], self.law["norm"]
        self.gdir = self.hx ** -2. if directional else np.repeat(self.h[:, None] ** -2., d, 1)
        if norm == "mean":
            self.gq, self.gbar = np.mean(self.gdir ** 2, 1), np.mean(self.gdir, 1)
        elif norm == "max":
            self.gq, self.gbar = self.gdir.max(1) ** 2, self.gdir.max(1)
        else:
            raise ValueError(norm)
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

    # ------------------------------------------------------------------ per-cell geometry
    def _geom(self, sl):
        """Weights (e,q), velocity/pressure gradient operators (e,q,v,i,j), (e,q,v,j) and divergence (e,q,v)."""
        ih = 1 / self.hx[sl]
        we = self.wr[None] * self.area[sl, None]
        Ge = self.Gr[None] * ih[:, None, None, None, :]
        Pe = self.Pr[None] * ih[:, None, None, :]
        dive = Ge.trace(axis1=3, axis2=4)
        return we, Ge, Pe, dive

    def _K0(self, we, Ge, dive):
        """Linear Stokes part per cell: (q, div u) - (p, div v) + 2 nu (eps(u), eps(v))."""
        E = .5 * (Ge + Ge.transpose(0, 1, 2, 4, 3))
        A = np.einsum("eq,qv,eqb->evb", we, self.Q, dive, optimize=True)
        return A - A.transpose(0, 2, 1) + 2 * self.nu * np.einsum("eq,eqvij,eqbij->evb", we, E, E, optimize=True)

    def _points(self, sl):
        return (self.lo[sl, None] + self.hx[sl, None] * self.xq).reshape(-1, self.d)

    def _data(self, sl):
        """Body force (and nu * Laplacian when consistent) at the assembly points, computed once."""
        if self._force is None:
            nq = len(self.wr)
            self._force = np.empty((self.ne, nq, self.d))
            self._visc = np.empty((self.ne, nq, self.d)) if self.consistent else None
            for start in range(0, self.ne, self.chunk):
                c = slice(start, min(self.ne, start + self.chunk))
                out = self.exact(self._points(c), True)
                self._force[c] = out[3].reshape(-1, nq, self.d)
                if self.consistent:
                    self._visc[c] = self.exact.visc(self._points(c)).reshape(-1, nq, self.d)
        return self._force[sl], (self._visc[sl] if self.consistent else None)

    def tau(self, u, sl=slice(None)):
        """tau_M, d tau_M/ds, tau_C, d tau_C/ds and u*g at the points of the cells sl; u has shape (e, q, d)."""
        L = self.law
        g = self.gdir[sl][:, None, :]
        q = self.gq[sl][:, None]
        gbar = self.gbar[sl][:, None]
        s = (u * u * g).sum(-1)
        nu = self.nu
        if L["tm"] == "alg":
            T = 1 / np.sqrt(4 * s + L["kv"] * (4 * nu) ** 2 * q)
            dT = -2 * T ** 3
        elif L["tm"] == "coth":
            P = np.sqrt(s / q) / (2 * nu)
            ratio, dratio, _ = xi_ratio(P)
            c0 = 1 / (4 * nu * np.sqrt(q))
            T = c0 * ratio
            dT = c0 * dratio / (8 * nu * nu * q)
        else:
            raise ValueError(L["tm"])
        if L["tc"] == "inv":
            tc = L["kc"] / (gbar * T)
            dtc = -tc / T * dT
        elif L["tc"] == "coth":
            P = np.sqrt(s / q) / (2 * nu)
            ratio, _, slope = xi_ratio(P)
            tc = 2 * nu * P * P * ratio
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
        V = self.V
        Rl = np.empty((ne, nd))
        Ml = np.empty((ne, nd))
        Cl = np.empty((ne, nd))
        Kl = np.empty((ne, nd, nd)) if jac else None
        for start in range(0, ne, self.chunk):
            sl = slice(start, min(ne, start + self.chunk))
            we, Ge, Pe, dive = self._geom(sl)
            K0 = self._K0(we, Ge, dive)
            a = z[self.loc[sl]]
            f, visc = self._data(sl)
            u = np.einsum("qvi,ev->eqi", V, a)
            du = np.einsum("eqvij,ev->eqij", Ge, a, optimize=True)
            adv = np.einsum("eqij,eqj->eqi", du, u) - f
            strong = adv + np.einsum("eqvi,ev->eqi", Pe, a)
            if visc is not None:
                strong = strong - visc
            test = np.einsum("eqvij,eqj->eqvi", Ge, u) + Pe
            dv = np.einsum("eqv,ev->eq", dive, a)
            T, dT, tc, dtc, ug = self.tau(u, sl)
            mm = m[sl]
            tm = we * mm[:, 0, None] * T
            tcw = we * mm[:, 1, None] * tc
            M = np.einsum("eqvi,eqi->ev", test, tm[:, :, None] * strong)
            C = np.einsum("eq,eqv->ev", tcw * dv, dive)
            Rl[sl] = np.einsum("evb,eb->ev", K0, a) + np.einsum("qvi,eqi->ev", V, we[:, :, None] * adv) + M + C
            Ml[sl], Cl[sl] = M, C
            if not jac:
                continue
            ds = test + np.einsum("eqij,qvj->eqvi", du, V)
            ugV = 2 * np.einsum("eqi,qvi->eqv", ug, V)
            dtm = (we * mm[:, 0, None] * dT)[:, :, None] * ugV
            dtcw = (we * mm[:, 1, None] * dtc)[:, :, None] * ugV
            K = K0 + np.einsum("qvi,eqbi->evb", V, we[:, :, None, None] * (ds - Pe), optimize=True)
            K += np.einsum("eqv,eqb->evb", dive, tcw[:, :, None] * dive + dv[:, :, None] * dtcw, optimize=True)
            dflux = tm[:, :, None, None] * ds + strong[:, :, None, :] * dtm[:, :, :, None]
            n_e = len(a)
            K += test.transpose(0, 2, 1, 3).reshape(n_e, nd, -1) @ \
                dflux.transpose(0, 2, 1, 3).reshape(n_e, nd, -1).transpose(0, 2, 1)
            K += np.einsum("eqvij,eqi,qbj->evb", Ge, tm[:, :, None] * strong, V, optimize=True)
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

    # ------------------------------------------------------------------ norms, floors, gradients
    def _ref(self, order):
        """Exact fields at the error points with per-cell weights (e,q) and shape gradients (e,q,a,j)."""
        if order not in self._refs:
            x, w, N, D = rule(order, self.d)
            pts = (self.lo[:, None] + self.hx[:, None] * x).reshape(-1, self.d)
            u, g, p = self.exact(pts, False)[:3]
            nq = len(w)
            self._refs[order] = (w[None] * self.area[:, None], N, D[None] / self.hx[:, None, None, :],
                                 u.reshape(self.ne, nq, self.d), g.reshape(self.ne, nq, self.d, self.d),
                                 p.reshape(self.ne, nq))
        return self._refs[order]

    def fields(self, z, order=None):
        """errors at the error points: weights (e,q), N, D (e,q,a,j), e (e,q,d), grad error (e,q,d,d),
        divergence (e,q), mean-free p error (e,q)."""
        w, N, D, u, grad, p = self._ref(order or self.error_order)
        d, na = self.d, self.na
        a = z[self.loc].reshape(self.ne, d + 1, na)
        e = np.einsum("qa,eia->eqi", N, a[:, :d]) - u
        g = np.einsum("eqaj,eia->eqij", D, a[:, :d])
        dv = g.trace(axis1=2, axis2=3)
        r = a[:, d] @ N.T - p
        r = r - np.sum(r * w) / w.sum()
        return w, N, D, e, g - grad, dv, r

    @staticmethod
    def _sq(t, w):
        return float(np.sum(t.reshape(w.shape[0], w.shape[1], -1) ** 2 * w[:, :, None]))

    def scores(self, z, order=None):
        w, N, D, e, ge, dv, r = self.fields(z, order)
        out = dict(u=np.sqrt(self._sq(e, w)), p=np.sqrt(self._sq(r, w)), d=np.sqrt(self._sq(dv, w)),
                   H1=np.sqrt(self._sq(ge, w)))
        if not np.isfinite(list(out.values())).all():
            raise ArithmeticError("invalid norms")
        return out

    def score_gradients(self, z):
        """d log(e_u), d log(e_p), d log(d), d log(H1) with respect to the free unknowns."""
        w, N, D, e, ge, dv, r = self.fields(z)
        d, na, ne = self.d, self.na, self.ne
        zero_u, zero_p = np.zeros((ne, d * na)), np.zeros((ne, na))
        out = {}
        gu = np.einsum("eqi,eq,qa->eia", e, w, N).reshape(ne, -1) / self._sq(e, w)
        out["u"] = self.gather(np.hstack([gu, zero_p]))
        gp = (r * w) @ N / self._sq(r, w)
        out["p"] = self.gather(np.hstack([zero_u, gp]))
        gd = np.einsum("eq,eqai->eia", dv * w, D).reshape(ne, -1) / self._sq(dv, w)
        out["d"] = self.gather(np.hstack([gd, zero_p]))
        gh = np.einsum("eqij,eq,eqaj->eia", ge, w, D).reshape(ne, -1) / self._sq(ge, w)
        out["H1"] = self.gather(np.hstack([gh, zero_p]))
        return out

    def floors(self, order=None):
        """Best-approximation errors in the discrete spaces: velocity L2 (boundary values fixed) and mean-free pressure L2."""
        w, N, D, u, grad, p = self._ref(order or self.error_order)
        d, na, ne, n = self.d, self.na, self.ne, self.n
        C = self.conn
        Me = np.einsum("eq,qa,qb->eab", w, N, N)
        rows, cols = np.repeat(C, na, axis=1).ravel(), np.tile(C, (1, na)).ravel()
        M = coo_matrix((Me.ravel(), (rows, cols)), shape=(n, n)).tocsc()
        lift = self.z0[:d * n].reshape(d, n)
        ul = np.einsum("qa,eia->eqi", N, lift[:, C].transpose(1, 0, 2))
        res = u - ul
        Mi = splu(M[self.inner][:, self.inner].tocsc())
        tot = float(np.sum(res ** 2 * w[:, :, None]))
        for i in range(d):
            b = np.bincount(C.ravel(), ((res[:, :, i] * w) @ N).ravel(), minlength=n)[self.inner]
            tot -= b @ Mi.solve(b)
        pm = p - np.sum(p * w) / w.sum()
        bp = np.bincount(C.ravel(), ((pm * w) @ N).ravel(), minlength=n)
        fp = float(np.sum(pm ** 2 * w)) - bp @ splu(M).solve(bp)
        return dict(u=np.sqrt(max(tot, 0.)), p=np.sqrt(max(fp, 0.)),
                    norm_u=float(np.sqrt(np.sum(u ** 2 * w[:, :, None]))), norm_p=float(np.sqrt(np.sum(pm ** 2 * w))))

    def peclet(self):
        """Cell Peclet numbers |u| h / (2 nu) of the exact velocity at the error points, h = (prod h_i)^(1/d) of the
        cell: area-weighted rms and max; the same with h_min of the cell."""
        w, N, D, u, grad, p = self._ref(self.error_order)
        speed2 = (u ** 2).sum(2)
        out = {}
        for name, h in (("", self.h), ("_hmin", self.hx.min(1))):
            P2 = speed2 * h[:, None] ** 2
            out["rms" + name] = float(np.sqrt((P2 * w).sum() / w.sum()) / (2 * self.nu))
            out["max" + name] = float(np.sqrt(P2.max()) / (2 * self.nu))
        return out

    # ------------------------------------------------------------------ mesh data
    def wall_mask(self, layers=2):
        """Cells in the `layers` cell layers next to any wall."""
        idx, grid = self.cell_index, np.array(self.grid)
        return np.any((idx < layers) | (idx >= grid - layers), 1)

    def wall_share(self, z, layers=2, order=None):
        """Share of the squared mean-free pressure error and of the squared velocity error in the wall layers,
        with the fraction of cells and of area that they occupy."""
        w, N, D, e, ge, dv, r = self.fields(z, order)
        mask = self.wall_mask(layers)
        p2 = (r ** 2 * w).sum(1)
        u2 = (e ** 2 * w[:, :, None]).sum((1, 2))
        return dict(p=float(p2[mask].sum() / p2.sum()), u=float(u2[mask].sum() / u2.sum()),
                    cells_fraction=float(mask.mean()), area_fraction=float(self.area[mask].sum() / self.area.sum()))

    def mesh_data(self):
        """A_w per direction, h_min and h_max over all edges."""
        return dict(A_w=[spacing_ratio(c) for c in self.coords], h_min=float(self.hx.min()), h_max=float(self.hx.max()))

    @classmethod
    def graded(cls, exact, nu, n, beta, d=2, **kw):
        """n cells per side, the same distribution graded_coords(n, beta) in every direction."""
        return cls(exact, nu, [graded_coords(n, beta)] * d, **kw)
