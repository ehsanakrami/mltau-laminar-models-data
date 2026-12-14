"""Direction-split momentum parameter on Cartesian Q1 cells.

The SUPG/PSPG term uses a diagonal tensor parameter, sum_K c_M (T ((u.grad) v + grad q), r_M), with

    T_ii = [4 s + kv (4 nu)^2 g_i^2]^(-1/2),   s = sum_j u_j^2 g_j,   g_i = h_i^-2.

For kv = 9 the diffusive limit is T_ii = h_i^2/(12 nu) in every coordinate direction, which is the wall-consistent
value of the wall-row lemma at a wall normal to x_i whatever the cell aspect ratio; the advective limit is the
scalar streamline parameter 1/(2 sqrt(s)). On cubes T is the scalar Shakib/Tezduyar parameter. The continuity
parameter follows the law option tc: "none", "coth" (as in fem.py) or "inv" with the scalar directional parameter
[4 s + kv (4 nu)^2 mean(g^2)]^(-1/2).

Everything else (weak form, unknowns, norms, adjoints) is inherited from fem.Problem."""
import numpy as np
from scipy.sparse import coo_matrix
from fem import Problem, xi_and_slope


class SplitProblem(Problem):
    def __init__(self, exact, nu, grid, law=None, **kw):
        base = dict(kv=9., tc="coth", kc=.25)
        base.update(law or {})
        base.update(tm="alg", directional=True)
        super().__init__(exact, nu, grid, law=base, **kw)

    def tau_split(self, u):
        L, nu = self.law, self.nu
        g = self.hx ** -2.
        q, gbar = np.mean(g * g), np.mean(g)
        s = (u * u * g).sum(-1)
        T = 1 / np.sqrt(4 * s[..., None] + L["kv"] * (4 * nu) ** 2 * g * g)          # (..., d)
        dT = -2 * T ** 3
        if L["tc"] == "none":
            tc, dtc = np.zeros_like(s), np.zeros_like(s)
        elif L["tc"] == "coth":
            P = np.sqrt(s / q) / (2 * nu)
            xi, dxi = xi_and_slope(P)
            small = P < 1.e-2
            Ps = np.where(small, 1., P)
            tc = 2 * nu * P * xi
            dtc = 2 * nu * np.where(small, 2 / 3 - 4 * P ** 2 / 45, xi / Ps + dxi) / (8 * nu * nu * q)
        elif L["tc"] == "inv":
            Ts = 1 / np.sqrt(4 * s + L["kv"] * (4 * nu) ** 2 * q)
            tc = L["kc"] / (gbar * Ts)
            dtc = 2 * tc * Ts ** 2
        else:
            raise ValueError(L["tc"])
        return T, dT, tc, dtc, u * g

    def assemble(self, z, m, jac=True):
        d, nd, ne = self.d, self.nd, self.ne
        V, G, P, w = self.V, self.G, self.P, self.w
        Rl, Ml, Cl = np.empty((ne, nd)), np.empty((ne, nd)), np.empty((ne, nd))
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
            T, dT, tc, dtc, ug = self.tau_split(u)
            mm = m[sl]
            tm = (w * mm[:, 0, None])[:, :, None] * T                              # (e, q, d)
            tcw = w * mm[:, 1, None] * tc
            flux = tm * strong
            M = np.einsum("eqvi,eqi->ev", test, flux)
            C = (tcw * dv) @ self.div
            Rl[sl] = a @ self.K0.T + np.einsum("qvi,eqi->ev", V, w[:, None] * adv) + M + C
            Ml[sl], Cl[sl] = M, C
            if not jac:
                continue
            ds = test + np.einsum("eqij,qvj->eqvi", du, V)
            ugV = 2 * np.einsum("eqi,qvi->eqv", ug, V)
            dtm = (w * mm[:, 0, None])[:, :, None] * dT                            # (e, q, d): d tm_i / ds
            dtcw = (w * mm[:, 1, None] * dtc)[:, :, None] * ugV
            K = self.K0 + np.einsum("qvi,eqbi->evb", V, w[:, None, None] * (ds - P), optimize=True)
            K += self.div.T @ (tcw[:, :, None] * self.div + dv[:, :, None] * dtcw)
            dflux = tm[:, :, None, :] * ds + (strong * dtm)[:, :, None, :] * ugV[:, :, :, None]
            n_e = len(a)
            K += test.transpose(0, 2, 1, 3).reshape(n_e, nd, -1) @ \
                dflux.transpose(0, 2, 1, 3).reshape(n_e, nd, -1).transpose(0, 2, 1)
            K += np.einsum("qvij,eqi,qbj->evb", G, flux, V, optimize=True)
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
