"""Exact symbolic expansion of the continuity row of the nodal Q1 interpolant at a boundary pressure node.

    rho(q0) = sum_K int_K q0 div(I u) + tau grad q0 . [ (grad I u) I u + grad I p - f ]       (option gd: - nu grad div I u)
    f = (grad u) u + grad p - nu Lap u,   tau = alpha h_n^2 / nu constant on the patch,

u solenoidal (curl of a generic polynomial stream function or vector potential), p a generic polynomial. The node is
at the origin; the wall is x_d = 0 with the fluid in x_d > 0 (inward normal e_d). With walls=2 (3) the planes x_1 = 0
(and x_2 = 0) are walls as well: a corner in two dimensions, an edge (corner) in three. Every length is scaled by eps
and the coefficient of eps^k is printed for k <= NMAX; the patch integrals are exact.

For a node on one wall with symmetric tangential widths the script also prints
  * the eps^(d+1) coefficient minus the leading term H h_n^2 [ (1/12) d_n^2 u_n - alpha (Lap u).n ]
    (with gd: minus H h_n^2 [ (1/12) d_n^2 u_n - alpha (Lap u).n + alpha d_n (div_t u_t) ]),
  * the eps^(d+2) coefficient,
  * with noslip and NMAX >= d+3: the eps^(d+3) coefficient minus
    H h_n^2 [ -(h_n^2/144) d_n^4 u_n + (1-12 alpha)/72 sum_i h_i^2 d_i^2 d_n^2 u_n - alpha/(12 nu) sum_i h_i^2 d_i^2 f_n ],
and, for a node on one wall with unequal widths h^-, h^+ (d = 2), the eps^3 coefficient minus
  (h^- + h^+)/2 h_n^2 [ ... ] + (1/24) h_n ((h^+)^2 - (h^-)^2) d_1^2 u_1 and the eps^4 coefficient.

usage: python symbolic.py d NMAX [conv] [noslip] [sym] [gd] [walls=1|2|3]
  examples (seconds):  2 5 conv noslip sym     2 4 conv     2 4 conv sym gd     2 5 conv noslip walls=2
  three dimensions (minutes):  3 5 sym     3 5 noslip walls=2     3 6 noslip walls=3
"""
import itertools
import sys

import sympy as sp

d = int(sys.argv[1])
NMAX = int(sys.argv[2])
opts = sys.argv[3:]
conv, noslip, sym, gd = ("conv" in opts), ("noslip" in opts), ("sym" in opts), ("gd" in opts)
walls = int(next((o.split("=")[1] for o in opts if o.startswith("walls=")), 1))
assert 1 <= walls <= d
eps, nu, alpha = sp.symbols("epsilon nu alpha", positive=True)
X = sp.symbols("x1:%d" % (d + 1))
hn = sp.Symbol("h_n", positive=True)
wall_axes = [d - 1] + list(range(walls - 1))          # x_d and, for edges/corners, x_1, x_2
if sym:
    hm = hp = [sp.Symbol("h_%d" % (i + 1), positive=True) for i in range(d - 1)]
else:
    hm = [sp.Symbol("hm_%d" % (i + 1), positive=True) for i in range(d - 1)]
    hp = [sp.Symbol("hp_%d" % (i + 1), positive=True) for i in range(d - 1)]

# Degrees needed for the terms up to eps^NMAX: a monomial of degree k in u enters the Galerkin part at eps^(d+k-1),
# a monomial of degree k in p the PSPG part at eps^(d+k); higher degrees only change higher powers of eps.
DU, DP = NMAX - d + 1, NMAX - d


def generic(deg, name):
    mons = [m for m in itertools.product(range(deg + 1), repeat=d) if 1 <= sum(m) <= deg]
    cs = {m: sp.Symbol("%s_%s" % (name, "".join(map(str, m)))) for m in mons}
    return sum(c * sp.prod([X[i] ** m[i] for i in range(d)]) for m, c in cs.items()), list(cs.values())


if d == 2:
    psi, coef = generic(DU + 1, "a")
    u = [sp.diff(psi, X[1]), -sp.diff(psi, X[0])]
else:
    A, coef = [], []
    for k in range(3):
        a, c = generic(DU + 1, "A%d" % k)
        A.append(a)
        coef += c
    u = [sp.diff(A[2], X[1]) - sp.diff(A[1], X[2]), sp.diff(A[0], X[2]) - sp.diff(A[2], X[0]),
         sp.diff(A[1], X[0]) - sp.diff(A[0], X[1])]
p, _ = generic(DP, "b")
u = [sp.expand(c) for c in u]
if noslip:                                             # u = 0 on every wall plane through the node
    eqs = []
    for ax in wall_axes:
        for c in u:
            eqs += sp.Poly(c.subs(X[ax], 0), *X).coeffs()
    sol = sp.solve(eqs, coef, dict=True)[0]
    u = [sp.expand(c.subs(sol)) for c in u]
assert sp.expand(sum(sp.diff(u[i], X[i]) for i in range(d))) == 0
lap = [sum(sp.diff(c, x, 2) for x in X) for c in u]
f = [sp.expand((sum(sp.diff(u[i], X[j]) * u[j] for j in range(d)) if conv else 0) + sp.diff(p, X[i]) - nu * lap[i])
     for i in range(d)]
tau = alpha * (eps * hn) ** 2 / nu

xi = sp.symbols("xi1:%d" % (d + 1))
verts = list(itertools.product((0, 1), repeat=d))
side_choices = [((1,) if i in wall_axes else (-1, 1)) for i in range(d - 1)]
rho = 0
for sides in itertools.product(*side_choices):
    lo, L, qf = [], [], []
    for i, s in enumerate(sides):
        w = eps * (hp[i] if s > 0 else hm[i])
        lo.append(0 if s > 0 else -w)
        L.append(w)
        qf.append(1 - xi[i] if s > 0 else xi[i])           # one-dimensional hat of the node in reference coordinates
    lo.append(0)
    L.append(eps * hn)
    qf.append(1 - xi[d - 1])
    sub = {X[i]: lo[i] + L[i] * xi[i] for i in range(d)}

    def interp(g):
        out = 0
        for v in verts:
            out += g.subs({X[i]: lo[i] + L[i] * v[i] for i in range(d)}) * \
                sp.prod([xi[i] if v[i] else 1 - xi[i] for i in range(d)])
        return sp.expand(out)

    def grad(g):
        return [sp.diff(g, xi[i]) / L[i] for i in range(d)]

    Iu = [interp(c) for c in u]
    Ip = interp(p)
    q0 = sp.prod(qf)
    gq = grad(q0)
    gIu = [grad(c) for c in Iu]
    div = sum(gIu[i][i] for i in range(d))
    gIp = grad(Ip)
    gdiv = grad(div) if gd else None
    res = []
    for i in range(d):
        r = gIp[i] - f[i].subs(sub)
        if conv:
            r += sum(gIu[i][j] * Iu[j] for j in range(d))
        if gd:
            r -= nu * gdiv[i]
        res.append(r)
    poly = sp.Poly(sp.expand(q0 * div + tau * sum(gq[i] * res[i] for i in range(d))), *xi)
    rho += sum(c * sp.prod([sp.Rational(1, m + 1) for m in mon]) for mon, c in poly.terms()) * sp.prod(L)

coeffs = {k[0]: sp.factor(sp.expand(c)) for k, c in sp.Poly(sp.expand(rho), eps).terms()}
for k in sorted(coeffs):
    if k <= NMAX:
        print("eps^%d:" % k, coeffs[k])
at0 = {x: 0 for x in X}


def D(g, *v):
    return sp.diff(g, *v).subs(at0)


un = u[d - 1]
if walls == 1 and sym:
    H = sp.prod(hp)
    lead = H * hn ** 2 * (D(un, X[d - 1], 2) / 12 - alpha * lap[d - 1].subs(at0))
    if gd:
        lead += H * hn ** 2 * alpha * sum(D(u[i], X[i], X[d - 1]) for i in range(d - 1))
    print("CHECK eps^(d+1) minus leading term:", sp.simplify(coeffs.get(d + 1, 0) - lead))
    print("CHECK eps^(d+2) coefficient:", sp.simplify(coeffs.get(d + 2, 0)))
    if noslip and not gd and NMAX >= d + 3:
        nxt = H * hn ** 2 * (-hn ** 2 / 144 * D(un, X[d - 1], 4)
                             + (1 - 12 * alpha) / 72 * sum(hp[i] ** 2 * D(un, X[i], X[i], X[d - 1], X[d - 1])
                                                           for i in range(d - 1))
                             - alpha / (12 * nu) * sum(hp[i] ** 2 * D(f[d - 1], X[i], X[i]) for i in range(d - 1)))
        print("CHECK eps^(d+3) minus next-term formula:", sp.simplify(sp.expand(coeffs.get(d + 3, 0) - nxt)))
if walls == 1 and not sym and d == 2:
    lead = (hm[0] + hp[0]) / 2 * hn ** 2 * (D(un, X[1], 2) / 12 - alpha * lap[1].subs(at0))
    extra = sp.Rational(1, 24) * hn * (hp[0] ** 2 - hm[0] ** 2) * D(u[0], X[0], 2)
    print("CHECK eps^3 minus [leading term with H = (h^- + h^+)/2 + unequal-width term]:",
          sp.simplify(coeffs.get(3, 0) - lead - extra))
