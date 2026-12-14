"""Symbolic check of every limit printed in the parameter-law table and in Section 2.

Laws as implemented in the open solver (verification/headroom/fem.py, study.law), with the optional
temporal term (2/dt)^2 of the production solver added inside the root of tau_M:

  s = sum_i u_i^2 g_i,  q = mean_i g_i^2,  gbar = mean_i g_i,  g_i = h^-2 (scalar) or h_i^-2 (directional)
  'alg'  tau_M = [ (2/dt)^2 + 4 s + kv (4 nu)^2 q ]^(-1/2),  kv = 1 (SH), 9 (ST), 36 d (metric)
  'inv'  tau_C = kc / (gbar tau_M),                          kc = 1 (SH), 1/4 (ST), 1/(4 d) (metric)
  'coth' tau_M = [ (2/dt)^2 + (2 sqrt(s)/xi(P))^2 ]^(-1/2),  P = sqrt(s/q)/(2 nu)   (steady: xi/(2 sqrt s))
         tau_C = sqrt(s/q) xi(P)
Also checks the metric law against the matrix form [u.G u + 36 nu^2 G:G]^(-1/2), 1/(tau_M tr G), G = diag(4/h_i^2).
Run: python3 verify_limits.py  (prints every check; exits non-zero on failure)
"""
import sys
import sympy as sp

nu, U, h, dt, a, hn = sp.symbols("nu U h Delta_t a h_n", positive=True)
P = sp.Symbol("P", positive=True)
xi = sp.cosh(P) / sp.sinh(P) - 1 / P   # coth P - 1/P (sympy limits fail on sp.coth near 0)
fails = []


def check(name, expr, target):
    ok = sp.simplify(expr - target) == 0
    print(f"{'OK ' if ok else 'FAIL'} {name}: {sp.simplify(expr)}  (expected {target})")
    if not ok:
        fails.append(name)


def law(kind, d, hs, u, time=False):
    """tau_M, tau_C for cell lengths hs (tuple, len d) and velocity vector u; directional or scalar length."""
    name, directional = kind
    hsc = sp.prod(hs) ** sp.Rational(1, d)
    g = [hi ** -2 for hi in hs] if directional else [hsc ** -2] * d
    s = sum(ui ** 2 * gi for ui, gi in zip(u, g))
    q = sum(gi ** 2 for gi in g) / d
    gbar = sum(g) / d
    tt = (2 / dt) ** 2 if time else 0
    if name in ("SH", "ST", "metric"):
        kv = {"SH": 1, "ST": 9, "metric": 36 * d}[name]
        kc = {"SH": 1, "ST": sp.Rational(1, 4), "metric": sp.Rational(1, 4 * d)}[name]
        tm = 1 / sp.sqrt(tt + 4 * s + kv * (4 * nu) ** 2 * q)
        tc = kc / (gbar * tm)
        return tm, tc, None
    Pc = sp.sqrt(s / q) / (2 * nu)
    if time:
        tm = 1 / sp.sqrt(tt + (2 * sp.sqrt(s) / xi.subs(P, Pc)) ** 2)
    else:
        tm = xi.subs(P, Pc) / (2 * sp.sqrt(s))
    tc = sp.sqrt(s / q) * xi.subs(P, Pc)
    return tm, tc, Pc


def lim0(e):            # diffusive limit U -> 0 (leading term)
    return sp.limit(e, U, 0)


def leadU(e, power):    # leading coefficient of U^power as U -> 0
    return sp.limit(e / U ** power, U, 0)


def limInf(e):          # advective limit: leading behaviour as U -> oo
    return sp.limit(e, U, sp.oo)


for d in (2, 3):
    print(f"\n=== d = {d}, cubic cells h_i = h, flow along x_1 and along the diagonal ===")
    hs = (h,) * d
    for udir in ("axis", "diag"):
        u = [U] + [0] * (d - 1) if udir == "axis" else [U / sp.sqrt(d)] * d
        tag = f"d={d},{udir}"
        # SH
        tm, tc, _ = law(("SH", False), d, hs, u)
        check(f"SH tauM diff {tag}", lim0(tm), h ** 2 / (4 * nu))
        check(f"SH tauM adv {tag}", limInf(tm * U), h / 2)
        check(f"SH tauC diff {tag}", lim0(tc), 4 * nu)
        check(f"SH tauC adv {tag}", limInf(tc / U), 2 * h)
        check(f"SH alpha {tag}", lim0(tm) * nu / h ** 2, sp.Rational(1, 4))
        # ST
        tm, tc, _ = law(("ST", False), d, hs, u)
        check(f"ST tauM diff {tag}", lim0(tm), h ** 2 / (12 * nu))
        check(f"ST tauM adv {tag}", limInf(tm * U), h / 2)
        check(f"ST tauC diff {tag}", lim0(tc), 3 * nu)
        check(f"ST tauC adv {tag}", limInf(tc / U), h / 2)
        check(f"ST alpha {tag}", lim0(tm) * nu / h ** 2, sp.Rational(1, 12))
        # metric (directional lengths; on cubic cells identical to scalar)
        tm, tc, _ = law(("metric", True), d, hs, u)
        check(f"metric tauM diff {tag}", lim0(tm), h ** 2 / (24 * sp.sqrt(d) * nu))
        check(f"metric tauM adv {tag}", limInf(tm * U), h / 2)
        check(f"metric tauC diff {tag}", lim0(tc), 6 * nu / sp.sqrt(d))
        check(f"metric tauC adv {tag}", limInf(tc / U), h / (2 * d))
        check(f"metric alpha {tag}", lim0(tm) * nu / h ** 2, 1 / (24 * sp.sqrt(d)))
        check(f"metric tauC = h^2/(4d tauM) {tag}", sp.simplify(tc * tm), h ** 2 / (4 * d))
        # matrix form of the metric law
        G = sp.diag(*[4 / hi ** 2 for hi in hs])
        uv = sp.Matrix(u)
        GG = sum(G[i, i] ** 2 for i in range(d))
        tmG = 1 / sp.sqrt((uv.T * G * uv)[0] + 36 * nu ** 2 * GG)
        check(f"metric matrix form tauM {tag}", sp.simplify(tmG - tm), 0)
        check(f"metric matrix form tauC {tag}", sp.simplify(1 / (tmG * G.trace()) - tc), 0)
        # SH / metric diffusive ratio
        tmSH = law(("SH", False), d, hs, u)[0]
        check(f"SH/metric tauM diff ratio {tag}", lim0(tmSH) / lim0(tm), 6 * sp.sqrt(d))
        # coth (scalar and directional coincide on cubic cells)
        for dirn in (False, True):
            tm, tc, Pc = law(("coth", dirn), d, hs, u)
            lab = f"coth{'-dir' if dirn else ''} {tag}"
            check(f"{lab} P", Pc, U * h / (2 * nu))
            check(f"{lab} tauM diff", lim0(tm), h ** 2 / (12 * nu))
            check(f"{lab} tauM adv", limInf(tm * U), h / 2)
            check(f"{lab} tauC diff ~ U^2", leadU(tc, 2), h ** 2 / (6 * nu))
            check(f"{lab} tauC adv", limInf(tc / U), h)
            check(f"{lab} alpha", lim0(tm) * nu / h ** 2, sp.Rational(1, 12))
            check(f"{lab} tauM = h xi/(2U)", sp.simplify(tm - h * xi.subs(P, U * h / (2 * nu)) / (2 * U)), 0)
            check(f"{lab} tauC = U h xi", sp.simplify(tc - U * h * xi.subs(P, U * h / (2 * nu))), 0)
        # temporal limits (dt -> 0) with the (2/dt)^2 term
        for nm, target_c in (("SH", 2 * h ** 2 / dt), ("ST", h ** 2 / (2 * dt)),
                             ("metric", h ** 2 / (2 * d * dt))):
            tm, tc, _ = law((nm, nm == "metric"), d, hs, u, time=True)
            check(f"{nm} tauM temporal {tag}", sp.limit(tm / dt, dt, 0), sp.Rational(1, 2))
            check(f"{nm} tauC temporal {tag}", sp.limit(tc * dt, dt, 0), target_c * dt)
        tm, tc, _ = law(("coth", False), d, hs, u, time=True)
        check(f"coth tauM temporal {tag}", sp.limit(tm / dt, dt, 0), sp.Rational(1, 2))
        check(f"coth tauC independent of dt {tag}", sp.diff(tc, dt), 0)

    print(f"\n=== d = {d}, wall layer: normal spacing h_n, d-1 tangential spacings h_t = a h_n, U -> 0 ===")
    hs = (a * hn,) * (d - 1) + (hn,)
    u = [U] + [0] * (d - 1)
    expo = sp.Rational(2 * (d - 1), d)
    for nm, dirn, target in (("SH", False, a ** expo / 4), ("ST", False, a ** expo / 12),
                             ("coth", False, a ** expo / 12),
                             ("metric", True, 1 / (24 * sp.sqrt(1 + (d - 1) * a ** -4))),
                             ("coth", True, sp.sqrt(d) / (12 * sp.sqrt(1 + (d - 1) * a ** -4)))):
        tm = law((nm, dirn), d, hs, u)[0]
        al = sp.simplify(lim0(tm) * nu / hn ** 2)
        check(f"alpha {nm}{'-dir' if dirn and nm == 'coth' else ''} stretched d={d}", al, target)
        if nm in ("metric",) or (nm == "coth" and dirn):
            print("     limit a -> oo:", sp.limit(al, a, sp.oo))
    check(f"metric alpha a->oo d={d}",
          sp.limit(1 / (24 * sp.sqrt(1 + (d - 1) * a ** -4)), a, sp.oo), sp.Rational(1, 24))
    check(f"coth-dir alpha a->oo d={d}",
          sp.limit(sp.sqrt(d) / (12 * sp.sqrt(1 + (d - 1) * a ** -4)), a, sp.oo), sp.sqrt(d) / 12)

print("\n=== 2D stretched, directional coth momentum parameter vs the DSAT momentum parameter ===")
hl, hs_ = sp.symbols("h_l h_s", positive=True)
for along in ("long", "short"):
    u = [U, 0] if along == "long" else [0, U]
    tm_c, tc_c, _ = law(("coth", True), 2, (hl, hs_), u)
    # DSAT: g_c = sqrt(u.G u), g_d = nu sqrt(G:G/2), P_g = g_c/g_d, tau_M = xi(P_g)/(g_d P_g) * ... steady:
    G = sp.diag(4 / hl ** 2, 4 / hs_ ** 2)
    uv = sp.Matrix(u)
    gc = sp.sqrt((uv.T * G * uv)[0])
    GG = G[0, 0] ** 2 + G[1, 1] ** 2
    gd = nu * sp.sqrt(GG / 2)
    Pg = gc / gd
    tm_dsat = xi.subs(P, Pg) / (gd * Pg)          # steady [ {g_d P_g / xi}^2 ]^(-1/2)
    hg = 2 * (2 / GG) ** sp.Rational(1, 4)
    tc_dsat = U * hg * xi.subs(P, Pg)
    check(f"coth-dir tauM == DSAT tauM (flow along {along} side)", sp.simplify(tm_c - tm_dsat), 0)
    diff = sp.simplify(tc_c - tc_dsat)
    print(f"     coth-dir tauC - DSAT tauC (flow along {along} side), numeric at h_l=4,h_s=1,U=1,nu=0.1:",
          sp.N(diff.subs({hl: 4, hs_: 1, U: 1, nu: sp.Rational(1, 10)})))

print("\n=== Time-step dependence of the SH wall coefficient at zero speed (cubic cell, h_n = h) ===")
alpha_dt = (1 / sp.sqrt((2 / dt) ** 2 + (4 * nu / h ** 2) ** 2)) * nu / h ** 2
check("SH alpha(dt -> oo)", sp.limit(alpha_dt, dt, sp.oo), sp.Rational(1, 4))
check("SH alpha(dt -> 0)", sp.limit(alpha_dt, dt, 0), 0)
sol = sp.solve(sp.Eq(alpha_dt, sp.Rational(1, 12)), dt)
print("     dt with alpha = 1/12:", sol)
check("SH alpha = 1/12 at dt = h^2/(4 sqrt 2 nu)", sp.simplify(alpha_dt.subs(dt, h ** 2 / (4 * sp.sqrt(2) * nu))), sp.Rational(1, 12))
dal = sp.simplify(sp.diff(alpha_dt, dt))
print("     d alpha/d dt =", dal, "(positive for dt > 0: alpha increases monotonically with dt)")
check("d alpha/d dt sign", sp.sign(dal.subs({h: 1, nu: 1, dt: sp.Rational(1, 7)})), 1)

print("\n=== SH continuity parameter versus Tezduyar-Osawa advective LSIC (h/2)|u| ===")
tm, tc, _ = law(("SH", False), 2, (h, h), [U, 0])
check("SH tauC adv / (U h/2)", limInf(tc / U) / (h / 2), 4)
tmc, tcc, _ = law(("coth", False), 2, (h, h), [U, 0])
check("SH/coth tauC adv", limInf(tc / U) / limInf(tcc / U), 2)
check("SH/coth tauM diff", lim0(tm) / lim0(tmc), 3)

print("\nFAILURES:", fails if fails else "none")
sys.exit(1 if fails else 0)
