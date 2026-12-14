"""Minimal demonstration: rules.Trainer returns a zero gradient for a channel whose intercept sits exactly
on a multiplier bound with zero slopes (strict inequality in the 'inside' mask)."""
import sys, time
sys.path.insert(0, "verification/headroom")
import numpy as np
from fem import Problem
from flows import planar
from study import BOUNDS, cell_features, evaluate
from rules import Trainer, standardise, design
t = time.time(); fl = planar("S", .75, 1., .04); print("flow build s", round(time.time() - t, 2))
prob = Problem(fl, .04, (8, 8))
z, rec = evaluate(prob, np.ones((prob.ne, 2)))
X = cell_features(prob, z)
A = design(X, standardise([X]))
tr = Trainer({"c": lambda: (prob, A)})
for eps in (0., 1e-9):
    theta = np.zeros((23, 2)); theta[0] = [np.log(.6), BOUNDS[0] + eps]
    F, G = tr(theta)
    print(f"intercept offset {eps:g}: F={F:.6f}, |grad continuity column|={np.abs(G[:, 1]).max():.3e}, |grad momentum|={np.abs(G[:, 0]).max():.3e}")
