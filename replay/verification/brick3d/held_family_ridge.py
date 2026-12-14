"""Post hoc refit of the pressure ridge on the held-family folds of the teacher pilot (supplement, held-family
regression): for each withheld family and each ridge penalty, the weighted mean squared error of the predicted log
multiplier of the training mean (constant) and of the ridge, on the withheld and on the training families.

  python3 held_family_ridge.py [DATA] > results/held_family_ridge.json

DATA is the directory with qualified_teachers.npz (default: ../similarity/release). The design of the folds
(weights, standardization, clipping of the inputs) is gpu_pilot.design; the ridge has an unpenalized intercept and
its output is clipped to [log 0.004, log 30], as the pressure ridge.
"""
import json
import sys
from pathlib import Path
import numpy as np
import gpu_pilot as gp

HERE = Path(__file__).resolve().parent
data = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "similarity" / "release"
out = []
for i in range(4):
    z, y, w, t, name = gp.design(data, i)
    b = w @ y
    for lam in (1e-3, 1e-1, 1.0, 10.0):
        Xc = z - w @ z
        yc = y - b
        A = (Xc * w[:, None]).T @ Xc + lam * np.eye(z.shape[1])
        s = np.linalg.solve(A, (Xc * w[:, None]).T @ yc)
        icpt = b - (w @ z) @ s
        pred = np.clip(z @ s + icpt, np.log(0.004), np.log(30))
        out.append(dict(family=name, lam=lam, const_held=float(t @ ((y - b) ** 2)),
                        ridge_held=float(t @ ((pred - y) ** 2)), ridge_train=float(w @ ((pred - y) ** 2)),
                        const_train=float(w @ ((y - b) ** 2))))
print(json.dumps(out, indent=1))
