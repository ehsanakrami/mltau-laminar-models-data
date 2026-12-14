import sys; sys.path.insert(0, "verification/headroom")
import time, resource, sys
import numpy as np
from fem import Problem
from flows import planar, brick
from study import _fg, evaluate, WEIGHTS
def t_case(prob, reps=4):
    m = np.tile([.6, 1/128], (prob.ne, 1))
    t = time.process_time(); z, r = evaluate(prob, np.ones((prob.ne, 2))); t_sh = time.process_time() - t
    st = {"z": z}; rng = np.random.default_rng(0)
    t = time.process_time()
    for i in range(reps):
        _fg(prob, m * np.exp(.05 * rng.standard_normal(m.shape)), WEIGHTS, st)
    return t_sh, (time.process_time() - t) / reps
for n in (12, 16, 24, 32, 48):
    p = Problem(planar("S", 1.25, 1.5, .02), .02, (n, n)); print("2d", n, *("%.3f" % x for x in t_case(p)), flush=True)
p = Problem(planar("S", 1.1, 1.75, .05), .05, (128, 8)); print("2d", (128, 8), *("%.3f" % x for x in t_case(p)), flush=True)
for g in ((4, 4, 4), (6, 4, 4), (5, 5, 5), (10, 10, 10), (16, 8, 8)):
    p = Problem(brick("S", 1.1, 1.75, .06), .06, g); print("3d", g, *("%.3f" % x for x in t_case(p, 2)), flush=True)
print("maxrss MB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
