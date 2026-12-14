"""Time of one sparse factorisation of the Newton matrix of a two-dimensional case with the default ordering of
the solver and in nested-dissection order (run_x7.nd_permutation), for several uniform pairs.
  python3 time_factorisation_2d.py N NU [NU ...]      (third deviation of PROTOCOL.md; output of 13 December 2026 in
  results/x1/factorisation_times_2d_n128.log)"""
import os, sys, time
os.environ["OPENBLAS_NUM_THREADS"] = "1"; os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.sparse.linalg import splu
from fem import Problem
from run_x1 import make_flow
from run_x7 import nd_permutation, ND_PIVOT
print("ND_PIVOT", ND_PIVOT, flush=True)
n = int(sys.argv[1]); nus = [float(x) for x in sys.argv[2:]]
for nu in nus:
    flow = make_flow(("planar", "S", 1.1, 1.75), nu)
    prob = Problem(flow, nu, (n, n), error_order=6)
    z = prob.z0.copy()
    for cm, cc in ((1., 1.), (1/3, 1/128), (1/128, 1/128), (4., 4.), (1/128, 4.)):
        m = np.tile([cm, cc], (prob.ne, 1))
        _, J, M, C = prob.assemble(z, m)
        J = J.tocsc()
        t = time.time(); lu = splu(J); td = time.time() - t; nd0 = lu.L.nnz + lu.U.nnz; del lu
        perm = nd_permutation(prob); Jp = J[perm][:, perm].tocsc()
        out = []
        for th in ND_PIVOT[:2]:
            t = time.time(); lu = splu(Jp, permc_spec="NATURAL", diag_pivot_thresh=th); tn = time.time() - t
            out.append((th, tn, lu.L.nnz + lu.U.nnz)); del lu
        print(f"nu {nu} pair ({cm:.4g},{cc:.4g}): default {td:.2f} s nnz {nd0/1e6:.1f}M | " +
              " | ".join(f"ND thresh {th}: {tn:.2f} s nnz {nz/1e6:.1f}M" for th, tn, nz in out), flush=True)
