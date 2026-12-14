"""Time of one sparse factorisation of the Newton matrix of a three-dimensional case in nested-dissection order
and, up to n = 16, with the default ordering of the solver.
  python3 time_factorisation_3d.py N NU [NU ...]      (third deviation of PROTOCOL.md; outputs of 13 December 2026 in
  results/x1/factorisation_times_3d.log)"""
import os, sys, time
os.environ["OPENBLAS_NUM_THREADS"] = "1"; os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.sparse.linalg import splu
from fem import Problem
from run_x1 import make_flow
from run_x7 import nd_permutation, ND_PIVOT
from study import law
n = int(sys.argv[1]); nus = [float(x) for x in sys.argv[2:]]
for nu in nus:
    flow = make_flow(("brick", "S", 1.1, 1.75), nu)
    for label in ("SH", "coth"):
        prob = Problem(flow, nu, (n, n, n), law=law(label, 3), error_order=6)
        z = prob.z0.copy()
        m = np.ones((prob.ne, 2))
        _, J, M, C = prob.assemble(z, m)
        J = J.tocsc()
        perm = nd_permutation(prob); Jp = J[perm][:, perm].tocsc()
        out = []
        for th in ND_PIVOT[:1]:
            t = time.time(); lu = splu(Jp, permc_spec="NATURAL", diag_pivot_thresh=th); tn = time.time() - t
            out.append((th, tn, lu.L.nnz + lu.U.nnz)); del lu
        print(f"3D n {n} nu {nu} law {label}: " + " | ".join(f"ND thresh {th}: {tn:.1f} s nnz {nz/1e6:.1f}M" for th, tn, nz in out), flush=True)
        if n <= 16:
            t = time.time(); lu = splu(J); td = time.time() - t; nd0 = lu.L.nnz + lu.U.nnz; del lu
            print(f"      default {td:.1f} s nnz {nd0/1e6:.1f}M", flush=True)
