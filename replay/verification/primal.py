"""Bracket the common radius for one fixed encoded load by exact integer comparisons."""
import argparse
import json
from pathlib import Path
import sys
from fractions import Fraction
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from verify_rank_one_exact import DATA, SCALE, certify, load_matrices, matvec, to_int

LOWER,UPPER = '1.0185603758731','1.0185603758732'

def propose(A,d,b,y):
    # Floating point only proposes a feasible vector. Certification is separate.
    from scipy.optimize import brentq
    u,s,vt = np.linalg.svd(A,full_matrices=False)
    alpha = u.T@d
    def trial(t):
        return vt.T@(-s*alpha/(s**2+t))
    def diff(t):
        q = trial(t)
        return np.linalg.norm(q)/np.linalg.norm(b)-np.linalg.norm(d+A@q)/np.linalg.norm(y)
    return trial(brentq(diff,0.,100.,xtol=1e-18))

def verify(path,search=False):
    record = json.loads((DATA/'rank_one_certificate.json').read_text())
    sha,E,A,B = load_matrices(path)
    if sha not in (record['public_matrices_sha256'],record['matrices_sha256']):
        raise ValueError('Matrix digest not recognized')
    y,z = (np.array(record[k],dtype=np.float64) for k in ('y','z'))
    ok,lo = certify(E,A,B,z,y)
    if not ok or lo<=Fraction(LOWER):
        raise ArithmeticError('Lower comparison failed')
    trial = propose(A,E@y,B@y,y) if search else np.array(json.loads((ROOT/'verification/primal_vector.json').read_text()),dtype=np.float64)
    if trial.shape!=(len(z),) or not np.isfinite(trial).all():
        raise ValueError('Bad candidate')
    v,yi = to_int(trial),to_int(y)
    by = matvec(to_int(B),yi)
    error = [x+t for x,t in zip(matvec(to_int(E),yi),matvec(to_int(A),v))]
    def square(x):
        return sum(t*t for t in x)
    r = Fraction(UPPER)
    # All entries use the same integer denominator SCALE. Each
    # matrix-vector product therefore has denominator SCALE squared.
    if not (square(v)*SCALE**2 < r*r*square(by)
            and square(error) < r*r*SCALE**2*square(yi)):
        raise ArithmeticError('Upper comparison failed')
    if search:
        return trial.tolist()
    return dict(matrix_sha256=sha,load='fixed rank-one y',strict_lower=LOWER,strict_upper=UPPER,
                width=str(Fraction(UPPER)-Fraction(LOWER)),dimension=len(v))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('matrices',type=Path)
    p.add_argument('--search',action='store_true',help='emit a newly computed and verified candidate')
    a=p.parse_args()
    print(json.dumps(verify(a.matrices,a.search),indent=2,allow_nan=False))
