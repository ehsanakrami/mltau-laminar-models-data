"""Post hoc refit: reconstruct the published ridge, then refit it on the sixteen dimensionless inputs."""
from collections import Counter
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent  # the similarity directory with release/
DATA = ROOT/'release'
KEEP = [1,2,3,4,10,12,13,14,15,16,17,18,20,21,22,23]

def fit():
    cases = [c for c in json.loads((DATA/'planned_cases.json').read_text()) if c['qualified_teacher']]
    assert len(cases)==45 and all(c['case']['split']=='train' for c in cases)
    counts = Counter(c['case']['family'] for c in cases)
    xs,ys,weights = [],[],[]
    with np.load(DATA/'qualified_teachers.npz') as data:
        for c in cases:
            key = 'case%03d_'%c['id']
            xs.append(data[key+'features'])
            ys.append(data[key+'teacher_log_field'])
            n = len(ys[-1])
            weights.extend([1/(len(counts)*counts[c['case']['family']]*n)]*n)
    X,y,w = np.arcsinh(np.vstack(xs)),np.concatenate(ys),np.asarray(weights)
    assert X.shape==(5424,24) and np.isclose(w.sum(),1)
    mean = w@X
    scale = np.maximum(1e-8,np.sqrt(w@(X-mean)**2))
    Z = np.clip((X-mean)/scale,-8,8)
    def model(cols):
        A = np.column_stack([Z[:,cols],np.ones(len(y))])
        M = A.T*w
        beta = np.linalg.solve(M@A + np.diag([.001]*len(cols)+[0]),M@y)
        return dict(kind='affine',parameters=[beta[:-1].tolist(),float(beta[-1])],
                    transform=dict(mean=mean[cols].tolist(),scale=scale[cols].tolist()),
                    feature_variant='continuous_metric24' if len(cols)==24 else 'similarity10')
    full = model(list(range(24)))
    published = json.loads((DATA/'selected_ridge.json').read_text())
    difference = max(abs(np.r_[*full['parameters']]-np.r_[*published['parameters']]))
    for key in ['mean','scale']:
        np.testing.assert_allclose(full['transform'][key],published['transform'][key],atol=1e-12,rtol=0)
    assert difference<1e-10, difference
    return dict(cases=dict(counts),cells=len(y),coefficient_max_difference=difference,
                constant=float(np.exp(w@y)),columns=KEEP,reduced=model(KEEP))

if __name__=='__main__':
    print(json.dumps(fit(),indent=2))
