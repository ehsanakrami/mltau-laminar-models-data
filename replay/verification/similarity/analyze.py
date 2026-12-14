"""Audit every denominator and regenerate the summary from the two solve rosters."""
import json
import numpy as np
from fit import ROOT
from experiment import ARMS, SCALES
from itertools import product

def analyze(path=ROOT):
    raw,high = [json.loads((path/file).read_text()) for file in ('results.json','higher.json')]
    def extract(rows,order):
        assert len(rows)==24
        out=[]
        for r,case in zip(rows,product([(12,8),(8,12)],[1.25,2.75],[.032,.064],SCALES)):
            assert ((r['nx'],r['ny']),r['k'],r['nu'],(r['U'],r['L']))==case
            assert r['order']==order and set(r['arms'])==set(ARMS)
            out.append([[r['arms'][a][f] for f in ('velocity_L2','p_L2','div_L2','residual','gm')] for a in ARMS])
        v=np.asarray(out).reshape(8,3,5,5)
        assert np.isfinite(v).all() and (v[:,:,:,:3]>0).all() and v[:,:,:,3].max()<1e-10
        return v
    x,h=extract(raw,8),extract(high,12)
    err=x[:,:,:,:3]
    change=err/err[:,:1]
    eps=abs(change[:,:,[0,1,4]]-1).max()
    assert eps<1e-7
    def gm(a): return np.exp(np.mean(np.log(a),axis=0)).tolist()
    score=dict(n=len(raw)*5,peak_residual=max(x[:,:,:,3].max(),h[:,:,:,3].max()),
               higher_relative_drift=abs(err/h[:,:,:,:3]-1).max(),
               control_relative_drift=eps,scales=[])
    for i,scale in enumerate(SCALES):
        group=dict(U=scale[0],L=scale[1])
        for j,name in enumerate(ARMS):
            a=err[:,i,j]
            joint=(a/err[:,i,0])
            group[name]=dict(vs_constant=gm(a/err[:,i,1]),versus_base=gm(change[:,i,j]),
                             min_change=change[:,i,j].min(0).tolist(),max_change=change[:,i,j].max(0).tolist(),
                             strict=int(((joint[:,0]<1)&(joint[:,1]<1)&(joint[:,2]<=1.2)).sum()))
        group['ridge_vs_uniform']=gm(err[:,i,2]/err[:,i,3])
        score['scales'].append(group)
    return score

if __name__=='__main__':
    print(json.dumps(analyze(),indent=2,allow_nan=False))
