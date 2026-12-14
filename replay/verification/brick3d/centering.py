"""One centered correction around the frozen, continuously calibrated pair."""
import argparse, json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import numpy as np
from experiment import attempt, predict, save
from solver import System

CASES = [((f,m,k,nu),grid) for f,(m,k,nu),grid in product(
    ["S","P"],[(.9,1.375,.045),(1.4,2.125,.055)],[(5,5,5),(8,4,4),(4,4,8)])]

def center(m,calibrated):
    c = calibrated[0]
    assert np.isclose(calibrated[1],1/128,atol=1.e-16,rtol=0.)
    baseline = np.tile([c,1/128],(len(m),1))
    v = np.log(m[:,0])
    d = v-v.mean()
    b = min(1.,np.log(4/c)/d.max()) if d.max()>0 else 1.
    if d.min()<0:
        b = min(b,np.log(128*c)/(-d.min()))
    def field(alpha):
        f = baseline.copy()
        f[:,0] *= np.exp(alpha*b*d)
        return f
    assert np.array_equal(field(0.),baseline)
    f = field(1.)
    assert f.min()>=1/128-1.e-15 and f.max()<=4+1.e-14
    err = np.log(f[:,0]).mean()-np.log(c)
    assert abs(err)<1.e-14
    return baseline,f,b,err

def run(job):
    mode,i,model,calibrated = job
    flow,grid = CASES[i]
    if mode=="fine":
        grid = tuple(2*n for n in grid)
    sys = System(flow,grid,6,10,tol=1.e-13) if mode=="gauss" else System(flow,grid)
    ones = np.ones((sys.ne,2))
    fields = dict(SH=ones,optimized=ones*[calibrated[0],1/128])
    rec = dict(index=i,case=[flow,grid],mode=mode,arms={})
    states = {}
    for arm in ["SH","optimized","learned","centered","permuted"]:
        if arm not in fields:
            rec["arms"][arm] = dict(failure="missing SH predictor")
            continue
        m = fields[arm]
        z,res = attempt(sys,m)
        rec["arms"][arm] = res
        if z is None:
            continue
        states[arm+"_z"] = z
        states[arm+"_m"] = m
        if arm=="SH":
            f = predict(model,sys.design(z))
            baseline,c,b,err = center(f,calibrated)
            assert np.array_equal(baseline,fields["optimized"])
            perm = np.random.default_rng(98300+i).permutation(c,axis=0)
            assert np.array_equal(np.sort(perm[:,0]),np.sort(c[:,0]))
            fields.update(learned=f,centered=c,permuted=perm)
            rec.update(b=b,log_mean_error=err,minimum=c[:,0].min(),maximum=c[:,0].max())
    return rec,states

def main(source,followup,out,workers):
    out.mkdir(exist_ok=False,parents=True)
    model = json.loads((source/"model.json").read_text())
    opt = json.loads((followup/"optimization.json").read_text())
    for mode in ["base","gauss","fine"]:
        with ProcessPoolExecutor(workers) as pool:
            jobs = [(mode,i,model,opt["selected"]) for i in range(len(CASES))]
            records,states = [],{}
            for rec,fields in pool.map(run,jobs):
                records.append(rec)
                i = rec["index"]
                states.update({f"{i}_"+k:v for k,v in fields.items()})
                print(mode,i,len(fields)//2,flush=True)
            save(out/(mode+".json"),records)
            np.savez_compressed(out/(mode+".npz"),**states)

if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("followup",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--workers",type=int,default=2)
    a = p.parse_args()
    main(a.source,a.followup,a.out,a.workers)
