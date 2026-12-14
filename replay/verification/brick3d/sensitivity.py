"""Additional checks defined in SENSITIVITY.md. No changes to the fit."""
import argparse, json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.optimize import minimize
from experiment import VAL, TEST, ARMS, BOUNDS, attempt, predict, save
from solver import System

def objective(job):
    item,logm = job
    sys = System(*item)
    m = np.tile(np.exp(logm),(sys.ne,1))
    z,r = attempt(sys,m)
    if z is None:
        raise ArithmeticError(r)
    return r,sys.gradient(z,m).sum(0)

def optimize(model,workers):
    traces = []
    with ProcessPoolExecutor(min(4,workers)) as pool:
        for start in [np.log(model["selected"]),np.array(model["intercept"])]:
            hist = []
            def fun(logm):
                vals = list(pool.map(objective,[(case,logm) for case in VAL]))
                F = np.mean([r["F"] for r,g in vals])
                grad = np.mean([g for r,g in vals],0)
                hist.append(dict(pair=np.exp(logm).tolist(),mean=F,gradient=grad.tolist(),
                                 scores=[r for r,g in vals]))
                return F,grad
            r = minimize(fun,start,method="L-BFGS-B",jac=True,
                         bounds=[tuple(BOUNDS)]*2,options=dict(ftol=1.e-12,gtol=1.e-7,maxiter=40))
            traces.append(dict(trace=hist,success=bool(r.success),message=str(r.message),
                               mean=r.fun,pair=np.exp(r.x).tolist()))
    return dict(traces=traces,selected=min((r["mean"],r["pair"]) for r in traces if r["success"])[1])

def run(job):
    mode,i,model,optimized = job
    flow,grid = TEST[i]
    if mode=="fine":
        grid = tuple(2*n for n in grid)
    sys = System(flow,grid,6,10,tol=1.e-13) if mode=="gauss" else System(flow,grid)
    ones = np.ones((sys.ne,2))
    fields = dict(SH=ones,directional=ones,grid=model["selected"]*ones,
                  constant=np.exp(model["intercept"])*ones,optimized=optimized*ones)
    rec = dict(index=i,case=[flow,grid],mode=mode,arms={})
    states = {}
    for arm in (["optimized"] if mode=="extra" else ARMS+["optimized"]):
        if arm not in fields:
            rec["arms"][arm] = dict(failure="missing SH predictor")
            continue
        m = fields[arm]
        z,res = attempt(sys,m,arm=="directional")
        rec["arms"][arm] = res
        if z is None:
            continue
        states[arm+"_z"] = z
        states[arm+"_m"] = m
        if arm=="SH":
            f = predict(model,sys.design(z))
            fields.update(learned=f,uniform=np.exp(np.log(f).mean(0))*ones,
                          permuted=np.random.default_rng(91200+i).permutation(f,axis=0))
    return rec,states

def main(source,out,workers):
    out.mkdir(exist_ok=False,parents=True)
    model = json.loads((source/"model.json").read_text())
    opt = optimize(model,workers)
    save(out/"optimization.json",opt)
    print("validation opt",opt["selected"],flush=True)
    for mode in ["extra","gauss","fine"]:
        with ProcessPoolExecutor(workers) as pool:
            jobs = [(mode,i,model,opt["selected"]) for i in range(len(TEST))]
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
    p.add_argument("out",type=Path)
    p.add_argument("--workers",type=int,default=2)
    a = p.parse_args()
    main(a.source,a.out,a.workers)
