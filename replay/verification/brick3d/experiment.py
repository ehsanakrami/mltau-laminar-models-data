"""One fixed fit, one finite-grid comparator and the complete 3D roster."""
import argparse, json, hashlib
from pathlib import Path
from itertools import product
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from solver import System
from checks import verify

base = Path(__file__).resolve().parent
TRAIN = [(("S",m,k,nu),grid) for (m,k),nu,grid in product(
    [(.75,1.),(1.25,2.),(1.75,1.5)],[.04,.08],[(4,4,4),(6,4,4)])]
VAL = [(("S",m,k,nu),grid) for (m,k,nu),grid in product(
    [(1.,1.5,.05),(1.5,1.25,.07)],[(5,5,4),(4,6,4)])]
TEST = [((f,m,k,nu),grid) for f,(m,k,nu),grid in product(
    ["S","P"],[(1.1,1.75,.06),(1.6,2.25,.035)],[(5,5,5),(8,4,4),(4,4,8)])]
PAIRS = list(product([1/128,1/64,1/16,1/4,1.,4.],repeat=2))
BOUNDS = np.log([1/128,4.])
ARMS = ["SH","directional","constant","grid","learned","uniform","permuted"]
assert len(set(q[0] for q in TRAIN+VAL+TEST))==12

def save(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")

def attempt(sys,m,directional=False,start=None):
    try:
        z,stats = sys.solve(m,directional,start)
        return z,dict(**stats,**sys.scores(z))
    except (RuntimeError,ArithmeticError) as err:
        return None,dict(failure=str(err))

def teach(item):
    sys = System(*item)
    ones = np.ones((sys.ne,2))
    sh,init = attempt(sys,ones)
    if sh is None:
        raise ArithmeticError(init)
    X = sys.design(sh)
    logm = np.log(.25*ones)
    z,score = attempt(sys,np.exp(logm))
    if z is None:
        raise ArithmeticError(score)
    hist = [dict(**score,accepted=True)]
    for it in range(6):
        g = sys.gradient(z,np.exp(logm))
        rms = np.sqrt((g*g).mean(0))
        direction = g/np.where(rms>0,rms,1.)
        for k in range(6):
            alpha = .8*2.**(-k)
            trial = np.clip(logm-alpha*direction,*BOUNDS)
            y,res = attempt(sys,np.exp(trial),start=z)
            accept = y is not None and bool(res["F"]<score["F"])
            hist.append(dict(**res,step=it+1,alpha=alpha,accepted=accept))
            if accept:
                logm,z,score = trial,y,res
                break
        else:
            break
    return dict(case=item,SH=init,history=hist),X,logm,z

def validate(arg):
    item,pair = arg
    sys = System(*item)
    z,res = attempt(sys,np.tile(pair,(sys.ne,1)))
    return dict(case=item,pair=pair,**res),z

def fit(X,y,w):
    mu,intercept = w@X,w@y
    scale = np.sqrt(w@((X-mu)**2)).clip(1.e-8)
    A = (X-mu)/scale
    H = A.T*w
    coef = np.linalg.solve(H@A+.01*np.eye(X.shape[1]),H@(y-intercept))
    return dict(mean=mu.tolist(),scale=scale.tolist(),intercept=intercept.tolist(),
                coef=coef.tolist(),train_cells=len(w))

def predict(model,X):
    A = (X-model["mean"])/model["scale"]
    return np.exp(np.clip(A@model["coef"]+model["intercept"],*BOUNDS))

def choose(rows):
    means = []
    for pair in PAIRS:
        group = [r for r in rows if tuple(r["pair"])==pair]
        assert len(group)==len(VAL)
        if all("F" in r for r in group):
            means.append((np.mean([r["F"] for r in group]),pair))
    return min(means)[1]

def pair_field(sys,model,z):
    return predict(model,sys.design(z))

def score(job):
    mode,i,item,model = job
    order,err,tol = dict(test=(4,8,1.e-11),ladder=(4,8,1.e-11),
                         refined=(5,10,1.e-13),tight=(4,8,1.e-13))[mode]
    sys = System(*item,order,err,tol=tol)
    rec = dict(index=i,case=item,mode=mode,arms={})
    states = {}
    ones = np.ones((sys.ne,2))
    fields = dict(SH=ones,directional=ones,constant=ones*np.exp(model["intercept"]),
                  grid=ones*model["selected"])
    for arm in (["SH","learned"] if mode=="ladder" else ARMS):
        if arm not in fields:
            rec["arms"][arm] = dict(failure="missing SH predictor")
            continue
        m = fields[arm]
        z,res = attempt(sys,m,arm=="directional")
        rec["arms"][arm] = res
        if z is None:
            continue
        if mode=="test" and i in (0,11):
            res["reintegrated"] = sys.scores(z,order=10)
        states[arm+"_z"] = z
        states[arm+"_m"] = m
        if arm=="SH":
            field = pair_field(sys,model,z)
            fields["learned"] = field
            fields["uniform"] = ones*np.exp(np.log(field).mean(0))
            fields["permuted"] = np.random.default_rng(91200+i).permutation(field,axis=0)
            rec["field"] = {key:func(field,axis=0).tolist() for key,func in
                            [("min",np.min),("max",np.max),("std",np.std)]}
            rec["field"]["gm"] = fields["uniform"][0].tolist()
    return rec,states

def run(out,workers):
    out.mkdir(parents=True,exist_ok=False)
    for line in (base/"protocol.sha256").read_text().splitlines():
        h,f = line.split()
        assert hashlib.sha256((base/f).read_bytes()).hexdigest()==h
    save(out/"checks.json",verify())
    with ProcessPoolExecutor(workers) as pool:
        train = list(pool.map(teach,TRAIN))
        save(out/"training.json",[r[0] for r in train])
        arrays = {f"{i}_{name}":r[j] for i,r in enumerate(train)
                  for j,name in enumerate(["X","y","z"],1)}
        np.savez_compressed(out/"teachers.npz",**arrays)
        x,y = (np.vstack([r[j] for r in train]) for j in [1,2])
        w = np.concatenate([np.full(len(r[1]),1/(len(train)*len(r[1]))) for r in train])
        model = fit(x,y,w)
        print("fit",len(w),np.exp(model["intercept"]),flush=True)
        val = list(pool.map(validate,product(VAL,PAIRS)))
        rows = [r[0] for r in val]
        save(out/"validation.json",rows)
        np.savez_compressed(out/"validation.npz",**{str(i):z for i,(_,z) in enumerate(val) if z is not None})
        model["selected"] = choose(rows)
        save(out/"model.json",model)
        print("validation",model["selected"],flush=True)
        jobs = [("test",i,item,model) for i,item in enumerate(TEST)]
        jobs += [(mode,i,TEST[i],model) for mode in ["tight","refined"] for i in [0,11]]
        jobs += [("ladder",n,(VAL[0][0],(n,n,n)),model) for n in (4,6,8)]
        records,states = [],{}
        for rec,fields in pool.map(score,jobs):
            records.append(rec)
            key = rec["mode"]+str(rec["index"])
            states.update({key+"_"+k:v for k,v in fields.items()})
            print(key,len(fields)//2,flush=True)
        save(out/"results.json",records)
        np.savez_compressed(out/"states.npz",**states)

if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--workers",type=int,default=2)
    a = p.parse_args()
    run(a.out,a.workers)
