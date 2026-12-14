"""One held-out family per device. This checks teacher prediction, never PDE accuracy."""
import argparse, json, os, time, resource
from pathlib import Path
import numpy as np

def load(d):
    cases=[r for r in json.loads((d/'planned_cases.json').read_text()) if r['qualified_teacher']]
    fam=sorted(set(r['case']['family'] for r in cases))
    assert len(cases)==45 and len(fam)==4 and all(r['case']['split']=='train' for r in cases)
    with np.load(d/'qualified_teachers.npz') as data:
        X=[]; y=[]; labels=[]; w=[]
        for r in cases:
            k='case%03d_'%r['id']
            f=r['case']['family']
            x=data[k+'features']
            X.append(x); y.append(data[k+'teacher_log_field'])
            labels.extend([fam.index(f)]*len(x))
            w.extend([1/(len(x)*sum(c['case']['family']==f for c in cases))]*len(x))
    return np.arcsinh(np.vstack(X)),np.concatenate(y),np.array(labels),np.array(w),fam

def design(d,index):
    X,y,g,w,fam=load(d)
    use=g!=index
    train=w*use/3
    mu=train@X
    std=np.sqrt(train@((X-mu)**2)).clip(1e-8)
    z=((X-mu)/std).clip(-8,8)
    return z,y,train,w*(~use),fam[index]

def fit(d,i,device):
    import torch
    start=time.monotonic()
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(1100+i)
    torch.set_default_dtype(torch.float64)
    X,Y,W,T,name=design(d,i)
    x,y,w=[torch.tensor(a,device=device) for a in (X,Y,W)]
    assert np.isclose(W.sum(),1.) and np.isclose(T.sum(),1.) and not (W*T).any()
    b=w@y
    layer1=torch.nn.Linear(24,32)
    layer2=torch.nn.Linear(32,1)
    model=torch.nn.Sequential(layer1,torch.nn.Tanh(),layer2).to(device)
    with torch.no_grad():
        layer2.weight.zero_();layer2.bias.fill_(b.item())
    opt=torch.optim.Adam(model.parameters(),lr=.003)
    train=[]
    for epoch in range(1501):
        opt.zero_grad()
        pred=model(x).flatten()
        loss=(w*(pred-y)**2).sum()
        if epoch in (0,100,500,1500):
            train.append(loss.item())
        if epoch==1500:
            break
        penalty=.001*(layer1.weight.square().sum()+layer2.weight.square().sum())
        (loss+penalty).backward()
        opt.step()
    actual=pred.detach().cpu().numpy()
    weights=[a.detach().cpu().numpy() for a in model.parameters()]
    rec=dict(family=name,seed=1100+i,train=train,constant_mse=float(T@((Y-b.item())**2)),
             held_mse=float(T@((actual-Y)**2)),torch=str(torch.__version__),dtype='float64',
             device=torch.cuda.get_device_name(device) if device.startswith('cuda') else device,
             peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
             seconds=time.monotonic()-start,affinity=sorted(os.sched_getaffinity(0)))
    if not np.isfinite(actual).all() or train[-1]>=train[0]:
        raise ArithmeticError(rec)
    return rec,weights

def check(d,dest):
    rows=[]
    for i in range(4):
        x,y,w,t,name=design(d,i)
        with np.load(dest/('fold%d.npz'%i),allow_pickle=False) as z:
            r=json.loads(z['record'].item())
            a,b,c,e=[z['arr_%d'%k] for k in range(4)]
            pred=(np.tanh(x@a.T+b)@c.T+e).ravel()
            assert r['family']==name and r['seed']==1100+i
            np.testing.assert_allclose([r['constant_mse'],r['held_mse'],r['train'][-1]],
                [t@((y-w@y)**2),t@((pred-y)**2),w@((pred-y)**2)],rtol=1e-11,atol=1e-13)
            rows.append(r)
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--check',action='store_true');p.add_argument('--cpu',action='store_true')
    a=p.parse_args()
    if a.check:
        print(json.dumps(check(a.data,a.out),indent=2,allow_nan=False))
    else:
        for i in (range(4) if a.cpu else [int(os.environ['SLURM_PROCID'])]):
            r,w=fit(a.data,i,'cpu' if a.cpu else 'cuda:0')
            with (a.out/('fold%d.npz'%i)).open('xb') as f:
                np.savez_compressed(f,*w,record=json.dumps(r,allow_nan=False))
            print(json.dumps(r),flush=True)
