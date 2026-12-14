"""Read the complete rosters and retain every direction, mesh and comparator."""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from direct_comparisons import counts, wins

def read(p):
    return json.loads(p.read_text())

def rosters(root):
    a = read(root/"results/results.json")
    original = [row for row in a if row["mode"]=="test"]
    for row,extra in zip(original,read(root/"followup/extra.json"),strict=True):
        assert row["index"]==extra["index"] and row["case"]==extra["case"]
        row["arms"].update(extra["arms"])
    yield "original",original,"learned"
    for mode in ("gauss","fine"):
        yield mode,read(root/"followup"/(mode+".json")),"learned"
    for mode in ("base","gauss","fine"):
        yield "center_"+mode,read(root/"centered"/(mode+".json")),"centered"

def norms(row,arm):
    return np.array([row["arms"][arm][k] for k in ("u","p","d")])

def compare(rows,a,b):
    assert all("failure" not in row["arms"][arm] for arm in [a,b] for row in rows)
    ratios = np.array([norms(r,a)/norms(r,b) for r in rows])
    def summary(data):
        return dict(n=len(data),gm=np.exp(np.log(data).mean(0)).tolist(),
                    min=data.min(0).tolist(),max=data.max(0).tolist(),
                    strict=counts(data),margin=counts(data,True),
                    lower=(data<1).sum(0).tolist())
    by_family = {}
    for family in ["S","P"]:
        data = ratios[[row["case"][0][0]==family for row in rows]]
        assert len(data)==6
        by_family[family] = summary(data)
    return dict(**summary(ratios),families=by_family,ratios=ratios.tolist())

def classify(row,arm,ref):
    v = norms(row,arm)/norms(row,ref)
    return [wins(x,m) for x in (v,1/v) for m in (False,True)]

def check_decisions(primary,repeat,target):
    maxdrift,flips = 0.,[]
    for i,(p,r) in enumerate(zip(primary,repeat,strict=True)):
        assert p["case"]==r["case"] and p["arms"].keys()==r["arms"].keys()
        for k in p["arms"]:
            maxdrift = max(maxdrift,abs(norms(r,k)/norms(p,k)-1).max())
            if k!=target and classify(p,target,k)!=classify(r,target,k):
                flips.append([i,k])
    return dict(max_relative_drift=maxdrift,joint_decision_changes=flips)

def analyze(root):
    report = {}
    for name,rows,target in rosters(root):
        assert len(rows)==12 and [r["index"] for r in rows]==list(range(12))
        rec = dict(paired={k:compare(rows,target,k) for k in rows[0]["arms"] if k!=target},
                   max_residual=max(a["residual"] for r in rows for a in r["arms"].values()))
        if target=="learned":
            rec["constants_vs_SH"] = {k:compare(rows,k,"SH") for k in ["constant","grid","optimized"]}
        if name in ("original","center_base"):
            ref = rows
        if name.endswith("gauss"):
            rec["repeat"] = check_decisions(ref,rows,target)
        report[name] = rec
    ladder = [r for r in read(root/"results/results.json") if r["mode"]=="ladder"]
    assert [r["index"] for r in ladder]==[4,6,8]
    report["orders"] = {}
    for arm in ("SH","learned"):
        report["orders"][arm] = {}
        for k in ("u","p","d","H1"):
            errors = np.array([r["arms"][arm][k] for r in ladder])
            report["orders"][arm][k] = (-np.diff(np.log(errors))/np.diff(np.log([4,6,8]))).tolist()
    return report

if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory",type=Path,nargs="?",default=Path(__file__).resolve().parent)
    print(json.dumps(analyze(p.parse_args().directory),indent=2,allow_nan=False))
