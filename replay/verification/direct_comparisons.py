"""Direct comparisons, kept separate from either arm's pass counts against SH."""
from pathlib import Path
import json
import numpy as np

def wins(x,margin=False):
    return ((max(x[:2])<=.95 if margin else max(x[:2])<1) and x[2]<=1.2)

def counts(ratios,margin=False):
    result = dict(learned=0,control=0,neither=0,missing=0)
    for r in ratios:
        if r is None:
            result["missing"] += 1
        else:
            assert min(r)>0 and np.isfinite(r).all()
            key = "learned" if wins(r,margin) else "control" if wins(1/np.array(r),margin) else "neither"
            result[key] += 1
    return result

def summarize(ratios):
    return dict(strict=counts(ratios),margin=counts(ratios,True))

def main():
    root = Path(__file__).resolve().parent
    pressure = json.loads((root/"pressure_ridge_plot_data.json").read_text())["rows"]
    ratios = [np.array(r["ridge_errors"])/r["constant_errors"]
              if r["ridge_complete"] and r["constant_complete"] else None for r in pressure]
    assert len(pressure)==len(set(r["case"] for r in pressure))==32
    grad = [1-v[1] for v,r in zip(ratios,pressure) if r["group"]=="family_test" and wins(v)]
    out = dict(pressure=summarize(ratios),gradient_pressure_reductions=grad,similarity=[])
    rows = json.loads((root/"similarity"/"results.json").read_text())
    for U,L in ((1,1),(2,1),(1,2)):
        arms = [r["arms"] for r in rows if (r["U"],r["L"])==(U,L)]
        assert len(arms)==8
        for model,control in [("ridge","constant"),("ridge","uniform"),("reduced","constant")]:
            ratios = [[a[model][k]/a[control][k] for k in ("velocity_L2","p_L2","div_L2")] for a in arms]
            out["similarity"].append(dict(U=U,L=L,model=model,control=control,**summarize(ratios)))
    return out

if __name__=="__main__":
    print(json.dumps(main(),indent=2,allow_nan=False))
