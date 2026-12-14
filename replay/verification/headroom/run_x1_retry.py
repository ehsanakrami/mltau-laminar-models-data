"""Deviation D1 of PROTOCOL.md: rerun the X1 cases in which at least one arm failed, after the interpolant-start
fallback was added to Problem.robust_solve. The discrete problems are unchanged; the original records stay in
their files and the reruns go to a separate file.
  python3 run_x1_retry.py ORIGINAL.jsonl RETRY.jsonl [--workers N]"""
import argparse, json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from run_x1 import run, key

def failed(rec):
    return "error" in rec or any("failure" in a for a in rec.get("arms", {}).values())

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("original", type=Path)
    ap.add_argument("retry", type=Path)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    recs = [json.loads(l) for l in a.original.read_text().splitlines() if l.strip()]
    done = {json.loads(l)["key"] for l in a.retry.read_text().splitlines() if l.strip()} if a.retry.exists() else set()
    todo = [dict(flow=r["flow"], nu=r["nu"], grid=tuple(r["grid"])) for r in recs if failed(r) and r["key"] not in done]
    print(f"{len(todo)} cases with a failed arm to rerun, {len(done)} already rerun", flush=True)
    with ProcessPoolExecutor(a.workers) as pool, a.retry.open("a") as fh:
        futs = {pool.submit(run, c): c for c in todo}
        for i, f in enumerate(as_completed(futs)):
            try:
                rec = f.result()
            except Exception as err:
                c = futs[f]
                rec = dict(key=key(c), flow=c["flow"], nu=c["nu"], grid=list(c["grid"]), error=repr(err))
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            print(i + 1, len(todo), rec["key"], round(rec.get("seconds", 0), 1), flush=True)
