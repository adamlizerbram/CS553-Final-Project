"""Quick paired comparison of single x1 vs single x5 (pilot dry run).

Usage (repo root, octo env):  python analysis/pilot_compare.py [outputs/eval_pilot/clean]
Exploratory only: the real statistics belong in the Task 10 script.
"""
import json, glob, sys
import numpy as np
from scipy.stats import binomtest
BASE = sys.argv[1] if len(sys.argv) > 1 else "outputs/eval_pilot/clean"
def load(cond):
    out = {}
    for f in glob.glob(f"{BASE}/{cond}/*.json"):
        r = json.load(open(f)); out[(r["task_id"], r["init_state"])] = r
    return out
a, b = load("single1_m0"), load("single5_m0")
keys = sorted(set(a) & set(b))
print(f"{len(keys)} paired episodes (single1: {len(a)}, single5: {len(b)})")
both = sum(a[k]["success"] and b[k]["success"] for k in keys)
only1 = sum(a[k]["success"] and not b[k]["success"] for k in keys)
only5 = sum(b[k]["success"] and not a[k]["success"] for k in keys)
neither = len(keys) - both - only1 - only5
print(f"both {both} | only single1 {only1} | only single5 {only5} | neither {neither}")
if only1 + only5:
    print(f"exact McNemar p = {binomtest(min(only1, only5), only1 + only5, 0.5).pvalue:.3f}")
print("\ntask  single1  single5")
for t in range(10):
    ks = [k for k in keys if k[0] == t]
    print(f"{t:>4}  {sum(a[k]['success'] for k in ks):>5}/{len(ks)}  {sum(b[k]['success'] for k in ks):>5}/{len(ks)}")
for name, d in (("single1", a), ("single5", b)):
    e = [r["elapsed_sec"] for r in d.values()]
    print(f"\n{name}: mean {np.mean(e):.0f} s per episode; about {np.sum(e) / 3 / 60:.0f} min wall-clock at 3 parallel")
dm = np.array([r["disagreement_mean"] for r in b.values()])
ok = np.array([r["success"] for r in b.values()])
print(f"\nsingle5 disagreement_mean: median {np.median(dm):.3f}, min {dm.min():.3f}, episodes at exactly 0: {(dm == 0).sum()}")
print(f"  successes {dm[ok].mean():.3f}  vs  failures {dm[~ok].mean() if (~ok).any() else float('nan'):.3f}")
