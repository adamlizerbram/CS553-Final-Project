"""Why did a run take longer than expected? Compare episode logs from one or more folders.

  python analysis/timing_report.py outputs/eval_pilot/clean/single5_m0 outputs/eval_ensemble/clean/single5_m0

For each folder it prints success rate, mean episode length (simulator steps), mean seconds
per episode, and seconds per simulator STEP. Read it like this:
  * more failures  -> longer episodes (failures run the full 300 steps) but a similar
                      seconds-per-step. The run is slower only because there is more to simulate.
  * slower machine -> seconds-per-step itself is higher: heat throttling, other programs,
                      power plan, or WSL running out of memory.
Pass --parallel N (default 3) to estimate wall-clock time at N parallel processes.
"""

import argparse
import glob
import json
from pathlib import Path

import numpy as np


def load(folder):
    rows = []
    for f in glob.glob(str(Path(folder) / "*.json")):
        d = json.load(open(f))
        rows.append((bool(d["success"]), int(d["length"]), float(d["elapsed_sec"])))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--parallel", type=int, default=3)
    args = ap.parse_args()

    print(f"{'folder':<46}{'n':>5}{'succ':>7}{'len':>7}{'sec/ep':>8}{'sec/step':>10}{'  wall(min)':>11}")
    for folder in args.folders:
        rows = load(folder)
        if not rows:
            print(f"{folder:<46}  no episode files found")
            continue
        ok = np.array([r[0] for r in rows]); length = np.array([r[1] for r in rows]); sec = np.array([r[2] for r in rows])
        name = folder if len(folder) <= 45 else "..." + folder[-42:]
        print(f"{name:<46}{len(rows):>5}{ok.mean():>7.1%}{length.mean():>7.0f}{sec.mean():>8.0f}"
              f"{sec.sum() / length.sum():>10.3f}{sec.sum() / args.parallel / 60:>11.0f}")
        if ok.any() and (~ok).any():
            print(f"{'':<46}  successes: {length[ok].mean():.0f} steps, {sec[ok].mean():.0f} s   |   "
                  f"failures: {length[~ok].mean():.0f} steps, {sec[~ok].mean():.0f} s")


if __name__ == "__main__":
    main()
