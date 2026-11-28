"""Writes SYNTHETIC episode logs in the exact format of evaluation/eval_ensemble.py, to test analyze.py.

  python analysis/make_fake_results.py --out outputs/fake_eval
  python analysis/analyze.py --results outputs/fake_eval --out outputs/fake_analysis

NOTHING here is a result. The numbers are drawn from a made-up model (task difficulty, a shared
per-initial-state difficulty, method and setting effects, disagreement that is higher for failures),
so the pipeline has realistic structure to work on. The folder gets a FAKE_DATA.txt marker, and
analyze.py stamps every report and figure from such a folder as synthetic.

Options let you leave things out the way a half-finished study would:
  --partial-ensemble   ensemble only for clean, main-camera settings and paraphrase, one setting incomplete
  --junk               add a few records that must be filtered out (no checkpoint id, old rules version)
"""

import argparse
import json
from pathlib import Path

import numpy as np

TASKS = [
    "open_the_middle_drawer_of_the_cabinet",
    "put_the_bowl_on_the_stove",
    "put_the_wine_bottle_on_top_of_the_cabinet",
    "open_the_top_drawer_and_put_the_bowl_inside",
    "put_the_bowl_on_top_of_the_cabinet",
    "push_the_plate_to_the_front_of_the_stove",
    "put_the_cream_cheese_in_the_bowl",
    "turn_on_the_stove",
    "put_the_bowl_on_the_plate",
    "put_the_wine_bottle_on_the_rack",
]
CAMERAS = ("main", "wrist", "both")
CORRS = ("gaussian_noise", "motion_blur", "jpeg_compression", "occlusion")
CORR_STRENGTH = {"gaussian_noise": 1.0, "motion_blur": 0.8, "jpeg_compression": 0.4, "occlusion": 1.5}
CAMERA_WEIGHT = {"main": 0.15, "wrist": 1.0, "both": 1.15}
LANGS = {"paraphrase": 0.0, "typo": -0.9, "empty": -5.0}


def settings():
    out = [dict(name="clean", corruption="none", camera=None, severity=0, instr="original", damage=0.0)]
    for sev in (2, 4):
        for cam in CAMERAS:
            for c in CORRS:
                out.append(dict(name=f"{cam}_{c}_sev{sev}", corruption=c, camera=cam, severity=sev,
                                instr="original", damage=CAMERA_WEIGHT[cam] * CORR_STRENGTH[c] * sev / 4 * 1.6))
    for lang, eff in LANGS.items():
        out.append(dict(name=lang, corruption="none", camera=None, severity=0, instr=lang, damage=-eff))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("outputs/fake_eval"))
    ap.add_argument("--inits", type=int, default=20, help="initial states per task (real study: 20)")
    ap.add_argument("--members", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--partial-ensemble", action="store_true")
    ap.add_argument("--junk", action="store_true")
    ap.add_argument("--no-steps", action="store_true", help="leave the per-step log out (smaller files)")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "FAKE_DATA.txt").write_text("Synthetic data written by analysis/make_fake_results.py. Not results.\n")

    task_diff = rng.normal(1.6, 0.8, len(TASKS))  # logit of success per task
    cluster_noise = rng.normal(0, 0.7, (len(TASKS), args.inits))  # shared difficulty of each initial state
    member_off = rng.normal(0, 0.3, args.members)
    ids = [f"fakeckpt{k:04d}" for k in range(args.members)]

    methods = [(f"single1_m{k}", "single1", k) for k in range(args.members)]
    methods += [("single5_m0", "single5", 0), ("ensemble5", "ensemble", None)]

    n_written = 0
    for st in settings():
        for label, cond, member in methods:
            if args.partial_ensemble and cond == "ensemble" and not (
                st["name"] in ("clean", "paraphrase") or (st["camera"] == "main")
            ):
                continue
            run_dir = args.out / st["name"] / label
            run_dir.mkdir(parents=True, exist_ok=True)
            for t in range(len(TASKS)):
                for i in range(args.inits):
                    if args.partial_ensemble and cond == "ensemble" and st["name"] == "main_motion_blur_sev2" and i >= args.inits // 2:
                        continue  # an incomplete setting
                    # method effect: ensemble benefits more as damage grows (so the fake data has an H1 signal)
                    if cond == "single1":
                        m_eff = member_off[member]
                    elif cond == "single5":
                        m_eff = member_off[0] + 0.15
                    else:
                        m_eff = member_off.mean() + 0.3 + 0.25 * st["damage"]
                    logit = task_diff[t] + cluster_noise[t, i] + m_eff - st["damage"]
                    success = bool(rng.random() < 1 / (1 + np.exp(-logit)))
                    length = int(rng.integers(70, 230)) if success else 300
                    n_chunks = (length + 3) // 4
                    if cond == "single1":
                        d = np.zeros(n_chunks)
                        g = np.zeros(n_chunks)
                    else:
                        scale = 0.05 if cond == "single5" else 0.09
                        lift = (0.12 if cond == "single5" else 0.3) * (0 if success else 1)
                        d = np.abs(rng.normal(scale * (1 + lift), scale * 0.9, n_chunks))
                        g = np.clip(rng.normal(0.05 + 0.1 * (not success), 0.08, n_chunks), 0, 0.4)
                    rec = {
                        "setting": st["name"],
                        "condition": cond,
                        "member": member,
                        "checkpoints": [f"/fake/{ids[member if member is not None else 0]}"],
                        "checkpoint_id": ids[member] if cond != "ensemble" else "+".join(ids),
                        "step": 80000,
                        "task_id": t,
                        "task_name": TASKS[t],
                        "instruction": "" if st["instr"] == "empty" else TASKS[t].replace("_", " "),
                        "original_instruction": TASKS[t].replace("_", " "),
                        "instruction_setting": st["instr"],
                        "init_state": i,
                        "corruption": st["corruption"],
                        "camera": st["camera"],
                        "corruption_version": "v2",
                        "severity": st["severity"],
                        "seed": 0,
                        "exec_horizon": 4,
                        "rules_version": "v1",
                        "success": success,
                        "length": length,
                        "disagreement_mean": round(float(d.mean()), 6),
                        "disagreement_max": round(float(d.max()), 6),
                        "elapsed_sec": round(float(rng.normal(40, 8)), 2),
                    }
                    if not args.no_steps:
                        rec["steps"] = [
                            {"step": 4 * j, "disagreement": round(float(d[j]), 6), "gripper_split": round(float(g[j]), 4),
                             "medoid": 0, "actions": []}
                            for j in range(n_chunks)
                        ]
                    (run_dir / f"task{t:02d}_init{i:02d}.json").write_text(json.dumps(rec))
                    n_written += 1

    if args.junk:
        run_dir = args.out / "clean" / "single1_m0"
        for k, patch in enumerate(({"checkpoint_id": None}, {"rules_version": "v0"}, {"corruption_version": "v1"})):
            f = next(run_dir.glob("task00_init0*.json"))
            rec = json.loads(f.read_text())
            rec.update(patch)
            rec["init_state"] = 90 + k
            (run_dir / f"task00_init{90 + k}.json").write_text(json.dumps(rec))
    print(f"wrote {n_written} synthetic episode files to {args.out}")


if __name__ == "__main__":
    main()
