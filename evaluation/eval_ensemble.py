"""Evaluation script for the ensemble study (Task 6): single x1, single x5, ensemble x5.

One resumable, shardable script for Tasks 7-9. Every (task, initial state) pair is one
episode and writes its own JSON file; episodes whose file already exists are skipped, so
a crash or restart loses at most the episodes in flight.

Conditions
  single1    one member, one sample per step (use --member K for an individual member)
  single5    one member, 5 samples per step with different random keys, then aggregate
  ensemble   N members (pass N odd checkpoints, normally 5), one sample each per step, then aggregate

Output layout: <out-dir>/<setting>/<condition>/task{T}_init{I}.json, where setting is
clean, <corruption>_sev<k> (Task 8) or the instruction setting (Task 9), so settings never collide.

Usage (from the repo root, inside the octo env):
  # single x1 with the pilot checkpoint, all tasks, 20 initial states each
  python evaluation/eval_ensemble.py --condition single1 --checkpoints ~/checkpoints/80000 --step 80000

  # single x5, only tasks 4 and 7, 3 episodes each (a quick test)
  python evaluation/eval_ensemble.py --condition single5 --checkpoints ~/checkpoints/80000 \
      --step 80000 --tasks 4 7 --num-episodes 3 --out-dir outputs/eval_test

  # ensemble x5, 3 parallel processes: run with --shard 0/3, 1/3, 2/3
  python evaluation/eval_ensemble.py --condition ensemble --checkpoints A B C D E --shard 0/3

Rollouts are deterministic per episode: the random key comes from (seed, task, initial
state), so results do not depend on run order or sharding.
"""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
from collections import deque
import json
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

import jax
import numpy as np

# Reuse the environment and preprocessing helpers from the pilot evaluation script, so
# every result is produced the same way. (Importing it also hides TensorFlow's GPU.)
from eval_libero import DUMMY_ACTION, NUM_SETTLE_STEPS, make_env, obs_to_octo_frame
from common.aggregation import RULES_VERSION, aggregate
from octo.model.octo_model import OctoModel
from octo.utils.gym_wrappers import stack_and_pad

CONDITIONS = ("single1", "single5", "ensemble")


def apply_corruption(image, corruption: str, severity: int, episode_seed: int, frame_index: int):
    """Hook for Task 8. Applied to the main camera AFTER Task 2's preprocessing.

    Must be deterministic so every method sees identical corruption. Seed per-frame noise
    from (episode_seed, frame_index); anything fixed for the whole episode (e.g. the occlusion
    position) must depend on episode_seed alone. frame_index is 0 for the first frame.
    Only "none" is implemented here.
    """
    if corruption == "none":
        return image
    raise NotImplementedError("Image corruptions are Task 8; plug them in here.")


def make_frame(obs, args, episode_seed, frame_index):
    frame = obs_to_octo_frame(obs)
    frame["image_primary"] = apply_corruption(
        frame["image_primary"], args.corruption, args.severity, episode_seed, frame_index
    )
    return frame


def run_episode(env, init_state, ep, models, task_specs, stats, window_size, samples, args, rng, episode_seed):
    env.seed(ep)
    env.reset()
    obs = env.set_init_state(init_state)
    for _ in range(NUM_SETTLE_STEPS):
        obs, _, _, _ = env.step(DUMMY_ACTION)

    history = deque([make_frame(obs, args, episode_seed, 0)] * window_size, maxlen=window_size)
    num_obs = 1
    step, success = 0, False
    step_log = []

    while step < args.max_steps and not success:
        batched_obs = jax.tree_map(lambda x: x[None], stack_and_pad(history, num_obs))

        candidates = []
        for model, task_spec, member_stats in zip(models, task_specs, stats):
            for _ in range(samples):
                rng, key = jax.random.split(rng)
                chunk = np.asarray(
                    model.sample_actions(
                        batched_obs, task_spec, unnormalization_statistics=member_stats, rng=key
                    )
                )[0]
                candidates.append(chunk)

        action_chunk, info = aggregate(np.stack(candidates))
        executed = action_chunk[: args.exec_horizon]
        step_log.append(
            {
                "step": step,
                "disagreement": round(info["disagreement"], 6),
                "gripper_split": round(info["gripper_split"], 4),
                "medoid": info["medoid"],
                "actions": np.round(executed, 4).tolist(),
            }
        )

        for action in executed:
            obs, _, done, _ = env.step(action)
            history.append(make_frame(obs, args, episode_seed, num_obs))
            num_obs += 1
            step += 1
            if done or step >= args.max_steps:
                success = bool(done)
                break

    return success, step, step_log, rng


def parse_shard(text):
    i, n = (int(x) for x in text.split("/"))
    if not 0 <= i < n:
        raise argparse.ArgumentTypeError("--shard must look like i/N with 0 <= i < N")
    return i, n


def summarize(run_dir: Path, tasks):
    print("-" * 60)
    total = succ = 0
    for t in tasks:
        files = sorted(run_dir.glob(f"task{t:02d}_init*.json"))
        s = sum(json.load(open(f))["success"] for f in files)
        total += len(files)
        succ += s
        print(f"task {t}: {s}/{len(files)} episodes on disk")
    if total:
        print(f"TOTAL on disk for these tasks: {succ}/{total} = {succ / total:.1%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--condition", choices=CONDITIONS, required=True)
    parser.add_argument("--checkpoints", nargs="+", required=True, help="one path (single*) or an odd number, normally five (ensemble)")
    parser.add_argument("--step", type=int, default=None, help="checkpoint step, applied to every member")
    parser.add_argument("--member", type=int, default=0, help="which checkpoint to use for single1/single5")
    parser.add_argument("--n-samples", type=int, default=5, help="samples per step for single5 (odd)")
    parser.add_argument("--tasks", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--num-episodes", type=int, default=20, help="fixed initial states per task")
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--exec-horizon", type=int, default=4, help="actions executed per chunk (1-4)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--shard", type=parse_shard, default=(0, 1), help="i/N: run every N-th episode, offset i")
    parser.add_argument("--corruption", default="none", help="Task 8 hook; only 'none' is implemented")
    parser.add_argument("--severity", type=int, default=0)
    parser.add_argument("--instruction-setting", default="original",
                        help="Task 9: original, empty, or a label (paraphrase, typo, ...) used with --instructions-file")
    parser.add_argument("--instructions-file", type=Path, default=None,
                        help="Task 9: JSON mapping task id (as a string) -> instruction, generated once and never changed")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "eval_ensemble")
    args = parser.parse_args()

    if args.corruption != "none" and args.instruction_setting != "original":
        parser.error("use either an image corruption or an instruction setting, not both")
    instructions = json.loads(args.instructions_file.read_text()) if args.instructions_file else None
    if args.instruction_setting not in ("original", "empty") and instructions is None:
        parser.error(f"--instruction-setting {args.instruction_setting} needs --instructions-file")
    if args.corruption != "none":
        setting = f"{args.corruption}_sev{args.severity}"
    elif args.instruction_setting != "original":
        setting = args.instruction_setting
    else:
        setting = "clean"

    # Which members to load, and how many samples to draw from each, per step
    if args.condition == "ensemble":
        if len(args.checkpoints) < 3 or len(args.checkpoints) % 2 == 0:
            parser.error("ensemble needs an odd number (3 or 5) of checkpoints")
        ckpts, samples, label = args.checkpoints, 1, f"ensemble{len(args.checkpoints)}"
        condition_name = label
    else:
        ckpts = [args.checkpoints[args.member]]
        samples = args.n_samples if args.condition == "single5" else 1
        if samples % 2 == 0:
            parser.error("--n-samples must be odd (the gripper vote has no tiebreak)")
        label = f"{args.condition}_m{args.member}"
        condition_name = args.condition

    run_dir = args.out_dir / setting / label
    run_dir.mkdir(parents=True, exist_ok=True)
    shard_i, shard_n = args.shard

    models = [OctoModel.load_pretrained(str(Path(c).expanduser().resolve()), step=args.step) for c in ckpts]
    window_size = int(models[0].config.get("window_size", 2))
    stats = [m.dataset_statistics["action"] for m in models]  # each member's OWN statistics
    print(f"Setting {setting}, condition {label}: {len(models)} member(s) x {samples} sample(s), window_size={window_size}")
    print(f"Writing episode files to {run_dir} (shard {shard_i}/{shard_n})\n")

    for task_id in args.tasks:
        todo = [
            ep
            for ep in range(args.num_episodes)
            if (task_id * 1000 + ep) % shard_n == shard_i
            and not (run_dir / f"task{task_id:02d}_init{ep:02d}.json").exists()
        ]
        if not todo:
            continue
        env, task_name, instruction, init_states = make_env(task_id)
        original_instruction = instruction
        if args.instruction_setting == "empty":
            instruction = ""
        elif args.instruction_setting != "original":
            instruction = instructions[str(task_id)]
        task_specs = [m.create_tasks(texts=[instruction]) for m in models]
        for ep in todo:
            episode_seed = (args.seed * 1000 + task_id) * 1000 + ep
            rng = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(args.seed), task_id), ep)
            start = time.perf_counter()
            success, length, step_log, rng = run_episode(
                env, init_states[ep], ep, models, task_specs, stats, window_size, samples, args, rng, episode_seed
            )
            record = {
                "setting": setting,
                "condition": condition_name,
                "member": args.member if args.condition != "ensemble" else None,
                "checkpoints": [str(c) for c in ckpts],
                "step": args.step,
                "task_id": task_id,
                "task_name": task_name,
                "instruction": instruction,
                "original_instruction": original_instruction,
                "instruction_setting": args.instruction_setting,
                "init_state": ep,
                "corruption": args.corruption,
                "severity": args.severity,
                "seed": args.seed,
                "exec_horizon": args.exec_horizon,
                "rules_version": RULES_VERSION,
                "success": success,
                "length": length,
                "disagreement_mean": round(float(np.mean([d["disagreement"] for d in step_log])), 6) if step_log else 0.0,
                "disagreement_max": round(float(np.max([d["disagreement"] for d in step_log])), 6) if step_log else 0.0,
                "elapsed_sec": round(time.perf_counter() - start, 2),
                "steps": step_log,
            }
            tmp = run_dir / f"task{task_id:02d}_init{ep:02d}.json.tmp"
            tmp.write_text(json.dumps(record))
            tmp.rename(run_dir / f"task{task_id:02d}_init{ep:02d}.json")  # atomic: no half-written files
            print(f"task {task_id} init {ep:2d}: {'success' if success else 'fail   '} in {length:3d} steps "
                  f"({record['elapsed_sec']:.0f}s)", flush=True)
        env.close()

    summarize(run_dir, args.tasks)


if __name__ == "__main__":
    main()
