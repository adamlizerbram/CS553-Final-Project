"""Evaluate a fine-tuned Octo checkpoint on LIBERO-Goal (10 tasks x 20 episodes).

Usage (from the repo root, inside the octo env):
  python evaluation/eval_libero.py \
    --checkpoint outputs/checkpoints/cs553_octo_libero/pilot_seed0/<run_dir> \
    --step 40000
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
import logging
from pathlib import Path
import sys
import time
import warnings

import jax
import numpy as np
import tensorflow as tf

tf.config.set_visible_devices([], "GPU")

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
logging.getLogger().setLevel(logging.ERROR)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.libero_preprocessing import get_octo_images
from octo.model.octo_model import OctoModel
from octo.utils.gym_wrappers import stack_and_pad

SUITE = "libero_goal"
NUM_SETTLE_STEPS = 10
DUMMY_ACTION = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)


def make_env(task_id: int):
    """Create the LIBERO-Goal environment for one task."""
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    suite = benchmark.get_benchmark_dict()[SUITE]()
    task = suite.get_task(task_id)
    bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = OffScreenRenderEnv(bddl_file_name=bddl_file, camera_heights=256, camera_widths=256)
    return env, task.name, task.language, suite.get_task_init_states(task_id)


def obs_to_octo_frame(obs) -> dict:
    """Convert raw LIBERO simulator obs into one preprocessed Octo observation frame."""
    imgs = get_octo_images(obs)
    return {
        "image_primary": imgs["primary"],
        "image_wrist": imgs["wrist"],
    }


def evaluate_task(
    model: OctoModel,
    task_id: int,
    num_episodes: int,
    max_steps: int,
    exec_horizon: int,
    window_size: int,
    rng: jax.Array,
    video_dir: Path | None = None,
):
    """Evaluate `model` on `num_episodes` initial states of `task_id`."""
    env, task_name, instruction, init_states = make_env(task_id)
    num_eval = min(num_episodes, len(init_states))
    task_spec = model.create_tasks(texts=[instruction])
    action_stats = model.dataset_statistics["action"]

    episodes_out = []
    successes = 0
    task_start = time.perf_counter()

    for ep in range(num_eval):
        env.seed(ep)
        env.reset()
        obs = env.set_init_state(init_states[ep])
        for _ in range(NUM_SETTLE_STEPS):
            obs, _, _, _ = env.step(DUMMY_ACTION)

        first_frame = obs_to_octo_frame(obs)
        history = deque([first_frame] * window_size, maxlen=window_size)
        num_obs = 1

        frames = [obs["agentview_image"][::-1, ::-1].copy()] if (video_dir is not None and ep == 0) else None
        step = 0
        success = False

        while step < max_steps and not success:
            stacked = stack_and_pad(history, num_obs)
            batched_obs = jax.tree_map(lambda x: x[None], stacked)

            rng, key = jax.random.split(rng)
            chunk = np.asarray(
                model.sample_actions(
                    batched_obs,
                    task_spec,
                    unnormalization_statistics=action_stats,
                    rng=key,
                )
            )[0]

            for raw_action in chunk[:exec_horizon]:
                action = np.clip(raw_action, -1.0, 1.0)
                obs, _, done, _ = env.step(action)
                history.append(obs_to_octo_frame(obs))
                num_obs += 1
                step += 1

                if frames is not None:
                    frames.append(obs["agentview_image"][::-1, ::-1].copy())

                if done or step >= max_steps:
                    success = bool(done)
                    break

        if success:
            successes += 1

        episodes_out.append({
            "episode": ep,
            "success": success,
            "steps": step,
        })

        if frames is not None and video_dir is not None:
            import imageio

            video_dir.mkdir(parents=True, exist_ok=True)
            tag = "succ" if success else "fail"
            video_path = video_dir / f"task{task_id:02d}_ep{ep:02d}_{tag}.mp4"
            imageio.mimwrite(video_path, frames, fps=20)

    env.close()
    elapsed = time.perf_counter() - task_start
    rate = successes / num_eval if num_eval > 0 else 0.0
    print(
        f"Task {task_id:2d} | {successes:2d}/{num_eval:2d} ({100.0 * rate:5.1f}%) "
        f"| {elapsed:5.1f}s | {instruction}"
    )

    return {
        "task_id": task_id,
        "task_name": task_name,
        "instruction": instruction,
        "successes": successes,
        "num_episodes": num_eval,
        "success_rate": rate,
        "elapsed_sec": round(elapsed, 2),
        "episodes": episodes_out,
    }, rng


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to run directory (with --step) or directly to a checkpoint step directory",
    )
    parser.add_argument("--step", type=int, default=None, help="Checkpoint step (e.g., 40000, 60000, 80000)")
    parser.add_argument("--tasks", type=int, nargs="+", default=list(range(10)), help="Task IDs to evaluate (0-9)")
    parser.add_argument("--num-episodes", type=int, default=20, help="Episodes per task (default: 20)")
    parser.add_argument("--max-steps", type=int, default=300, help="Max simulator steps per episode (default: 300)")
    parser.add_argument("--exec-horizon", type=int, default=4, help="Actions executed per chunk (1-4, default: 4)")
    parser.add_argument("--seed", type=int, default=0, help="PRNG seed for diffusion sampling")
    parser.add_argument("--save-videos", action="store_true", help="Save ep 0 rollout MP4 for each task")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "eval",
        help="Directory for JSON metrics and optional videos",
    )
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint).resolve()
    model = OctoModel.load_pretrained(str(ckpt_path), step=args.step)
    window_size = int(model.config.get("window_size", 2))
    step_label = args.step if args.step is not None else ckpt_path.name
    run_label = f"{ckpt_path.parent.name if args.step is None else ckpt_path.name}_step{step_label}"

    print(f"Loaded checkpoint: {ckpt_path} (step={step_label}, window_size={window_size})")
    print(f"Evaluating {len(args.tasks)} tasks x {args.num_episodes} episodes (exec_horizon={args.exec_horizon})\n")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    video_dir = (args.out_dir / f"{run_label}_videos") if args.save_videos else None

    rng = jax.random.PRNGKey(args.seed)
    eval_start = time.perf_counter()
    task_results = []

    for task_id in args.tasks:
        res, rng = evaluate_task(
            model=model,
            task_id=task_id,
            num_episodes=args.num_episodes,
            max_steps=args.max_steps,
            exec_horizon=args.exec_horizon,
            window_size=window_size,
            rng=rng,
            video_dir=video_dir,
        )
        task_results.append(res)

    total_succ = sum(r["successes"] for r in task_results)
    total_eps = sum(r["num_episodes"] for r in task_results)
    overall_rate = total_succ / total_eps if total_eps > 0 else 0.0
    total_time = time.perf_counter() - eval_start

    print("-" * 72)
    print(f"OVERALL: {total_succ}/{total_eps} ({100.0 * overall_rate:.1f}%) in {total_time / 60.0:.1f} min")

    summary = {
        "checkpoint": str(ckpt_path),
        "step": step_label,
        "window_size": window_size,
        "exec_horizon": args.exec_horizon,
        "max_steps": args.max_steps,
        "seed": args.seed,
        "total_successes": total_succ,
        "total_episodes": total_eps,
        "overall_success_rate": overall_rate,
        "total_elapsed_sec": round(total_time, 2),
        "tasks": task_results,
    }
    out_json = args.out_dir / f"{run_label}.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved results to {out_json}")


if __name__ == "__main__":
    main()
