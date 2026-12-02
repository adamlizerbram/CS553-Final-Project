"""Run pretrained Octo-Small for one LIBERO-Goal episode, save a video, and time it.

This checks that Octo and the LIBERO simulator work together, and measures how long
one episode takes, which sets our evaluation budget. Pretrained Octo has never seen
LIBERO, so the robot is expected to fail the task; that's fine here.

Usage (from the repo root, inside the octo env):
  python setup/libero_smoke_test.py            # task 0, up to 300 steps
  python setup/libero_smoke_test.py --task 3   # a different LIBERO-Goal task
"""

import os

# These must be set before importing libero, robosuite or jax
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")  # silence TensorFlow startup noise
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import time
import logging 
import time 
import warnings
from pathlib import Path

import numpy as np

# Hide known, harmless warnings from old dependencies and Octo's "missing items" notes
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
logging.getLogger().setLevel(logging.ERROR)

REPO_ROOT = Path(__file__).resolve().parents[1]

SUITE = "libero_goal"
NUM_SETTLE_STEPS = 10  # after reset, objects fall into place for a few steps; OpenVLA's eval waits 10
DUMMY_ACTION = [0, 0, 0, 0, 0, 0, -1]  # no movement, gripper open

OCTO_MODEL = "hf://rail-berkeley/octo-small-1.5"
ACTION_STATS = "bridge_dataset"  # pretrained Octo has no LIBERO statistics; Bridge is a similar tabletop arm


def make_env(task_id):
    """Create the LIBERO-Goal environment for one task. Returns (env, instruction, initial states)."""
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    suite = benchmark.get_benchmark_dict()[SUITE]()
    task = suite.get_task(task_id)
    bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = OffScreenRenderEnv(bddl_file_name=bddl_file, camera_heights=256, camera_widths=256)
    return env, task.language, suite.get_task_init_states(task_id)


def get_images(obs):
    """Return (main camera, wrist camera) images from a LIBERO observation.

    LIBERO renders upside down compared to the training data (OpenVLA's preprocessed
    LIBERO dataset), so both images are rotated 180 degrees, as in OpenVLA's eval code.
    """
    main_image = obs["agentview_image"][::-1, ::-1]
    wrist_image = obs["robot0_eye_in_hand_image"][::-1, ::-1]
    return main_image, wrist_image

def make_octo_observation(main_image, wrist_image):
    """Shape images as Octo expects: [batch=1, time=1, H, W, 3], main 256x256, wrist 128x128."""
    from PIL import Image

    wrist_small = np.array(Image.fromarray(np.ascontiguousarray(wrist_image)).resize((128, 128), Image.BILINEAR))
    return {
        "image_primary": np.ascontiguousarray(main_image)[None, None],
        "image_wrist": wrist_small[None, None],
        "timestep_pad_mask": np.array([[True]]),
    }

def to_libero_action(action):
    """Convert one Octo action (Bridge format) into LIBERO's 7-D action in [-1, 1]."""
    action = np.clip(action, -1, 1)  # also makes a copy, so the original isn't changed
    # Bridge gripper: 1 = open, 0 = closed. LIBERO gripper: -1 = open, +1 = closed.
    action[6] = -1.0 if action[6] > 0.5 else 1.0
    return action


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", type=int, default=0, help="LIBERO-Goal task index (0-9)")
    parser.add_argument("--init-state", type=int, default=0, help="which of LIBERO's fixed starting layouts to use")
    parser.add_argument("--max-steps", type=int, default=300, help="step limit (300 matches OpenVLA's LIBERO-Goal eval)")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "outputs" / "smoke_test", help="where to save the video")
    args = parser.parse_args()
   
    env, instruction, init_states = make_env(args.task)
    env.seed(0)
    env.reset()
    obs = env.set_init_state(init_states[args.init_state])
    for _ in range(NUM_SETTLE_STEPS):
        obs, _, _, _ = env.step(DUMMY_ACTION)

    import jax
    from octo.model.octo_model import OctoModel

    model = OctoModel.load_pretrained(OCTO_MODEL)
    task = model.create_tasks(texts=[instruction])
    stats = model.dataset_statistics[ACTION_STATS]["action"]
    rng = jax.random.PRNGKey(0)

    import imageio

    print(f"Task {args.task}: {instruction!r}")
    frames = [get_images(obs)[0].copy()]  # main camera at every step, for the video
    predict_times = []
    step, success = 0, False
    episode_start = time.perf_counter()
    while step < args.max_steps and not success:
        main_image, wrist_image = get_images(obs)
        rng, key = jax.random.split(rng)  # a fresh random key for every prediction
        start = time.perf_counter()
        chunk = np.asarray(  # np.asarray waits for the GPU to finish, so the timing is accurate
            model.sample_actions(
                make_octo_observation(main_image, wrist_image), task, unnormalization_statistics=stats, rng=key
            )
        )
        predict_times.append(time.perf_counter() - start)
        for action in chunk[0]:  # carry out all 4 actions, then look again
            obs, _, done, _ = env.step(to_libero_action(action))
            frames.append(get_images(obs)[0].copy())
            step += 1
            if done or step >= args.max_steps:
                success = done
                break
    episode_time = time.perf_counter() - episode_start
    env.close()

    args.out.mkdir(parents=True, exist_ok=True)
    video_path = args.out / f"task{args.task}_init{args.init_state}.mp4"
    imageio.mimwrite(video_path, frames, fps=20)  # LIBERO runs at 20 steps per second

    compile_time = predict_times[0]
    octo_time = sum(predict_times[1:])
    sim_time = episode_time - sum(predict_times)
    print(f"{'Success' if success else 'Failure'} after {step} steps")
    print(f"Video saved to {video_path}")
    print(f"Episode time: {episode_time:.1f} s ({step} steps, {len(predict_times)} Octo calls)")
    print(f"  first Octo call (includes one-time compile): {compile_time:.1f} s")
    print(f"  other Octo calls: {octo_time:.1f} s total, {1000 * octo_time / max(len(predict_times) - 1, 1):.0f} ms each")
    print(f"  simulator + rendering: {sim_time:.1f} s")
    print(f"Typical episode without the one-time compile: {episode_time - compile_time:.1f} s")





if __name__ == "__main__":
    main()
