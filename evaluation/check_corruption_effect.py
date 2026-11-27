"""Does the model's output actually change when the main camera, the wrist camera or both are corrupted?

  python evaluation/check_corruption_effect.py --checkpoint $CK --step 80000

For a few real mid-episode states it asks the model for an action chunk with the clean images, then
again with each of the 8 study corruptions applied to the main camera, the wrist camera and both (24 variants),
using THE SAME random key every time, and reports how much
the predicted continuous actions move (mean absolute difference over the 6 continuous dims). Two controls
show what a large change looks like: a blank main camera and a blank wrist camera. A second clean sample
with a different random key gives the "noise floor": the change you get from sampling randomness alone.

How to read the table. Every row uses the SAME random key as the clean reference, so a model that never
received the changed image would show a change of exactly 0. "ratio" = change / noise floor, where the floor is
the change from a different random key alone:
  * corruption change > 0 and growing with severity -> the corrupted image reaches the model.
  * compare the "main:", "wrist:" and "both:" rows of one corruption: the camera whose rows move the output
    most is the one the model relies on.
  * corruption ratio well below 1 -> the change is smaller than ordinary sampling randomness: the model is
    robust to it, or it is not leaning on the main camera.
  * CONTROL blank main camera vs CONTROL blank wrist camera -> which camera the model depends on. If blanking
    the main camera moves the output less than the floor while blanking the wrist camera moves it far more,
    the model is driven by the wrist view and main-camera corruptions cannot hurt it much.
Small samples: the default (5 states, 1 sample each) gives rough numbers. Use --task 7 --states 10 for a number to quote.
Runs on the CPU in a few minutes; only the model and one environment are loaded. Not part of any result.
"""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
from collections import deque
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

import jax
import numpy as np

from eval_libero import DUMMY_ACTION, NUM_SETTLE_STEPS, make_env, obs_to_octo_frame
from common.aggregation import aggregate
from frame_corruptions import IMAGE_KEY, apply_corruption, cameras_to_corrupt
from octo.model.octo_model import OctoModel
from octo.utils.gym_wrappers import stack_and_pad

SETTINGS = [(c, s) for c in ("gaussian_noise", "motion_blur", "jpeg_compression", "occlusion") for s in (2, 4)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--step", type=int, default=None)
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--states", type=int, default=5, help="how many initial states to measure at")
    ap.add_argument("--warmup-chunks", type=int, default=5, help="clean chunks to run before measuring (mid-task state)")
    args = ap.parse_args()

    model = OctoModel.load_pretrained(str(Path(args.checkpoint).expanduser().resolve()), step=args.step)
    window = int(model.config.get("window_size", 2))
    stats = model.dataset_statistics["action"]
    env, _, instruction, init_states = make_env(args.task)
    task_spec = model.create_tasks(texts=[instruction])
    print(f"task {args.task}: {instruction!r}, window_size={window}\n")

    def sample(frames, num_obs, key):
        batched = jax.tree_map(lambda x: x[None], stack_and_pad(deque(frames, maxlen=window), num_obs))
        return np.asarray(model.sample_actions(batched, task_spec, unnormalization_statistics=stats, rng=key))[0]

    rows = {}  # variant name -> list of mean |change| per measured state
    for ep in range(args.states):
        env.seed(ep)
        env.reset()
        obs = env.set_init_state(init_states[ep])
        for _ in range(NUM_SETTLE_STEPS):
            obs, _, _, _ = env.step(DUMMY_ACTION)
        frames = deque([obs_to_octo_frame(obs)] * window, maxlen=window)
        num_obs, rng = 1, jax.random.PRNGKey(ep)

        for _ in range(args.warmup_chunks):  # run the clean policy a little so we measure mid-task
            rng, key = jax.random.split(rng)
            chunk, _ = aggregate(sample(frames, num_obs, key)[None])
            for action in chunk[:4]:
                obs, _, _, _ = env.step(action)
                frames.append(obs_to_octo_frame(obs))
                num_obs += 1

        clean = list(frames)
        key_a, key_b = jax.random.split(jax.random.PRNGKey(1000 + ep))
        ref = sample(clean, num_obs, key_a)

        def measure(name, variant_frames, key):
            out = sample(variant_frames, num_obs, key)
            rows.setdefault(name, []).append(float(np.abs(out[..., :6] - ref[..., :6]).mean()))

        measure("noise floor (clean, other key)", clean, key_b)
        for cam in ("main", "wrist", "both"):
            for c, s in SETTINGS:
                corrupted = []
                for i, f in enumerate(clean):
                    g = dict(f)
                    for one in cameras_to_corrupt(cam):
                        g[IMAGE_KEY[one]] = apply_corruption(f[IMAGE_KEY[one]], c, s, ep, num_obs - len(clean) + i, one)
                    corrupted.append(g)
                measure(f"{cam}: {c} sev {s}", corrupted, key_a)
        measure("CONTROL blank main camera", [{**f, "image_primary": np.zeros_like(f["image_primary"])} for f in clean], key_a)
        measure("CONTROL blank wrist camera", [{**f, "image_wrist": np.zeros_like(f["image_wrist"])} for f in clean], key_a)
        print(f"measured state {ep + 1}/{args.states}", flush=True)
    env.close()

    floor = np.mean(rows["noise floor (clean, other key)"])
    print(f"\n{'variant':<38}{'mean |change|':>14}{'ratio to floor':>16}")
    for name, vals in rows.items():
        m = np.mean(vals)
        print(f"{name:<38}{m:>14.4f}{m / floor:>16.2f}")


if __name__ == "__main__":
    main()
