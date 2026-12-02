"""Check the downloaded LIBERO-Goal dataset: episode and task counts, shapes, action ranges.

Also saves the first frame of a few episodes so you can check the images are upright.
Run from the repo root, inside the octo env, after bash data/download_libero.sh:
  python data/check_libero_data.py
"""

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # CPU is enough; leave the GPU free
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from collections import Counter
from pathlib import Path

import numpy as np
import tensorflow_datasets as tfds
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data" / "libero_rlds" / "libero_goal_no_noops" / "1.0.0"
OUT_DIR = REPO_ROOT / "outputs" / "data_check"

EXPECTED_EPISODES = 428
EXPECTED_TASKS = 10
NUM_SAMPLE_FRAMES = 4


def check(name, ok, detail):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    return ok


def main():
    builder = tfds.builder_from_directory(str(DATA_DIR))
    dataset = builder.as_dataset(split="train")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tasks = Counter()
    lengths, actions = [], []
    image_shapes = set()

    print(f"Reading {DATA_DIR} (takes a minute or two)...")
    for i, episode in enumerate(dataset):
        steps = next(iter(episode["steps"].batch(1000)))  # all steps of the episode at once
        tasks[steps["language_instruction"][0].numpy().decode()] += 1
        lengths.append(len(steps["action"]))
        actions.append(steps["action"].numpy())
        image_shapes.add(tuple(steps["observation"]["image"].shape[1:]))
        image_shapes.add(tuple(steps["observation"]["wrist_image"].shape[1:]))

        if i < NUM_SAMPLE_FRAMES:  # main and wrist camera side by side
            main_image = steps["observation"]["image"][0].numpy()
            wrist_image = steps["observation"]["wrist_image"][0].numpy()
            Image.fromarray(np.hstack([main_image, wrist_image])).save(OUT_DIR / f"episode{i}.png")

    actions = np.concatenate(actions)
    gripper_values = np.unique(actions[:, 6])

    results = [
        check("Episodes", len(lengths) == EXPECTED_EPISODES, f"{len(lengths)} (expected {EXPECTED_EPISODES})"),
        check("Tasks", len(tasks) == EXPECTED_TASKS, f"{len(tasks)} (expected {EXPECTED_TASKS})"),
        check("Image shapes", image_shapes == {(256, 256, 3)}, f"{sorted(image_shapes)}"),
        check("Movement actions in [-1, 1]", np.abs(actions[:, :6]).max() <= 1,
              f"largest {np.abs(actions[:, :6]).max():.3f}"),
        check("Gripper is -1 (open) or +1 (close)", set(gripper_values) == {-1.0, 1.0}, f"{gripper_values}"),
    ]

    print(f"\n{sum(lengths)} steps; episode length {min(lengths)}-{max(lengths)}, mean {np.mean(lengths):.0f}")
    print("Demos per task:")
    for task, count in sorted(tasks.items()):
        print(f"  {count:3d}  {task}")
    print(f"\nSample frames (main | wrist) saved to {OUT_DIR}. Check they're upright.")

    if not all(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
