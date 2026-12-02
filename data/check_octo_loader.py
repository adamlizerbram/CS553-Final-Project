"""Check that Octo's own data loader reads LIBERO-Goal with our settings.

Loads one training batch the way fine-tuning will, prints its shapes, and saves
the batch's first frame (after Octo's resizing) to outputs/data_check/.
Run from the repo root, inside the octo env:
  python data/check_octo_loader.py
"""

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # CPU is enough; leave the GPU free
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import sys
import warnings
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))  # so "common" can be imported when run as data/check_octo_loader.py

from common.libero_dataset import DATASET_KWARGS, IMAGE_SIZES
from octo.data.dataset import make_single_dataset

warnings.filterwarnings("ignore")
OUT_DIR = REPO_ROOT / "outputs" / "data_check"


def main():
    dataset = make_single_dataset(
        DATASET_KWARGS,
        train=True,
        traj_transform_kwargs=dict(window_size=2, action_horizon=4),  # same as pretrained Octo-Small 1.5
        frame_transform_kwargs=dict(resize_size=IMAGE_SIZES),
    )
    batch = next(dataset.iterator())  # one trajectory, all its frames

    print("Observation:")
    for key in ["image_primary", "image_wrist", "timestep_pad_mask"]:
        print(f"  {key}: {batch['observation'][key].shape}")
    print(f"Action: {batch['action'].shape}  (frames, history, action chunk, action values)")
    print(f"Instruction: {batch['task']['language_instruction'][0].decode()}")

    stats = dataset.dataset_statistics
    print(f"Dataset: {stats['num_trajectories']} episodes, {stats['num_transitions']} steps")
    print(f"Action mean: {np.round(stats['action']['mean'], 3)}")
    print(f"Action std:  {np.round(stats['action']['std'], 3)}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    main_image = batch["observation"]["image_primary"][0, -1]  # first frame, current timestep
    wrist_image = np.array(Image.fromarray(batch["observation"]["image_wrist"][0, -1]).resize((256, 256)))
    Image.fromarray(np.hstack([main_image, wrist_image])).save(OUT_DIR / "octo_loader.png")
    print(f"\nFirst frame (main | wrist, enlarged) saved to {OUT_DIR / 'octo_loader.png'}")


if __name__ == "__main__":
    main()
