"""Compare simulator images (after our evaluation preprocessing) with training images.

For a few LIBERO-Goal tasks, saves the simulator's first frame next to the first frame of a
training demo for the same task. If preprocessing matches, the two look alike: same orientation,
colors and sharpness. Object positions can differ slightly, since the demo started from a
different initial state.
Run from the repo root, inside the octo env:
  python data/compare_sim_vs_dataset.py
"""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import sys
import warnings
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))  # so "common" can be imported when run as data/compare_sim_vs_dataset.py

import dlimp as dl
import tensorflow as tf

tf.config.set_visible_devices([], "GPU")  # TensorFlow on CPU; rendering still uses the GPU through EGL


from common.libero_dataset import DATASET_KWARGS, IMAGE_SIZES
from common.libero_preprocessing import get_octo_images

warnings.filterwarnings("ignore")

SUITE = "libero_goal"
TASK_IDS = [0, 1, 2]
NUM_SETTLE_STEPS = 10  # let objects settle after reset, as in evaluation
DUMMY_ACTION = [0, 0, 0, 0, 0, 0, -1]
OUT_DIR = REPO_ROOT / "outputs" / "data_check"


def sim_first_frame(task_id):
    """Reset the simulator for a task and return (instruction, preprocessed images)."""
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    suite = benchmark.get_benchmark_dict()[SUITE]()
    task = suite.get_task(task_id)
    bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = OffScreenRenderEnv(bddl_file_name=bddl_file, camera_heights=256, camera_widths=256)
    env.seed(0)
    env.reset()
    obs = env.set_init_state(suite.get_task_init_states(task_id)[0])
    for _ in range(NUM_SETTLE_STEPS):
        obs, _, _, _ = env.step(DUMMY_ACTION)
    env.close()
    return task.language, get_octo_images(obs)


def dataset_first_frames(instructions):
    """Return {instruction: (main image, wrist image)} from the first demo of each task."""
    import tensorflow_datasets as tfds

    data_dir = Path(DATASET_KWARGS["data_dir"]) / DATASET_KWARGS["name"] / "1.0.0"
    frames = {}
    for episode in tfds.builder_from_directory(str(data_dir)).as_dataset(split="train"):
        first_step = next(iter(episode["steps"]))
        instruction = first_step["language_instruction"].numpy().decode()
        if instruction in instructions and instruction not in frames:
            obs = first_step["observation"]
            frames[instruction] = (obs["image"].numpy(), obs["wrist_image"].numpy())
        if len(frames) == len(instructions):
            break
    return frames


def side_by_side(main_image, wrist_image):
    wrist_image = np.array(Image.fromarray(wrist_image).resize((256, 256)))  # enlarge to match
    return np.hstack([main_image, wrist_image])


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sim = {}
    for task_id in TASK_IDS:
        instruction, images = sim_first_frame(task_id)
        sim[instruction] = images
    dataset = dataset_first_frames(set(sim))

    for task_id, (instruction, images) in zip(TASK_IDS, sim.items()):
        main_data, wrist_data = dataset[instruction]
        # the dataset's wrist image is 256x256; shrink it the way Octo's loader does, for a fair comparison
        wrist_data = dl.transforms.resize_image(tf.constant(wrist_data), IMAGE_SIZES["wrist"]).numpy()
        top = side_by_side(images["primary"], images["wrist"])
        bottom = side_by_side(main_data, wrist_data)
        path = OUT_DIR / f"compare_task{task_id}.png"
        Image.fromarray(np.vstack([top, bottom])).save(path)
        print(f"Task {task_id} ({instruction}): top = simulator, bottom = dataset -> {path}")
        print(f"  mean color (R, G, B)  simulator {images['primary'].mean((0, 1)).round(1)}"
              f"  dataset {main_data.mean((0, 1)).round(1)}")


if __name__ == "__main__":
    main()
