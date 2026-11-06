"""Settings for loading LIBERO-Goal with Octo's data loader. Shared by training and evaluation."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Image sizes Octo-Small 1.5 expects; evaluation must resize simulator images to these too
IMAGE_SIZES = {"primary": (256, 256), "wrist": (128, 128)}

# Passed to octo.data.dataset.make_single_dataset as dataset_kwargs.
# Key names come from data/libero_rlds/libero_goal_no_noops/1.0.0/features.json.
DATASET_KWARGS = dict(
    name="libero_goal_no_noops",
    data_dir=str(REPO_ROOT / "data" / "libero_rlds"),
    image_obs_keys={"primary": "image", "wrist": "wrist_image"},  # Octo's name: dataset's name
    language_key="language_instruction",
    action_proprio_normalization_type="normal",
    action_normalization_mask=[True] * 6 + [False],  # normalize arm movement; gripper stays -1/+1
)
