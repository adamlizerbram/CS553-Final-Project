"""Settings for loading LIBERO-Goal with Octo's data loader. Shared by training and evaluation."""

import base64
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds

from octo.utils.spec import ModuleSpec

REPO_ROOT = Path(__file__).resolve().parents[1]

IMAGE_SIZES = {"primary": (256, 256), "wrist": (128, 128)}

DATASET_KWARGS = dict(
    name="libero_goal_no_noops",
    data_dir=str(REPO_ROOT / "data" / "libero_rlds"),
    image_obs_keys={"primary": "image", "wrist": "wrist_image"},
    language_key="language_instruction",
    action_proprio_normalization_type="normal",
    action_normalization_mask=[True] * 6 + [False],
)


def compute_stratified_subset(
    data_dir: str,
    dataset_name: str,
    subset_seed: int,
    subset_fraction: float = 0.85,
) -> dict:
    """Eagerly selects `subset_fraction` of demos within each task using `subset_seed` and logs metadata."""
    builder = tfds.builder(dataset_name, data_dir=data_dir)
    ds = builder.as_dataset(split="train", shuffle_files=False)

    episodes_by_task = defaultdict(list)
    for global_idx, ep in enumerate(ds):
        fp_bytes = ep["episode_metadata"]["file_path"].numpy()
        first_act = tf.cast(next(iter(ep["steps"]))["action"], tf.float32)
        task_stem = Path(fp_bytes.decode("utf-8")).stem
        raw_key = tf.io.serialize_tensor(first_act).numpy()
        b64_key = base64.b64encode(raw_key).decode("ascii")
        episodes_by_task[task_stem].append((global_idx, b64_key))

    rng = np.random.default_rng(subset_seed)
    kept_b64_keys = []
    task_summary = {}

    for task_stem in sorted(episodes_by_task.keys()):
        items = episodes_by_task[task_stem]
        n_total = len(items)
        n_keep = max(1, int(round(subset_fraction * n_total)))
        chosen_local_indices = sorted(
            rng.choice(n_total, size=n_keep, replace=False).tolist()
        )
        chosen_global_indices = [items[i][0] for i in chosen_local_indices]
        for i in chosen_local_indices:
            kept_b64_keys.append(items[i][1])

        task_summary[task_stem] = {
            "total_demos": n_total,
            "kept_demos": n_keep,
            "kept_task_demo_indices": chosen_local_indices,
            "kept_global_episode_indices": chosen_global_indices,
        }

    metadata = {
        "dataset_name": dataset_name,
        "subset_seed": int(subset_seed),
        "subset_fraction": float(subset_fraction),
        "total_episodes": sum(v["total_demos"] for v in task_summary.values()),
        "kept_episodes": len(kept_b64_keys),
        "tasks": task_summary,
    }

    log_dir = REPO_ROOT / "outputs" / "subset_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"member_seed{subset_seed}_frac{int(round(subset_fraction * 100))}.json"
    if not log_path.exists():
        log_path.write_text(json.dumps(metadata, indent=2))

    metadata["kept_b64_keys"] = tuple(kept_b64_keys)
    return metadata


def stratified_task_filter(traj, *, kept_b64_keys: tuple):
    allowed = tf.constant(list(kept_b64_keys), dtype=tf.string)
    first_action = tf.cast(traj["action"][0], tf.float32)
    b64_key = tf.io.encode_base64(tf.io.serialize_tensor(first_action), pad=True)
    return tf.reduce_any(tf.equal(allowed, b64_key))


def build_dataset_kwargs(subset_seed: int | None = None, subset_fraction: float = 0.85) -> dict:
    """Returns DATASET_KWARGS, optionally attaching a deterministic per-task demo filter."""
    kwargs = dict(DATASET_KWARGS)
    if subset_seed is not None and subset_fraction < 1.0:
        metadata = compute_stratified_subset(
            data_dir=kwargs["data_dir"],
            dataset_name=kwargs["name"],
            subset_seed=int(subset_seed),
            subset_fraction=float(subset_fraction),
        )
        kwargs["filter_functions"] = [
            ModuleSpec.create(
                stratified_task_filter,
                kept_b64_keys=metadata["kept_b64_keys"],
            )
        ]
    return kwargs
