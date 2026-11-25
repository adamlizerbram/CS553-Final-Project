"""Fine-tuning config for Octo-Small 1.5 on LIBERO-Goal (16 GB RAM / 16 GB VRAM safe)."""

import sys
from pathlib import Path

from ml_collections import ConfigDict
from ml_collections.config_dict import FieldReference, placeholder

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.libero_dataset import IMAGE_SIZES, build_dataset_kwargs


def get_config(config_string="full,text_conditioned,0"):
    parts = config_string.split(",")
    mode = parts[0]
    task = parts[1]
    member_seed = int(parts[2]) if len(parts) >= 3 else 0
    subset_fraction = float(parts[3]) if len(parts) >= 4 else 0.85

    assert mode in ["full", "head_only", "head_mlp_only"]
    assert task in ["image_conditioned", "text_conditioned", "multimodal"]

    if mode == "full":
        frozen_keys = None
    elif mode == "head_only":
        frozen_keys = ("octo_transformer.*",)
    elif mode == "head_mlp_only":
        frozen_keys = (
            "octo_transformer.*",
            "heads_*.map_head.probe",
            "heads_*.map_head.MultiHeadDotProductAttention_0.*",
        )

    grad_accum = 4
    num_updates = 20000
    max_steps = FieldReference(num_updates * grad_accum)
    window_size = FieldReference(default=2)

    if task == "image_conditioned":
        goal_relabeling_strategy = "uniform"
        keep_image_prob = 1.0
    elif task == "text_conditioned":
        goal_relabeling_strategy = None
        keep_image_prob = 0.0
    elif task == "multimodal":
        goal_relabeling_strategy = "uniform"
        keep_image_prob = 0.5

    workspace_augment_kwargs = dict(
        random_resized_crop=dict(scale=[0.8, 1.0], ratio=[0.9, 1.1]),
        random_brightness=[0.1],
        random_contrast=[0.9, 1.1],
        random_saturation=[0.9, 1.1],
        random_hue=[0.05],
        augment_order=[
            "random_resized_crop",
            "random_brightness",
            "random_contrast",
            "random_saturation",
            "random_hue",
        ],
    )
    wrist_augment_kwargs = dict(
        random_brightness=[0.1],
        random_contrast=[0.9, 1.1],
        random_saturation=[0.9, 1.1],
        random_hue=[0.05],
        augment_order=[
            "random_brightness",
            "random_contrast",
            "random_saturation",
            "random_hue",
        ],
    )

    dataset_kwargs = build_dataset_kwargs(
        subset_seed=member_seed,
        subset_fraction=subset_fraction,
    )

    group_name = (
        f"ensemble_seed{member_seed}_85pct"
        if subset_fraction < 1.0
        else f"pilot_seed{member_seed}"
    )

    config = dict(
        pretrained_path="hf://rail-berkeley/octo-small-1.5",
        pretrained_step=placeholder(int),
        batch_size=8,  # 8 * grad_accumulation_steps (4) = effective batch size 32
        shuffle_buffer_size=2000,
        num_steps=max_steps,
        log_interval=100 * grad_accum,
        eval_interval=5000 * grad_accum,
        save_interval=5000 * grad_accum,
        save_dir=str(REPO_ROOT / "outputs" / "checkpoints"),
        seed=member_seed,
        subset_seed=member_seed,
        subset_fraction=subset_fraction,
        wandb=dict(
            project="cs553_octo_libero",
            group=group_name,
            entity=placeholder(str),
        ),
        dataset_kwargs=dataset_kwargs,
        modality=task,
        finetuning_mode=mode,
        window_size=window_size,
        optimizer=dict(
            learning_rate=dict(
                name="cosine",
                init_value=0.0,
                peak_value=3e-4,
                warmup_steps=1000,
                decay_steps=num_updates,
                end_value=0.0,
            ),
            weight_decay=0.01,
            clip_gradient=1.0,
            frozen_keys=frozen_keys,
            grad_accumulation_steps=grad_accum,
        ),
        val_kwargs=dict(
            val_shuffle_buffer_size=500,
            num_val_batches=8,
        ),
        viz_kwargs=dict(
            eval_batch_size=8,
            trajs_for_metrics=20,
            trajs_for_viz=4,
            samples_per_state=4,
        ),
        traj_transform_kwargs=dict(
            window_size=window_size,
            action_horizon=4,
            goal_relabeling_strategy=goal_relabeling_strategy,
            task_augment_strategy="delete_task_conditioning",
            task_augment_kwargs=dict(keep_image_prob=keep_image_prob),
        ),
        frame_transform_kwargs=dict(
            resize_size=dict(IMAGE_SIZES),
            image_augment_kwargs=dict(
                primary=workspace_augment_kwargs,
                wrist=wrist_augment_kwargs,
            ),
        ),
        frame_transform_threads=8,
    )
    return ConfigDict(config)
