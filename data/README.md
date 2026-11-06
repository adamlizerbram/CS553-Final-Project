# data (step 2)

Scripts to download and check LIBERO-Goal. Downloaded data goes in `data/libero_rlds/` and is ignored by git.

| File | What it is |
|---|---|
| `download_libero.sh` | Downloads LIBERO-Goal (about 1.8 GB) from Hugging Face |
| `check_libero_data.py` | Checks episode and task counts, image shapes and action ranges, and saves sample frames to `outputs/data_check/` |

## Dataset

We use `libero_goal_no_noops` from OpenVLA's [`openvla/modified_libero_rlds`](https://huggingface.co/datasets/openvla/modified_libero_rlds), pinned to commit `6ce6aaa`. It's the original LIBERO-Goal demos, already preprocessed by OpenVLA:
- images at 256×256 and rotated 180°, to match what our evaluation sees from the simulator
- steps where the robot doesn't move (no-ops) removed
- demos that failed when replayed removed
- saved in RLDS format, which Octo's data loader reads

| | |
|---|---|
| Episodes | 428 (33–50 per task, not 50 each, because failed demos were removed) |
| Tasks | 10 |
| Steps | 52,042 (episodes are 75–270 steps, 122 on average) |
| Cameras | `image` (main) and `wrist_image`, both 256×256 |
| Actions | 7 values: 6 for arm movement, in [-1, 1], then the gripper: -1 = open, +1 = close |

## Download

From the repo root, inside the `octo` env:

```bash
bash data/download_libero.sh
```

This downloads into `data/libero_rlds/`. To keep large files outside the repo (for example on a shared data disk), pass a folder. The script downloads there and links it to `data/libero_rlds`, so code finds it at the same path either way:

```bash
bash data/download_libero.sh /data2/<you>/libero_rlds
```

Running it again is safe. It only downloads missing files.

## Check

```bash
python data/check_libero_data.py
```

It takes a minute or two on the CPU. All checks should show `[PASS]`. Open the images in `outputs/data_check/` to confirm they're upright: in the main camera (left), the robot is at the top, behind the table.
