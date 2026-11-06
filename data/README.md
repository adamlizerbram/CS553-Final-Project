# data (step 2)

Scripts to download and check LIBERO-Goal. Downloaded data goes in `data/libero_rlds/` and is ignored by git.

| File | What it is |
|---|---|
| `download_libero.sh` | Downloads LIBERO-Goal (about 1.8 GB) from Hugging Face |
| `check_libero_data.py` | Checks episode and task counts, image shapes and action ranges, and saves sample frames to `outputs/data_check/` |
| `check_octo_loader.py` | Loads one training batch with Octo's own data loader, using our settings in `common/libero_dataset.py` |
| `compare_sim_vs_dataset.py` | Saves simulator frames (after our evaluation preprocessing) next to dataset frames, to confirm training and evaluation images match |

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

### Octo's data loader

```bash
python data/check_octo_loader.py
```

This reads the data the way fine-tuning will. Expected output:

```
Observation:
  image_primary: (104, 2, 256, 256, 3)
  image_wrist: (104, 2, 128, 128, 3)
  timestep_pad_mask: (104, 2)
Action: (104, 2, 4, 7)  (frames, history, action chunk, action values)
Instruction: put the bowl on the stove
Dataset: 428 episodes, 52042 steps
```

The first number (frames in the batch) and the instruction change from run to run. The rest should match. The first time it runs, Octo saves the action statistics it computed as a `dataset_statistics_*.json` file next to the data.

### Training vs. evaluation images

```bash
python data/compare_sim_vs_dataset.py
```

This saves `outputs/data_check/compare_task0.png` to `compare_task2.png`, with the simulator on top and the dataset below. They should look the same (orientation, colors, sharpness), with objects in slightly different places because each starts from a different layout. The printed mean colors should be within about 1 of each other, for example:

```
mean color (R, G, B)  simulator [125.1 116.9 106.2]  dataset [125.7 117.5 106.8]
```

You can ignore the Gym deprecation message and `datasets path .../libero_hdf5 does not exist` warnings. That folder is for LIBERO's original dataset, which we don't use.
