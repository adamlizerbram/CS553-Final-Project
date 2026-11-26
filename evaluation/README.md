# evaluation (steps 6–9)

Scripts that run Octo checkpoints in the LIBERO-Goal simulator and log every episode.

| File | What it is |
|---|---|
| `eval_ensemble.py` | **The script for Tasks 6–9.** Runs single×1, single×5 or an ensemble, on clean inputs or with a corruption or changed instruction. Resumable and shardable. |
| `frame_corruptions.py` | **Task 8 image corruptions** (gaussian noise, motion blur, JPEG, gray-square occlusion), seeded per episode. Imported by `eval_ensemble.py`. |
| `run_corruptions.sh` | Runs one condition over the corruption settings (severity 2 first), 3 shards at a time. Resumable. Usage is in its header and below. |
| `run_language.sh` | Runs one condition over the Task 9 language settings (paraphrase, typo, empty). Resumable. |
| `make_typo_instructions.py` | Generated `instructions/typos.json` once (seed 0). Do not regenerate. |
| `instructions/` | **Frozen** `paraphrases.json` and `typos.json`: one instruction per task id. Never edit after results exist. |
| `check_corruptions.py` | Writes a picture of every setting and runs determinism checks. Run it before any corruption run. |
| `check_corruption_effect.py` | **Diagnostic, not a result.** Measures how much the model's predicted actions change under each corruption, with blank-camera controls, so you can tell whether a flat success rate means "robust" or "the corruption isn't used". Run it once per checkpoint before spending hours on corrupted runs. See "Does the corruption reach the model?" below. |
| `eval_libero.py` | Original pilot evaluation of one checkpoint (all 10 tasks × 20 episodes, one JSON). `eval_ensemble.py` imports its environment and preprocessing helpers, so don't rename or restructure it without telling the group. |

The aggregation rule lives in [`../common/aggregation.py`](../common/aggregation.py).

## Rules, version v1 (frozen)

Fixed before any real results existed. If any of these change, bump `RULES_VERSION` in `common/aggregation.py` and tell the group, because every log records the version.

- **Continuous dims:** execute the medoid action chunk (smallest summed L2 distance to the other candidates).
- **Gripper:** strict majority vote across all candidates, separately at each of the 4 chunk steps. `gripper > 0` means close. Odd candidate count only (no tiebreak). This applies to **every** condition, so single×1 also uses a ±1 gripper.
- **Chunk execution:** all 4 actions, no temporal ensembling.
- **Disagreement:** mean pairwise L2 distance between candidates on the 6 continuous dims. For single×5 it is the within-model spread; for the ensemble it is between-member disagreement; for single×1 it is 0.
- **Episode-level scores:** both the mean and the max of the per-step disagreement are saved and will both be reported.

## Conditions

| `--condition` | What it does | Checkpoints to pass |
|---|---|---|
| `single1` | One member, one sample per step. `--member K` picks which checkpoint (default 0). Use this for the individual members too. | 1 or more (uses `--member`) |
| `single5` | One member, 5 samples per step with different random keys, then aggregate | 1 or more (uses `--member`) |
| `ensemble` | N members, one sample each per step, then aggregate. Each member is unnormalized with its **own** statistics. | 5 (or 3 for the optional size curve) |

Settings (the `<setting>` folder name): `clean`, `<corruption>_sev<k>` (Task 8), or the `--instruction-setting` name (Task 9).

## Before you run

1. `git pull`, then activate the env: `conda activate octo`.
2. Set the rendering variables for your machine **before** running:

   | Machine | Variables |
   |---|---|
   | Linux with working NVIDIA EGL | `export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl XLA_PYTHON_CLIENT_PREALLOCATE=false` |
   | NVIDIA Blackwell card (RTX 50-series) | the above plus `export JAX_PLATFORMS=cpu` (Octo's pinned JAX can't use these GPUs; the model runs on the CPU) |
   | Windows + WSL2 | the above plus `export GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA` for GPU rendering |
   | No EGL anywhere | `MUJOCO_GL=osmesa` and `PYOPENGL_PLATFORM=osmesa` (slow, CPU rendering) |

   Saving these lines in a file such as `~/octo_env.sh` and running `source ~/octo_env.sh` saves retyping.
3. Each checkpoint folder must contain `config.json`, `dataset_statistics.json`, `example_batch.msgpack` and the step folder (for example `80000/`). Checkpoints are not in git; keep them outside the repo (for example `~/checkpoints/<run>/`). Pass `--step` to say which step to load.
4. Run everything from the repo root, inside `tmux` for anything longer than a few minutes.

## Commands

Quick test first (a few minutes). Write it to a throwaway folder, check the files look sane, then delete it:

```bash
CK=~/checkpoints/<run>
python evaluation/eval_ensemble.py --condition single1 --checkpoints $CK --step 80000 \
    --tasks 7 --num-episodes 2 --out-dir outputs/eval_test
rm -rf outputs/eval_test
```

A full clean condition (10 tasks × 20 initial states = 200 episodes) as 3 parallel shards:

```bash
mkdir -p logs
for i in 0 1 2; do
  python evaluation/eval_ensemble.py --condition single5 --checkpoints $CK --step 80000 \
      --shard $i/3 > logs/single5_$i.log 2>&1 &
done; wait
```

- **Resuming:** if anything stops, rerun the same command. Episodes whose file already exists are skipped, and files are written atomically, so at most the episodes in flight are lost. If a rerun prints almost nothing, it's already done.
- **Several machines:** `--shard i/N` takes every N-th episode, where N is the **total** number of processes across all machines. For example, with 2 machines × 3 processes use `N=6`: machine A runs shards `0/6`, `1/6`, `2/6`, and machine B runs `3/6`, `4/6`, `5/6`. Never give the same shard to two machines. Then copy the output folders together (file names are unique per episode).
- **Individual members:** `--condition single1 --member K --checkpoints M0 M1 M2 M3 M4`.
- **Ensemble:** `--condition ensemble --checkpoints M0 M1 M2 M3 M4`.
- **Language settings (Task 9):** `bash evaluation/run_language.sh single1 80000 $CK` runs `paraphrase`, `typo` and `empty` in turn (3 shards each). By hand: `--instruction-setting empty`, or `--instruction-setting paraphrase --instructions-file evaluation/instructions/paraphrases.json` (likewise `typo` with `typos.json`). The files map task id (as a string) to the instruction. The paraphrases were written once and checked by hand against the originals; the typos come from `make_typo_instructions.py` (seed 0, about 20% of words, one swap or dropped letter each). Both are committed and frozen. Each log records the `instruction` used and the `original_instruction`.
- **Image corruptions (Task 8):** `--corruption gaussian_noise|motion_blur|jpeg_compression|occlusion --severity 2|4`. 8 settings in total; each writes to its own `<corruption>_sev<k>/` folder. See "Image corruptions" below.

Pilot and dry-run results go in their own folder (`--out-dir outputs/eval_pilot`) so they never get mixed with the real data.

## Image corruptions (Task 8)

One-time setup in the `octo` env. Install the package **without dependencies**, so it can't change the pinned packages (its normal install pulls a second OpenCV):

```bash
pip install --no-deps imagecorruptions
grep -E '^[A-Za-z0-9_.-]+==' requirements.txt | tr -d '\r' > /tmp/pins.txt
pip install -c /tmp/pins.txt scikit-image     # the package needs it; the pins stop anything else from changing
python -c "import imagecorruptions; print('ok')"     # if this fails, paste the error; a missing dependency may need a pinned install
python evaluation/check_corruptions.py               # looks at a real frame; add --synthetic if the simulator isn't set up
```

Open `outputs/corruption_check/corruption_grid.png` and look at it: the 8 settings should look like mild-to-strong versions of what they're named after, and the robot arm should still be visible in severity 2. Every line of the printed checks should say PASS.

To run a whole condition over all settings (severity 2 first, then 4), inside tmux:

```bash
bash evaluation/run_corruptions.sh single1 80000 "2 4" $CK       # about 6 h on a 12-core PC (estimate)
bash evaluation/run_corruptions.sh single5 80000 "2" $CK         # about 7-10 h; run "4" separately or on another machine
bash evaluation/run_corruptions.sh ensemble 80000 "2 4" M0 M1 M2 M3 M4
```

`CORRUPTIONS="motion_blur"` limits it to some corruptions, `SHARDS=2` changes the parallelism, `DRY_RUN=1` prints the commands. One setting by hand (3 shards):

```bash
for i in 0 1 2; do
  python evaluation/eval_ensemble.py --condition single1 --checkpoints $CK --step 80000 \
      --corruption gaussian_noise --severity 2 --shard $i/3 > logs/gn2_s1_$i.log 2>&1 &
done; wait
```

Frozen spec v1 (logged as `corruption_version` in every episode file; the full text is in `frame_corruptions.py`):
- Applied to the **main camera only**, after the Task 2 preprocessing. The wrist camera is untouched.
- Deterministic given (corruption, severity, episode, frame), so every method sees the same corruption parameters and noise stream in the same episode. The frames still differ between methods, because each drives the arm differently.
- **gaussian_noise:** new noise each frame. **motion_blur:** one blur direction for the whole episode. **jpeg_compression:** no randomness. **occlusion:** a gray square covering 10% (severity 2) or 25% (severity 4) of the image, at a position fixed for the episode.
- Severities 2 and 4 only for the study. The three library corruptions accept 1-5 for experiments; occlusion accepts 2 and 4.

## Does the corruption reach the model? (diagnostic)

A corrupted run that shows no drop in success is ambiguous: the model may be robust, or the corruption may not matter to it. `check_corruption_effect.py` separates the two **before** you commit hours to the long runs. It loads one checkpoint and one environment, plays a few clean chunks to reach a mid-task state, then asks the model for an action chunk on the clean frames and again on each of the 8 corrupted versions, **with the same random key every time**. It prints how far the predicted continuous actions move. Two controls show what a big change looks like: a blank main camera and a blank wrist camera. A clean sample with a different key gives the noise floor (the change from sampling randomness alone).

```bash
mkdir -p logs
python evaluation/check_corruption_effect.py --checkpoint $CK --step 80000 --task 7 --states 10 2>&1 | tee logs/corruption_effect.log
```

About 1-2 minutes on a CPU. Options: `--task` (default 0), `--states` (default 5), `--warmup-chunks` (default 5). It writes nothing to `outputs/` and is not part of any result.

How to read it (`ratio` = change / noise floor):
- A corruption's change above 0 that grows from severity 2 to 4 means the corrupted image does reach the model. Because the key is shared, a model that never saw the change would score exactly 0.
- A ratio well below 1 means the change is smaller than ordinary sampling randomness: the model is robust to it, or does not lean on the main camera.
- Compare the two controls. If blanking the main camera moves the output less than blanking the wrist camera, the model is driven mostly by the wrist view, and main-camera corruptions will not hurt it much.

Result on member 0 (step 80000, one task, 5 states, one sample each; rough, rerun with `--states 10` for a number to quote):

| Variant | Mean abs. change | Ratio to noise floor |
|---|---|---|
| gaussian noise sev 2 / 4 | 0.0062 / 0.0149 | 0.21 / 0.51 |
| motion blur sev 2 / 4 | 0.0060 / 0.0090 | 0.21 / 0.31 |
| JPEG sev 2 / 4 | 0.0019 / 0.0036 | 0.07 / 0.12 |
| occlusion sev 2 / 4 | 0.0033 / 0.0106 | 0.11 / 0.37 |
| **blank main camera** | 0.0197 | 0.68 |
| **blank wrist camera** | 0.3347 | 11.52 |

The corruptions do reach the model, but this fine-tuned model depends about 17× more on the wrist camera than on the main camera. That matches the flat single×1 image-corruption results (73-84.5% against 80.5% clean). Whether to report this as a negative result and/or also corrupt the wrist camera is **a group decision**; do not start single×5 or ensemble image-corruption runs until it is made.

## Output layout

Default: `outputs/eval_ensemble/<setting>/<condition>/task{TT}_init{II}.json`, for example `clean/single5_m0/task07_init03.json`. One file per episode:

| Field | Meaning |
|---|---|
| `setting`, `condition`, `member`, `checkpoints`, `step` | what was run (`member` is empty for ensembles) |
| `task_id`, `task_name`, `init_state` | which task and LIBERO initial state (0–19) |
| `instruction`, `original_instruction`, `instruction_setting` | the instruction actually used, and the original |
| `corruption`, `severity`, `corruption_version`, `seed`, `exec_horizon` | run options (`corruption_version` must be `v1`) |
| `rules_version` | must be `v1` for real results |
| `success`, `length` | outcome and number of simulator steps (300 = timed out) |
| `disagreement_mean`, `disagreement_max` | episode-level scores (see rules) |
| `elapsed_sec` | wall-clock time for the episode |
| `steps` | per chunk: `step`, `disagreement`, `gripper_split`, `medoid`, `actions` (the executed actions) |

Results are deterministic per episode: the random key comes from (seed, task, initial state), so run order and sharding don't matter. Different hardware can still give slightly different rollouts, because CPU and GPU round differently.

## Timing reference

Measured on a 12-core Ryzen 9 9900X (WSL2, Octo on CPU, 3 episodes at once), pilot checkpoint, clean inputs:

| Condition | Mean per episode | 200 episodes |
|---|---|---|
| single×1 | 28 s | ~31 min |
| single×5 | 76 s | ~84 min |

Ensemble should cost about the same as single×5 (5 Octo calls per step). Corrupted settings will probably be slower, because more episodes fail and run the full 300 steps. GPU machines should be faster in the Octo part.

## Status

- **Verified (pilot checkpoint):** single×1 and single×5, clean, sharded, resumable.
- **Not yet verified:** `--condition ensemble` with real members (only the plumbing can be tested with one checkpoint repeated), `--instruction-setting` with a file, and `--instruction-setting empty` (check that Octo's tokenizer accepts an empty string).
- **Image corruptions:** `check_corruptions.py` passes on a real LIBERO frame, and a short real run (motion blur, severity 4, single×1) completed at about 0.225 s per step against 0.19 for clean, so the corruption itself adds roughly 15%. Single×1 has since been run on member 0 for all 8 settings (73-84.5% against 80.5% clean). `check_corruption_effect.py` shows why the drop is small (see the diagnostic section). Single×5 and ensemble image-corruption runs are on hold pending the group decision.

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| `No such file ... config.json` | `--checkpoints` points at the wrong folder; it must be the folder that contains `config.json` |
| Script finishes instantly | every episode in that shard already exists (resume) |
| `the 'imagecorruptions' package is not importable` | run `pip install --no-deps imagecorruptions` in the `octo` env |
| `No module named 'skimage'` when importing imagecorruptions | `pip install -c /tmp/pins.txt scikit-image`, where `/tmp/pins.txt` is the `name==version` lines of `requirements.txt` (so no pinned package can change) |
| pip warns `imagecorruptions requires opencv-python` | harmless. `opencv-python-headless` already provides `cv2`; do **not** install `opencv-python` as well |
| `No module named 'pkg_resources'` | handled automatically by `frame_corruptions.py` (newer setuptools dropped it); no action needed |
| `check_corruption_effect.py` ends with all ratios near 0 and the blank-camera controls also near 0 | the model is not receiving the changed frames; stop and check `frame_corruptions.py` and the camera keys before any long run |
| `expected a uint8 (H, W, 3) image` | the preprocessed frame has a different format; paste the dtype and shape from the message |
| EGL errors / blank images | the rendering variables above aren't set for this machine |
| `ModuleNotFoundError: eval_libero` | run from the repo root; the script expects `eval_libero.py` in the same folder |
| `--instruction-setting ... needs --instructions-file` | pass the JSON file for anything other than `original` and `empty` |
