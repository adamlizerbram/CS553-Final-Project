# evaluation (steps 6–9)

Scripts that run Octo checkpoints in the LIBERO-Goal simulator and log every episode.

| File | What it is |
|---|---|
| `eval_ensemble.py` | **The script for Tasks 6–9.** Runs single×1, single×5 or an ensemble, on clean inputs or with a corruption or changed instruction. Resumable and shardable. |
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
- **Language settings (Task 9):** `--instruction-setting empty`, or
  `--instruction-setting paraphrase --instructions-file path/to/paraphrases.json`.
  The JSON maps task id (as a string) to the instruction, for example `{"0": "open the middle drawer of the cabinet", ...}`. Generate these files once, commit them, and never edit them afterwards.
- **Image corruptions (Task 8):** `--corruption <name> --severity <k>`. Not implemented yet; see Status.

Pilot and dry-run results go in their own folder (`--out-dir outputs/eval_pilot`) so they never get mixed with the real data.

## Output layout

Default: `outputs/eval_ensemble/<setting>/<condition>/task{TT}_init{II}.json`, for example `clean/single5_m0/task07_init03.json`. One file per episode:

| Field | Meaning |
|---|---|
| `setting`, `condition`, `member`, `checkpoints`, `step` | what was run (`member` is empty for ensembles) |
| `task_id`, `task_name`, `init_state` | which task and LIBERO initial state (0–19) |
| `instruction`, `original_instruction`, `instruction_setting` | the instruction actually used, and the original |
| `corruption`, `severity`, `seed`, `exec_horizon` | run options |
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
- **Not implemented:** image corruptions. `apply_corruption()` in `eval_ensemble.py` is a stub that raises `NotImplementedError`. Task 8's owner fills it in. It must be deterministic: seed per-frame noise from `(episode_seed, frame_index)` and anything fixed per episode (such as the occlusion position) from `episode_seed` alone. `imagecorruptions` uses NumPy's global random state, so seed it explicitly before each call. Install it with `pip install --no-deps imagecorruptions` and add only the missing pieces by hand, so it can't change the pinned packages.

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| `No such file ... config.json` | `--checkpoints` points at the wrong folder; it must be the folder that contains `config.json` |
| Script finishes instantly | every episode in that shard already exists (resume) |
| `NotImplementedError: Image corruptions are Task 8` | expected until the hook is written |
| EGL errors / blank images | the rendering variables above aren't set for this machine |
| `ModuleNotFoundError: eval_libero` | run from the repo root; the script expects `eval_libero.py` in the same folder |
| `--instruction-setting ... needs --instructions-file` | pass the JSON file for anything other than `original` and `empty` |
