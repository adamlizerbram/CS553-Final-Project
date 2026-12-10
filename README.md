# CS553-Final-Project

## Repo layout

Folders follow the steps in our project outline:

```
CS553-Final-Project/
├── README.md
├── requirements.txt     # every package pinned to a tested version
├── octo/                # Octo's code, git submodule (don't edit)
├── LIBERO/              # LIBERO simulator, git submodule (don't edit)
├── setup/               # step 1: env setup script, smoke test, JupyterHub notebook
├── data/                # step 2: download/prep scripts (datasets are gitignored)
├── training/            # steps 3–5: fine-tuning, member subsets, diversity check
├── evaluation/          # steps 6–9: eval loop, corruptions
├── analysis/            # step 10: statistics and figures
├── common/              # code shared across stages
└── outputs/             # checkpoints, logs, videos (gitignored, created on first run)
```

Each folder has a short README describing what goes in it.

## Octo + LIBERO Setup

| Path | What it is |
|---|---|
| `octo/` | Octo's code, as a git submodule pinned to commit `241fb35`. Don't edit it, so it stays identical to upstream. |
| `LIBERO/` | The LIBERO simulator, as a git submodule pinned to commit `8f1084e`. Don't edit it. |
| `requirements.txt` | Every package (Octo + LIBERO) pinned to a version we've confirmed works. Use this, **not** `octo/requirements.txt` or `LIBERO/requirements.txt`. |
| `setup/setup_env.sh` | Creates the `octo` conda env from `requirements.txt`, then installs Octo and LIBERO. |
| `setup/setup_libero.sh` | Adds LIBERO to an existing env, writes its config and runs a render test. Safe to re-run. |
| `setup/octo_smoke_test.py` | Checks that the env and model work. |
| `setup/libero_smoke_test.py` | Runs Octo for one LIBERO-Goal episode, saves a video and times it. |

## Requirements

- Linux (x86_64) with an NVIDIA GPU and a working driver (`nvidia-smi` should list your GPU)
- [conda](https://docs.conda.io/en/latest/miniconda.html) (Miniconda is fine)
- About 7 GB of disk for the env, plus about 1.5 GB for both model checkpoints

You don't need to install CUDA yourself. The CUDA 11 libraries come in through pip.

macOS, Windows and machines without an NVIDIA GPU won't work with `requirements.txt` as is.

## Setup

### 1. Clone with the submodules

```bash
git clone --recursive https://github.com/adamlizerbram/CS553-Final-Project.git
cd CS553-Final-Project
```

If you already cloned without `--recursive`, the `octo/` and `LIBERO/` folders will be empty. Fix it with:

```bash
git submodule update --init
```

### 2. Create the environment

```bash
bash setup/setup_env.sh
conda activate octo
```

This creates a conda env named `octo` with Python 3.10, installs everything in `requirements.txt` with `--no-deps`, installs Octo from `octo/`, then runs `setup/setup_libero.sh` to install LIBERO, write its config and test rendering. It should end with `[PASS] LIBERO works with MUJOCO_GL=egl` (or `osmesa`).

**Re-running `setup_env.sh` deletes and rebuilds an existing `octo` env.** To add LIBERO to an env you already have, see below.

<details>
<summary>Doing it by hand instead (e.g. your own env name or a venv)</summary>

```bash
conda create -n octo python=3.10
conda activate octo
pip install --no-deps -r requirements.txt
pip install -e ./octo --no-deps
CONDA_ENV=octo bash setup/setup_libero.sh
```

`--no-deps` matters. `requirements.txt` already lists every package, and without the flag pip can add or upgrade packages (from Octo's unpinned requirements, or `opencv-python` for robosuite) that break Octo. If your env has a different name, change `CONDA_ENV=octo`.
</details>

<details>
<summary>Already have the <code>octo</code> env from before LIBERO was added?</summary>

You don't need to rebuild it. From the repo root:

```bash
git pull
git submodule update --init
conda activate octo
pip install --no-deps -r requirements.txt
bash setup/setup_libero.sh
```

This adds LIBERO's packages without changing any of Octo's.
</details>

### 3. Run the smoke test

From the repo root:

```bash
python setup/octo_smoke_test.py
```

The first run downloads the octo-small checkpoint (about 550 MB) from Hugging Face. Expected output:

```
[PASS] Python version: 3.10.22
[PASS] Packages match requirements.txt: 177 pinned packages match
[PASS] JAX sees a GPU: cuda:0
[PASS] Load octo-small-1.5: hf://rail-berkeley/octo-small-1.5, 136.7M parameters
[PASS] Inference returns valid actions: actions (1, 4, 7), 359 ms per call

All checks passed. The Octo environment is ready.
```

The script exits with code 0 if everything passes and 1 if anything fails.

Options:

| Command | What it does |
|---|---|
| `python setup/octo_smoke_test.py --model base` | Test octo-base-1.5 instead (downloads about 810 MB) |
| `python setup/octo_smoke_test.py --cpu` | Skip the GPU check |

Some output is expected and harmless:
- A warning that `'observations' is missing items compared to example_batch` (the test only sends one camera image, and Octo fills in the rest).
- Parameter counts larger than the advertised 27M/93M. They include Octo's frozen T5 text encoder.

### 4. Run the LIBERO smoke test

This runs pretrained Octo-Small for one full LIBERO-Goal episode in the simulator, saves a video and prints how long it took. From the repo root:

```bash
python setup/libero_smoke_test.py
```

It sets the rendering variables from [Running LIBERO](#running-libero) itself, so you don't need to export them first. Expected output (timings from a lab workstation with an RTX A4000):

```
Task 0: 'open the middle drawer of the cabinet'
Failure after 300 steps
Video saved to .../outputs/smoke_test/task0_init0.mp4
Episode time: 17.7 s (300 steps, 75 Octo calls)
  first Octo call (includes one-time compile): 9.3 s
  other Octo calls: 3.2 s total, 44 ms each
  simulator + rendering: 5.2 s
Typical episode without the one-time compile: 8.4 s
```

**`Failure` is expected.** Pretrained Octo has never seen LIBERO, so it moves the arm but doesn't finish the task. The test checks that Octo and the simulator work together. Open the video to confirm the camera view is upright and the robot moves.

Options:

| Command | What it does |
|---|---|
| `python setup/libero_smoke_test.py --task 3` | Run a different LIBERO-Goal task (0–9) |
| `python setup/libero_smoke_test.py --init-state 5` | Start from a different initial layout of the scene |
| `python setup/libero_smoke_test.py --max-steps 100` | Shorter episode, for a quick check |
| `python setup/libero_smoke_test.py --out <folder>` | Save the video somewhere else (default `outputs/smoke_test/`) |

#### What the timing means for evaluation

The first Octo call includes JAX compiling the model, which happens once per run. After that, a 300-step episode takes about 8.4 s: 3.2 s in Octo and 5.2 s in the simulator. The two 5× methods (single×5, ensemble×5) make 5 Octo calls per step, which comes to about 21.5 s per episode.

| Method | Episodes | Time per episode | Total |
|---|---|---|---|
| single×1 | 2,400 | 8.4 s | 5.6 h |
| single×5 | 2,400 | ~21.5 s | 14.3 h |
| ensemble×5 | 2,400 | ~21.5 s | 14.3 h |
| 5 members individually | 1,000 | 8.4 s | 2.3 h |
| **Total** | **8,200** | | **~37 h in one process, ~6–9 h with 4–6 in parallel** |

Episodes are 12 settings (clean, 8 image corruptions, 3 language corruptions) × 200 for each method. These are upper estimates: successful episodes end before 300 steps, and single×5 can batch its 5 samples into one call. If you run the test on JupyterHub or the cluster, add your timing to issue 1.

## Running LIBERO

Set these **before** importing `libero`, `robosuite` or `jax`:

```bash
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl XLA_PYTHON_CLIENT_PREALLOCATE=false
```

In a notebook, put this in the first cell instead:

```python
import os
os.environ.update(MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", XLA_PYTHON_CLIENT_PREALLOCATE="false")
```

| Setting | Why |
|---|---|
| `MUJOCO_GL=egl`, `PYOPENGL_PLATFORM=egl` | Renders the simulator on the GPU without a display. If `setup_libero.sh` reported `osmesa` on your machine, use `osmesa` for both instead (slower, but works without GPU rendering). |
| `XLA_PYTHON_CLIENT_PREALLOCATE=false` | Stops JAX from reserving most of the GPU's memory at startup, so several jobs can share a GPU. |

`setup_libero.sh` writes LIBERO's config to `~/.libero/config.yaml`, pointing at the checkout it was run from. If you have more than one copy of the repo, the last one to run the script wins.

## Troubleshooting

| Failed check | Likely cause and fix |
|---|---|
| Python version | You're not in the env. Run `conda activate octo`. |
| Packages match requirements.txt | Something installed a different version. Run `pip install --no-deps -r requirements.txt` again, and don't run `pip install -r octo/requirements.txt`. |
| JAX sees a GPU | `nvidia-smi` should list a GPU. If it does, re-run `pip install --no-deps -r requirements.txt` to get the `+cuda11` jaxlib. |
| JAX sees a GPU fails with `CUDA_ERROR_OUT_OF_MEMORY` | Someone else is using that GPU (check `nvidia-smi`). Pick a free one, e.g. `CUDA_VISIBLE_DEVICES=1 python setup/octo_smoke_test.py`. |
| Load octo-small-1.5 | Usually no internet access to huggingface.co, or the disk is full (`df -h ~`). |
| `octo` import errors / empty `octo/` folder | The submodule wasn't cloned. Run `git submodule update --init`. |
| `No module named 'libero'` | LIBERO isn't installed in this env. Run `bash setup/setup_libero.sh` (with `CONDA_ENV=<name>` if your env isn't `octo`). |
| `setup_libero.sh` ends with `[FAIL] Neither EGL nor OSMesa rendering worked` | Read the error above it. EGL needs NVIDIA's EGL driver libraries and can fail on split (MIG) GPUs; try `MUJOCO_EGL_DEVICE_ID=<GPU index>`. OSMesa needs `libOSMesa` installed on the machine; ask the admin. If the error is `No module named 'libero'`, see the row above. |
| pip warns `robosuite 1.4.1 requires opencv-python, which is not installed` | Harmless. We install `opencv-python-headless`, the same `cv2` library without the GUI parts servers don't have. |

## Using a specific GPU

On shared machines, choose the GPU per command:

```bash
CUDA_VISIBLE_DEVICES=1 python setup/octo_smoke_test.py
```

## Generative AI

We used Claude and Gemini to assist with setting up the environment to run Octo and developing some of the project code.
