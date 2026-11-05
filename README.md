# CS553-Final-Project

## Repo layout

Folders follow the steps in our project outline:

```
CS553-Final-Project/
├── README.md
├── requirements.txt     # every package pinned to a tested version
├── setup_env.sh         # creates the octo conda env
├── external/            # third-party code as git submodules (don't edit)
│   └── octo/
├── setup/               # step 1: smoke test, JupyterHub setup notebook
├── data/                # step 2: download/prep scripts (datasets are gitignored)
├── training/            # steps 3–5: fine-tuning, member subsets, diversity check
├── evaluation/          # steps 6–9: eval loop, corruptions
├── analysis/            # step 10: statistics and figures
├── common/              # code shared across stages
└── outputs/             # checkpoints, logs, videos (gitignored, created on first run)
```

Each folder has a short README describing what goes in it.

## Octo Setup

| Path | What it is |
|---|---|
| `external/octo/` | Octo's code, as a git submodule pinned to commit `241fb35`. Don't edit it, so it stays identical to upstream. |
| `requirements.txt` | Every package pinned to a version we've confirmed works. Use this, **not** `external/octo/requirements.txt`. |
| `setup_env.sh` | Creates the `octo` conda env from `requirements.txt`. |
| `setup/octo_smoke_test.py` | Checks that the env and model work. |

## Requirements

- Linux (x86_64) with an NVIDIA GPU and a working driver (`nvidia-smi` should list your GPU)
- [conda](https://docs.conda.io/en/latest/miniconda.html) (Miniconda is fine)
- About 6 GB of disk for the env, plus about 1.5 GB for both model checkpoints

You don't need to install CUDA yourself. The CUDA 11 libraries come in through pip.

macOS, Windows and machines without an NVIDIA GPU won't work with `requirements.txt` as is.

## Setup

### 1. Clone with the submodules

```bash
git clone --recursive https://github.com/adamlizerbram/CS553-Final-Project.git
cd CS553-Final-Project
```

If you already cloned without `--recursive`, the `external/octo/` folder will be empty. Fix it with:

```bash
git submodule update --init
```

### 2. Create the environment

```bash
bash setup_env.sh
conda activate octo
```

This creates a conda env named `octo` with Python 3.10, installs `requirements.txt`, then installs Octo from `external/octo/` with `--no-deps`.

<details>
<summary>Doing it by hand instead (e.g. your own env name or a venv)</summary>

```bash
conda create -n octo python=3.10
conda activate octo
pip install -r requirements.txt
pip install -e ./external/octo --no-deps
```

`--no-deps` matters. Without it, pip reads Octo's own unpinned requirements and can upgrade packages to versions that break Octo.
</details>

<details>
<summary>Already set up before Octo moved to <code>external/octo/</code>?</summary>

Your env still points at the old `octo/` folder, so `import octo` fails after you pull. From the repo root, with the env active:

```bash
git pull
git submodule update --init
pip install -e ./external/octo --no-deps
python setup/octo_smoke_test.py
```

Git may leave an empty `octo/` folder behind; it's safe to delete.
</details>

### 3. Run the smoke test

From the repo root:

```bash
python setup/octo_smoke_test.py
```

The first run downloads the octo-small checkpoint (about 550 MB) from Hugging Face. Expected output:

```
[PASS] Python version: 3.10.22
[PASS] Packages match requirements.txt: 147 pinned packages match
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

## Troubleshooting

| Failed check | Likely cause and fix |
|---|---|
| Python version | You're not in the env. Run `conda activate octo`. |
| Packages match requirements.txt | Something installed a different version. Run `pip install -r requirements.txt` again, and don't run `pip install -r external/octo/requirements.txt`. |
| JAX sees a GPU | `nvidia-smi` should list a GPU. If it does, re-run `pip install -r requirements.txt` to get the `+cuda11` jaxlib. |
| JAX sees a GPU fails with `CUDA_ERROR_OUT_OF_MEMORY` | Someone else is using that GPU (check `nvidia-smi`). Pick a free one, e.g. `CUDA_VISIBLE_DEVICES=1 python setup/octo_smoke_test.py`. |
| Load octo-small-1.5 | Usually no internet access to huggingface.co, or the disk is full (`df -h ~`). |
| `octo` import errors / empty `external/octo/` folder | The submodule wasn't cloned, or your env still points at the old `octo/` folder. See the setup steps above. |

## Using a specific GPU

On shared machines, choose the GPU per command:

```bash
CUDA_VISIBLE_DEVICES=1 python setup/octo_smoke_test.py
```
