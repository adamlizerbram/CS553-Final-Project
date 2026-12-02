# setup (step 1)

Environment checks and setup records. See the [main README](../README.md) for setup steps.

| File | What it is |
|---|---|
| `setup_env.sh` | Creates the `octo` conda env from `requirements.txt`, then installs Octo and LIBERO. Run from the repo root: `bash setup/setup_env.sh` |
| `setup_libero.sh` | Adds LIBERO to an existing env, writes `~/.libero/config.yaml` and runs a render test. Safe to re-run: `bash setup/setup_libero.sh` |
| `octo_smoke_test.py` | Checks Python, package versions, GPU, model loading and inference. Run from the repo root: `python setup/octo_smoke_test.py` |
| `libero_smoke_test.py` | Runs pretrained Octo-Small for one LIBERO-Goal episode, saves a video to `outputs/smoke_test/` and prints timing. Run from the repo root: `python setup/libero_smoke_test.py` |
| `octo_setup_jupyterhub.ipynb` | Step-by-step setup on JupyterHub, with saved outputs from a working run |
