#!/usr/bin/env bash
# Adds the LIBERO simulator to the existing "octo" conda env, then verifies it.
# Run from anywhere (it cd's to the repo root). Safe to re-run.
#
#   bash setup/setup_libero.sh                 # uses env "octo"
#   CONDA_ENV=myenv bash setup/setup_libero.sh       # different env name
#
# Design notes (read these if something breaks):
#  * LIBERO is installed with --no-deps. Its own requirements.txt pins old
#    numpy/torch/cloudpickle/etc. and would overwrite the Octo pins.
#  * Every other install uses `-c` with the pins from requirements.txt, so pip
#    can never change a package Octo depends on. A conflict fails loudly
#    instead of silently breaking Octo.
#  * torch is CPU-only. LIBERO only uses it to torch.load() initial states, and
#    CUDA torch would drag in CUDA 12 libs that fight JAX's CUDA 11 libs.
#    torch must also stay <2.6 (2.6 changed torch.load defaults, breaking LIBERO).
#  * The submodule dir MUST be named "LIBERO" (uppercase). A lowercase "libero/"
#    at the repo root would shadow the installed `libero` Python package.
#  * LIBERO prompts on stdin the first time it is imported if ~/.libero/config.yaml
#    is missing. That hangs notebooks and scripts, so we write the file ourselves.
set -euo pipefail

CONDA_ENV="${CONDA_ENV:-octo}"
cd "$(dirname "${BASH_SOURCE[0]}")/.."
ROOT="$PWD"

PIP="conda run -n $CONDA_ENV --no-capture-output pip"
PY="conda run -n $CONDA_ENV --no-capture-output python"

step() { printf '\n==> %s\n' "$*"; }

# ---------------------------------------------------------------- 1. source
step "1/6 Getting LIBERO source into ./LIBERO"
if [ ! -f LIBERO/setup.py ]; then
    git submodule update --init LIBERO
fi

# ----------------------------------------------------------- 2. constraints
step "2/6 Building constraints from requirements.txt"
CONSTRAINTS="$(mktemp)"
# keep only plain `name==version` lines (pip rejects URL pins / options in -c files)
grep -E '^[A-Za-z0-9_.-]+==' requirements.txt > "$CONSTRAINTS"
echo "$(wc -l < "$CONSTRAINTS") pins will be protected"

# --------------------------------------------------------------- 3. install
step "3/6 Installing LIBERO and simulator dependencies"
$PIP install -e ./LIBERO --no-deps --config-settings editable_mode=compat
$PIP install --no-deps "robosuite==1.4.1"
# pip warns "robosuite requires opencv-python": headless is the same cv2 without GUI libs; safe to ignore
$PIP install -c "$CONSTRAINTS" \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    "torch==2.5.1+cpu" \
    "mujoco==2.3.7" \
    "bddl==1.0.1" \
    "easydict==1.9" \
    "numba==0.59.1" \
    "opencv-python-headless==4.10.0.84" \
    pynput future

# ------------------------------------------------------------------ 4. config
step "4/6 Writing LIBERO config (avoids the interactive first-import prompt)"
mkdir -p "$HOME/.libero"
BR="$ROOT/LIBERO/libero/libero"
cat > "$HOME/.libero/config.yaml" <<EOF
benchmark_root: $BR
bddl_files: $BR/bddl_files
init_states: $BR/init_files
datasets: $ROOT/data/libero_hdf5
assets: $BR/assets
EOF
echo "wrote $HOME/.libero/config.yaml (points at this checkout: $ROOT)"
mkdir -p "$ROOT/data/libero_hdf5"   # LIBERO warns if this is missing; we don't use its datasets
$PY -m robosuite.scripts.setup_macros </dev/null >/dev/null 2>&1 || true   # silences a harmless robosuite warning; </dev/null: on re-runs it asks "overwrite?" and would hang

# ------------------------------------------------- 5. did we break Octo?
step "5/6 Checking Octo pins are untouched"
$PY -c "import sys; sys.path.insert(0, 'setup'); import octo_smoke_test as t; print(t.check_requirements())"

# ------------------------------------------------------- 6. LIBERO sim test
step "6/6 Running LIBERO simulation test (tries EGL, then OSMesa)"
TEST="$(mktemp --suffix=.py)"
cat > "$TEST" <<'PYEOF'
import os
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import numpy as np
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

suite = benchmark.get_benchmark_dict()["libero_goal"]()
task = suite.get_task(0)
bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
env.seed(0)
env.reset()
obs = env.set_init_state(suite.get_task_init_states(0)[0])
for _ in range(5):
    obs, reward, done, info = env.step([0, 0, 0, 0, 0, 0, -1])
img, wrist = obs["agentview_image"], obs["robot0_eye_in_hand_image"]
assert img.shape == (256, 256, 3) and wrist.shape == (256, 256, 3), (img.shape, wrist.shape)
assert img.std() > 1.0, "rendered image is blank; rendering backend is not working"
env.close()
print(f"task: {task.language!r} | {len(suite.get_task_names())} tasks in libero_goal | image {img.shape}")
PYEOF

GL_OK=""
for gl in egl osmesa; do
  echo "--- trying MUJOCO_GL=$gl"
  if OUT="$(MUJOCO_GL=$gl PYOPENGL_PLATFORM=$gl $PY "$TEST" 2>&1)"; then
    echo "$OUT" | tail -n 3
    GL_OK="$gl"
    break
  else
    echo "$OUT" | tail -n 6
  fi
done
rm -f "$TEST" "$CONSTRAINTS"

echo
if [ -n "$GL_OK" ]; then
  echo "[PASS] LIBERO works with MUJOCO_GL=$GL_OK"
  echo
  echo "Set these before importing libero/robosuite (shell, or first notebook cell):"
  echo "  export MUJOCO_GL=$GL_OK PYOPENGL_PLATFORM=$GL_OK XLA_PYTHON_CLIENT_PREALLOCATE=false"
  echo "  # notebook:  import os; os.environ.update(MUJOCO_GL='$GL_OK', PYOPENGL_PLATFORM='$GL_OK', XLA_PYTHON_CLIENT_PREALLOCATE='false')"
else
  echo "[FAIL] Neither EGL nor OSMesa rendering worked. Output of both attempts is above."
  echo "  EGL: needs the NVIDIA EGL driver libs; can fail on MIG-partitioned GPUs."
  echo "       Try MUJOCO_EGL_DEVICE_ID=<n> (n = GPU index) and re-run the test."
  echo "  OSMesa: needs libOSMesa on the machine (apt: libosmesa6); ask the cluster admin if missing."
  exit 1
fi
