#!/usr/bin/env bash
# Creates the "octo" conda env with GPU JAX. From the repo root:
#   git submodule update --init && bash setup/setup_env.sh
set -euo pipefail

cd "$(dirname "$0")/.."  # run from the repo root wherever this is called from

ENV=octo
conda create -y -n "$ENV" python=3.10
PIP="conda run -n $ENV --no-capture-output pip"

# requirements.txt pins every package to a known-working version
# (Octo's own requirements are unpinned and newer releases break it)
$PIP install -r requirements.txt
$PIP install -e ./octo --no-deps

conda run -n "$ENV" python -c "import jax; print('JAX devices:', jax.devices())"
