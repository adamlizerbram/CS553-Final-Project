"""Smoke test for the Octo environment.

Checks, in order:
  1. Python version is 3.10
  2. Installed packages match the pins in requirements.txt
  3. JAX can see a GPU
  4. Octo imports and a pretrained checkpoint loads from Hugging Face
  5. Inference on a dummy image + instruction returns valid actions

Usage (from the repo root, inside the octo env):
  python setup/octo_smoke_test.py                # octo-small-1.5 on GPU
  python setup/octo_smoke_test.py --model base   # octo-base-1.5
  python setup/octo_smoke_test.py --cpu          # skip the GPU check
"""

import argparse
import os
import re
import sys
import time
from importlib import metadata
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")  # silence TensorFlow startup noise
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

REQUIREMENTS = Path(__file__).resolve().parents[1] / "requirements.txt"
MODELS = {
    "small": "hf://rail-berkeley/octo-small-1.5",
    "base": "hf://rail-berkeley/octo-base-1.5",
}

failures = []


def check(name, fn):
    """Run one check, print PASS/FAIL, and record failures."""
    print(f"[....] {name}", end="\r", flush=True)
    try:
        detail = fn()
        print(f"[PASS] {name}" + (f": {detail}" if detail else ""))
        return True
    except Exception as e:
        print(f"[FAIL] {name}: {type(e).__name__}: {e}")
        failures.append(name)
        return False


def normalize(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def check_python():
    version = sys.version_info
    if (version.major, version.minor) != (3, 10):
        raise RuntimeError(f"found Python {version.major}.{version.minor}, need 3.10")
    return sys.version.split()[0]


def check_requirements():
    mismatches = []
    pinned = 0
    for line in REQUIREMENTS.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith(("#", "-")) or "==" not in line:
            continue
        name, wanted = line.split("==", 1)
        pinned += 1
        try:
            installed = metadata.version(name)
        except metadata.PackageNotFoundError:
            mismatches.append(f"{name} (missing, want {wanted})")
            continue
        if normalize(installed) != normalize(wanted):
            mismatches.append(f"{name} {installed} (want {wanted})")
    if mismatches:
        shown = ", ".join(mismatches[:10])
        more = f", ... and {len(mismatches) - 10} more" if len(mismatches) > 10 else ""
        raise RuntimeError(
            f"{len(mismatches)} package(s) differ from requirements.txt: {shown}{more}"
        )
    return f"{pinned} pinned packages match"


def check_gpu():
    import jax

    gpus = [d for d in jax.devices() if d.platform == "gpu"]
    if not gpus:
        raise RuntimeError(
            f"JAX only sees {jax.devices()}. Check that the NVIDIA driver works "
            "(nvidia-smi) and that jaxlib is the +cuda11 build"
        )
    import jax.numpy as jnp

    x = jnp.ones((1000, 1000))
    (x @ x).block_until_ready()
    return ", ".join(str(d) for d in gpus)


def load_model(path):
    from octo.model.octo_model import OctoModel

    return OctoModel.load_pretrained(path)


def check_inference(model):
    import jax
    import numpy as np

    # One fake 256x256 camera frame, shaped [batch=1, time=1, H, W, C]
    image = np.random.default_rng(0).integers(0, 256, (1, 1, 256, 256, 3), dtype=np.uint8)
    observation = {"image_primary": image, "timestep_pad_mask": np.array([[True]])}
    task = model.create_tasks(texts=["pick up the spoon"])
    stats = model.dataset_statistics["bridge_dataset"]["action"]

    def sample(seed):
        return np.asarray(
            model.sample_actions(
                observation, task, unnormalization_statistics=stats, rng=jax.random.PRNGKey(seed)
            )
        )

    sample(0)  # first call compiles; don't time it
    start = time.perf_counter()
    actions = sample(0)
    elapsed_ms = (time.perf_counter() - start) * 1000

    # [batch, action_chunk, action_dim]: Octo predicts 4 future steps of a 7-D action
    if actions.shape != (1, 4, 7):
        raise RuntimeError(f"expected action shape (1, 4, 7), got {actions.shape}")
    if not np.all(np.isfinite(actions)):
        raise RuntimeError("actions contain NaN or inf")
    if not np.allclose(actions, sample(0)):
        raise RuntimeError("same seed gave different actions")
    return f"actions {actions.shape}, {elapsed_ms:.0f} ms per call"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=MODELS, default="small")
    parser.add_argument("--cpu", action="store_true", help="allow running without a GPU")
    args = parser.parse_args()

    check("Python version", check_python)
    check("Packages match requirements.txt", check_requirements)
    if not args.cpu:
        check("JAX sees a GPU", check_gpu)

    model = None

    def load():
        nonlocal model
        import jax

        model = load_model(MODELS[args.model])
        n_params = sum(x.size for x in jax.tree_util.tree_leaves(model.params))
        return f"{MODELS[args.model]}, {n_params / 1e6:.1f}M parameters"

    if check(f"Load octo-{args.model}-1.5", load):
        check("Inference returns valid actions", lambda: check_inference(model))

    print()
    if failures:
        print(f"{len(failures)} check(s) failed: {', '.join(failures)}")
        sys.exit(1)
    print("All checks passed. The Octo environment is ready.")


if __name__ == "__main__":
    main()
