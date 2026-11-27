"""Image corruptions for Task 8, applied after Task 2's preprocessing to the MAIN camera, the WRIST
camera, or BOTH (the --camera option of eval_ensemble.py).

Four corruptions, each run at severities 2 and 4 (8 settings per camera choice, 24 in all):
  gaussian_noise, motion_blur, jpeg_compression   from the `imagecorruptions` package
  occlusion                                       a gray square, written here

FROZEN SPEC, version "v2" (every episode log records CORRUPTION_VERSION). v2 only ADDS the wrist
camera to v1: the main-camera output is bit-for-bit what v1 produced (checked), and the wrist camera uses
its own random stream, so "both" never applies the same noise or square position to the two views.
  * Input/output: uint8 array of shape (H, W, 3); the output has the same shape and dtype.
  * camera "main" uses the v1 random streams unchanged. camera "wrist" uses the same recipe with one
    extra number appended to every seed ([episode_seed, frame_index, 1] instead of
    [episode_seed, frame_index]), giving an independent stream. "both" corrupts the two images
    separately, each with its own stream. Occlusion size is a fraction of EACH image's own area.
  * Everything is deterministic given (corruption, severity, episode_seed, frame_index), so
    every method sees the same corruption parameters and noise stream in the same episode.
    (The frames themselves still differ between methods, because each drives the arm
    differently; "identical corrupted frames" can only mean identical seeds.)
  * gaussian_noise : fresh noise every frame, seeded from (episode_seed, frame_index).
  * motion_blur    : the blur direction is drawn by the library; it is seeded from
                     episode_seed ALONE, so the direction is fixed for the whole episode
                     (no flicker from a new direction on every frame).
  * jpeg_compression: deterministic, no randomness.
  * occlusion      : a gray (128) square covering 10% (severity 2) or 25% (severity 4) of
                     the image area. Its position depends on episode_seed alone, so it
                     stays put for the whole episode. The position is drawn as a fraction
                     of the free space, so the severity 2 and 4 squares of one episode share
                     the same relative location.
  * The global NumPy random state is saved and restored around every library call, so
    corrupting a frame never disturbs any other code that uses np.random.

Severity numbers 1-5 are the `imagecorruptions` severities. Occlusion supports 2 and 4 only.
"""

import numpy as np

CORRUPTION_VERSION = "v2"

# --camera choices, and which Octo image key each camera name corresponds to
CAMERAS = ("main", "wrist", "both")
IMAGE_KEY = {"main": "image_primary", "wrist": "image_wrist"}
_STREAM = {"main": 0, "wrist": 1}  # main keeps the v1 seeds exactly; wrist appends 1


def cameras_to_corrupt(camera: str):
    """('main',), ('wrist',) or ('main', 'wrist') for the --camera value."""
    if camera not in CAMERAS:
        raise ValueError(f"unknown camera {camera!r}; choose from {CAMERAS}")
    return ("main", "wrist") if camera == "both" else (camera,)


def _seed(camera: str, *parts):
    """The v1 seed for the main camera; the same seed with a 1 appended for the wrist camera."""
    if camera not in _STREAM:
        raise ValueError(f"image camera must be 'main' or 'wrist' (got {camera!r}); 'both' is handled by the caller")
    return [int(x) for x in parts] + ([1] if _STREAM[camera] else [])

LIBRARY_CORRUPTIONS = ("gaussian_noise", "motion_blur", "jpeg_compression")
CORRUPTIONS = LIBRARY_CORRUPTIONS + ("occlusion",)
OCCLUSION_FRACTION = {2: 0.10, 4: 0.25}
OCCLUSION_GRAY = 128

# Only these corruptions need a fresh random stream on every frame
_PER_FRAME_SEED = {"gaussian_noise"}


def validate_corruption(corruption: str, severity: int) -> None:
    """Raise ValueError for an unknown corruption or unsupported severity. 'none' is always fine."""
    if corruption == "none":
        return
    if corruption not in CORRUPTIONS:
        raise ValueError(f"unknown corruption {corruption!r}; choose from {('none',) + CORRUPTIONS}")
    if corruption == "occlusion":
        if severity not in OCCLUSION_FRACTION:
            raise ValueError(f"occlusion supports severities {sorted(OCCLUSION_FRACTION)}, got {severity}")
    elif severity not in (1, 2, 3, 4, 5):
        raise ValueError(f"severity must be 1-5 for {corruption}, got {severity}")
    if corruption in LIBRARY_CORRUPTIONS:
        _import_library()  # fail now, not on the first frame of a long run


def _ensure_pkg_resources():
    """`imagecorruptions` does `from pkg_resources import resource_filename` at import time, but recent
    setuptools releases no longer ship pkg_resources. It only uses it to locate bundled image files
    (for the 'frost' corruption, which this study doesn't use), so a tiny stand-in is enough and
    avoids changing any package in the pinned environment."""
    try:
        import pkg_resources  # noqa: F401
    except ModuleNotFoundError:
        import importlib.util
        import os
        import sys
        import types

        def resource_filename(package, resource):
            spec = importlib.util.find_spec(package)
            base = os.path.dirname(spec.origin) if spec is not None and spec.origin else ""
            return os.path.join(base, resource)

        shim = types.ModuleType("pkg_resources")
        shim.resource_filename = resource_filename
        sys.modules["pkg_resources"] = shim


def _import_library():
    _ensure_pkg_resources()
    try:
        from imagecorruptions import corrupt

        return corrupt
    except ImportError as e:
        raise ImportError(
            "the 'imagecorruptions' package is not importable in this env. Install it WITHOUT "
            "dependencies so it cannot change the pinned packages: pip install --no-deps imagecorruptions "
            f"(original error: {e})"
        ) from e


def _library_corrupt(image, corruption, severity, seed):
    corrupt = _import_library()
    saved = np.random.get_state()
    try:
        np.random.seed(seed)  # the library draws from NumPy's global random state
        out = corrupt(image, corruption_name=corruption, severity=severity)
    finally:
        np.random.set_state(saved)
    out = np.clip(np.asarray(out), 0, 255).astype(np.uint8)
    if out.shape != image.shape:
        raise RuntimeError(f"{corruption} changed the image shape {image.shape} -> {out.shape}")
    return out


def occlusion_box(shape, severity: int, episode_seed: int, camera: str = "main"):
    """(top, left, side) of the gray square. Depends on episode_seed (and the camera) alone."""
    h, w = shape[:2]
    side = int(round(np.sqrt(OCCLUSION_FRACTION[severity] * h * w)))
    if side > min(h, w):
        raise ValueError(f"a {OCCLUSION_FRACTION[severity]:.0%} square does not fit in a {h}x{w} image")
    u, v = np.random.default_rng(_seed(camera, episode_seed, 7919)).random(2)
    return int(u * (h - side)), int(v * (w - side)), side


def apply_corruption(image, corruption: str, severity: int, episode_seed: int, frame_index: int, camera: str = "main"):
    """Apply one corruption to one frame of ONE camera ('main' or 'wrist'). See the module docstring."""
    if corruption == "none":
        return image
    validate_corruption(corruption, severity)
    if camera not in _STREAM:
        raise ValueError(f"apply_corruption takes one camera, 'main' or 'wrist' (got {camera!r})")
    image = np.asarray(image)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(
            f"expected a uint8 (H, W, 3) image from the preprocessing, got dtype={image.dtype}, shape={image.shape}"
        )

    if corruption == "occlusion":
        top, left, side = occlusion_box(image.shape, severity, episode_seed, camera)
        out = image.copy()
        out[top : top + side, left : left + side] = OCCLUSION_GRAY
        return out

    if corruption in _PER_FRAME_SEED:
        seed = _seed(camera, episode_seed, frame_index)
    else:
        seed = _seed(camera, episode_seed, 0)  # fixed for the episode (blur direction; jpeg ignores it)
    return _library_corrupt(image, corruption, severity, seed)
