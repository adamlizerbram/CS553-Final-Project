"""Look at, and sanity-check, the Task 8 corruptions before any long run.

  python evaluation/check_corruptions.py                # uses a real LIBERO frame (needs the sim)
  python evaluation/check_corruptions.py --synthetic    # no simulator: a made-up test image

Writes <out-dir>/corruption_grid_main.png and corruption_grid_wrist.png (clean + the 8 study settings
for each camera; open both and look) and prints PASS/FAIL checks for the properties the study depends on:
  * same inputs give an identical output (deterministic)
  * gaussian noise differs between frames and between episodes
  * motion blur and occlusion are fixed for the whole episode (same output for any frame index)
  * occlusion covers the intended fraction of the image
  * NumPy's global random state is untouched
  * the wrist camera gets its own random stream (never the same noise / square position as the main camera)
  * the main camera is unchanged by the camera option (default and camera="main" agree)
Exit code 1 if any check fails.
"""

import argparse
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from frame_corruptions import OCCLUSION_FRACTION, apply_corruption as _apply, occlusion_box

SETTINGS = [(c, s) for c in ("gaussian_noise", "motion_blur", "jpeg_compression", "occlusion") for s in (2, 4)]


def synthetic_image(size=256):
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:size, 0:size]
    img = np.stack([xx * 255 // size, yy * 255 // size, (xx + yy) * 255 // (2 * size)], -1).astype(np.uint8)
    pil = Image.fromarray(img)
    d = ImageDraw.Draw(pil)
    for _ in range(12):
        x, y = rng.integers(10, size - 60, 2)
        d.rectangle([x, y, x + int(rng.integers(15, 50)), y + int(rng.integers(15, 50))],
                    outline=tuple(int(v) for v in rng.integers(0, 255, 3)), width=3)
    return np.asarray(pil)


def real_frames():
    """(main, wrist) preprocessed images from one real LIBERO frame."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from eval_libero import NUM_SETTLE_STEPS, DUMMY_ACTION, make_env, obs_to_octo_frame

    env, _, _, init_states = make_env(0)
    env.seed(0)
    env.reset()
    obs = env.set_init_state(init_states[0])
    for _ in range(NUM_SETTLE_STEPS):
        obs, _, _, _ = env.step(DUMMY_ACTION)
    frame = obs_to_octo_frame(obs)
    env.close()
    return np.asarray(frame["image_primary"]), np.asarray(frame["image_wrist"])


def check_camera(camera, img, out_dir, check):
    """Run the grid and checks for one camera's image."""
    def apply_corruption(image, c, sev, ep, fr):
        return _apply(image, c, sev, ep, fr, camera)

    EP, FR = 123, 7
    tiles = [("clean", img)]
    for c, s in SETTINGS:
        out = apply_corruption(img, c, s, EP, FR)
        tiles.append((f"{c} {s}", out))
        change = np.abs(out.astype(int) - img.astype(int)).mean()
        print(f"  {c:>16} sev {s}: mean |change| = {change:5.1f}")
    tag = f"[{camera}] "

    for c, s in SETTINGS:
        check(tag + f"{c} sev {s} deterministic",
              np.array_equal(apply_corruption(img, c, s, EP, FR), apply_corruption(img, c, s, EP, FR)))

    a = apply_corruption(img, "gaussian_noise", 2, EP, 0)
    check(tag + "gaussian_noise differs between frames", not np.array_equal(a, apply_corruption(img, "gaussian_noise", 2, EP, 1)))
    check(tag + "gaussian_noise differs between episodes", not np.array_equal(a, apply_corruption(img, "gaussian_noise", 2, EP + 1, 0)))

    for c in ("motion_blur", "occlusion"):
        check(tag + f"{c} identical across frames of one episode",
              np.array_equal(apply_corruption(img, c, 4, EP, 0), apply_corruption(img, c, 4, EP, 250)))
    ang = [apply_corruption(img, "motion_blur", 4, e, 0) for e in range(5)]
    check(tag + "motion_blur direction varies across episodes", any(not np.array_equal(ang[0], x) for x in ang[1:]))
    boxes = {occlusion_box(img.shape, 4, e, camera)[:2] for e in range(20)}
    check(tag + "occlusion position varies across episodes", len(boxes) > 5)

    for s, frac in OCCLUSION_FRACTION.items():
        out = apply_corruption(img, "occlusion", s, EP, 0)
        covered = (out != img).any(-1).mean()
        top, left, side = occlusion_box(img.shape, s, EP, camera)
        print(f"  occlusion sev {s}: box top={top} left={left} side={side}, changed pixels {covered:.1%}")
        check(tag + f"occlusion sev {s} covers about {frac:.0%}", abs(side * side / (img.shape[0] * img.shape[1]) - frac) < 0.005)

    np.random.seed(5)
    before = np.random.get_state()[1].copy()
    apply_corruption(img, "gaussian_noise", 4, EP, 3)
    apply_corruption(img, "motion_blur", 4, EP, 3)
    check(tag + "global np.random state unchanged", np.array_equal(before, np.random.get_state()[1]))

    out_dir.mkdir(parents=True, exist_ok=True)
    cols = 3
    rows = (len(tiles) + cols - 1) // cols
    h, w = img.shape[:2]
    sheet = Image.new("RGB", (cols * w, rows * (h + 18)), "white")
    d = ImageDraw.Draw(sheet)
    for i, (label, t) in enumerate(tiles):
        x, y = (i % cols) * w, (i // cols) * (h + 18)
        d.text((x + 4, y + 3), f"{camera}: {label}", fill="black")
        sheet.paste(Image.fromarray(np.asarray(t)), (x, y + 18))
    path = out_dir / f"corruption_grid_{camera}.png"
    sheet.save(path)
    print(f"  wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true", help="use made-up images instead of a LIBERO frame")
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/corruption_check"))
    args = ap.parse_args()

    if args.synthetic:
        main_img, wrist_img = synthetic_image(256), synthetic_image(128)
    else:
        main_img, wrist_img = real_frames()
    print(f"main image:  dtype={main_img.dtype} shape={main_img.shape}")
    print(f"wrist image: dtype={wrist_img.dtype} shape={wrist_img.shape}")
    ok = True

    def check(name, cond):
        nonlocal ok
        ok &= bool(cond)
        print(f"[{'PASS' if cond else 'FAIL'}] {name}")

    for camera, img in (("main", main_img), ("wrist", wrist_img)):
        print(f"\n--- {camera} camera ---")
        check_camera(camera, img, args.out_dir, check)

    print("\n--- camera independence ---")
    EP, FR = 123, 7
    for c, s in (("gaussian_noise", 4), ("motion_blur", 4), ("occlusion", 4)):
        check(f"{c}: wrist stream differs from main stream (same image, same episode/frame)",
              not np.array_equal(_apply(main_img, c, s, EP, FR, "main"), _apply(main_img, c, s, EP, FR, "wrist")))
    for c, s in SETTINGS:
        check(f"main camera unchanged by the camera option ({c} sev {s})",
              np.array_equal(_apply(main_img, c, s, EP, FR), _apply(main_img, c, s, EP, FR, "main")))

    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
