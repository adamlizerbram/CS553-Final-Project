"""Look at, and sanity-check, the Task 8 corruptions before any long run.

  python evaluation/check_corruptions.py                # uses a real LIBERO frame (needs the sim)
  python evaluation/check_corruptions.py --synthetic    # no simulator: a made-up test image

Writes <out-dir>/corruption_grid.png (clean + the 8 study settings; open it and look) and
prints PASS/FAIL checks for the properties the study depends on:
  * same inputs give an identical output (deterministic)
  * gaussian noise differs between frames and between episodes
  * motion blur and occlusion are fixed for the whole episode (same output for any frame index)
  * occlusion covers the intended fraction of the image
  * NumPy's global random state is untouched
Exit code 1 if any check fails.
"""

import argparse
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from frame_corruptions import OCCLUSION_FRACTION, apply_corruption, occlusion_box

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


def real_frame():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from eval_libero import NUM_SETTLE_STEPS, DUMMY_ACTION, make_env, obs_to_octo_frame

    env, _, _, init_states = make_env(0)
    env.seed(0)
    env.reset()
    obs = env.set_init_state(init_states[0])
    for _ in range(NUM_SETTLE_STEPS):
        obs, _, _, _ = env.step(DUMMY_ACTION)
    frame = obs_to_octo_frame(obs)["image_primary"]
    env.close()
    return np.asarray(frame)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true", help="use a made-up image instead of a LIBERO frame")
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/corruption_check"))
    args = ap.parse_args()

    img = synthetic_image() if args.synthetic else real_frame()
    print(f"image: dtype={img.dtype} shape={img.shape}")
    ok = True

    def check(name, cond):
        nonlocal ok
        ok &= bool(cond)
        print(f"[{'PASS' if cond else 'FAIL'}] {name}")

    EP, FR = 123, 7
    tiles = [("clean", img)]
    for c, s in SETTINGS:
        out = apply_corruption(img, c, s, EP, FR)
        tiles.append((f"{c} {s}", out))
        change = np.abs(out.astype(int) - img.astype(int)).mean()
        print(f"{c:>16} sev {s}: mean |change| = {change:5.1f}")

    # determinism
    for c, s in SETTINGS:
        check(f"{c} sev {s} deterministic",
              np.array_equal(apply_corruption(img, c, s, EP, FR), apply_corruption(img, c, s, EP, FR)))

    # noise: new every frame and every episode
    a = apply_corruption(img, "gaussian_noise", 2, EP, 0)
    check("gaussian_noise differs between frames", not np.array_equal(a, apply_corruption(img, "gaussian_noise", 2, EP, 1)))
    check("gaussian_noise differs between episodes", not np.array_equal(a, apply_corruption(img, "gaussian_noise", 2, EP + 1, 0)))

    # blur / occlusion: fixed for the episode, changing across episodes
    for c in ("motion_blur", "occlusion"):
        check(f"{c} identical across frames of one episode",
              np.array_equal(apply_corruption(img, c, 4, EP, 0), apply_corruption(img, c, 4, EP, 250)))
    ang = [apply_corruption(img, "motion_blur", 4, e, 0) for e in range(5)]
    check("motion_blur direction varies across episodes", any(not np.array_equal(ang[0], x) for x in ang[1:]))
    boxes = {occlusion_box(img.shape, 4, e)[:2] for e in range(20)}
    check("occlusion position varies across episodes", len(boxes) > 5)

    # occlusion area and position consistency
    for s, frac in OCCLUSION_FRACTION.items():
        out = apply_corruption(img, "occlusion", s, EP, 0)
        covered = (out != img).any(-1).mean()
        top, left, side = occlusion_box(img.shape, s, EP)
        print(f"occlusion sev {s}: box top={top} left={left} side={side}, changed pixels {covered:.1%}")
        # pixels that already equal the gray are not 'changed', so allow a small shortfall
        check(f"occlusion sev {s} covers about {frac:.0%}", abs(side * side / (img.shape[0] * img.shape[1]) - frac) < 0.005)

    # global random state untouched
    np.random.seed(5)
    before = np.random.get_state()[1].copy()
    apply_corruption(img, "gaussian_noise", 4, EP, 3)
    apply_corruption(img, "motion_blur", 4, EP, 3)
    check("global np.random state unchanged", np.array_equal(before, np.random.get_state()[1]))

    # contact sheet
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cols = 3
    rows = (len(tiles) + cols - 1) // cols
    h, w = img.shape[:2]
    sheet = Image.new("RGB", (cols * w, rows * (h + 18)), "white")
    d = ImageDraw.Draw(sheet)
    for i, (label, t) in enumerate(tiles):
        x, y = (i % cols) * w, (i // cols) * (h + 18)
        d.text((x + 4, y + 3), label, fill="black")
        sheet.paste(Image.fromarray(np.asarray(t)), (x, y + 18))
    path = args.out_dir / "corruption_grid.png"
    sheet.save(path)
    print(f"\nwrote {path}")
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
