#!/usr/bin/env python3
"""
eval_testset.py - score rendered test views against the real held-out photos.

Computes, for every test view and on average:
  * PSNR (dB)  = -10 * log10(MSE), with pixel values scaled to [0, 1]
  * SSIM       = structural similarity (Wang et al. 2004): 11x11 Gaussian
                 window, sigma 1.5, K1 = 0.01, K2 = 0.03, averaged over the
                 three colour channels (the standard settings)

The same calculation is applied to every method, so the numbers are directly
comparable (e.g. plain NeRF vs HashNeRF).

Ground truth for LLFF scenes (fortress, fern, ...):
  the photos in <scene>/images_8 (the 1/8-size copies the training used),
  sorted by file name; the test views are every `llffhold`-th photo
  (0, 8, 16, ... for llffhold = 8), exactly as the training code chooses them.

Rendered test views: the PNG files in a testset_XXXXXX folder, sorted by name
(000.png, 001.png, ...), one per test view, in the same order.

Usage
-----
  python eval_testset.py \
      --gt_dir  ~/B31XS/nerf-pytorch/data/nerf_llff_data/fortress/images_8 \
      --pred    NeRF=~/B31XS/nerf-pytorch/logs/fortress_test/testset_200000 \
      --pred    HashNeRF=~/B31XS/HashNeRF-pytorch/logs/<long name>/testset_050000 \
      --csv     fortress_scores.csv

Each --pred is LABEL=FOLDER; give as many as you like.
Needs only numpy and imageio (both in the nerf2 environment).
"""

import argparse
import csv
import glob
import os
import sys

import imageio.v2 as imageio
import numpy as np


IMG_EXT = (".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG")


def load_rgb(path):
    """Read an image as float64 RGB in [0, 1] (drops an alpha channel)."""
    img = imageio.imread(path)
    if img.ndim == 2:                       # greyscale -> 3 channels
        img = np.stack([img] * 3, axis=-1)
    img = img[..., :3].astype(np.float64)
    maxval = 65535.0 if img.max() > 255 else 255.0
    return img / maxval


def psnr(a, b):
    mse = np.mean((a - b) ** 2)
    return float("inf") if mse == 0 else float(-10.0 * np.log10(mse))


def _gaussian_kernel(size=11, sigma=1.5):
    x = np.arange(size) - (size - 1) / 2.0
    g = np.exp(-(x ** 2) / (2 * sigma ** 2))
    return g / g.sum()


def _filter2d_valid(img, k):
    """Separable 2-D filtering with a 1-D kernel k, 'valid' region only
    (no padding), on a single-channel image."""
    n = len(k)
    # along rows (axis 1)
    tmp = sum(k[i] * img[:, i:img.shape[1] - n + 1 + i] for i in range(n))
    # along columns (axis 0)
    return sum(k[i] * tmp[i:tmp.shape[0] - n + 1 + i, :] for i in range(n))


def ssim(a, b, data_range=1.0, size=11, sigma=1.5, K1=0.01, K2=0.03):
    """Mean SSIM over the image, averaged over colour channels."""
    k = _gaussian_kernel(size, sigma)
    C1 = (K1 * data_range) ** 2
    C2 = (K2 * data_range) ** 2
    vals = []
    for c in range(a.shape[-1]):
        x, y = a[..., c], b[..., c]
        mu_x = _filter2d_valid(x, k)
        mu_y = _filter2d_valid(y, k)
        sxx = _filter2d_valid(x * x, k) - mu_x ** 2
        syy = _filter2d_valid(y * y, k) - mu_y ** 2
        sxy = _filter2d_valid(x * y, k) - mu_x * mu_y
        num = (2 * mu_x * mu_y + C1) * (2 * sxy + C2)
        den = (mu_x ** 2 + mu_y ** 2 + C1) * (sxx + syy + C2)
        vals.append(np.mean(num / den))
    return float(np.mean(vals))


def list_images(folder):
    files = [f for f in sorted(glob.glob(os.path.join(folder, "*")))
             if f.endswith(IMG_EXT)]
    if not files:
        sys.exit(f"No images found in {folder}")
    return files


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gt_dir", required=True,
                   help="folder of ground-truth photos (e.g. .../fortress/images_8)")
    p.add_argument("--pred", action="append", required=True,
                   help="LABEL=FOLDER of rendered test views; repeat for each method")
    p.add_argument("--llffhold", type=int, default=8,
                   help="every N-th photo is a test view (default 8, as in training)")
    p.add_argument("--csv", default=None, help="optional CSV file for the results")
    args = p.parse_args()

    gt_files = list_images(os.path.expanduser(args.gt_dir))
    test_ids = list(range(0, len(gt_files), args.llffhold))
    gt_test = [gt_files[i] for i in test_ids]
    print(f"Ground truth: {len(gt_files)} photos; test views (every "
          f"{args.llffhold}th): {test_ids}")

    rows = []
    summary = []
    for spec in args.pred:
        if "=" not in spec:
            sys.exit(f"--pred must be LABEL=FOLDER, got: {spec}")
        label, folder = spec.split("=", 1)
        pred_files = list_images(os.path.expanduser(folder))
        if len(pred_files) != len(gt_test):
            sys.exit(f"{label}: {len(pred_files)} rendered images but "
                     f"{len(gt_test)} test views. Check the folder and --llffhold.")
        ps, ss = [], []
        print(f"\n{label}  ({folder})")
        print(f"  {'view':>4}  {'photo':<18} {'PSNR (dB)':>10} {'SSIM':>8}")
        for vid, pf, gf in zip(test_ids, pred_files, gt_test):
            pr, gt = load_rgb(pf), load_rgb(gf)
            if pr.shape != gt.shape:
                sys.exit(f"{label}: size mismatch {os.path.basename(pf)} "
                         f"{pr.shape} vs {os.path.basename(gf)} {gt.shape}")
            v_psnr, v_ssim = psnr(pr, gt), ssim(pr, gt)
            ps.append(v_psnr)
            ss.append(v_ssim)
            rows.append([label, vid, os.path.basename(gf),
                         os.path.basename(pf), f"{v_psnr:.4f}", f"{v_ssim:.4f}"])
            print(f"  {vid:>4}  {os.path.basename(gf):<18} {v_psnr:>10.3f} {v_ssim:>8.4f}")
        summary.append((label, np.mean(ps), np.std(ps), np.mean(ss), np.std(ss)))

    print("\nSummary (mean ± standard deviation over the test views)")
    print(f"  {'method':<12} {'PSNR (dB)':>16} {'SSIM':>18}")
    for label, mp, sp, ms, s_s in summary:
        print(f"  {label:<12} {mp:>9.3f} ± {sp:<5.3f} {ms:>11.4f} ± {s_s:.4f}")

    if args.csv:
        with open(os.path.expanduser(args.csv), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["method", "view_index", "gt_file", "pred_file", "psnr_db", "ssim"])
            w.writerows(rows)
            for label, mp, sp, ms, s_s in summary:
                w.writerow([label, "mean", "", "", f"{mp:.4f}", f"{ms:.4f}"])
                w.writerow([label, "std", "", "", f"{sp:.4f}", f"{s_s:.4f}"])
        print(f"\nSaved {args.csv}")


if __name__ == "__main__":
    main()
