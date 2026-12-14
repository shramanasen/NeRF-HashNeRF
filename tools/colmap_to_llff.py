#!/usr/bin/env python3
"""
colmap_to_llff.py - turn a COLMAP reconstruction (text format) into an LLFF
scene folder that NeRF / HashNeRF can train on, keeping only the cameras
that face roughly the same way (the forward-facing settings use NDC, which
assumes this).

Steps
  1. read cameras.txt / images.txt / points3D.txt (COLMAP text model)
  2. viewing direction of every registered photo; keep those within
     --max_angle degrees of the average direction
  3. near/far depth bounds per photo from the 3D points it sees
     (0.1 and 99.9 percentiles, as LLFF's imgs2poses does)
  4. write <out>/poses_bounds.npy (photos sorted by name, LLFF axis order),
     <out>/images/ (links to the selected photos) and <out>/images_8/
     (1/8-size PNG copies, what the factor-8 settings load)

Like LLFF's imgs2poses, only the focal length is used: the principal point
is taken as the image centre and lens distortion is not modelled.

Usage
  python colmap_to_llff.py --model sparse_txt --images fruits/images \
                           --out fruits_ff --max_angle 40
"""

import argparse
import os
import sys

import numpy as np
from PIL import Image


def qvec2rotmat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
        [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
        [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y]])


def read_cameras(path):
    cams = {}
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        p = line.split()
        cams[int(p[0])] = (p[1], int(p[2]), int(p[3]), np.array(list(map(float, p[4:]))))
    return cams


def read_images(path):
    """Returns {name: (R w2c, t, camera_id, [point3D ids seen])}."""
    imgs = {}
    lines = [l for l in open(path) if not l.startswith("#")]
    for k in range(0, len(lines) - 1, 2):
        p = lines[k].split()
        if not p:
            continue
        q = np.array(list(map(float, p[1:5])))
        t = np.array(list(map(float, p[5:8])))
        cam_id, name = int(p[8]), p[9]
        pts = lines[k + 1].split()
        ids = [int(pts[i]) for i in range(2, len(pts), 3) if int(pts[i]) != -1]
        imgs[name] = (qvec2rotmat(q), t, cam_id, ids)
    return imgs


def read_points(path):
    pts = {}
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        p = line.split()
        pts[int(p[0])] = np.array(list(map(float, p[1:4])))
    return pts


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="folder with cameras.txt, images.txt, points3D.txt")
    ap.add_argument("--images", required=True, help="folder with the original photos")
    ap.add_argument("--out", required=True, help="scene folder to create")
    ap.add_argument("--max_angle", type=float, default=40.0,
                    help="keep photos whose viewing direction is within this many degrees of the mean")
    ap.add_argument("--factor", type=int, default=8, help="downsampling factor for the small copies")
    args = ap.parse_args()

    cams = read_cameras(os.path.join(args.model, "cameras.txt"))
    imgs = read_images(os.path.join(args.model, "images.txt"))
    pts = read_points(os.path.join(args.model, "points3D.txt"))
    all_photos = sorted(f for f in os.listdir(args.images)
                        if f.lower().endswith((".jpg", ".jpeg", ".png")))
    print(f"COLMAP registered {len(imgs)} of {len(all_photos)} photos; "
          f"{len(pts)} 3D points; {len(cams)} camera model(s)")
    missing = sorted(set(all_photos) - set(imgs))
    if missing:
        print(f"  not registered (left out): {missing}")
    if len(cams) != 1:
        sys.exit("More than one camera model: NeRF's LLFF loader needs a single focal length.")
    model, W, H, params = next(iter(cams.values()))
    focal = params[0]                      # SIMPLE_RADIAL / SIMPLE_PINHOLE / RADIAL: f first
    print(f"camera {model}, {W}x{H}, focal {focal:.2f} px, params {np.round(params, 4).tolist()}")

    names = sorted(imgs)
    dirs = np.array([imgs[n][0].T @ np.array([0, 0, 1.0]) for n in names])   # viewing directions (world)
    mean_dir = dirs.mean(0)
    mean_dir /= np.linalg.norm(mean_dir)
    ang = np.degrees(np.arccos(np.clip(dirs @ mean_dir, -1, 1)))
    keep = [n for n, a in zip(names, ang) if a <= args.max_angle]
    print(f"viewing angle from the mean direction: min {ang.min():.1f}, median {np.median(ang):.1f}, "
          f"max {ang.max():.1f} deg")
    print(f"keeping {len(keep)} photos within {args.max_angle:.0f} deg; "
          f"left out: {[n for n, a in zip(names, ang) if a > args.max_angle]}")
    if len(keep) < 10:
        sys.exit("Fewer than 10 photos kept: increase --max_angle.")

    rows = []
    for n in keep:
        R, t, _, ids = imgs[n]
        X = np.array([pts[i] for i in ids if i in pts])
        z = (X @ R.T + t)[:, 2]
        z = z[z > 0]
        near, far = np.percentile(z, 0.1), np.percentile(z, 99.9)
        c2w = np.eye(4)
        c2w[:3, :3] = R.T
        c2w[:3, 3] = -R.T @ t
        P = np.concatenate([c2w[:3, :4], np.array([[H], [W], [focal]])], axis=1)
        # OpenCV axes [right, down, forward] -> LLFF [down, right, backwards]
        P = np.concatenate([P[:, 1:2], P[:, 0:1], -P[:, 2:3], P[:, 3:4], P[:, 4:5]], axis=1)
        rows.append(np.concatenate([P.ravel(), [near, far]]))
    pb = np.array(rows)

    os.makedirs(args.out, exist_ok=True)
    d_img = os.path.join(args.out, "images")
    d_small = os.path.join(args.out, f"images_{args.factor}")
    for d in (d_img, d_small):
        if os.path.exists(d) and os.listdir(d):
            sys.exit(f"{d} already exists and is not empty: remove it first.")
        os.makedirs(d, exist_ok=True)
    src = os.path.abspath(args.images)
    for n in keep:
        os.symlink(os.path.join(src, n), os.path.join(d_img, n))
        im = Image.open(os.path.join(src, n))
        im = im.resize((round(im.width / args.factor), round(im.height / args.factor)), Image.LANCZOS)
        im.save(os.path.join(d_small, os.path.splitext(n)[0] + ".png"))
    np.save(os.path.join(args.out, "poses_bounds.npy"), pb)
    print(f"wrote {args.out}/poses_bounds.npy ({len(keep)} photos), images/ and images_{args.factor}/ "
          f"({round(W / args.factor)}x{round(H / args.factor)})")
    print(f"near/far bounds: near min {pb[:, -2].min():.3f}, far max {pb[:, -1].max():.3f}")


if __name__ == "__main__":
    main()
