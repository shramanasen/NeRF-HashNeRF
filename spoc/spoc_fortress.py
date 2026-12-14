#!/usr/bin/env python3
"""
spoc_fortress.py - estimate camera poses with SPOC instead of COLMAP's mapper,
and write them as an LLFF poses_bounds.npy that NeRF / HashNeRF can train on.

Pipeline (each stage is timed):
  1. tracks    read COLMAP's geometrically verified matches from database.db
               (feature detection + matching are still COLMAP's) and link them
               into multi-view point tracks (union-find)
  2. W         choose a photo order and keep each track's prefix so that the
               missing entries form a Young diagram (SPOC's requirement)
  3. SPOC      complete W (spoc.py)
  4. factorise subtract row means, rank-3 SVD, weak-perspective metric upgrade
               -> rotation R_f, scale s_f, depth Z_f = focal / s_f per photo;
               the affine depth-reversal ambiguity is resolved by choosing the
               mirror image with the lower perspective reprojection error
  5. write     poses_bounds.npy (LLFF format, photos sorted by name), with
               near/far bounds from the reconstructed points
  6. compare   (optional) align to a reference poses_bounds.npy (e.g. the
               COLMAP one shipped with the dataset) and report errors

The focal length is COLMAP's *prior* stored in database.db, which comes from
the photos' EXIF data, not from COLMAP's reconstruction. Lens distortion is
ignored (the affine model has none).

Usage:
  python spoc_fortress.py \
      --database ~/B31XS/colmap_fortress/database.db \
      --scene    ~/B31XS/nerf-pytorch/data/nerf_llff_data/fortress \
      --out      ~/B31XS/nerf-pytorch/data/nerf_llff_data/fortress_spoc \
      --compare  ~/B31XS/nerf-pytorch/data/nerf_llff_data/fortress/poses_bounds.npy
"""

import argparse
import json
import os
import sqlite3
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spoc import spoc_complete  # noqa: E402

MAX_ID = 2147483647  # COLMAP: pair_id = image_id1 * MAX_ID + image_id2


# --------------------------------------------------------------------------
# 1. tracks from COLMAP's database
# --------------------------------------------------------------------------

def read_database(path):
    con = sqlite3.connect(path)
    cur = con.cursor()
    images = {}  # image_id -> (name, camera_id)
    for iid, name, cid in cur.execute("SELECT image_id, name, camera_id FROM images"):
        images[iid] = (name, cid)
    cameras = {}
    for cid, model, w, h, params in cur.execute(
            "SELECT camera_id, model, width, height, params FROM cameras"):
        cameras[cid] = (model, w, h, np.frombuffer(params, dtype=np.float64))
    keypoints = {}
    for iid, rows, cols, data in cur.execute(
            "SELECT image_id, rows, cols, data FROM keypoints"):
        if rows and data:
            keypoints[iid] = np.frombuffer(data, dtype=np.float32).reshape(rows, cols)[:, :2]
    matches = []
    for pair_id, rows, cols, data in cur.execute(
            "SELECT pair_id, rows, cols, data FROM two_view_geometries"):
        if not rows or data is None:
            continue
        i2 = pair_id % MAX_ID
        i1 = (pair_id - i2) // MAX_ID
        m = np.frombuffer(data, dtype=np.uint32).reshape(rows, cols)
        matches.append((int(i1), int(i2), m))
    con.close()
    return images, cameras, keypoints, matches


def build_tracks(keypoints, matches):
    """Union-find over (image_id, keypoint index) nodes. Returns a list of
    tracks, each a dict image_id -> keypoint index. Tracks that contain two
    different keypoints in the same image are inconsistent and dropped."""
    parent = {}

    def find(a):
        root = a
        while parent.get(root, root) != root:
            root = parent[root]
        while parent.get(a, a) != root:
            parent[a], a = root, parent[a]
        return root

    for i1, i2, m in matches:
        for k1, k2 in m:
            a, b = (i1, int(k1)), (i2, int(k2))
            parent.setdefault(a, a)        # register every node, roots included
            parent.setdefault(b, b)
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb

    groups = {}
    for node in list(parent.keys()):
        groups.setdefault(find(node), []).append(node)
    tracks, dropped = [], 0
    for nodes in groups.values():
        t = {}
        ok = True
        for iid, kp in nodes:
            if iid in t and t[iid] != kp:
                ok = False
                break
            t[iid] = kp
        if ok and len(t) >= 2:
            tracks.append(t)
        elif not ok:
            dropped += 1
    return tracks, dropped


# --------------------------------------------------------------------------
# 2. photo order and Young-diagram observation matrix
# --------------------------------------------------------------------------

def greedy_order(vis):
    """vis: (n_tracks, n_images) boolean. Start with the photo that sees most
    tracks; repeatedly append the photo that keeps the most tracks 'alive'
    (seen in every photo chosen so far). This keeps the prefixes long."""
    n_img = vis.shape[1]
    order = [int(np.argmax(vis.sum(axis=0)))]
    alive = vis[:, order[0]].copy()
    remaining = set(range(n_img)) - set(order)
    while remaining:
        best = max(remaining, key=lambda j: (np.count_nonzero(alive & vis[:, j]), -j))
        order.append(best)
        alive &= vis[:, best]
        remaining.remove(best)
    return order


def build_W(tracks, image_ids, keypoints, order, min_frames, max_tracks, seed,
            select="longest"):
    """Rows: 2 per photo (u, v) in the chosen order. Columns: tracks seen in the
    first `min_frames` photos of the order, each truncated at its first gap
    (so the observed part is a prefix and missing entries form a Young
    diagram). If there are more than max_tracks candidates, keep either a
    random subset (select='random') or the ones with the longest prefixes
    (select='longest', ties broken at random)."""
    F = len(order)
    cols, lengths = [], []
    for t in tracks:
        L = 0
        while L < F and image_ids[order[L]] in t:
            L += 1
        if L >= min_frames:
            cols.append(t)
            lengths.append(L)
    lengths = np.array(lengths)
    n_candidates = len(cols)
    if max_tracks and len(cols) > max_tracks:
        rng = np.random.default_rng(seed)
        if select == "random":
            keep = rng.choice(len(cols), size=max_tracks, replace=False)
        else:
            tiebreak = rng.random(len(cols))
            keep = np.lexsort((tiebreak, -lengths))[:max_tracks]
        keep = np.sort(keep)
        cols = [cols[k] for k in keep]
        lengths = lengths[keep]
    print(f"    candidate tracks (seen in the first {min_frames} photos of the order): "
          f"{n_candidates}; kept {len(cols)} ({select})")
    N = len(cols)
    W = np.zeros((2 * F, N))
    mask = np.zeros((2 * F, N), dtype=bool)
    for j, (t, L) in enumerate(zip(cols, lengths)):
        for f in range(L):
            iid = image_ids[order[f]]
            u, v = keypoints[iid][t[iid]]
            W[2 * f, j], W[2 * f + 1, j] = u, v
            mask[2 * f:2 * f + 2, j] = True
    return W, mask, lengths


# --------------------------------------------------------------------------
# 4. factorisation with weak-perspective metric upgrade
# --------------------------------------------------------------------------

def _sym_coeffs(a, b):
    """Coefficients c such that a^T L b = c . l for symmetric 3x3 L stored as
    l = [L11, L12, L13, L22, L23, L33]."""
    return np.array([a[0] * b[0], a[0] * b[1] + a[1] * b[0], a[0] * b[2] + a[2] * b[0],
                     a[1] * b[1], a[1] * b[2] + a[2] * b[1], a[2] * b[2]])


def weak_perspective_factorise(W_full, cx, cy):
    """Returns per-photo R (3x3, world->camera, OpenCV axes), scale s,
    image-plane translation (tu, tv) relative to the principal point, and 3D
    points S (3 x N, world frame centred on the points' centroid)."""
    Wc = W_full.copy()
    Wc[0::2] -= cx
    Wc[1::2] -= cy
    t = Wc.mean(axis=1)
    Wt = Wc - t[:, None]
    U, sv, Vt = np.linalg.svd(Wt, full_matrices=False)
    M = U[:, :3] * np.sqrt(sv[:3])
    S = np.sqrt(sv[:3])[:, None] * Vt[:3]
    F = W_full.shape[0] // 2

    A, rhs = [], []
    for f in range(F):
        m, n = M[2 * f], M[2 * f + 1]
        A.append(_sym_coeffs(m, m) - _sym_coeffs(n, n)); rhs.append(0.0)  # equal length
        A.append(_sym_coeffs(m, n)); rhs.append(0.0)                       # perpendicular
    m0 = M[0]
    A.append(_sym_coeffs(m0, m0) * 10.0); rhs.append(10.0)  # fix the overall scale
    l, *_ = np.linalg.lstsq(np.array(A), np.array(rhs), rcond=None)
    L = np.array([[l[0], l[1], l[2]], [l[1], l[3], l[4]], [l[2], l[4], l[5]]])
    ev, evec = np.linalg.eigh(L)
    if ev.min() <= 0:
        print(f"  note: metric matrix not positive definite (eigenvalues {ev}); "
              "clipping, which means the affine model fits these data poorly")
        ev = np.maximum(ev, 1e-6 * ev.max())
    Q = evec * np.sqrt(ev)
    M2 = M @ Q
    S2 = np.linalg.solve(Q, S)
    return M2, S2, t


def cameras_from_M(M, t, mirror):
    """Build rotations and scales. mirror=True applies the depth-reversal
    (Necker) alternative: flip the third world axis."""
    F = M.shape[0] // 2
    D = np.diag([1.0, 1.0, -1.0]) if mirror else np.eye(3)
    Rs, s = [], []
    for f in range(F):
        m, n = M[2 * f] @ D, M[2 * f + 1] @ D
        sm, sn = np.linalg.norm(m), np.linalg.norm(n)
        r1 = m / sm
        r2 = n - (n @ r1) * r1
        r2 /= np.linalg.norm(r2)
        r3 = np.cross(r1, r2)
        Rs.append(np.stack([r1, r2, r3]))
        s.append(0.5 * (sm + sn))
    return np.array(Rs), np.array(s), D


def perspective_check(Rs, s, t, S, focal, W_full, mask, cx, cy):
    """Use the weak-perspective cameras as perspective cameras (depth of the
    centroid Z_f = focal / s_f) and measure the reprojection error on observed
    entries. Returns (median error in pixels, fraction of points in front)."""
    errs, front = [], []
    for f in range(len(Rs)):
        Z = focal / s[f]
        T = np.array([t[2 * f] / s[f], t[2 * f + 1] / s[f], Z])
        Xc = Rs[f] @ S + T[:, None]
        obs = mask[2 * f]
        z = Xc[2, obs]
        front.append(np.mean(z > 0))
        u = focal * Xc[0, obs] / z + cx
        v = focal * Xc[1, obs] / z + cy
        errs.append(np.hypot(u - W_full[2 * f, obs], v - W_full[2 * f + 1, obs]))
    errs = np.concatenate(errs)
    return float(np.median(errs)), float(np.mean(front))


# --------------------------------------------------------------------------
# 5. LLFF poses_bounds.npy
# --------------------------------------------------------------------------

def to_llff(Rs, Ts, H, Wd, focal, near, far):
    """Same conversion as LLFF's imgs2poses: camera-to-world [R|C] in OpenCV
    axes (right, down, forward), then columns reordered to [down, right,
    backwards], plus [H, W, focal], plus near/far bounds -> (n, 17)."""
    out = []
    for R, T, nr, fr in zip(Rs, Ts, near, far):
        c2w = np.eye(4)
        c2w[:3, :3] = R.T
        c2w[:3, 3] = -R.T @ T
        P = np.concatenate([c2w[:3, :4], np.array([[H], [Wd], [focal]])], axis=1)  # 3x5
        P = np.concatenate([P[:, 1:2], P[:, 0:1], -P[:, 2:3], P[:, 3:4], P[:, 4:5]], axis=1)
        out.append(np.concatenate([P.ravel(), [nr, fr]]))
    return np.array(out)


def llff_c2w(pb):
    """(n,17) LLFF rows -> rotations (n,3,3) and centres (n,3), in the LLFF
    column order (both inputs use the same order, so they compare directly)."""
    P = pb[:, :15].reshape(-1, 3, 5)
    return P[:, :, :3], P[:, :, 3]


def umeyama(src, dst):
    """Similarity transform (scale c, rotation R, translation t) minimising
    || dst - (c R src + t) ||^2."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    Sigma = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(Sigma)
    E = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        E[2, 2] = -1
    R = U @ E @ Vt
    c = np.trace(np.diag(D) @ E) / xs.var(0).sum()
    t = mu_d - c * R @ mu_s
    return c, R, t


def _angle_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def _nearest_rotation(A):
    U, _, Vt = np.linalg.svd(A)
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    return U @ D @ Vt


def compare(pb_est, pb_ref):
    """Three error measures against a reference set of cameras.
    * relative: for every pair of cameras (i, j), the angle between the
      estimated and reference relative rotations R_i^T R_j. Needs no
      alignment at all, so it cannot be distorted by the alignment step.
    * absolute rotation: after aligning the two sets with the single rotation
      that best maps the estimated camera orientations onto the reference
      ones (aligning on orientations, not positions: forward-facing cameras
      lie almost on a plane, and a planar set of positions cannot fix the
      rotation).
    * position: with that rotation fixed, best scale and shift for the camera
      centres; error as a fraction of the reference cameras' mean distance
      from their centroid."""
    R_e, C_e = llff_c2w(pb_est)
    R_r, C_r = llff_c2w(pb_ref)
    n = len(R_e)

    rel = []
    for i in range(n):
        for j in range(i + 1, n):
            rel.append(_angle_deg((R_e[i].T @ R_e[j]) @ (R_r[i].T @ R_r[j]).T))
    rel = np.array(rel)

    Ra = _nearest_rotation(sum(R_r[i] @ R_e[i].T for i in range(n)))
    rot = np.array([_angle_deg((Ra @ R_e[i]) @ R_r[i].T) for i in range(n)])

    xe = (Ra @ (C_e - C_e.mean(0)).T).T
    xr = C_r - C_r.mean(0)
    c = float(np.sum(xe * xr) / np.sum(xe * xe))
    pos = np.linalg.norm(c * xe - xr, axis=1)
    spread = np.linalg.norm(xr, axis=1).mean()
    return rel, rot, pos / spread


# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--database", required=True)
    ap.add_argument("--scene", required=True, help="original LLFF scene folder (for images)")
    ap.add_argument("--out", required=True, help="new scene folder to create")
    ap.add_argument("--compare", default=None, help="reference poses_bounds.npy")
    ap.add_argument("--min_frames", type=int, default=3,
                    help="keep tracks seen in at least the first N photos of the order (>= 2)")
    ap.add_argument("--max_tracks", type=int, default=1500,
                    help="random subset of tracks to keep W manageable (0 = all)")
    ap.add_argument("--select", choices=["longest", "random"], default="longest",
                    help="which tracks to keep when there are more than --max_tracks")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.min_frames < 2:
        sys.exit("--min_frames must be at least 2 (SPOC needs the first 2 photos complete)")

    timings = {}
    T0 = time.perf_counter()

    t = time.perf_counter()
    images, cameras, keypoints, matches = read_database(os.path.expanduser(args.database))
    image_ids = sorted(images, key=lambda i: images[i][0])        # sorted by file name
    names = [images[i][0] for i in image_ids]
    tracks, n_bad = build_tracks(keypoints, matches)
    timings["1_read_and_tracks"] = time.perf_counter() - t
    print(f"[1] {len(images)} photos, {len(matches)} verified pairs, "
          f"{len(tracks)} tracks ({n_bad} inconsistent dropped)")

    cid = images[image_ids[0]][1]
    model, Wd, H, params = cameras[cid]
    focal = float(params[0])
    cx, cy = (float(params[1]), float(params[2])) if len(params) >= 3 else (Wd / 2, H / 2)
    print(f"    camera {model}, {Wd}x{H}, prior focal {focal:.2f} px (from EXIF), "
          f"principal point ({cx:.1f}, {cy:.1f})")

    t = time.perf_counter()
    vis = np.zeros((len(tracks), len(image_ids)), dtype=bool)
    col_of = {iid: k for k, iid in enumerate(image_ids)}
    for r, tr in enumerate(tracks):
        for iid in tr:
            vis[r, col_of[iid]] = True
    n_seen = vis.sum(axis=1)
    print("    tracks by number of photos they appear in: "
          + ", ".join(f">={k}: {int(np.sum(n_seen >= k))}" for k in (2, 5, 10, 20, 30, 42)))
    order = greedy_order(vis)
    alive = np.ones(len(tracks), dtype=bool)
    alive_counts = []
    for o in order:
        alive &= vis[:, o]
        alive_counts.append(int(alive.sum()))
    print("    tracks seen without a gap from the first photo of the order up to photo k: "
          + ", ".join(f"k={k}: {alive_counts[k - 1]}" for k in (1, 2, 5, 10, 20, 30, len(order))))
    W, mask, lengths = build_W(tracks, image_ids, keypoints, order,
                               args.min_frames, args.max_tracks, args.seed, args.select)
    timings["2_build_W"] = time.perf_counter() - t
    F, N = len(order), W.shape[1]
    print(f"[2] W is {2 * F} x {N}; observed {mask.mean() * 100:.1f}%, "
          f"{int((~mask).sum())} missing entries; tracks seen in all photos: "
          f"{int(np.sum(lengths == F))}")

    t = time.perf_counter()
    W_full, info = spoc_complete(W, mask, rank=4)
    timings["3_spoc"] = time.perf_counter() - t
    print(f"[3] SPOC filled {info['n_missing']} entries in {info['seconds']:.1f} s "
          f"(fallbacks {info['n_fallback']}); sigma_5 = {info['sigma_k_final']:.3f}")

    t = time.perf_counter()
    M, S, tt = weak_perspective_factorise(W_full, cx, cy)
    best = None
    for mirror in (False, True):
        Rs, s, D = cameras_from_M(M, tt, mirror)
        Sm = D @ S
        err, front = perspective_check(Rs, s, tt, Sm, focal, W_full, mask, cx, cy)
        print(f"    {'mirrored' if mirror else 'direct  '}: median perspective "
              f"reprojection error {err:.2f} px, points in front {front * 100:.1f}%")
        key = (front < 0.9, err)
        if best is None or key < best[0]:
            best = (key, mirror, Rs, s, Sm)
    _, mirror, Rs, s, S = best
    Ts = np.stack([tt[0::2] / s, tt[1::2] / s, focal / s], axis=1)   # in the chosen order
    timings["4_factorise"] = time.perf_counter() - t
    print(f"[4] chose {'mirrored' if mirror else 'direct'} solution")

    t = time.perf_counter()
    near, far = [], []
    for f in range(F):
        z = (Rs[f] @ S + Ts[f][:, None])[2, mask[2 * f]]
        z = z[z > 0]
        near.append(np.percentile(z, 0.1))
        far.append(np.percentile(z, 99.9))
    # reorder from the SPOC photo order back to file-name order
    inv = np.argsort(order)
    pb = to_llff(Rs[inv], Ts[inv], H, Wd, focal, np.array(near)[inv], np.array(far)[inv])

    out = os.path.expanduser(args.out)
    scene = os.path.expanduser(args.scene)
    os.makedirs(out, exist_ok=True)
    for sub in sorted(os.listdir(scene)):
        if sub.startswith("images"):
            link = os.path.join(out, sub)
            if not os.path.exists(link):
                os.symlink(os.path.join(scene, sub), link)
    np.save(os.path.join(out, "poses_bounds.npy"), pb)
    timings["5_write"] = time.perf_counter() - t
    timings["total_spoc_route"] = time.perf_counter() - T0
    print(f"[5] wrote {os.path.join(out, 'poses_bounds.npy')} ({pb.shape[0]} photos)")

    result = {"timings_s": timings, "W_shape": [2 * F, N], "select": args.select,
              "observed_fraction": float(mask.mean()),
              "n_missing": info["n_missing"], "n_fallback": info["n_fallback"],
              "mirror": bool(mirror), "focal_px": focal, "photo_order": [names[k] for k in order]}

    if args.compare:
        ref = np.load(os.path.expanduser(args.compare))
        if ref.shape[0] != pb.shape[0]:
            print(f"[6] reference has {ref.shape[0]} photos, ours {pb.shape[0]}: skipped")
        else:
            rel, rot, pos = compare(pb, ref)
            print(f"[6] vs reference:")
            print(f"    relative rotation between camera pairs (no alignment needed): "
                  f"median {np.median(rel):.2f} deg, 90th percentile "
                  f"{np.percentile(rel, 90):.2f}, max {rel.max():.2f}")
            print(f"    absolute rotation after aligning orientations: "
                  f"median {np.median(rot):.2f} deg, max {rot.max():.2f}")
            print(f"    camera position: median {np.median(pos) * 100:.1f}% of camera spread "
                  f"(max {pos.max() * 100:.1f}%)")
            Rr_all, _ = llff_c2w(ref)
            spread_deg = [_angle_deg(Rr_all[i].T @ Rr_all[j])
                          for i in range(len(Rr_all)) for j in range(i + 1, len(Rr_all))]
            print(f"    for scale: the reference cameras' own relative rotations have "
                  f"median {np.median(spread_deg):.2f} deg (max {max(spread_deg):.2f})")
            result["relative_rotation_error_deg"] = {"median": float(np.median(rel)),
                                                     "p90": float(np.percentile(rel, 90)),
                                                     "max": float(rel.max())}
            result["absolute_rotation_error_deg"] = {"median": float(np.median(rot)), "max": float(rot.max())}
            result["position_error_rel"] = {"median": float(np.median(pos)), "max": float(pos.max())}
            result["reference_relative_rotation_deg"] = {"median": float(np.median(spread_deg)),
                                                         "max": float(max(spread_deg))}

    print("\nTimings (s):")
    for k, v in timings.items():
        print(f"  {k:<20} {v:8.2f}")
    with open(os.path.join(out, "spoc_report.json"), "w") as fh:
        json.dump(result, fh, indent=2)
    print(f"Saved {os.path.join(out, 'spoc_report.json')}")


if __name__ == "__main__":
    main()
