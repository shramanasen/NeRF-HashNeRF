#!/usr/bin/env python3
"""
spoc.py - SPectrally Optimal Completion (SPOC) of an incomplete observation
matrix, following:

    P. M. Q. Aguiar, J. M. F. Xavier, M. Stosic,
    "Globally optimal solution to exploit rigidity when recovering
    structure from motion under occlusion", ICIP 2008.

What it does
------------
W is the 2F x N observation matrix: column j holds the image track of point j
(row 2f = u-coordinate in frame f, row 2f+1 = v-coordinate in frame f).
For a rigid scene seen by an affine camera, W has rank 4 without noise.
Some entries are missing because points become occluded.

SPOC fills the missing entries so that the 5th largest singular value of the
completed matrix (sigma_5) is as small as possible, i.e. the completion is as
close as possible to rank 4.  It does this entry by entry, in a fixed order,
with a closed-form solution for each entry, and the paper proves the result is
the global optimum.

Requirement on the missing-data pattern (from the paper)
--------------------------------------------------------
Every track must be observed on a PREFIX of the frames: visible from frame 0
up to some last frame, then missing for the rest of the sequence (the point
never comes back).  After sorting the columns from shortest to longest track,
the missing entries form a staircase in the bottom-left corner of W
(a "Young diagram").  young_column_order() checks this and does the sorting.

Two further conditions make every entry determined (checked in the code):
  * the first row containing a missing entry must have at least `rank` fully
    known rows above it (for rank 4: the first 2 frames fully observed);
  * at least rank+1 columns must lie to the right of (and including) every
    missing entry, e.g. at least 5 points visible in all frames.

Usage
-----
    from spoc import spoc_complete
    W_full, info = spoc_complete(W, mask, rank=4)

    W    : (2F, N) array; values at missing positions are ignored
    mask : (2F, N) boolean array, True where W is observed

Run `python spoc.py` to execute a self-test on synthetic data.
"""

import time
import numpy as np


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------

def _kth_sv_from_gram(G, k):
    """k-th largest singular value of a matrix X, given its Gram matrix
    G = X X^T (square, symmetric).  Returns 0 if X has fewer than k rows."""
    if G.shape[0] < k:
        return 0.0
    ev = np.linalg.eigvalsh(G)              # eigenvalues in ascending order
    return float(np.sqrt(max(ev[-k], 0.0)))


def young_column_order(mask):
    """Check that every column is observed on a prefix of its rows, and return
    the column order (shortest track first) that turns the missing entries
    into a Young diagram in the bottom-left corner."""
    mask = np.asarray(mask, dtype=bool)
    m, _ = mask.shape
    lengths = mask.sum(axis=0)
    prefix = np.arange(m)[:, None] < lengths[None, :]
    bad = np.where((mask != prefix).any(axis=0))[0]
    if bad.size:
        raise ValueError(
            f"{bad.size} column(s) are not observed on a prefix of rows "
            f"(first few: {bad[:10].tolist()}). SPOC needs every track to "
            "start at frame 0 and, once lost, never reappear. Remove or "
            "shorten those tracks first.")
    return np.argsort(lengths, kind="stable")


def _scan_minimise(f, centre, half_width=4.0, n_grid=161, n_golden=60):
    """Robust 1-D minimisation of f: coarse grid, then golden-section search
    around the best grid point.  Used only as a fallback."""
    xs = np.linspace(centre - half_width, centre + half_width, n_grid)
    vals = np.array([f(x) for x in xs])
    b = int(np.argmin(vals))
    step = xs[1] - xs[0]
    lo, hi = xs[b] - step, xs[b] + step
    g = (np.sqrt(5.0) - 1.0) / 2.0
    x1, x2 = hi - g * (hi - lo), lo + g * (hi - lo)
    f1, f2 = f(x1), f(x2)
    for _ in range(n_golden):
        if f1 <= f2:
            hi, x2, f2 = x2, x1, f1
            x1 = hi - g * (hi - lo)
            f1 = f(x1)
        else:
            lo, x1, f1 = x1, x2, f2
            x2 = lo + g * (hi - lo)
            f2 = f(x2)
    return 0.5 * (lo + hi)


# --------------------------------------------------------------------------
# one missing entry:  X = [[a, C], [x, b^T]],  find x minimising sigma_k(X)
# --------------------------------------------------------------------------

def _solve_entry(P, a, q0, c0, k):
    """
    Solve problem (2) of the paper for the bottom-left entry x of
        X = [[a, C],
             [x, b^T]]
    using only small Gram matrices (size = number of rows of X):
        P  = [a C][a C]^T  = a a^T + C C^T
        q0 = C b
        c0 = b^T b
    so that  X X^T = [[P,            q0 + x a ],
                      [(q0 + x a)^T, c0 + x^2 ]].

    Returns (x, sigma_k achieved, lower bound sigma_min, used_fallback).
    """
    i = P.shape[0]

    def gram(x):
        G = np.empty((i + 1, i + 1))
        G[:i, :i] = P
        q = q0 + x * a
        G[:i, i] = q
        G[i, :i] = q
        G[i, i] = c0 + x * x
        return G

    def sigma_k(x):
        return _kth_sv_from_gram(gram(x), k)

    # Lower bounds from the interlacing inequalities, eq. (3):
    #   sigma_k(X) >= sigma_k([a C])      (X without its last row)
    #   sigma_k(X) >= sigma_k([C; b^T])   (X without its first column)
    s_rows = _kth_sv_from_gram(P, k)
    Gc = np.empty((i + 1, i + 1))
    Gc[:i, :i] = P - np.outer(a, a)
    Gc[:i, i] = q0
    Gc[i, :i] = q0
    Gc[i, i] = c0
    ev_c, U_c = np.linalg.eigh(Gc)                  # ascending eigenvalues
    s_cols = float(np.sqrt(max(ev_c[-k], 0.0))) if i + 1 >= k else 0.0
    s_min = max(s_rows, s_cols)

    # Low-rank prediction of x: the new column [a; x] should lie in the
    # span of the top (k-1) left singular vectors of [C; b^T]. Fit the
    # coefficients on the known part a, read off the last entry.
    # Used only to choose among values that are ALL optimal (sigma_k equal
    # to the bound s_min) and to centre the fallback search.
    Ur = U_c[:, -(k - 1):]
    coef, *_ = np.linalg.lstsq(Ur[:i], a, rcond=None)
    x_pred = float(Ur[i] @ coef)

    # Eq. (5): det(X X^T - s_min^2 I) = 0 is a quadratic in x.
    # The determinant is exactly quadratic in x, so three evaluations
    # determine it.  log-determinants avoid overflow; values are rescaled
    # by a common factor, which does not change the roots.
    shift = s_min ** 2 * np.eye(i + 1)

    def quadratic_roots(centre, t):
        """Fit the quadratic det(XX^T - s_min^2 I) from its values at
        centre-t, centre, centre+t and return its real root(s)."""
        xs = (centre - t, centre, centre + t)
        logs = [np.linalg.slogdet(gram(x) - shift) for x in xs]
        finite = [l for s, l in logs if s != 0 and np.isfinite(l)]
        if not finite:
            return []
        ref = max(finite)
        d = [s * np.exp(l - ref) if s != 0 and np.isfinite(l) else 0.0
             for s, l in logs]
        # coefficients in the shifted variable u = x - centre
        alpha = (d[2] + d[0] - 2.0 * d[1]) / (2.0 * t * t)
        beta = (d[2] - d[0]) / (2.0 * t)
        gamma = d[1]
        scale = abs(alpha) + abs(beta) + abs(gamma)
        if abs(alpha) > 1e-12 * scale:
            disc = beta * beta - 4.0 * alpha * gamma
            if disc >= 0.0:
                r = np.sqrt(disc)
                us = [(-beta + r) / (2 * alpha), (-beta - r) / (2 * alpha)]
            else:                      # noise pushed a double root complex
                us = [-beta / (2 * alpha)]
        elif abs(beta) > 1e-12 * scale:
            us = [-gamma / beta]
        else:
            us = []
        return [centre + u for u in us if np.isfinite(u)]

    def pick_best(candidates):
        # Several roots can make s_min^2 *an* eigenvalue; keep the one at
        # which it is the k-th largest, i.e. the smallest sigma_k.
        # Among roots that reach the bound, take the one closest to the
        # low-rank prediction; otherwise the one with the smallest sigma_k.
        scored = [(x, sigma_k(x)) for x in candidates]
        if not scored:
            return None, np.inf
        optimal = [(x, s) for x, s in scored if s <= s_min + tol]
        if optimal:
            return min(optimal, key=lambda xs: abs(xs[0] - x_pred))
        return min(scored, key=lambda xs: xs[1])

    tol = 1e-6 * s_min + 1e-9

    # If the low-rank prediction already reaches the bound it is optimal
    # (the bound is the minimum), and it is the most plausible of the
    # optimal values when the optimum is not unique.
    s_pred = sigma_k(x_pred)
    if s_pred <= s_min + tol:
        return x_pred, s_pred, s_min, False

    # First fit around 0, then re-fit close to the best root found: the
    # determinant is exactly quadratic, and sampling near the root makes
    # the computed root far more accurate in floating point.
    best_x, best_s = pick_best(quadratic_roots(x_pred, 1.0))
    for _ in range(2):
        if best_x is None or best_s <= s_min + tol:
            break
        h = 1e-2 * max(1.0, abs(best_x))
        x2, s2 = pick_best(quadratic_roots(best_x, h) + [best_x])
        if x2 is not None and s2 < best_s:
            best_x, best_s = x2, s2

    if best_x is not None and best_s <= s_min + tol:
        return best_x, best_s, s_min, False

    # Fallback: closed form was numerically unreliable (typically noiseless
    # data, where the determinant is identically zero).  Minimise sigma_k
    # directly over the single unknown.
    x = _scan_minimise(sigma_k, x_pred)
    s_x = sigma_k(x)
    if best_x is not None and best_s < s_x:
        x, s_x = best_x, best_s
    return x, s_x, s_min, True


# --------------------------------------------------------------------------
# full SPOC
# --------------------------------------------------------------------------

def spoc_complete(W, mask, rank=4, verbose=False):
    """
    Spectrally optimal completion of W (missing entries where mask is False).
    Returns (W_completed, info).  Observed entries are returned unchanged.
    """
    W = np.asarray(W, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    if W.shape != mask.shape:
        raise ValueError("W and mask must have the same shape")
    m, n = W.shape
    k = rank + 1

    order = young_column_order(mask)
    inverse = np.argsort(order)
    Wy = W[:, order].copy()
    My = mask[:, order]
    Wy[~My] = 0.0

    # rescale for numerical stability (the optimal completion scales with W)
    scale = float(np.abs(Wy[My]).max()) if My.any() else 1.0
    scale = scale if scale > 0 else 1.0
    Wy /= scale

    lengths = My.sum(axis=0)
    n_missing = int((~My).sum())
    n_fallback = 0
    worst_gap = 0.0
    t0 = time.perf_counter()

    # Fill rows top to bottom; within a row, right to left (Section 3).
    for i in range(m):
        c = int(np.sum(lengths <= i))      # missing columns in row i: 0..c-1
        if c == 0:
            continue
        if i < rank:
            raise ValueError(
                f"Row {i} has missing entries but only {i} rows above it; "
                f"need at least {rank} fully known rows above the first "
                "missing entry (for rank 4: first 2 frames fully observed).")
        if n - (c - 1) < k:
            raise ValueError(
                f"Row {i}: only {n - (c - 1)} columns from the rightmost "
                f"missing entry onwards; need at least {k} (e.g. at least "
                f"{k} points visible in every frame).")

        top = Wy[:i, :]                    # rows above i: complete by now
        j = c - 1
        P = top[:, j + 1:] @ top[:, j + 1:].T
        q0 = top[:, j + 1:] @ Wy[i, j + 1:]
        c0 = float(Wy[i, j + 1:] @ Wy[i, j + 1:])

        for j in range(c - 1, -1, -1):
            a = top[:, j]
            P = P + np.outer(a, a)         # Gram of rows 0..i-1, columns j..
            x, s_got, s_min, fb = _solve_entry(P, a, q0, c0, k)
            Wy[i, j] = x
            n_fallback += int(fb)
            worst_gap = max(worst_gap, s_got - s_min)
            # column j becomes part of C and b for the next entry (j-1)
            q0 = q0 + a * x
            c0 = c0 + x * x

        if verbose:
            print(f"  row {i + 1}/{m} done ({c} entries filled)")

    seconds = time.perf_counter() - t0
    W_out = (Wy * scale)[:, inverse]
    W_out[mask] = W[mask]                  # observed entries exactly as given

    info = {
        "rank": rank,
        "n_missing": n_missing,
        "n_fallback": n_fallback,
        "seconds": seconds,
        "sigma_k_final": float(np.linalg.svd(W_out, compute_uv=False)[k - 1]),
        "worst_gap_to_bound": worst_gap * scale,
    }
    return W_out, info


# --------------------------------------------------------------------------
# self-test on synthetic rigid-body data
# --------------------------------------------------------------------------

def _rodrigues(w):
    """Rotation matrix from an axis-angle vector w (angle = |w|)."""
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    kx, ky, kz = w / th
    K = np.array([[0, -kz, ky], [kz, 0, -kx], [-ky, kx, 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def make_synthetic(F=15, N=150, noise=0.5, n_full=10, min_frames=3, seed=0):
    """Affine projections of a rigid 3-D point cloud.  Returns the noiseless
    W (rank 4), a noisy copy, and a Young-diagram observation mask."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-50, 50, size=(3, N))
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    rows = []
    for f in range(F):
        R = _rodrigues(axis * 0.06 * f)
        t = rng.uniform(-20, 20, size=2)
        rows.append(R[:2] @ X + t[:, None])
    W = np.vstack(rows)
    W_noisy = W + noise * rng.normal(size=W.shape)
    L = rng.integers(min_frames, F + 1, size=N)   # frames each point is seen
    L[:n_full] = F
    mask = np.arange(2 * F)[:, None] < 2 * L[None, :]
    return W, W_noisy, mask


def _self_test():
    np.set_printoptions(precision=4, suppress=True)
    for noise in (0.0, 0.5, 2.0):
        W_true, W_obs, mask = make_synthetic(noise=noise)
        W_hat, info = spoc_complete(W_obs, mask, rank=4)

        missing = ~mask
        sv = lambda A: np.linalg.svd(A, compute_uv=False)[4]
        W_truthfill = W_obs.copy()
        W_truthfill[missing] = W_true[missing]
        W_zerofill = W_obs.copy()
        W_zerofill[missing] = 0.0
        rms = np.sqrt(np.mean((W_hat[missing] - W_true[missing]) ** 2))

        print(f"\nnoise std = {noise}")
        print(f"  missing entries          : {info['n_missing']} "
              f"of {mask.size} ({100 * info['n_missing'] / mask.size:.0f}%)")
        print(f"  time                     : {info['seconds']:.2f} s "
              f"(fallbacks: {info['n_fallback']})")
        print(f"  observed entries kept    : "
              f"{np.array_equal(W_hat[mask], W_obs[mask])}")
        print(f"  sigma_5 SPOC completion  : {sv(W_hat):.6f}")
        print(f"  sigma_5 true-value fill  : {sv(W_truthfill):.6f}"
              "   (SPOC should be <= this)")
        print(f"  sigma_5 zero fill        : {sv(W_zerofill):.6f}")
        print(f"  RMS error of filled vals : {rms:.4f} pixels")


if __name__ == "__main__":
    _self_test()
