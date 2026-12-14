"""Re-render the held-out test views of a trained HashNeRF model and save them as
plain PNGs (same size as the photos), so eval_testset.py can compute PSNR and SSIM.

It does NOT train and does NOT change any HashNeRF file: it imports HashNeRF's own
functions from run_nerf.py and loads the latest checkpoint of the experiment.

Put this file in ~/B31XS/HashNeRF-pytorch and run it from that folder with the SAME
options used for training, plus:
  --exp_folder  name of the folder inside ./logs that holds the checkpoints
  --out         folder where the plain renders are written
"""
import argparse
import os
import sys

import imageio.v2 as imageio
import numpy as np
import torch

# our two extra options; everything else goes to HashNeRF's own option parser
extra = argparse.ArgumentParser(add_help=False)
extra.add_argument("--exp_folder", required=True)
extra.add_argument("--out", required=True)
ours, rest = extra.parse_known_args()

import run_nerf                                    # HashNeRF's training script (training does not start on import)
from run_nerf import config_parser, create_nerf, render
from load_llff import load_llff_data
from run_nerf_helpers import get_rays
try:                                               # the bounding-box helper lives in one of these two files
    from load_llff import get_bbox3d_for_llff
except ImportError:
    from utils import get_bbox3d_for_llff

args = config_parser().parse_args(rest)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# HashNeRF sets this inside its own "__main__" block, which does not run when we import it:
# new tensors (sample positions along rays, etc.) are then created on the GPU, as in training
if torch.cuda.is_available():
    torch.set_default_tensor_type("torch.cuda.FloatTensor")

# ---- load the scene exactly as training did -----------------------------------
out = load_llff_data(args.datadir, args.factor, recenter=True, bd_factor=.75, spherify=args.spherify)
images, poses = out[0], out[1]
hwf = poses[0, :3, -1]
poses = poses[:, :3, :4]
i_test = np.arange(images.shape[0])[::args.llffhold]          # every 8th photo
H, W, focal = int(hwf[0]), int(hwf[1]), float(hwf[2])
K = np.array([[focal, 0, 0.5 * W], [0, focal, 0.5 * H], [0, 0, 1]])
args.bounding_box = get_bbox3d_for_llff(poses[:, :3, :4], [H, W, focal], near=0.0, far=1.0)

# ---- build the networks and load the latest checkpoint --------------------------
args.expname = ours.exp_folder
nerf = create_nerf(args)
render_kwargs_test, start = nerf[1], nerf[2]
render_kwargs_test.update({"near": 0.0, "far": 1.0})
print(f"Loaded checkpoint at iteration {start}; test views {list(i_test)}; size {W}x{H}")

# ---- render and save --------------------------------------------------------------
os.makedirs(ours.out, exist_ok=True)
psnrs = []
with torch.no_grad():
    for k, idx in enumerate(i_test):
        # make the rays on the CPU (as HashNeRF's get_rays does), then move them to the GPU
        rays_o, rays_d = get_rays(H, W, K, torch.Tensor(poses[idx]))
        rays = (rays_o.to(device), rays_d.to(device))
        rgb = render(H, W, K, chunk=args.chunk, rays=rays, **render_kwargs_test)[0]
        rgb = rgb.clamp(0, 1).cpu().numpy()
        mse = np.mean((rgb - images[idx]) ** 2)
        psnrs.append(-10 * np.log10(mse))
        imageio.imwrite(os.path.join(ours.out, f"{k:03d}.png"), (255 * rgb).round().astype(np.uint8))
        print(f"  view {idx:>3}: PSNR {psnrs[-1]:.3f} dB  -> {k:03d}.png")
print(f"Average PSNR over the test set: {np.mean(psnrs):.3f} dB")
print(f"Saved plain renders in {ours.out}")
