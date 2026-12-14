# NeRF vs HashNeRF on real scenes: Fortress and Fruits

Comparison of NeRF (nerf-pytorch) and hash-grid NeRF (HashNeRF-pytorch,
an implementation of Instant-NGP's multiresolution hash encoding) on two
forward-facing scenes:

Fortress from the LLFF dataset (42 photos, 6 held out for testing)
Fruits, my own iPhone capture, with camera poses from COLMAP, trained twice: on 48 photos and on 70 photos (every 8th photo held out). The 48 photos are part of the 70-photo set, so only the 70-photo data and runs are stored here; the 48-photo COLMAP model is in colmap/colmap_fruits.

| RESULTS.md | all results: timings, training PSNR, test PSNR and SSIM for every run |

Shramana Sen, MSc, Imaging, Vision and High Performance Computing, Heriot Watt University and University of Edinburgh.


## Repository layout

| Folder | Contents |
|---|---|
| `nerf-pytorch/` | NeRF code and configs as used for these runs |
| `HashNeRF-pytorch/` | HashNeRF code and configs, plus `render_test_plain.py` (renders the test views) |
| `data/fortress/`, `data/fruits2_ff/` | `poses_bounds.npy` and the 1/8-size training images (`images_8`); Fruits also has the original photos |
| `colmap/` | COLMAP sparse models (text format) |
| `results/<scene>_<method>/` | training logs (`.out`, `.err`), run settings and rendered test views (`run/`) |
| `results/scores/` | per-view PSNR and SSIM tables from `eval_testset.py` |
| `tools/` | `colmap_to_llff.py`, `view_spread.py`, `eval_testset.py`, `plot_psnr_time.py`, `pipeline.py` |
| `slurm/` | Slurm job scripts used on the GPU cluster |
| `spoc/` | an attempt to estimate the Fortress camera poses with SPOC (Aguiar et al., ICIP 2008) instead of COLMAP; it did not give usable poses, so all runs use COLMAP poses |

| environment.yml | the conda environment used (rebuild with conda env create -f environment.yml) |

Model checkpoints are not included (too large for GitHub).

## Reproducing

1. **Poses for your own photos:** run COLMAP (feature extraction, exhaustive
   matching, mapper; see `slurm/`), then
   `python tools/colmap_to_llff.py --model <sparse_txt> --images <images> --out <scene> --max_angle 40`
   to write `poses_bounds.npy` in LLFF format.
2. **NeRF:** `cd nerf-pytorch && python run_nerf.py --config configs/<scene config>`
3. **HashNeRF:** `cd HashNeRF-pytorch && python run_nerf.py --config configs/<scene config> --finest_res 512 --log2_hashmap_size 19 --lrate 0.01 --lrate_decay 10`
4. **Scores:** `python tools/eval_testset.py --gt_dir <scene>/images_8 --pred NeRF=<testset folder> --pred HashNeRF=<testset folder> --csv scores.csv`

## Credits

* nerf-pytorch by Yen-Chen Lin (MIT licence), https://github.com/yenchenlin/nerf-pytorch
* HashNeRF-pytorch by Yash Bhalgat (MIT licence), https://github.com/yashbhalgat/HashNeRF-pytorch
* NeRF: Mildenhall et al., ECCV 2020. Instant-NGP: Müller et al., SIGGRAPH 2022.
* COLMAP: Schönberger and Frahm, CVPR 2016.
* Fortress scene: LLFF dataset, Mildenhall et al., SIGGRAPH 2019.
