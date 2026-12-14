# Results: NeRF vs HashNeRF

All runs on one RTX 2080 Ti GPU, 1,024 rays per iteration, every 8th photo held out for testing.
NeRF: 200,000 iterations, Adam. HashNeRF: 50,000 iterations, RAdam.

## Summary table

| Dataset | Method | Iterations | Training time | Training PSNR (dB) | Test PSNR (dB) | Test SSIM |
|---|---|---|---|---|---|---|
| Fortress | NeRF | 200,000 | 7 h 13 m | 33.64 ± 0.44 | 32.61 ± 0.91 | 0.922 ± 0.011 |
| Fortress | HashNeRF | 50,000 | 4 h 42 m | 32.64 ± 0.58 | 31.84 ± 1.21 | 0.912 ± 0.016 |
| Fruits (48 photos) | NeRF | 200,000 | 6 h 21 m | 34.89 ± 0.59 | 24.37 ± 1.47 | 0.877 |
| Fruits (48 photos) | HashNeRF | 50,000 | 3 h 59 m | 32.18 ± 0.69 | 25.74 ± 3.04 | 0.839 |
| Fruits (70 photos) | NeRF | 200,000 | 6 h 49 m | 33.15 ± 0.26 | 25.71 ± 3.37 | 0.880 |
| Fruits (70 photos) | HashNeRF | 50,000 | 4 h 14 m | 31.49 ± 0.31 | 26.24 ± 4.25 | 0.840 |

## How each number was obtained

- **Training time**: wall-clock time of the full training run.
- **Training PSNR**: from the training log (`[TRAIN]` lines, printed every 100 iterations). Each value is the PSNR of the fine network's colours on that iteration's random batch of 1,024 training pixels. The table gives the mean ± standard deviation of the last 20 logged values (the last 2,000 iterations).
- **Test PSNR**: PSNR = 10 log10(1 / MSE), with pixel values in [0, 1], computed on each held-out test view and averaged; ± is the standard deviation over the test views.
- **Test SSIM**: structural similarity (11 × 11 Gaussian window, sigma 1.5), averaged over the test views.
- Training PSNR and test PSNR/SSIM are computed on different images: training PSNR on the photos the model learned from, test scores on photos it never saw.

## Datasets

| Dataset | Photos | Training views | Test views | Image size used |
|---|---|---|---|---|
| Fortress (LLFF) | 42 | 36 | 6 | 504 × 378 |
| Fruits (48 photos) | 48 | 42 | 6 | 504 × 284 |
| Fruits (70 photos) | 70 | 61 | 9 | 504 × 284 |

## Training time saved by HashNeRF

| Dataset | NeRF | HashNeRF | Saving |
|---|---|---|---|
| Fortress | 7 h 13 m | 4 h 42 m | 35 % |
| Fruits (48 photos) | 6 h 21 m | 3 h 59 m | 37 % |
| Fruits (70 photos) | 6 h 49 m | 4 h 14 m | 38 % |

## Additional results

- Fruits (70 photos) without test view IMG_9280 (a photo with a hand shadow, about 17 dB for both methods): test PSNR 26.74 dB for NeRF, 27.39 dB for HashNeRF.
- Single test views shown in the report: Fortress view 16, NeRF 34.25 dB, HashNeRF 33.87 dB; Fruits IMG_9210, NeRF 29.63 dB, HashNeRF 30.50 dB.

## Gap between training and test PSNR

| Dataset | NeRF | HashNeRF |
|---|---|---|
| Fortress | 1.0 dB | 0.8 dB |
| Fruits (48 photos) | 10.5 dB | 6.4 dB |
| Fruits (70 photos) | 7.4 dB | 5.3 dB |

On Fortress both methods carry what they learn over to unseen views almost fully. On the Fruits data both fit the training photos well but score much lower on held-out views; possible reasons are the fewer, less evenly spread views and the hand-shadow photo. More photos (48 to 70) shrink the gap for NeRF, and HashNeRF's gap is smaller than NeRF's on every dataset.
