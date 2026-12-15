# Course project — verified screening results (provisional final report)
## Objective
Replace the intermediate SwinIR RGB reconstruction, resize and TiTok patch embedding with a learned feature-to-feature convolution, while retaining pretrained feature extraction, TiTok transformer, token predictor and decoder. Bridge B is a 4×4 stride-4 convolution (180→768 channels); 2,212,608 trainable parameters. Distillation aligns the pre-position-embedding patch representation using L1. All native models frozen.

## Protocol
VOC2012 Mix-B, 1,464 training images, development 100, screening 300, seed 20261209, FP32, K=24. Both bridges trained 3,000 updates, selected on development mean gain retention. AdamW 1e-3 for 400 updates, restarted at 1e-4 thereafter, weight decay .01, clipping 1. Selected checkpoint SHA256: `7379b33ed82af6398a9c9b81abf746e433b5404116d9e9b6a3e7ae9297f6a885`.

## Observed results
| Method | mIoU A (%) | mIoU B (%) | PSNR (dB) | SSIM |
|---|---:|---:|---:|---:|
| degraded | 22.27 | 23.46 | 20.86 | 0.5608 |
| native | 59.90 | 64.05 | 18.78 | 0.4668 |
| random_B | 3.38 | 3.39 | 6.58 | 0.1228 |
| A_pool | 34.23 | 32.68 | 18.25 | 0.4256 |
| B_stride | 57.89 | 63.09 | 18.70 | 0.4591 |

Bridge B retains 94.66% / 97.63% of native downstream gain (mean 96.14%). Relative to native, mIoU difference is −2.01 / −0.96 pp; paired image bootstrap 95% intervals from screening are [−3.36, −0.82] / [−2.48, 0.69]. The latter is not proof of equivalence. On T4, encoder P50 latency 82.88→51.27 ms (−38.14%); full-image restoration 336.61→270.92 ms (−19.52%). Counted MAC reduction of replaced region 97.58%, not whole pipeline. See source CSVs in results and visual examples.

## Conclusion and limitations
The direct bridge is an effective course-project optimization, not a claim of SOTA. Pooling and strided convolution differ in capacity, so ablation does not isolate sampling alone. The original decoder and unused tensors remain stored. One seed, one degradation suite, one downstream task. Final confirmation (1,049 images) is not yet evaluated. No fabricated confirmation metric. Standalone deployment requires real GPU replay.
