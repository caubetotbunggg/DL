# Final course-project results (16 December 2026)

**Use this file for the submitted slides and report.** The earlier RESULTS.md and MPS run are historical, not the final T4 benchmark.

## Accuracy — locked 300-image VOC2012 Mix-B screening

| Method | mIoU A (%) | mIoU B (%) | Mean mIoU (%) |
|---|---:|---:|---:|
| TaskTok | 59.90 | 64.05 | 61.98 |
| Bridge B | 57.89 | 63.09 | 60.49 |
| V0 DA-HLF | 42.57 | 41.40 | 41.98 |

Bridge B retains 96.14% of TaskTok's improvement over degraded inputs (average of the evaluator-specific gain-retention ratios; not raw mIoU retention). Accuracy is historical screening; it was not measured during the latency run.

## Final Kaggle Tesla T4 latency

FP32, sequential batch-one processing, ten locked development images (two 512×512 patches each), synchronized timing, 10 warmups per image/method/mode, 50 encoder repetitions and 30 restoration/full repetitions; 5,700 timed measurements. P50 latency in milliseconds:

| Mode | TaskTok | Bridge B | V0 DA-HLF |
|---|---:|---:|---:|
| encoder_patch | 82.26 | 51.57 | 5.69 |
| encoder_all_patches | 165.46 | 102.86 | 11.49 |
| restore_patch | 167.66 | 134.97 | 87.49 |
| restore_image | 338.16 | 272.56 | 175.56 |
| image_plus_A | 360.46 | 295.26 | 198.86 |

Bridge B reduces encoder P50 latency by **37.31%** and full restoration + evaluator A latency by **18.09%**.

[Raw timing and protocol](results/kaggle_t4_final/), [E1/E2 screening and gradient audit](results/v0_e1_e2/), [E3/E4 loss and decoder experiments](results/v0_e3_e4/).

## V0 experiments and checkpoint

V0 uses a 3,545,312-parameter convolution–attention encoder. The selected 6,000-update DA-HLF weights are in [checkpoints/V0_DA_HLF.pt](checkpoints/V0_DA_HLF.pt); architecture in [v0.py](v0.py). E1/E2 and E3/E4 notebooks require the original complete resume bundles described in their first cells; the final weights-only checkpoint cannot replace those bundles. The notebooks are original research artifacts, not an independent rerun.

For benchmark reproduction, use the existing notebooks/TDIR_Latency_Benchmark_Kaggle_Mac.ipynb with the original TDIR_Latency_Weights.zip and private pinned assets. The included benchmark_bundle.json records exact file hashes. If using a directory instead of the ZIP, the files in that directory must match every hash in this manifest; otherwise use the original archive. No private dataset, credentials, or external pretrained tensors are included here. Obtain authorized access to the original private Kaggle assets from the project owner.

The separate full-validation diagnostic found mismatched regenerated degraded inputs; no independent 1,049-image or full 1,449-image mIoU is claimed. [Diagnostic evidence](results/confirmation_diagnostic/).

## Submitted materials

- [Presentation (PDF)](https://drive.google.com/file/d/1N036gbOxkGPSYWserOghztqRxWxbfG-A/view)
- [Technical report (PDF)](https://drive.google.com/file/d/1_Jr28eiB1amK6gSAL-__HafCjl12tsKw/view)
