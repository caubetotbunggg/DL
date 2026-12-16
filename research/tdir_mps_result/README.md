# TDIR latency benchmark on Apple MPS

This directory contains the executed benchmark notebook and the reproducible result files from the 10-image locked development subset.

- Device: Apple arm64 macOS, PyTorch 2.9.1, FP32 MPS
- Measurements: 10 warmups; 50 encoder repetitions; 30 full-pipeline repetitions
- Rows: 5,700; native preflight parity passed (`swin=0`, `tail=0`, `decode=0`)
- Accuracy values are historical frozen screening values; this run measures latency only.

See `latency_summary.csv` for aggregate timings and `latency_raw.csv` for all measurements.
