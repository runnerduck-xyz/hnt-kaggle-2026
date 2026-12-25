Variant: stack_blend3_tau
See train.sh header for training order. Inference: predict.sh (per-clip, deterministic).

CPU-safe build of S7c (2026-12-19). Weights, training code and the decision rule are unchanged
from S7c (bundle sha256 c4ddb6a1...e7ba). Only inference device/precision handling changed:
code/device_policy.py, used by code/submission_02/infer.py and code/trackb/test_logits.py.
- Default: CUDA with bfloat16 autocast when the GPU supports bf16 natively (compute capability >= 8.0),
  which is the path that produced the reference predictions; otherwise float32 on CUDA (e.g. T4/P100)
  or on CPU when no GPU is present.
- Overrides: NT_DEVICE=cpu|cuda, NT_PRECISION=bf16|fp32. The chosen device and precision are printed to stderr.
- CPU inference is slow: about 15-18 s per clip on a 16-thread laptop CPU (full 1,414-clip test set ~6-7 h).
