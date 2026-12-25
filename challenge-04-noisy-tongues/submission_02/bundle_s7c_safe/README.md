Variant: stack_blend3_tau
See train.sh header for training order. Inference: predict.sh (per-clip, deterministic).
Device: inference uses CUDA with bf16 autocast when a GPU with native bf16 is present (same computation as S7c); otherwise it falls back to fp32 on CPU or on older GPUs. CPU fp32 matched S7c on a 40-clip test subset; CPU runtime is roughly 17 s per clip on a laptop CPU.
