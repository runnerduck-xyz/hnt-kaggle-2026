Variant: stack_blend3_tau
See train.sh header for training order. Inference: predict.sh (per-clip, deterministic).

## Inference device

Prediction selects CUDA with BF16 autocast on a GPU with native BF16 support.
CUDA devices without native BF16 run in FP32 with TF32 disabled. With no CUDA
device, prediction uses CPU FP32. Set `S7C_DEVICE=cpu` to force CPU or
`S7C_DEVICE=cuda` to require CUDA. Set `S7C_CPU_THREADS` to change the CPU
inference thread count from its default of four. Training still requires CUDA.
