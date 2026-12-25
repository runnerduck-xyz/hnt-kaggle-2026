"""Device and precision policy for inference (added for the CPU-safe S7c bundle).

Default ('auto'): CUDA with bfloat16 autocast when the GPU supports bf16 natively
(compute capability >= 8.0) - the exact path used to produce the S7c weights' reference
CSV; otherwise float32, on CUDA (older GPUs such as T4/P100) or on CPU.
Override with NT_PRECISION=bf16 or NT_PRECISION=fp32, and NT_DEVICE=cpu or NT_DEVICE=cuda.
"""
import contextlib
import os
import sys
import torch


def device():
    want = os.environ.get('NT_DEVICE', 'auto')
    if want == 'auto':
        want = 'cuda' if torch.cuda.is_available() else 'cpu'
    return torch.device(want)


def precision(dev):
    mode = os.environ.get('NT_PRECISION', 'auto')
    if mode == 'auto':
        mode = 'bf16' if dev.type == 'cuda' and torch.cuda.get_device_capability(dev) >= (8, 0) else 'fp32'
    assert mode in ('bf16', 'fp32'), mode
    return mode


def amp(dev, mode):
    return torch.autocast(dev.type, dtype=torch.bfloat16) if mode == 'bf16' else contextlib.nullcontext()


def report(tag, dev, mode):
    name = torch.cuda.get_device_name(dev) if dev.type == 'cuda' else 'cpu'
    print(f'[{tag}] device {dev} ({name}), precision {mode}, torch {torch.__version__}', file=sys.stderr, flush=True)
