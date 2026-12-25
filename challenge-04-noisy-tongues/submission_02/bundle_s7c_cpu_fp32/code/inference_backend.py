"""Select the inference device and precision for the S7c prediction scripts."""
import os

import torch


def inference_backend():
    requested = os.environ.get('S7C_DEVICE', 'auto')
    if requested not in ('auto', 'cpu', 'cuda'):
        raise ValueError('S7C_DEVICE must be auto, cpu, or cuda')

    cuda_available = requested != 'cpu' and torch.cuda.is_available()
    if requested == 'cuda' and not cuda_available:
        raise RuntimeError('S7C_DEVICE=cuda requires an available CUDA device')
    if not cuda_available:
        torch.set_num_threads(int(os.environ.get('S7C_CPU_THREADS', '4')))
        return torch.device('cpu'), False

    on_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    if not on_bf16:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    return torch.device('cuda'), on_bf16
