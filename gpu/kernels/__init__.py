"""Triton kernels of ForgeML (M7). Run in the environment `gpu/README.md` sets up, not in python/'s."""

import torch


def device() -> str:
    """The GPU to run on: CUDA if there is one, else Apple's (through triton-msl)."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    raise RuntimeError("no GPU: Triton kernels need CUDA or Metal (triton-msl)")


def synchronize() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    else:
        torch.mps.synchronize()
