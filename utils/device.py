"""Device and mixed-precision helpers."""

import contextlib

import torch


def get_device():
    """The GPU when one is available, otherwise the CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def use_amp(requested, device):
    """AMP is only used when it was requested and the device is a GPU."""
    return bool(requested) and device.type == "cuda"


def autocast_context(device, enabled):
    """Context manager for fp16 autocast; a no-op when disabled."""
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def make_grad_scaler(device, enabled):
    """GradScaler for fp16 loss scaling (disabled on CPU or when AMP is off)."""
    return torch.amp.GradScaler("cuda", enabled=bool(enabled) and device.type == "cuda")


def reset_peak_memory(device):
    """Reset the GPU peak-memory counter (no-op on CPU)."""
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def peak_memory_gb(device):
    """Peak allocated GPU memory in GB (0.0 on CPU)."""
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / 1024 ** 3
    return 0.0


def to_device(batch_tensor, device, channels_last=False):
    """Move an image batch to the device, optionally in channels_last memory format."""
    batch_tensor = batch_tensor.to(device, non_blocking=True)
    if channels_last and batch_tensor.ndim == 4:
        batch_tensor = batch_tensor.contiguous(memory_format=torch.channels_last)
    return batch_tensor
