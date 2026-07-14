# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch


def resolve_device(value: str | torch.device = "auto") -> torch.device:
    """Resolve an inference device and validate explicitly requested backends."""
    if str(value) == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but PyTorch cannot access a CUDA device")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested, but PyTorch cannot access Apple Metal")
    return device


def resolve_dtype(value: str, device: torch.device) -> torch.dtype:
    """Use the fastest stable inference dtype for the selected backend."""
    if value == "auto":
        if device.type == "cuda":
            return torch.bfloat16
        if device.type == "mps":
            return torch.bfloat16 if torch.backends.mps.is_macos_or_newer(14, 0) else torch.float16
        return torch.float32
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[value]


def make_generator(device: torch.device, seed: int) -> torch.Generator:
    """Create a deterministic generator; MPS draws originate on CPU for portability."""
    generator_device = device if device.type == "cuda" else torch.device("cpu")
    return torch.Generator(device=generator_device).manual_seed(seed)


def randn_tensor(
    shape,
    *,
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator,
) -> torch.Tensor:
    """Draw on the generator's backend and transfer once when the target is MPS."""
    source_device = torch.device(generator.device)
    return torch.randn(shape, device=source_device, dtype=dtype, generator=generator).to(device)


def empty_device_cache(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()
