# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from pid._src.models.pid_distill_model_infer import PidInferenceModel, _sample_spatial_tiles
from pid._src.networks.lq_projection_2d import SigmaAwarePerTokenAndDimGate, SigmaAwarePerTokenGate


@pytest.mark.parametrize("gate_cls", [SigmaAwarePerTokenGate, SigmaAwarePerTokenAndDimGate])
def test_sigma_gate_preserves_low_precision_dtype(gate_cls) -> None:
    gate = gate_cls(8).to(dtype=torch.float16)
    x = torch.randn((1, 4, 8), dtype=torch.float16)
    lq = torch.randn_like(x)
    sigma = torch.tensor([0.5], dtype=torch.float32)

    output = gate(x, lq, sigma)

    assert output.dtype is torch.float16


def test_multistep_sampler_keeps_state_in_model_dtype() -> None:
    model = PidInferenceModel.__new__(PidInferenceModel)
    torch.nn.Module.__init__(model)
    model.fm_trainer = SimpleNamespace(timescale=1.0)
    model.config = SimpleNamespace(student_sample_type="sde", prediction_type="velocity")
    model.autocast_dtype = None
    model.device = torch.device("cpu")
    seen_dtypes = []

    def net(x, *_args, **_kwargs):
        seen_dtypes.append(x.dtype)
        return torch.zeros_like(x)

    noise = torch.randn((1, 3, 4, 4), dtype=torch.bfloat16)
    result = model._student_sample_loop(
        noise,
        torch.tensor([0.9, 0.4, 0.0], dtype=torch.float32),
        torch.zeros((1, 2, 4), dtype=torch.bfloat16),
        torch.zeros((1, 2, 2, 2), dtype=torch.bfloat16),
        torch.zeros(1, dtype=torch.float32),
        generator=torch.Generator().manual_seed(0),
        net=net,
    )

    assert seen_dtypes == [torch.bfloat16, torch.bfloat16]
    assert result.dtype is torch.bfloat16


def test_spatial_tiling_bounds_and_blends_large_mps_aspect_ratio() -> None:
    # Scaled-down equivalent of the failing 656x1008 -> 2624x4032 request:
    # the same 82x126 latent grid and the same 32x32 latent tile plan.
    noise = torch.zeros((1, 3, 504, 328))
    lq_latent = torch.zeros((1, 16, 126, 82))
    seen_shapes = []

    def sample_tile(noise_tile, lq_tile):
        seen_shapes.append((noise_tile.shape[-2:], lq_tile.shape[-2:]))
        return torch.ones_like(noise_tile)

    result = _sample_spatial_tiles(
        noise,
        lq_latent,
        sample_tile,
        max_output_size=128,
        overlap=16,
    )

    assert len(seen_shapes) == 15
    assert all(max(output_shape) <= 128 for output_shape, _ in seen_shapes)
    assert result.shape == noise.shape
    torch.testing.assert_close(result, torch.ones_like(result))
