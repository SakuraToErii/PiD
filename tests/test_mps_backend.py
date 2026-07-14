# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from pid._src.models.pid_distill_model_infer import PidInferenceModel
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
