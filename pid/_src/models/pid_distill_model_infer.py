# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
PID distillation model — inference subset of the DMD2-distilled student.

The training-time teacher / fake_score / discriminator / DMD-loss machinery has been
stripped; what remains is the student net (`self.net`) plus the few-step sampler
(`_get_t_list`, `_student_sample_loop`, `_velocity_to_x0`) consumed by
`generate_samples_from_batch`.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from typing import Any, Callable, Optional

import attrs
import torch
from torch import Tensor

from pid._ext.imaginaire.lazy_config import instantiate as lazy_instantiate
from pid._ext.imaginaire.utils import misc
from pid._src.models.pixeldit_model import PixelDiTModel, PixelDiTModelConfig
from pid._src.utils.device import make_generator, randn_tensor

logger = logging.getLogger(__name__)
_MPS_TILE_SIZE = 1024
_MPS_TILE_OVERLAP = 128


def _tile_ranges(length: int, tile_size: int, overlap: int) -> list[tuple[int, int]]:
    if tile_size <= overlap or overlap < 0:
        raise ValueError(f"Expected tile_size > overlap >= 0, got tile_size={tile_size}, overlap={overlap}")
    if length <= tile_size:
        return [(0, length)]

    starts = list(range(0, length - tile_size + 1, tile_size - overlap))
    final_start = length - tile_size
    if starts[-1] != final_start:
        starts.append(final_start)
    return [(start, start + tile_size) for start in starts]


def _axis_blend_weight(
    length: int,
    leading_overlap: int,
    trailing_overlap: int,
) -> torch.Tensor:
    weight = torch.ones(length, dtype=torch.float32)
    if leading_overlap:
        weight[:leading_overlap] *= torch.linspace(0, 1, leading_overlap + 2, dtype=torch.float32)[1:-1]
    if trailing_overlap:
        weight[-trailing_overlap:] *= torch.linspace(1, 0, trailing_overlap + 2, dtype=torch.float32)[1:-1]
    return weight


def _sample_spatial_tiles(
    noise: torch.Tensor,
    lq_latent: torch.Tensor,
    sample_tile: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    *,
    max_output_size: int = _MPS_TILE_SIZE,
    overlap: int = _MPS_TILE_OVERLAP,
) -> torch.Tensor:
    """Sample overlapping spatial tiles and blend them into one full-resolution image."""
    image_h, image_w = noise.shape[-2:]
    latent_h, latent_w = lq_latent.shape[-2:]
    if image_h % latent_h or image_w % latent_w:
        raise ValueError(
            f"Tiled PiD requires integer output/latent scale, got output={(image_h, image_w)} "
            f"and latent={(latent_h, latent_w)}"
        )

    scale_h, scale_w = image_h // latent_h, image_w // latent_w
    tile_h = max(1, max_output_size // scale_h)
    tile_w = max(1, max_output_size // scale_w)
    overlap_h = min(tile_h - 1, overlap // scale_h)
    overlap_w = min(tile_w - 1, overlap // scale_w)
    y_ranges = _tile_ranges(latent_h, tile_h, overlap_h)
    x_ranges = _tile_ranges(latent_w, tile_w, overlap_w)
    if len(y_ranges) == len(x_ranges) == 1:
        return sample_tile(noise, lq_latent)

    logger.info(
        "MPS tiled attention: %d tiles, output=%dx%d, tile<=%d, overlap=%d",
        len(y_ranges) * len(x_ranges),
        image_h,
        image_w,
        max_output_size,
        overlap,
    )
    output_sum = torch.zeros(noise.shape, dtype=torch.float32, device="cpu")
    weight_sum = torch.zeros((1, 1, image_h, image_w), dtype=torch.float32, device="cpu")
    tile_count = len(y_ranges) * len(x_ranges)
    tile_index = 0

    for yi, (latent_top, latent_bottom) in enumerate(y_ranges):
        output_top, output_bottom = latent_top * scale_h, latent_bottom * scale_h
        leading_y = (y_ranges[yi - 1][1] - latent_top) * scale_h if yi else 0
        trailing_y = (latent_bottom - y_ranges[yi + 1][0]) * scale_h if yi + 1 < len(y_ranges) else 0
        weight_y = _axis_blend_weight(output_bottom - output_top, leading_y, trailing_y)

        for xi, (latent_left, latent_right) in enumerate(x_ranges):
            tile_index += 1
            output_left, output_right = latent_left * scale_w, latent_right * scale_w
            leading_x = (x_ranges[xi - 1][1] - latent_left) * scale_w if xi else 0
            trailing_x = (latent_right - x_ranges[xi + 1][0]) * scale_w if xi + 1 < len(x_ranges) else 0
            weight_x = _axis_blend_weight(output_right - output_left, leading_x, trailing_x)
            weight = weight_y[:, None] * weight_x[None, :]

            logger.info(
                "MPS tile %d/%d: output y=%d:%d x=%d:%d",
                tile_index,
                tile_count,
                output_top,
                output_bottom,
                output_left,
                output_right,
            )
            tile_noise = noise[..., output_top:output_bottom, output_left:output_right]
            tile_latent = lq_latent[..., latent_top:latent_bottom, latent_left:latent_right]
            tile_output = sample_tile(tile_noise, tile_latent).float().cpu()
            output_sum[..., output_top:output_bottom, output_left:output_right] += tile_output * weight
            weight_sum[..., output_top:output_bottom, output_left:output_right] += weight

    return (output_sum / weight_sum).to(device=noise.device, dtype=noise.dtype)


@attrs.define(slots=False)
class PidInferenceConfig(PixelDiTModelConfig):
    """Inference config for the distilled student."""

    # Frozen VAE config for encoding LQ images to latent.
    tokenizer: Any = None
    # VAE latent channels (must match tokenizer.latent_ch).
    state_ch: int = 16

    # Few-step student schedule.
    student_timestep: float = 1.0
    student_sample_steps: int = 4
    student_sample_type: str = "sde"
    student_t_list: Optional[list] = None


class PidInferenceModel(PixelDiTModel):
    """Inference-only PID distilled student."""

    def __init__(self, config: PidInferenceConfig):
        super().__init__(config)

        if config.tokenizer is not None:
            with misc.timer("PidModel: load_vae"):
                from pid._src.tokenizers.base_vae import BaseVAE

                self.vae_encoder: BaseVAE = lazy_instantiate(config.tokenizer)
                if config.state_ch > 0:
                    assert self.vae_encoder.latent_ch == config.state_ch, (
                        f"latent_ch {self.vae_encoder.latent_ch} != state_ch {config.state_ch}"
                    )
        else:
            self.vae_encoder = None
            logger.warning("No VAE configured — LQ latent encoding disabled.")

    @torch.no_grad()
    def encode_lq_latent(self, lq_image: Tensor) -> Tensor:
        """Encode an LQ image through the frozen VAE.

        Args:
            lq_image: [B, C, H_lq, W_lq] in [-1, 1].

        Returns:
            LQ latent [B, z_dim, zH, zW].
        """
        if lq_image.ndim == 4:
            lq_image = lq_image.unsqueeze(2)
        latent = self.vae_encoder.encode(lq_image)
        if latent.ndim == 5:
            latent = latent[:, :, 0, :, :]
        return latent

    # ---------------------------------------------------------------------
    # Net output ↔ (x0, velocity) conversion
    # ---------------------------------------------------------------------

    def _net_output_to_x0(
        self,
        x_t: torch.Tensor,
        net_output: torch.Tensor,
        t: torch.Tensor,
        prediction_type: str,
    ) -> torch.Tensor:
        if prediction_type == "x0":
            return net_output.to(x_t.dtype)
        if prediction_type == "velocity":
            original_dtype = x_t.dtype
            work_dtype = torch.float32 if x_t.device.type == "mps" else torch.float64
            s = [x_t.shape[0]] + [1] * (x_t.ndim - 1)
            t_shaped = t.to(work_dtype).view(*s)
            return (x_t.to(work_dtype) - t_shaped * net_output.to(work_dtype)).to(original_dtype)
        raise ValueError(f"Invalid prediction_type: {prediction_type}")

    def _net_output_to_velocity(
        self,
        x_t: torch.Tensor,
        net_output: torch.Tensor,
        t: torch.Tensor,
        prediction_type: str,
    ) -> torch.Tensor:
        if prediction_type == "velocity":
            return net_output
        if prediction_type == "x0":
            original_dtype = x_t.dtype
            work_dtype = torch.float32 if x_t.device.type == "mps" else torch.float64
            s = [x_t.shape[0]] + [1] * (x_t.ndim - 1)
            t_shaped = t.to(work_dtype).view(*s).clamp(min=5e-2)
            return ((x_t.to(work_dtype) - net_output.to(work_dtype)) / t_shaped).to(original_dtype)
        raise ValueError(f"Invalid prediction_type: {prediction_type}")

    def _velocity_to_x0(self, x_t: torch.Tensor, net_output: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self._net_output_to_x0(x_t, net_output, t, self.config.prediction_type)

    # ---------------------------------------------------------------------
    # Multi-step student sampler
    # ---------------------------------------------------------------------

    def _get_t_list(self, device, num_steps: Optional[int] = None) -> torch.Tensor:
        target_steps = num_steps if num_steps is not None else self.config.student_sample_steps

        if self.config.student_t_list is not None:
            full_t = torch.tensor(self.config.student_t_list, device=device, dtype=torch.float32)
            if target_steps != self.config.student_sample_steps:
                indices = torch.linspace(0, len(full_t) - 1, target_steps + 1).round().long()
                t_list = full_t[indices]
            else:
                t_list = full_t
        else:
            t_list = torch.linspace(
                self.config.student_timestep,
                0.0,
                target_steps + 1,
                device=device,
                dtype=torch.float32,
            )
        assert abs(t_list[-1].item()) < 1e-6, "t_list must end at 0"
        if num_steps is not None:
            logger.info(f"[distill inference] num_steps={num_steps}, t_list={t_list.tolist()}")
        return t_list

    def _student_sample_loop(
        self,
        noise: torch.Tensor,
        t_list: torch.Tensor,
        caption_embs: torch.Tensor,
        lq_latent: torch.Tensor,
        degrade_sigma_tensor: torch.Tensor,
        generator: Optional[torch.Generator] = None,
        net=None,
    ) -> torch.Tensor:
        B = noise.shape[0]
        timescale = self.fm_trainer.timescale
        autocast_ctx = self._autocast_context()
        x = noise
        net = net if net is not None else self.net

        with autocast_ctx:
            for t_cur, t_next in zip(t_list[:-1], t_list[1:]):
                t_cur_batch = t_cur.expand(B)
                t_cur_scaled = t_cur_batch * timescale

                v_pred = net(
                    x,
                    t_cur_scaled,
                    caption_embs,
                    lq_video_or_image=None,
                    lq_latent=lq_latent,
                    degrade_sigma=degrade_sigma_tensor,
                )

                if t_next.item() > 0:
                    if self.config.student_sample_type == "ode":
                        v_for_step = self._net_output_to_velocity(x, v_pred, t_cur_batch, self.config.prediction_type)
                        dt = t_next - t_cur
                        x = (x + dt * v_for_step).to(noise.dtype)
                    else:
                        x0_pred = self._velocity_to_x0(x, v_pred, t_cur_batch)
                        eps_infer = (
                            randn_tensor(
                                x0_pred.shape,
                                device=x0_pred.device,
                                dtype=x0_pred.dtype,
                                generator=generator,
                            )
                            if generator is not None
                            else torch.randn_like(x0_pred)
                        )
                        s = [B] + [1] * (x.ndim - 1)
                        t_next_bcast = t_next.reshape(1).expand(s)
                        x = ((1.0 - t_next_bcast) * x0_pred + t_next_bcast * eps_infer).to(noise.dtype)
                else:
                    x = self._velocity_to_x0(x, v_pred, t_cur_batch).to(noise.dtype)

        return x

    # ---------------------------------------------------------------------
    # Inference entry point
    # ---------------------------------------------------------------------

    def _validate_inference_data_batch(self, data_batch: dict) -> None:
        """Validate the strict three-field latent-only PiD inference contract."""
        expected_keys = {self.config.input_caption_key, "LQ_latent", "degrade_sigma"}
        actual_keys = set(data_batch)
        if actual_keys != expected_keys:
            missing = sorted(expected_keys - actual_keys)
            unexpected = sorted(actual_keys - expected_keys)
            raise ValueError(
                "PiD inference batch must contain exactly "
                f"{sorted(expected_keys)}; missing={missing}, unexpected={unexpected}"
            )
        if not isinstance(data_batch["LQ_latent"], torch.Tensor):
            raise ValueError("PiD inference requires a pre-computed LQ_latent tensor")
        if data_batch["LQ_latent"].ndim != 4:
            raise ValueError(
                f"PiD inference expects LQ_latent with shape [B, C, H, W], got {tuple(data_batch['LQ_latent'].shape)}"
            )

    def _resolve_inference_image_size(self, lq_latent: Tensor, image_size=None) -> tuple[int, int]:
        """Resolve output H/W from an override or from latent/VAE/SR scales."""
        if image_size is not None:
            if isinstance(image_size, (list, tuple)):
                if len(image_size) != 2:
                    raise ValueError(f"image_size must be a scalar or (H, W), got {image_size}")
                img_h, img_w = int(image_size[0]), int(image_size[1])
            else:
                img_h = img_w = int(image_size)
        else:
            if self.vae_encoder is None:
                raise ValueError("Cannot infer output size without a configured VAE; pass image_size explicitly")
            vae_scale = int(self.vae_encoder.spatial_compression_factor)
            net = self.net.module if hasattr(self.net, "module") else self.net
            if not hasattr(net, "sr_scale"):
                raise ValueError("Cannot infer output size because the PiD network has no sr_scale")
            sr_scale = int(net.sr_scale)
            img_h = int(lq_latent.shape[-2]) * vae_scale * sr_scale
            img_w = int(lq_latent.shape[-1]) * vae_scale * sr_scale

        if img_h <= 0 or img_w <= 0:
            raise ValueError(f"Resolved image_size must be positive, got {(img_h, img_w)}")
        return img_h, img_w

    @torch.no_grad()
    def generate_samples_from_batch(
        self,
        data_batch: dict,
        cfg_scale: float = None,
        num_steps: int = None,
        seed: int = 0,
        image_size=None,
        shift: float = None,
        **kwargs,
    ):
        """Generate SR images from a strict caption/latent/sigma batch."""
        self._validate_inference_data_batch(data_batch)

        lq_latent = data_batch["LQ_latent"]
        B = lq_latent.shape[0]
        img_h, img_w = self._resolve_inference_image_size(lq_latent, image_size)

        # Determine shift: explicit arg > SD3-style dynamic_shift (if configured) > config default.
        # The 4-step distilled sampler doesn't consume `shift` directly (it uses
        # student_t_list), but we keep the precedence ladder symmetric with the
        # non-distilled inference path in case future call sites read it.
        if shift is None and self.config.dynamic_shift is not None:
            import math

            _ds = self.config.dynamic_shift
            shift = _ds["base_shift"] * math.sqrt(max(img_h, img_w) / _ds["base_image_size_for_shift_calc"])

        captions = data_batch[self.config.input_caption_key]
        if isinstance(captions, str):
            captions = [captions] * B
        elif isinstance(captions, tuple):
            captions = list(captions)
        elif isinstance(captions, list) and len(captions) == 1 and B > 1:
            captions = captions * B
        if not isinstance(captions, list) or len(captions) != B:
            raise ValueError(
                f"data_batch[{self.config.input_caption_key!r}] must provide one caption per latent "
                f"(B={B}), got {type(captions).__name__} with length "
                f"{len(captions) if hasattr(captions, '__len__') else 'unknown'}"
            )
        caption_embs, _ = self._encode_text_raw(captions)
        caption_embs = caption_embs.to(**self.tensor_kwargs)

        lq_latent = lq_latent.to(**self.tensor_kwargs)

        sigma_val = data_batch["degrade_sigma"]
        if isinstance(sigma_val, torch.Tensor):
            degrade_sigma_tensor = sigma_val.to(device=self.device, dtype=torch.float32).reshape(-1)
            if degrade_sigma_tensor.numel() == 1:
                degrade_sigma_tensor = degrade_sigma_tensor.expand(B).contiguous()
            assert degrade_sigma_tensor.shape == (B,), (
                f"data_batch['degrade_sigma'] expected [B={B}], got {tuple(degrade_sigma_tensor.shape)}"
            )
        elif isinstance(sigma_val, (list, tuple)):
            degrade_sigma_tensor = torch.tensor(sigma_val, device=self.device, dtype=torch.float32)
            assert degrade_sigma_tensor.shape == (B,), (
                f"data_batch['degrade_sigma'] expected length {B}, got {len(sigma_val)}"
            )
        else:
            degrade_sigma_tensor = torch.full((B,), float(sigma_val), device=self.device, dtype=torch.float32)

        gen = make_generator(self.device, int(seed))
        noise = randn_tensor(
            (B, 3, img_h, img_w),
            device=self.device,
            dtype=self.precision,
            generator=gen,
        )

        self.net.eval()
        text_len = min(caption_embs.shape[1], self.net.txt_max_length)
        effective_steps = num_steps if num_steps is not None else self.config.student_sample_steps
        t_list = self._get_t_list(device=self.device, num_steps=num_steps) if effective_steps != 1 else None

        def sample(tile_noise: torch.Tensor, tile_lq_latent: torch.Tensor) -> torch.Tensor:
            # Select the net per tile shape so optional torch.compile caching remains correct.
            net = self._maybe_compile_net(tile_noise.shape[-2], tile_noise.shape[-1], text_len)
            if effective_steps == 1:
                t_student = torch.full((B,), self.config.student_timestep, device=self.device, dtype=torch.float32)
                t_student_scaled = t_student * self.fm_trainer.timescale
                with self._autocast_context():
                    v_student = net(
                        tile_noise,
                        t_student_scaled,
                        caption_embs,
                        lq_video_or_image=None,
                        lq_latent=tile_lq_latent,
                        degrade_sigma=degrade_sigma_tensor,
                    )
                return self._velocity_to_x0(tile_noise, v_student, t_student)

            return self._student_sample_loop(
                tile_noise,
                t_list,
                caption_embs,
                tile_lq_latent,
                degrade_sigma_tensor,
                generator=gen,
                net=net,
            )

        # MPS SDPA materializes a quadratic score buffer; spatial tiles bound it.
        if self.device.type == "mps" and max(img_h, img_w) > _MPS_TILE_SIZE:
            x0_student = _sample_spatial_tiles(noise, lq_latent, sample)
        else:
            x0_student = sample(noise, lq_latent)

        return x0_student.clamp(-1, 1).unsqueeze(2)

    # ---------------------------------------------------------------------
    # Checkpoint helpers (only the student `net.` prefix matters at inference)
    # ---------------------------------------------------------------------

    def model_dict(self) -> dict:
        return {"net": self.net}

    def state_dict(self, *args, **kwargs):
        return self.net.state_dict(prefix="net.")

    def load_state_dict(self, state_dict, strict=True, assign=False, **kwargs):
        _net_sd = OrderedDict()
        for k, v in state_dict.items():
            if k.startswith("net.") and not k.startswith("net_ema."):
                _net_sd[k[len("net.") :]] = v
            elif k.startswith("net_ema.") or k.startswith("fake_score.") or k.startswith("discriminator."):
                continue
            else:
                _net_sd[k] = v

        missing, unexpected = self.net.load_state_dict(_net_sd, strict=False, assign=assign)
        if missing:
            lq_missing = [k for k in missing if "lq_proj" in k]
            other_missing = [k for k in missing if "lq_proj" not in k]
            if lq_missing:
                logger.info(f"Expected missing LQ keys ({len(lq_missing)} keys)")
            if other_missing and strict:
                logger.warning(f"Missing keys in net: {other_missing}")
        if unexpected:
            logger.warning(f"Unexpected keys in net: {unexpected}")

    def on_train_start(self, memory_format=torch.preserve_format) -> None:
        super().on_train_start(memory_format)
