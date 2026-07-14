# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from pid._src.inference import pipeline_registry


class _FakeGGUFQuantizationConfig:
    def __init__(self, compute_dtype):
        self.compute_dtype = compute_dtype


class _FakeTransformer:
    load_args = None
    load_kwargs = None

    @classmethod
    def from_single_file(cls, *args, **kwargs):
        cls.load_args = args
        cls.load_kwargs = kwargs
        return cls()


class _FakePipeline:
    load_args = None
    load_kwargs = None

    def __init__(self):
        self.device = None
        self.offload_gpu_id = None
        self.vae = SimpleNamespace(
            config=SimpleNamespace(force_upcast=True),
            dtype=None,
            to=lambda *, dtype: setattr(self.vae, "dtype", dtype),
        )

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        cls.load_args = args
        cls.load_kwargs = kwargs
        return cls()

    def to(self, device):
        self.device = device
        return self

    def enable_model_cpu_offload(self, gpu_id):
        self.offload_gpu_id = gpu_id


class GGUFLoadPipelineTest(unittest.TestCase):
    def setUp(self):
        _FakeTransformer.load_args = None
        _FakeTransformer.load_kwargs = None
        _FakePipeline.load_args = None
        _FakePipeline.load_kwargs = None
        self.fake_diffusers = SimpleNamespace(
            GGUFQuantizationConfig=_FakeGGUFQuantizationConfig,
            ZImagePipeline=_FakePipeline,
            ZImageTransformer2DModel=_FakeTransformer,
        )

    def test_injects_gguf_transformer_into_pipeline(self):
        with tempfile.NamedTemporaryFile(suffix=".gguf") as gguf_file:
            with mock.patch.object(pipeline_registry.importlib, "import_module", return_value=self.fake_diffusers):
                pipeline, cfg = pipeline_registry.load_pipeline(
                    "zimage-turbo",
                    model_id="Tongyi-MAI/Z-Image-Turbo",
                    dtype=torch.bfloat16,
                    gguf_transformer_path=gguf_file.name,
                )

        self.assertEqual(cfg.name, "zimage-turbo")
        self.assertEqual(_FakeTransformer.load_args, (gguf_file.name,))
        self.assertEqual(_FakeTransformer.load_kwargs["config"], "Tongyi-MAI/Z-Image-Turbo")
        self.assertEqual(_FakeTransformer.load_kwargs["subfolder"], "transformer")
        self.assertEqual(_FakeTransformer.load_kwargs["torch_dtype"], torch.bfloat16)
        self.assertEqual(
            _FakeTransformer.load_kwargs["quantization_config"].compute_dtype,
            torch.bfloat16,
        )
        self.assertIsInstance(_FakePipeline.load_kwargs["transformer"], _FakeTransformer)
        self.assertEqual(pipeline.device, "cuda")

    def test_regular_pipeline_loading_is_unchanged(self):
        with mock.patch.object(pipeline_registry.importlib, "import_module", return_value=self.fake_diffusers):
            pipeline, _ = pipeline_registry.load_pipeline("zimage-turbo", device="cpu")

        self.assertNotIn("transformer", _FakePipeline.load_kwargs)
        self.assertEqual(pipeline.device, "cpu")

    def test_gguf_pipeline_moves_resident_weights_to_mps(self):
        with tempfile.NamedTemporaryFile(suffix=".gguf") as gguf_file:
            with mock.patch.object(pipeline_registry.importlib, "import_module", return_value=self.fake_diffusers):
                pipeline, _ = pipeline_registry.load_pipeline(
                    "zimage-turbo",
                    device="mps",
                    dtype=torch.float16,
                    gguf_transformer_path=gguf_file.name,
                )

        self.assertEqual(pipeline.device, "mps")
        self.assertEqual(pipeline.vae.dtype, torch.float32)
        self.assertEqual(_FakeTransformer.load_kwargs["quantization_config"].compute_dtype, torch.float16)

    def test_gguf_pipeline_uses_selected_gpu_for_cpu_offload(self):
        with tempfile.NamedTemporaryFile(suffix=".gguf") as gguf_file:
            with (
                mock.patch.object(pipeline_registry.importlib, "import_module", return_value=self.fake_diffusers),
                mock.patch.object(torch.cuda, "current_device", return_value=2),
            ):
                pipeline, _ = pipeline_registry.load_pipeline(
                    "zimage-turbo",
                    cpu_offload=True,
                    gguf_transformer_path=gguf_file.name,
                )

        self.assertEqual(pipeline.offload_gpu_id, 2)
        self.assertIsNone(pipeline.device)

    def test_sdxl_reports_supported_gguf_backbones(self):
        with self.assertRaisesRegex(ValueError, "zimage-turbo"):
            pipeline_registry.load_pipeline("sdxl", gguf_transformer_path="model.gguf")

    def test_low_vram_pipeline_uses_hybrid_cpu_offload(self):
        with tempfile.NamedTemporaryFile(suffix=".gguf") as gguf_file:
            with (
                mock.patch.object(pipeline_registry.importlib, "import_module", return_value=self.fake_diffusers),
                mock.patch.object(torch.cuda, "current_device", return_value=3),
                mock.patch.object(pipeline_registry, "_enable_low_vram_pipeline_offload") as enable_offload,
            ):
                pipeline, _ = pipeline_registry.load_pipeline(
                    "zimage-turbo",
                    low_vram_offload=True,
                    gguf_transformer_path=gguf_file.name,
                )

        enable_offload.assert_called_once_with(pipeline, 3)
        self.assertIsNone(pipeline.device)


if __name__ == "__main__":
    unittest.main()
