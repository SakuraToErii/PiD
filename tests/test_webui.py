from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
from PIL import Image

from pid._src.inference.webui import (
    GenerationSettings,
    SuperResolutionSettings,
    WebUIConfig,
    build_inference_command,
    build_super_resolution_command,
    locate_result_images,
    locate_super_resolution_images,
)
from pid._src.utils.device import resolve_dtype


def _config(tmp_path: Path) -> WebUIConfig:
    return WebUIConfig(
        repo_root=tmp_path,
        backbone_model=tmp_path / "base",
        gguf_model=tmp_path / "model.gguf",
        output_root=tmp_path / "results",
    )


def test_build_inference_command_preserves_prompt_as_one_argument(tmp_path: Path) -> None:
    settings = GenerationSettings(
        prompt="a red cube; keep this literal",
        resolution=1024,
        ldm_steps=9,
        pid_steps=4,
        seed=7,
        max_sequence_length=512,
    )

    command = build_inference_command(_config(tmp_path), settings, tmp_path / "run")

    assert command[0] == sys.executable
    assert command[1:4] == ["-m", "pid._src.inference.from_ldm", "--backbone"]
    assert command[command.index("--prompt") + 1] == settings.prompt
    assert command[command.index("--resolution") + 1] == "1024"
    assert command[command.index("--device") + 1] == "auto"
    assert command[command.index("--dtype") + 1] == "auto"
    assert "--low_vram" not in command
    assert "--gguf_transformer_path" in command


def test_auto_dtype_uses_bf16_on_modern_mps(monkeypatch) -> None:
    monkeypatch.setattr(torch.backends.mps, "is_macos_or_newer", lambda *_: True)
    assert resolve_dtype("auto", torch.device("mps")) is torch.bfloat16


def test_auto_dtype_uses_fp16_on_legacy_mps(monkeypatch) -> None:
    monkeypatch.setattr(torch.backends.mps, "is_macos_or_newer", lambda *_: False)
    assert resolve_dtype("auto", torch.device("mps")) is torch.float16


@pytest.mark.parametrize("resolution", [511, 513, 4100])
def test_generation_settings_reject_invalid_resolution(resolution: int) -> None:
    settings = GenerationSettings(
        prompt="valid",
        resolution=resolution,
        ldm_steps=9,
        pid_steps=4,
        seed=0,
        max_sequence_length=512,
    )

    with pytest.raises(ValueError, match="输出分辨率"):
        settings.validate()


def test_locate_result_images(tmp_path: Path) -> None:
    baseline = tmp_path / "vae_decode" / "step_x0" / "00000000.png"
    pid_image = tmp_path / "zimage-turbo_pid" / "step_x0" / "00000000.png"
    baseline.parent.mkdir(parents=True)
    pid_image.parent.mkdir(parents=True)
    baseline.touch()
    pid_image.touch()

    assert locate_result_images(tmp_path) == (pid_image, baseline)


def test_locate_result_images_requires_pid_output(tmp_path: Path) -> None:
    baseline = tmp_path / "vae_decode" / "step_x0" / "00000000.png"
    baseline.parent.mkdir(parents=True)
    baseline.touch()

    with pytest.raises(FileNotFoundError, match="Expected one PiD result"):
        locate_result_images(tmp_path)


def test_build_super_resolution_command_uses_from_clean_and_resident_model(tmp_path: Path) -> None:
    input_image = tmp_path / "source.png"
    Image.new("RGB", (64, 48)).save(input_image)
    settings = SuperResolutionSettings(
        input_image=input_image,
        prompt="a red cube",
        pid_steps=4,
        seed=5,
    )

    command = build_super_resolution_command(_config(tmp_path), settings, tmp_path / "run")

    assert command[1:3] == ["-m", "pid._src.inference.from_clean"]
    assert command[command.index("--input_path") + 1] == str(input_image)
    assert command[command.index("--prompt") + 1] == settings.prompt
    assert command[command.index("--degrade_sigmas") + 1] == "0.0"
    assert command[command.index("--device") + 1] == "auto"
    assert "--low_vram" not in command
    assert settings.geometry() == (64, 48, 256, 192)


def test_locate_super_resolution_images(tmp_path: Path) -> None:
    baseline = tmp_path / "vae_decode" / "sigma_0.000" / "source.png"
    pid_image = tmp_path / "flux_pid" / "sigma_0.000" / "source.png"
    baseline.parent.mkdir(parents=True)
    pid_image.parent.mkdir(parents=True)
    baseline.touch()
    pid_image.touch()

    assert locate_super_resolution_images(tmp_path) == (pid_image, baseline)
