# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Local Gradio UI for PiD 1.5 image super-resolution and text generation.

The primary workflow wraps ``from_clean`` for uploaded-image 4x super-resolution.
The secondary workflow wraps ``from_ldm`` for Z-Image-Turbo GGUF generation.
Every request runs in its own subprocess, isolating accelerator state and
releasing model memory after each request.
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterator

from PIL import Image, UnidentifiedImageError

from pid._src.inference.checkpoint_registry import get_pid_checkpoint

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BASE_MODEL = Path("models/Z-Image-Turbo-base")
DEFAULT_GGUF_MODEL = Path("models/z-image-turbo-gguf/z-image-turbo-Q6_K.gguf")
DEFAULT_OUTPUT_ROOT = Path("results/webui")
ANSI_ESCAPE = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")
WEB_CSS = """
.pid-shell {max-width: 1480px; margin: 0 auto;}
.pid-title h1 {font-size: 2.05rem; margin-bottom: 0.2rem;}
.pid-title p {color: var(--body-text-color-subdued); margin-top: 0;}
.pid-status {min-height: 72px;}
.pid-model-card {border: 1px solid var(--border-color-primary); border-radius: 12px; padding: 12px 16px;}
"""


@dataclass(frozen=True)
class WebUIConfig:
    repo_root: Path
    backbone_model: Path
    gguf_model: Path
    output_root: Path
    pid_checkpoint_type: str = "2kto4k_v1pt5"
    device: str = "auto"

    def validate(self) -> None:
        model_index = self.backbone_model / "model_index.json"
        if not model_index.is_file():
            raise FileNotFoundError(f"Z-Image base model is missing: {model_index}")
        if not self.gguf_model.is_file():
            raise FileNotFoundError(f"GGUF transformer is missing: {self.gguf_model}")

        checkpoint = get_pid_checkpoint("zimage-turbo", self.pid_checkpoint_type)
        checkpoint_path = self.repo_root / checkpoint.checkpoint_path
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"PiD checkpoint is missing: {checkpoint_path}")

        vae_path = self.repo_root / "checkpoints/ae.safetensors"
        if not vae_path.is_file():
            raise FileNotFoundError(f"PiD VAE is missing: {vae_path}")

        self.output_root.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class GenerationSettings:
    prompt: str
    resolution: int
    ldm_steps: int
    pid_steps: int
    seed: int
    max_sequence_length: int

    def validate(self) -> None:
        if not self.prompt.strip():
            raise ValueError("请输入提示词")
        if len(self.prompt) > 4000:
            raise ValueError("提示词长度上限为 4000 个字符")
        if self.resolution < 512 or self.resolution > 4096 or self.resolution % 4:
            raise ValueError("输出分辨率需位于 512–4096，且可被 4 整除")
        if self.ldm_steps < 1 or self.ldm_steps > 100:
            raise ValueError("Z-Image 步数需位于 1–100")
        if self.pid_steps < 1 or self.pid_steps > 20:
            raise ValueError("PiD 步数需位于 1–20")
        if self.seed < 0 or self.seed > 2**31 - 1:
            raise ValueError(f"Seed 需位于 0–{2**31 - 1}")
        if self.max_sequence_length < 16 or self.max_sequence_length > 512:
            raise ValueError("文本长度需位于 16–512 tokens")


@dataclass(frozen=True)
class SuperResolutionSettings:
    input_image: Path
    prompt: str
    pid_steps: int
    seed: int

    def validate(self) -> None:
        if not self.input_image.is_file():
            raise FileNotFoundError("请上传一张原图")
        if not self.prompt.strip():
            raise ValueError("请输入描述原图内容的提示词")
        if len(self.prompt) > 4000:
            raise ValueError("提示词长度上限为 4000 个字符")
        if self.pid_steps < 1 or self.pid_steps > 20:
            raise ValueError("PiD 步数需位于 1–20")
        if self.seed < 0 or self.seed > 2**31 - 1:
            raise ValueError(f"Seed 需位于 0–{2**31 - 1}")

        try:
            with Image.open(self.input_image) as image:
                width, height = image.size
        except (OSError, UnidentifiedImageError) as exc:
            raise ValueError(f"图片读取失败：{self.input_image.name}") from exc
        if width < 16 or height < 16:
            raise ValueError("原图宽高至少为 16 像素")

    def geometry(self) -> tuple[int, int, int, int]:
        """Return input width/height and PiD output width/height."""
        with Image.open(self.input_image) as image:
            width, height = image.size
        output_width = (width // 16) * 16 * 4
        output_height = (height // 16) * 16 * 4
        return width, height, output_width, output_height


def _resolve_path(value: str | Path, repo_root: Path) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else repo_root / path).resolve()


def build_inference_command(config: WebUIConfig, settings: GenerationSettings, run_dir: Path) -> list[str]:
    """Build a shell-free command for the existing, tested inference entry point."""
    settings.validate()
    return [
        sys.executable,
        "-m",
        "pid._src.inference.from_ldm",
        "--backbone",
        "zimage-turbo",
        "--backbone_model_id",
        str(config.backbone_model),
        "--gguf_transformer_path",
        str(config.gguf_model),
        "--device",
        config.device,
        "--dtype",
        "auto",
        "--max_sequence_length",
        str(settings.max_sequence_length),
        "--prompt",
        settings.prompt.strip(),
        "--pid_ckpt_type",
        config.pid_checkpoint_type,
        "--resolution",
        str(settings.resolution),
        "--ldm_inference_steps",
        str(settings.ldm_steps),
        "--pid_inference_steps",
        str(settings.pid_steps),
        "--seed",
        str(settings.seed),
        "--save_format",
        "png",
        "--output_dir",
        str(run_dir),
    ]


def build_super_resolution_command(
    config: WebUIConfig, settings: SuperResolutionSettings, run_dir: Path
) -> list[str]:
    """Build the official from_clean command for uploaded-image 4x super-resolution."""
    settings.validate()
    return [
        sys.executable,
        "-m",
        "pid._src.inference.from_clean",
        "--backbone",
        "flux",
        "--input_path",
        str(settings.input_image),
        "--prompt",
        settings.prompt.strip(),
        "--degrade_sigmas",
        "0.0",
        "--pid_ckpt_type",
        config.pid_checkpoint_type,
        "--device",
        config.device,
        "--dtype",
        "auto",
        "--pid_inference_steps",
        str(settings.pid_steps),
        "--seed",
        str(settings.seed),
        "--scale",
        "4",
        "--save_format",
        "png",
        "--output_dir",
        str(run_dir),
    ]


def locate_result_images(run_dir: Path) -> tuple[Path, Path]:
    """Return (PiD image, native VAE image) for one web run."""
    baseline = run_dir / "vae_decode" / "step_x0" / "00000000.png"
    pid_candidates = [
        path
        for path in sorted(run_dir.glob("*/step_x0/00000000.png"))
        if path.parent.parent.name != "vae_decode"
    ]
    if not baseline.is_file():
        raise FileNotFoundError(f"VAE result is missing: {baseline}")
    if len(pid_candidates) != 1:
        raise FileNotFoundError(f"Expected one PiD result under {run_dir}, found {len(pid_candidates)}")
    return pid_candidates[0], baseline


def locate_super_resolution_images(run_dir: Path) -> tuple[Path, Path]:
    """Return (4x PiD image, native-size VAE reconstruction) for an upload run."""
    baseline_candidates = sorted(run_dir.glob("vae_decode/sigma_0.000/*.png"))
    pid_candidates = [
        path
        for path in sorted(run_dir.glob("*/sigma_0.000/*.png"))
        if path.parent.parent.name != "vae_decode"
    ]
    if len(baseline_candidates) != 1:
        raise FileNotFoundError(
            f"Expected one VAE reconstruction under {run_dir}, found {len(baseline_candidates)}"
        )
    if len(pid_candidates) != 1:
        raise FileNotFoundError(f"Expected one PiD super-resolution result under {run_dir}, found {len(pid_candidates)}")
    return pid_candidates[0], baseline_candidates[0]


def _clean_log_line(line: str) -> str:
    return ANSI_ESCAPE.sub("", line).replace("\r", "").strip()


class InferenceRunner:
    """Own the single accelerator subprocess used by the web interface."""

    def __init__(self, config: WebUIConfig):
        self.config = config
        self._lock = threading.Lock()
        self._active_process: subprocess.Popen[str] | None = None

    def _set_active(self, process: subprocess.Popen[str] | None) -> None:
        with self._lock:
            self._active_process = process

    def _get_active(self) -> subprocess.Popen[str] | None:
        with self._lock:
            return self._active_process

    @staticmethod
    def _terminate(process: subprocess.Popen[str]) -> None:
        if process.poll() is not None:
            return
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                return
            process.wait(timeout=3)

    def stop(self) -> str:
        process = self._get_active()
        if process is None or process.poll() is not None:
            return "当前推理队列为空。"
        self._terminate(process)
        return "⏹️ 已停止当前生成任务，模型内存正在释放。"

    def _new_run_dir(self, workflow: str) -> Path:
        run_name = datetime.now().strftime("%Y%m%d-%H%M%S") + f"-{uuid.uuid4().hex[:8]}"
        run_dir = self.config.output_root / workflow / run_name
        run_dir.mkdir(parents=True, exist_ok=False)
        return run_dir

    def _stream_command(
        self,
        command: list[str],
        run_dir: Path,
        initial_status: str,
        result_locator: Callable[[Path], tuple[Path, Path]],
        completion_note: str = "",
    ) -> Iterator[tuple[str | None, str | None, str, str]]:
        active_process = self._get_active()
        if active_process is not None and active_process.poll() is None:
            yield None, None, "⏳ GPU 正在处理上一项任务。", "GPU queue is busy"
            return

        command_preview = shlex.join(command)
        log_lines: deque[str] = deque([f"$ {command_preview}"], maxlen=240)
        started_at = time.monotonic()
        yield None, None, initial_status, "\n".join(log_lines)

        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(
            part for part in (str(self.config.repo_root), env.get("PYTHONPATH", "")) if part
        )
        env.setdefault("HF_HUB_OFFLINE", "1")
        env.setdefault("HF_ENABLE_PARALLEL_LOADING", "true")
        env.setdefault("TOKENIZERS_PARALLELISM", "false")
        env.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
        env.setdefault("PYTORCH_MPS_FAST_MATH", "1")
        env.setdefault("PYTORCH_MPS_PREFER_METAL", "1")
        env.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

        process: subprocess.Popen[str] | None = None
        try:
            process = subprocess.Popen(
                command,
                cwd=self.config.repo_root,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                start_new_session=True,
            )
            self._set_active(process)
            assert process.stdout is not None

            last_update = 0.0
            for raw_line in process.stdout:
                line = _clean_log_line(raw_line)
                if line:
                    log_lines.append(line)
                now = time.monotonic()
                if now - last_update >= 0.5:
                    elapsed = now - started_at
                    yield None, None, f"⏳ 处理中 · {elapsed:.0f} 秒", "\n".join(log_lines)
                    last_update = now

            return_code = process.wait()
            elapsed = time.monotonic() - started_at
            if return_code != 0:
                status = "⏹️ 任务已停止。" if return_code < 0 else f"❌ 推理进程退出，代码 {return_code}。"
                yield None, None, status, "\n".join(log_lines)
                return

            pid_image, vae_image = result_locator(run_dir)
            details = f"\n\n{completion_note}" if completion_note else ""
            status = f"✅ 完成 · {elapsed:.1f} 秒{details}\n\n输出目录：`{run_dir}`"
            yield str(pid_image), str(vae_image), status, "\n".join(log_lines)
        except Exception as exc:
            log_lines.append(f"{type(exc).__name__}: {exc}")
            yield None, None, f"❌ {exc}", "\n".join(log_lines)
        finally:
            if process is not None and process.poll() is None:
                self._terminate(process)
            if self._get_active() is process:
                self._set_active(None)

    def stream_super_resolution(
        self,
        input_image: str | None,
        prompt: str,
        pid_steps: int | float,
        seed: int | float,
    ) -> Iterator[tuple[str | None, str | None, str, str]]:
        """Run uploaded-image -> VAE encode -> PiD 4x super-resolution."""
        image_path = Path(input_image).resolve() if input_image else Path("")
        settings = SuperResolutionSettings(
            input_image=image_path,
            prompt=str(prompt or ""),
            pid_steps=int(pid_steps),
            seed=int(seed),
        )
        try:
            self.config.validate()
            settings.validate()
        except (FileNotFoundError, KeyError, ValueError) as exc:
            yield None, None, f"❌ {exc}", str(exc)
            return

        input_width, input_height, output_width, output_height = settings.geometry()
        run_dir = self._new_run_dir("super_resolution")
        command = build_super_resolution_command(self.config, settings, run_dir)
        initial_status = (
            f"⏳ 正在加载 PiD 1.5 · 原图 {input_width}×{input_height} · "
            f"目标 {output_width}×{output_height}"
        )
        completion_note = f"原图：{input_width}×{input_height} · PiD 输出：{output_width}×{output_height}"
        yield from self._stream_command(
            command,
            run_dir,
            initial_status,
            locate_super_resolution_images,
            completion_note,
        )

    def stream(
        self,
        prompt: str,
        resolution: int | float,
        ldm_steps: int | float,
        pid_steps: int | float,
        seed: int | float,
        max_sequence_length: int | float,
    ) -> Iterator[tuple[str | None, str | None, str, str]]:
        """Run one request and stream (PiD, VAE, status, logs) updates."""
        settings = GenerationSettings(
            prompt=str(prompt or ""),
            resolution=int(resolution),
            ldm_steps=int(ldm_steps),
            pid_steps=int(pid_steps),
            seed=int(seed),
            max_sequence_length=int(max_sequence_length),
        )
        try:
            self.config.validate()
            settings.validate()
        except (FileNotFoundError, KeyError, ValueError) as exc:
            yield None, None, f"❌ {exc}", str(exc)
            return

        run_dir = self._new_run_dir("text_to_image")
        command = build_inference_command(self.config, settings, run_dir)
        yield from self._stream_command(
            command,
            run_dir,
            "⏳ 正在加载 Z-Image-Turbo Q6_K…",
            locate_result_images,
        )


def build_app(config: WebUIConfig):
    import gradio as gr

    runner = InferenceRunner(config)
    with gr.Blocks(title="PiD 1.5 · 图片 4× 超分") as demo:
        with gr.Column(elem_classes=["pid-shell"]):
            gr.Markdown(
                """
                # PiD 1.5 · 本地超分工作台
                上传原图后，PiD 通过 Flux VAE latent 直接生成 4× 分辨率图像。现代 macOS 自动使用 MPS + BF16，模型组件常驻统一内存。
                """,
                elem_classes=["pid-title"],
            )

            with gr.Tabs():
                with gr.Tab("上传图片 · 4× 超分"):
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=5):
                            input_image = gr.Image(
                                label="上传原图",
                                type="filepath",
                                sources=["upload"],
                                height=420,
                            )
                            sr_prompt = gr.Textbox(
                                label="原图内容描述",
                                placeholder="例如：一只棕色虎斑猫坐在木桌上，清晰眼睛，柔和自然光",
                                lines=3,
                                max_lines=8,
                                info="PiD 使用这段文字约束结构与纹理，请准确描述原图主体。",
                            )
                            with gr.Row():
                                sr_pid_steps = gr.Slider(1, 8, value=4, step=1, label="PiD 步数")
                                sr_seed = gr.Number(value=5, precision=0, label="Seed")
                            with gr.Row():
                                sr_button = gr.Button("开始 4× 超分", variant="primary", scale=4)
                                sr_stop_button = gr.Button("停止", variant="stop", scale=1)
                            gr.Markdown(
                                "原图宽高会中心裁剪到 16 的倍数，再分别放大 4 倍。示例：512×512 → 2048×2048。"
                            )

                        with gr.Column(scale=7):
                            with gr.Row():
                                sr_output = gr.Image(label="PiD 1.5 · 4× 输出", type="filepath", interactive=False)
                                sr_vae_output = gr.Image(
                                    label="Flux VAE 重建基线",
                                    type="filepath",
                                    interactive=False,
                                )
                            sr_status = gr.Markdown("请上传原图并填写内容描述。", elem_classes=["pid-status"])

                    with gr.Accordion("超分运行日志", open=False):
                        sr_logs = gr.Textbox(label="日志", lines=16, max_lines=24, interactive=False)

                with gr.Tab("文生图 · Z-Image-Turbo + PiD"):
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=5):
                            prompt = gr.Textbox(
                                label="提示词",
                                placeholder="例如：电影感人像，清晰的眼睛，柔和侧光，精细织物纹理",
                                lines=5,
                                max_lines=12,
                            )
                            with gr.Row():
                                resolution = gr.Dropdown(
                                    choices=[512, 768, 1024, 1536, 2048],
                                    value=1024,
                                    label="输出分辨率",
                                )
                                seed = gr.Number(value=0, precision=0, label="Seed")
                            with gr.Row():
                                ldm_steps = gr.Slider(1, 12, value=9, step=1, label="Z-Image 步数")
                                pid_steps = gr.Slider(1, 8, value=4, step=1, label="PiD 步数")
                            max_sequence_length = gr.Dropdown(
                                choices=[64, 128, 256, 512],
                                value=512,
                                label="提示词 token 上限",
                                info="官方默认 512；短提示词测试可选 64。",
                            )
                            with gr.Row():
                                generate_button = gr.Button("生成并提升分辨率", variant="primary", scale=4)
                                stop_button = gr.Button("停止", variant="stop", scale=1)

                        with gr.Column(scale=7):
                            with gr.Row():
                                pid_output = gr.Image(label="PiD 1.5 输出", type="filepath", interactive=False)
                                vae_output = gr.Image(
                                    label="Z-Image VAE 基线",
                                    type="filepath",
                                    interactive=False,
                                )
                            status = gr.Markdown("等待生成任务。", elem_classes=["pid-status"])

                    with gr.Accordion("文生图运行日志", open=False):
                        logs = gr.Textbox(label="日志", lines=16, max_lines=24, interactive=False)

            gr.Markdown(
                f"""
                **当前模型**

                - 图片超分：Flux VAE + PiD `{config.pid_checkpoint_type}`
                - 文生图 GGUF：`{config.gguf_model}`
                - Z-Image 组件：`{config.backbone_model}`
                """,
                elem_classes=["pid-model-card"],
            )

        sr_event = sr_button.click(
            fn=runner.stream_super_resolution,
            inputs=[input_image, sr_prompt, sr_pid_steps, sr_seed],
            outputs=[sr_output, sr_vae_output, sr_status, sr_logs],
            concurrency_limit=1,
            concurrency_id="pid-gpu",
            api_name="super_resolve",
        )
        run_event = generate_button.click(
            fn=runner.stream,
            inputs=[prompt, resolution, ldm_steps, pid_steps, seed, max_sequence_length],
            outputs=[pid_output, vae_output, status, logs],
            concurrency_limit=1,
            concurrency_id="pid-gpu",
            api_name="stream",
        )
        sr_stop_button.click(
            fn=runner.stop,
            outputs=sr_status,
            queue=False,
            cancels=[sr_event, run_event],
        )
        stop_button.click(
            fn=runner.stop,
            outputs=status,
            queue=False,
            cancels=[sr_event, run_event],
        )
        demo.queue(default_concurrency_limit=1, max_size=8)

    demo._pid_runner = runner
    return demo


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PiD 1.5 local Gradio web interface")
    parser.add_argument("--host", default="127.0.0.1", help="Listen address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=7860, help="Listen port (default: 7860)")
    parser.add_argument("--share", action="store_true", help="Create a temporary Gradio public link")
    parser.add_argument("--inbrowser", action="store_true", help="Open the local URL in the default browser")
    parser.add_argument("--backbone-model", default=str(DEFAULT_BASE_MODEL), help="Z-Image-Turbo base component directory")
    parser.add_argument("--gguf-model", default=str(DEFAULT_GGUF_MODEL), help="Z-Image-Turbo GGUF transformer file")
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT), help="Web UI result directory")
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "mps", "cpu"],
        default="auto",
        help="Inference backend (default: auto)",
    )
    return parser


def main() -> None:
    import gradio as gr

    args = build_parser().parse_args()
    repo_root = REPO_ROOT.resolve()
    config = WebUIConfig(
        repo_root=repo_root,
        backbone_model=_resolve_path(args.backbone_model, repo_root),
        gguf_model=_resolve_path(args.gguf_model, repo_root),
        output_root=_resolve_path(args.output_root, repo_root),
        device=args.device,
    )
    config.validate()
    demo = build_app(config)
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        inbrowser=args.inbrowser,
        show_error=True,
        allowed_paths=[str(config.output_root)],
        theme=gr.themes.Soft(),
        css=WEB_CSS,
    )


if __name__ == "__main__":
    main()
