"""Gradio Web UI standard components.

The UI is intentionally thin: every click turns into the same
:class:`GenerationRequest` and :class:`JobManager` used by the HTTP API,
then follows the job until it finishes.  No layout is hand-rolled beyond a
title and a max-width rule; all widgets come from Gradio's standard library.
"""

from __future__ import annotations

import io
import time
from pathlib import Path
from typing import Any, Iterator

from . import __version__
from .config import GatewayConfig
from .jobs import Job, JobManager
from .params import build_request
from .types import GatewayError, ImageInput

CSS = """
.gradio-container { max-width: 1200px !important; margin: 0 auto !important; }
.moss-header h1 { margin-bottom: 0.1rem !important; }
.moss-header p { margin-top: 0 !important; color: var(--body-text-color-subdued); }
"""

_STAGE_LABELS = {
    "queued": "排队中",
    "loading": "正在加载模型（首次调用需要较久）",
    "encode": "正在理解参考图",
    "denoising": "正在去噪绘制",
    "decode": "正在解码图像",
    "saving": "正在保存结果",
    "done": "已完成",
    "failed": "生成失败",
    "cancelled": "已取消",
}

_PROMPT_EXAMPLES = [
    ["一只戴着宇航头盔的橘猫，漂浮在彩色星云之间，电影感体积光，超高细节"],
    ["雨后的江南水乡小巷，青石板路映着暖黄灯笼，清晨薄雾，摄影质感"],
    ["极简主义海报：一棵松树站在雪山前，米白色背景，大面积留白，扁平插画"],
    ["赛博朋克风格的深夜拉面摊，霓虹灯倒映在积水里，35mm 胶片感"],
]

_EDIT_EXAMPLES = [
    ["保持主体和构图不变，把画面改成清新明亮的水彩插画风格，柔和粉彩配色", 0.8],
    ["把场景改成冬天：地面和屋檐覆盖积雪，湖面结冰，飘雪，光线偏冷", 0.8],
    ["把场景换成黄昏时的海边，主体仍然清晰醒目，暖色逆光，电影感", 0.8],
    ["提升细节和清晰度，修正瑕疵，保持原图内容不变", 0.4],
]

#: Compact one-line presets for the img2img tab: (label, "example_index:strength").
_EDIT_PRESETS = [
    ("水彩 / 绘本插画风 · 强度 0.8", "0:0.8"),
    ("换成冬天雪景 · 强度 0.8", "1:0.8"),
    ("换成黄昏海边 · 强度 0.8", "2:0.8"),
    ("提升细节、修正瑕疵 · 强度 0.4", "3:0.4"),
]


def _apply_edit_preset(choice: str | None) -> tuple[str, float] | tuple[None, None]:
    """Return (prompt, strength) for a preset choice; untouched fields if cleared."""
    if not choice or ":" not in str(choice):
        return None, None
    index_text, strength_text = str(choice).split(":", 1)
    prompt, strength = _EDIT_EXAMPLES[int(index_text)]
    return prompt, float(strength_text or strength)


def _stage_label(stage: str) -> str:
    return _STAGE_LABELS.get(stage, stage)


def _progress_text(job: Job) -> str:
    stage = _stage_label(job.stage)
    pct = int(round(max(0.0, min(1.0, job.progress)) * 100))
    elapsed = time.time() - (job.started_at or job.created_at)
    if job.status == "queued":
        return f"⏳ {stage}…（前方还有任务，队列按先来后到执行）"
    if job.stage in {"denoising"} and job.total_steps:
        return f"⏳ {stage} · 第 {min(job.step + 1, job.total_steps)}/{job.total_steps} 步 · {pct}% · 已用 {elapsed:.0f} 秒"
    return f"⏳ {stage} · {pct}% · 已用 {elapsed:.0f} 秒"


def _image_list(job: Job) -> list[Any]:
    """Return Gallery-compatible values: saved paths when available, else PIL images."""
    paths: list[Any] = []
    if job.outputs:
        for index, out in enumerate(job.outputs):
            path = out.get("path")
            if path and Path(path).is_file():
                paths.append((path, f"结果 {index + 1}"))
    if not paths and job.result is not None:
        from PIL import Image

        for index, data in enumerate(job.result.images):
            paths.append((Image.open(io.BytesIO(data)).convert("RGB"), f"结果 {index + 1}"))
    return paths


def build_ui(jobs: JobManager, cfg: GatewayConfig):
    import gradio as gr

    profile_choices = [(info.get("label", key), key) for key, info in cfg.profiles.items()]
    default_profile = cfg.default_profile if cfg.default_profile in cfg.profiles else list(cfg.profiles)[0]
    ratio_choices = [
        ("1:1 方形", "1:1"),
        ("16:9 横版", "16:9"),
        ("9:16 竖版", "9:16"),
        ("4:3 横版", "4:3"),
        ("3:4 竖版", "3:4"),
    ]

    def follow(job: Job) -> Iterator[tuple[Any, str, Any]]:
        """Yield (gallery, status_markdown, download_update) until the job ends."""
        while True:
            status = job.status
            if status == "succeeded":
                break
            if status in {"failed", "cancelled"}:
                err = job.error or {}
                message = err.get("message", "生成失败")
                if err.get("code") == "gpu_oom":
                    message += " 也可以切换到「快速」档并把生成张数设为 1。"
                icon = "⏹" if status == "cancelled" else "❌"
                yield None, f"{icon} **{message}**", gr.update()

                return
            if status == "queued" or job.stage == "loading":
                detail = ""
                if status == "queued":
                    detail = "（模型首次加载较慢，请稍候）" if not cfg.preload else ""
                yield None, f"⏳ **{_progress_text(job)}**{detail}", gr.update()
            else:
                yield None, f"⏳ **{_progress_text(job)}**", gr.update()
            time.sleep(0.4)

        gallery = _image_list(job)
        result = job.result
        elapsed = (job.finished_at or time.time()) - (job.started_at or job.created_at)
        seed_text = f"种子 **{result.seed}**（同一描述 + 相同种子可复现）"
        if result.info.get("mode") == "img2img":
            applied = result.info.get("applied_steps")
            total = result.info.get("total_steps")
            strength = result.info.get("strength")
            if applied is not None and total is not None:
                seed_text += f" · 强度 {strength:.2f}（实际去噪 {applied}/{total} 步）"
        saved = ""
        if job.outputs:
            saved = f"\n\n已保存到 `{job.outputs[0].get('path', '')}`"
        status_md = f"✅ **完成** · {result.width}×{result.height} · 用时 {elapsed:.1f} 秒 · {seed_text}{saved}"
        download_update = gr.update(value=str(job.outputs[0]["path"]), interactive=True) if job.outputs else gr.update()
        yield gallery, status_md, download_update

    def apply_edit_preset(choice: str | None):
        prompt, strength = _apply_edit_preset(choice)
        if prompt is None:
            return gr.update(), gr.update()
        return prompt, strength

    def txt2img_run(prompt, negative, profile, ratio, seed, count, guidance) -> Iterator[tuple[Any, str, Any]]:
        try:
            request = build_request(
                cfg,
                prompt,
                mode="txt2img",
                profile=profile,
                size=ratio,
                negative_prompt=negative,
                seed=seed,
                n=int(count) if count is not None else 1,
                guidance_scale=guidance,
            )
            job = jobs.submit(request)
        except GatewayError as exc:
            yield None, f"⚠️ **{exc.message}**", gr.update()
            return
        except Exception as exc:  # defensive: a UI callback must never hang
            yield None, f"❌ **出错了：{type(exc).__name__}: {exc}**", gr.update()
            return
        yield from follow(job)

    def img2img_run(src_path, prompt, negative, profile, strength, seed, guidance) -> Iterator[tuple[Any, str, Any]]:
        if not src_path:
            yield None, "⚠️ **请先上传、拖入或粘贴一张参考图。**", gr.update()
            return
        try:
            path = Path(src_path)
            data = path.read_bytes()
            if len(data) > 30 * 1024 * 1024:
                raise GatewayError("参考图超过 30MB 限制，请换一张小一点的图片。", code="edit-image-too-large")
            from PIL import Image

            try:
                with Image.open(io.BytesIO(data)) as probe:
                    width, height = probe.size
            except Exception as exc:
                raise GatewayError(f"参考图无法解码：{exc}", code="edit-image-invalid") from None
            request = build_request(
                cfg,
                prompt,
                mode="img2img",
                profile=profile,
                size=f"{width}:{height}",  # follow the reference image's aspect ratio
                negative_prompt=negative,
                strength=float(strength),
                seed=seed,
                guidance_scale=guidance,
                source=ImageInput(data=data, filename=path.name),
            )
            job = jobs.submit(request)
        except GatewayError as exc:
            yield None, f"⚠️ **{exc.message}**", gr.update()
            return
        except Exception as exc:
            yield None, f"❌ **出错了：{type(exc).__name__}: {exc}**", gr.update()
            return
        yield from follow(job)

    with gr.Blocks(title="MOSS 本地生图") as demo:
        gr.Markdown(
            f"# MOSS 本地生图\n"
            f"在本机运行 **{cfg.model_name}**，文生图与图生图共用同一套模型。默认「快速」档为 512px / 8 步，适合在 DSH 对话里直接调用；"
            f"想要更精细的画面，请在右侧切换到「均衡」或「精细」档。",
            elem_classes=["moss-header"],
        )
        with gr.Tabs():
            # ---------------------------------------------------- txt2img
            with gr.Tab("文生图"):
                with gr.Row():
                    with gr.Column(scale=5, min_width=360, variant="panel"):
                        t_prompt = gr.Textbox(
                            label="画面描述",
                            lines=5,
                            placeholder="用一段话描述你想生成的画面，例如：一只戴着宇航头盔的橘猫，漂浮在彩色星云之间，电影感光线…",
                            autofocus=True,
                        )
                        gr.Examples(examples=_PROMPT_EXAMPLES, inputs=[t_prompt], label="没有灵感？点一条示例填入")
                        with gr.Row():
                            t_profile = gr.Dropdown(
                                choices=profile_choices,
                                value=default_profile,
                                label="速度 / 质量档位",
                                info="档位决定分辨率上限与去噪步数",
                            )
                            t_ratio = gr.Radio(
                                choices=ratio_choices,
                                value="1:1",
                                label="画幅比例",
                                info="输出会按档位缩放到对应分辨率",
                            )
                        with gr.Accordion("更多选项（可选）", open=False):
                            t_negative = gr.Textbox(
                                label="不想出现的内容（负向提示词）",
                                lines=2,
                                placeholder="例如：模糊、低质量、变形的肢体、多余的肢体",
                            )
                            with gr.Row():
                                t_seed = gr.Number(label="随机种子（-1 = 每次随机）", value=-1, precision=0, minimum=-1, maximum=2147483647)
                                t_count = gr.Slider(minimum=1, maximum=4, step=1, value=1, label="生成张数")
                            t_guidance = gr.Slider(minimum=1.0, maximum=8.0, step=0.1, value=3.0, label="提示词引导强度（CFG）", info="默认 3.0 即可，数值越大越贴近描述")
                        t_run = gr.Button("开始生成", variant="primary", size="lg")
                        gr.Markdown("想改一张现成的图？切到上方 **「图生图」** 标签页，上传图片并写一句话即可。")
                    with gr.Column(scale=6, min_width=380):
                        t_status = gr.Markdown("填写画面描述后，点击左侧 **开始生成**。")
                        t_gallery = gr.Gallery(
                            label="生成结果",
                            columns=2,
                            rows=2,
                            height=480,
                            object_fit="contain",
                            preview=True,
                            allow_preview=True,
                        )
                        t_download = gr.DownloadButton("下载第一张结果", value=None, interactive=False, variant="secondary")
                t_run.click(
                    txt2img_run,
                    inputs=[t_prompt, t_negative, t_profile, t_ratio, t_seed, t_count, t_guidance],
                    outputs=[t_gallery, t_status, t_download],
                )

            # ---------------------------------------------------- img2img
            with gr.Tab("图生图"):
                with gr.Row():
                    with gr.Column(scale=5, min_width=360, variant="panel"):
                        i_image = gr.Image(
                            label="参考图（点击上传 / 拖拽到这里 / 直接粘贴截图）",
                            type="filepath",
                            sources=["upload", "clipboard"],
                            height=260,
                            elem_id="moss-source-image",
                        )
                        i_prompt = gr.Textbox(
                            label="想怎么改？（用一句话描述）",
                            lines=3,
                            placeholder="例如：保持主体和构图不变，把画面改成水彩插画风格；或者：把背景换成黄昏的海边…",
                        )
                        i_strength = gr.Slider(
                            minimum=0.05,
                            maximum=0.95,
                            step=0.05,
                            value=0.8,
                            label="改动强度",
                            info="推荐 0.8：换风格/场景仍能保留主体。0.85 以上会大幅重画（可能丢主体/构图）；0.3–0.5 轻微润色",
                        )
                        i_preset = gr.Dropdown(
                            choices=_EDIT_PRESETS,
                            value=None,
                            label="快捷改图指令（可选）",
                            info="点选后自动填入描述和强度，仍可手动修改",
                        )
                        i_preset.change(apply_edit_preset, inputs=[i_preset], outputs=[i_prompt, i_strength])
                        i_profile = gr.Dropdown(
                            choices=profile_choices,
                            value=default_profile,
                            label="速度 / 质量档位",
                            info="输出比例自动跟随参考图，分辨率按档位缩放",
                        )
                        with gr.Accordion("更多选项（可选）", open=False):
                            i_negative = gr.Textbox(label="不想出现的内容（负向提示词）", lines=2, placeholder="例如：模糊、低质量、多余的肢体")
                            with gr.Row():
                                i_seed = gr.Number(label="随机种子（-1 = 每次随机）", value=-1, precision=0, minimum=-1, maximum=2147483647)
                            i_guidance = gr.Slider(minimum=1.0, maximum=8.0, step=0.1, value=3.0, label="提示词引导强度（CFG）")
                        i_run = gr.Button("开始图生图", variant="primary", size="lg")
                    with gr.Column(scale=6, min_width=380):
                        i_status = gr.Markdown("左侧上传一张参考图，写一句修改要求，然后点击 **开始图生图**。")
                        i_gallery = gr.Gallery(
                            label="生成结果",
                            columns=2,
                            rows=2,
                            height=480,
                            object_fit="contain",
                            preview=True,
                            allow_preview=True,
                        )
                        i_download = gr.DownloadButton("下载第一张结果", value=None, interactive=False, variant="secondary")
                i_run.click(
                    img2img_run,
                    inputs=[i_image, i_prompt, i_negative, i_profile, i_strength, i_seed, i_guidance],
                    outputs=[i_gallery, i_status, i_download],
                )

        with gr.Accordion("开发者信息 · API 与当前配置", open=False):
            profiles_md = "\n".join(
                f"- `{key}` — {info.get('label', '')}：最长边 ≤ {info.get('max_side')}px，去噪 {info.get('steps')} 步"
                for key, info in cfg.profiles.items()
            )
            gr.Markdown(
                f"当前版本 **{__version__}** · 推理后端 `{cfg.backend}` · 模型名 `{cfg.model_name}`\n\n"
                f"- OpenAI 兼容接口：`POST /v1/images/generations`（文生图）、`POST /v1/images/edits`（图生图，multipart 字段 `image` + `prompt` + `strength`）\n"
                f"- 任务查询：`GET /v1/tasks/{{task_id}}`；完整交互文档：[/docs](/docs)\n"
                f"- 内置档位：\n{profiles_md}\n\n"
                f"DSH 生图插件里的渠道配置：API 地址填 `http://{cfg.host}:{cfg.port}/v1`，模型填 `{cfg.model_name}`，"
                f"密钥随意填一个非空值（本网关未设置 api_key 时不校验）。"
            )
    return demo


def mount_ui(app, jobs: JobManager, cfg: GatewayConfig) -> None:
    import gradio as gr

    demo = build_ui(jobs, cfg)
    demo.queue()
    theme = gr.themes.Soft(primary_hue="indigo", neutral_hue="slate", radius_size="lg")
    gr.mount_gradio_app(
        app,
        demo,
        path="/ui",
        theme=theme,
        css=CSS,
        footer_links=[],
        max_file_size="30mb",
    )
