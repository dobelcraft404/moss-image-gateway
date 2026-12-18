# MOSS Image Gateway

把本机的 **MOSS-Image** 变成一个即插即用的生图入口：

- **给 DSH 用**：提供 OpenAI 兼容的 `/v1/images/generations` 与 `/v1/images/edits`，在 DSH「设置 → 生图配置 → 渠道」里填 `http://127.0.0.1:8765/v1` 就能在侧边栏「生图」和对话工具 `generate_image` / `edit_image` 里直接选到 `moss-image`，不需要手动开命令行或复制粘贴图片。
- **给自己用**：内置中文 Web UI（`/ui`），文生图、拖图/粘贴图生图、强度滑杆、快捷改图预设、下载按钮都在一个页面里。
- **图生图**：对参考图做真实潜空间 SDEdit（加噪到中间时间步后重新去噪），换风格、换季节、换背景都是一次点击；不是把参考图垫在下面假装编辑。
- **可扩展、可换环境**：FastAPI 网关 + 可插拔 `Backend` 注册表；默认 `moss` 后端，自带零显存的 `mock` 后端用于演示与自动化测试；模型路径、显存策略、端口、档位等全部可配置。

> 模型权重不随仓库分发。仓库只包含网关代码，默认配置只是本机示例，请按自己的环境修改 `config.local.json`。

---

## 1. 已验证的效果

测试环境：Windows 11、Python 3.13、NVIDIA GeForce RTX 4070 Laptop GPU（8 GB）、MOSS-Image-Base（diffusers 格式，`hybrid` 显存卸载）、Gradio 6。

| 场景 | 实测耗时 | 结果 |
| --- | --- | --- |
| 进程启动 + 模型首次加载 | 约 30–56 秒 | `/health` 返回 `backend.state = "ready"`（最新一次 29.9 秒） |
| 文生图：快速档 512×512 / 8 步 | 约 74–78 秒 | 照片级木屋湖景，构图、光线正常 |
| 图生图：强度 0.65 / 8 步取后 5 步 | 约 64 秒 | 轻微改动（薄雪、霜痕） |
| 图生图：强度 0.80 / 8 步取后 6 步 | 约 68 秒 | **默认值**：写实红狐 → 柔和粉彩绘本风（起点 sigma 0.926） |
| 图生图：强度 0.85–0.90 / 8 步取后 7 步 | 约 72 秒 | 大幅重绘（起点 sigma 0.968）：日落湖景 → 雪夜木屋效果很好；但「红狐换黄昏海边」实测丢失主体，变成狐狸耳朵特写 |
| Web UI 真实操作（最终版）：点下拉预设「水彩 / 绘本插画风 · 强度 0.8」→ 上传红狐照片 → 点「开始图生图」 | 51.7 秒（推理 47.54 秒） | 下拉自动填入水彩提示词、强度 `0.80`；页面显示大图、种子与保存路径，可下载。输出 512×512 PNG：写实红狐 → 柔和明亮的水彩绘本风，仍保留狐狸主体（见 `screenshots/05-img2img-real-result.png`） |
| Web UI 反例：旧预设「黄昏海边 · 强度 0.85」 | 51.0 秒 | 实际去噪 7/8 步、起点 sigma 0.968，输出变成狐狸耳朵局部特写而非海边场景 → 已把所有快捷预设降到 `≤0.8` 并在界面写明警告；该截图仅留在本地 `outputs/debug-strength-085-fox-ear.png` 作排查记录 |
| DSH `generate_image`（模型 `moss-image`） | 约 74 秒 | 成功返回并展示 512×512 PNG |
| DSH `edit_image`（上传参考图，默认 0.80） | 约 66 秒 | 成功返回 512×512 PNG；水彩风、粉彩配色、保留狐狸主体与姿态，DSH 附件 sha256 与网关输出一致 |

耗时只代表这张 8 GB 显卡上的量级；显存更小或开启更多 offload 会更慢。首次调用会包含 CUDA kernel 预热。

---

## 2. 架构

```
┌──────────────────────────┐        ┌──────────────────────────┐
│ DSH 生图面板 / Agent 工具 │        │ 浏览器 Web UI（Gradio）   │
│ generate_image / edit_image│        │ http://127.0.0.1:8765/ui │
└─────────────┬────────────┘        └─────────────┬────────────┘
              │ OpenAI 兼容 HTTP（同步或异步轮询）      │ 同一个任务队列
              ▼                                     ▼
┌───────────────────────────────────────────────────────────────┐
│ FastAPI 网关  moss_gateway                                    │
│  server.py   路由 / 校验 / OpenAI 响应                        │
│  params.py   档位、比例→分辨率、参数解析                        │
│  jobs.py     单工作线程 FIFO 队列（GPU 串行）、进度、取消、过期  │
│  backends/base.py   Backend 抽象 + REGISTRY 注册表             │
│  backends/mock.py   合成图后端（无 torch，秒回）                │
│  backends/moss.py   MOSS 加载、文生图、图生图、资源回收          │
└───────────────────────────────┬───────────────────────────────┘
                                ▼
                  MOSS-Image diffusers 管线（本机 GPU）
```

关键设计：

- **GPU 串行**：推理只在一个后台工作线程里跑，HTTP 请求只负责入队与等待，避免并发把 8 GB 显存撑爆；`/health` 会报告排队数、当前任务与模型加载状态。
- **同步友好、超时可续**：DSH 客户端单次请求约 240 秒超时，网关默认同步等待上限 232 秒。超时返回 HTTP 504 并带 `task_id`，任务仍在后台运行，可轮询或到 UI 查看结果，不会白算。
- **结果落盘**：每张图一张 PNG + 同名 `.json` 记录完整请求、种子、实际步数、耗时、开始时间步，方便复现。
- **可扩展**：新推理引擎只需实现 `Backend.generate()` 并用 `@register_backend("名字")` 注册；HTTP 层、队列、UI 与 DSH 协议不用改。

---

## 3. 目录结构

```
moss-image-gateway/
├─ moss_gateway/
│  ├─ __main__.py       CLI 入口：python -m moss_gateway
│  ├─ config.py         默认值 ← JSON 文件 ← 环境变量 ← CLI
│  ├─ params.py         参数与档位解析
│  ├─ jobs.py           队列、状态机、取消、结果快照
│  ├─ server.py         FastAPI 路由与 OpenAI 兼容层
│  ├─ ui.py             Gradio 中文界面（挂载在 /ui）
│  ├─ types.py          GenerationRequest / BackendResult 等数据结构
│  └─ backends/
│     ├─ base.py        Backend 抽象与注册表
│     ├─ mock.py        合成图后端（测试/演示）
│     └─ moss.py        真实 MOSS-Image 后端
├─ tests/               unittest 测试（API、配置、参数、队列、后端、mock）
├─ config.example.json  配置模板
├─ requirements.txt     网关 + UI 依赖（无需 torch）
├─ requirements-model.txt  真实模型后端额外依赖
├─ start_gateway.bat    Windows 一键启动
└─ outputs/             生成结果与 sidecar（已 gitignore）
```

---

## 4. 快速开始

### 4.1 环境要求

- Windows / Linux / macOS 均可运行网关与 mock；真实推理需 NVIDIA GPU（CUDA 版 PyTorch）。本机在 Windows + RTX 4070 Laptop 8 GB 上验证。
- Python 3.10+（本机 3.13）。
- 真实模型需要 diffusers 格式目录。本机使用 `F:/models/MOSS image/MOSS-Image-Base`；同目录下的 `MOSS-Image`（原版权重）只用于对照，网关读取的是 Base 的 `model_index.json` + `transformer/` `text_encoder/` `vae/` `tokenizer/` `scheduler/` `pipeline_moss_image.py` 等。

### 4.2 安装依赖

```powershell
cd E:\ai-talk\moss-image-gateway
python -m pip install -r requirements.txt
# 真实后端还需要（若已有匹配 CUDA 的 torch 可先跳过 torch 行）：
python -m pip install -r requirements-model.txt
```

`requirements.txt` 不包含 torch：只演示 UI 或跑测试时用 `mock` 后端即可。

### 4.3 配置

复制 `config.example.json` 为 `config.local.json`（每台机器一份，已 gitignore），修改 `model_dir` 等字段；也可以不建文件，全部走环境变量或 CLI。

```powershell
Copy-Item config.example.json config.local.json
# 按需编辑 model_dir、port、offload、default_profile ...
```

配置优先级（高 → 低）：**CLI 参数 > 环境变量 > `config.local.json` > `config.json` > 内置默认值**。

环境变量统一前缀 `MOSS_GATEWAY_`：`CONFIG`、`BACKEND`、`MODEL_DIR`、`REPO_DIR`、`MODEL_NAME`、`HOST`、`PORT`、`API_KEY`、`PRELOAD`、`DEVICE`、`OFFLOAD`、`DEFAULT_PROFILE`、`OUTPUT_DIR`、`MAX_QUEUE`、`TASK_TTL_SECONDS`、`MOCK_DELAY`、`ALLOW_EXACT_SIZES`、`SYNC_TIMEOUT_SECONDS`。

| 字段 | 默认 | 说明 |
| --- | --- | --- |
| `backend` | `moss` | `moss` 真实推理；`mock` 合成测试图；也可注册新后端 |
| `model_dir` | 示例路径 | MOSS diffusers 模型目录，相对路径相对项目根 |
| `model_name` | `moss-image` | 对外模型名，DSH 渠道里选这个 |
| `host` / `port` | `127.0.0.1` / `8765` | 监听地址；默认只允许本机 |
| `api_key` | 空 | 为空则不校验；非空时请求需带 `Authorization: Bearer <key>` |
| `preload` | `true` | 启动即在后台加载模型 |
| `device` | `auto` | `auto` / `cuda` / `cuda:0` / `cpu` |
| `offload` | `auto` | `auto` / `hybrid` / `model` / `sequential` / `none`；8 GB 显存用 `hybrid` 实测可跑 |
| `default_profile` | `fast` | 默认速度/质量档位 |
| `output_dir` | `outputs` | 结果保存目录（相对项目根） |
| `max_queue` | `16` | 排队上限 |
| `task_ttl_seconds` | `3600` | 已完成任务在内存中保留的秒数 |
| `sync_timeout_seconds` | `232` | 同步请求最长等待；略低于 DSH 的 240 秒客户端超时 |
| `profiles` | 见下 | 档位表：`label`、`max_side`、`max_pixels`、`steps` |

内置档位（`config.local.json` 中可覆盖）：

| 名称 | 标签 | 分辨率上限 | 步数 | 说明 |
| --- | --- | --- | --- | --- |
| `fast` | 快速 · 512px / 8 步 | 长边 512，≤262144 像素 | 8 | 默认，适合 DSH 同步调用 |
| `balanced` | 均衡 · 768px / 16 步 | 长边 768，≤589824 像素 | 16 | 质量与时间的折中 |
| `quality` | 精细 · 1024px / 28 步 | 长边 1024，≤1048576 像素 | 28 | 本机 8 GB 可能超过 232 秒同步上限 |
| `native` | 原生 · 1024px / 50 步 | 长边 1024，≤1048576 像素 | 50 | 最慢，建议异步或 UI 使用 |

### 4.4 启动

```powershell
.\start_gateway.bat
# 或者
python -m moss_gateway --port 8765 --open-ui
# 没有 GPU 时先预览界面：
python -m moss_gateway --mock --port 8766 --open-ui
```

启动后：

- Web UI：<http://127.0.0.1:8765/ui>（根路径 `/` 自动跳转）
- 健康检查：<http://127.0.0.1:8765/health>
- OpenAPI 交互文档：<http://127.0.0.1:8765/docs>
- API 基址：`http://127.0.0.1:8765/v1`

看到日志 `preloading backend moss ...` 后约 30–56 秒模型就绪；期间 `/health` 返回 `ok: true` 且 `backend.state: "loading"`，此时提交的任务会自动排队等模型就绪。

---

## 5. 接入 DSH（生图选项栏 / 对话工具）

在 DSH Web GUI「设置 → 生图配置 → 渠道」新增一个渠道：

| 设置项 | 值 |
| --- | --- |
| 名称 | 本地 MOSS（F盘） |
| API 地址 | `http://127.0.0.1:8765/v1` |
| API Key | 网关 `api_key` 为空时随便填一个非空占位（例如 `local`）；设置后必须与网关一致 |
| 协议 | 图像生成（`images`） |
| 模型目录 / 模型 ID | 添加 `moss-image`（ID 与别名同名即可） |
| 默认渠道 / 默认模型 | 按需；不改则仍用你原来的云端模型，只是在模型下拉里多出 `moss-image` |

保存后，DSH 的「生图」面板模型下拉、侧边栏生图入口、对话里的 `generate_image` / `edit_image` 都可以指定 `moss-image`：

- 文生图走 `POST /v1/images/generations`；图生图走 `POST /v1/images/edits`，参考图随 multipart 的 `image` 字段上传。
- DSH 的 `edit_image` 没有强度参数，网关使用默认 `strength=0.8`：对「换风格/换季节/换背景」这类指令足够明显，通常仍能保留主体和构图。想要更细的控制，用 Web UI 的强度滑杆或直接调 API。注意 DSH 的编辑同样受下面「强度怎么选」的规律约束：要求严格保持人物/主体时，不要指望高强度的整图重绘。
- DSH 工具的结果图片由网关以 base64 返回，DSH 自己转存为附件；网关同时在 `outputs/` 留一份原图与 `.json`。
- 如果 DSH 面板里选了「精细」档（`quality=high` 会映射到 `quality` 档，1024px/28 步），在 8 GB 笔记本上可能超过 232 秒：网关会返回超时并保留任务继续算完，但 DSH 的同步工具调用可能只显示超时。本地快速体验请保持「自动/低」或直接选 `moss-image` 默认档。

WS 调试/自动化提示：DSH 设置接口需要浏览器会话或启动令牌，仓库不包含任何 DSH 配置或密钥；渠道应通过 GUI 或 DSH 自己的 API 配置。

---

## 6. Web UI 使用

页面截图（均来自本机真实运行的页面，不是设计稿）：

| 文生图 | 图生图 |
| --- | --- |
| ![文生图](screenshots/01-txt2img.png) | ![图生图](screenshots/02-img2img.png) |

图生图预设真实运行结果（左：上传的参考图；右：本地 MOSS 输出）：

![图生图真实运行结果](screenshots/05-img2img-real-result.png)

- **文生图**：输入提示词 → 选档位和比例 → 点「开始生成」。右侧实时显示排队/加载/编码/去噪/解码进度，完成后展示大图、耗时、种子、实际步数，可一键下载。示例提示词点一下即可填入。
- **图生图**：切到「图生图」→ 上传、拖入或直接粘贴参考图 → 用一句话说明想怎么改（或从「快捷改图指令」里点选一个预设，自动填入描述和强度，仍可手动修改）→ 选「改动强度」（默认 0.8）→ 点「开始图生图」。输出自动跟随参考图宽高比，画幅按档位像素上限等比缩放并对齐到 16 的倍数。左列是输入、右列是结果，主要按钮在 1440×1120 桌面窗口首屏可见，窄屏自动上下堆叠。
- **强度怎么选（重要）**：`0.3–0.5` 轻微润色/提细节（可能几乎看不出变化）；`0.6–0.7` 与 0.8 在快速档可能落到同一实际步数；**`0.8` 是换风格/换季节/换背景的推荐默认**（实测写实红狐 → 柔和粉彩绘本插画，仍保留主体姿态）；`0.85–0.95` 属于大幅重绘，快速档与 0.9 落在同一步数，只保留大致主题/色调，**不保证保留主体和构图**——实测 0.85 + 红狐换海边背景得到的是狐狸耳朵特写而非完整狐狸。需要严格保留主体时请用 `≤0.8`，或改用真正的局部重绘/蒙版工具（本网关不支持）。原理：强度决定从完整去噪时间表里跳过多少起始步，`fast` 档 8 步只有几个离散落点：0.65 → 5 步 / sigma 0.871；0.8 → 6 步 / sigma 0.926；0.85 与 0.90 → 7 步 / sigma 0.968；更高还会落到 8 步全量重绘。
- **开发者信息**：页面底部折叠区列出当前配置、接口地址与模型目录，方便排查。

---

## 7. API 参考

### 7.1 模型列表

```bash
curl http://127.0.0.1:8765/v1/models
```

返回单个模型 `moss-image`，`capabilities: ["txt2img", "img2img"]`。

### 7.2 文生图 `POST /v1/images/generations`

```bash
curl -X POST http://127.0.0.1:8765/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{"prompt":"一只坐在雪地松林里的红狐狸，清晨柔光，浅景深，照片级细节","size":"1:1","profile":"fast","seed":42}'
```

请求体字段（JSON）：

| 字段 | 说明 |
| --- | --- |
| `prompt` | 必填，提示词 |
| `profile` | `fast` / `balanced` / `quality` / `native`；与 `quality` 同时给出时 `profile` 优先 |
| `quality` | 兼容别名：`auto`/`low`→fast，`standard`/`medium`→balanced，`high`/`hd`/`1k`→quality，`2k`/`ultra`→native |
| `size` | 宽高比字符串，如 `1:1`、`16:9`、`9:16`、`4:3`；按档位像素上限等比缩放 |
| `width` / `height` | 直接指定像素（64–2048，量化到 16 的倍数；档位上限仍生效），优先于 `size` |
| `steps` | 覆盖档位步数 |
| `guidance_scale` | CFG 引导强度，默认 3.0 |
| `shift` | 流匹配调度 shift，默认 5.0 |
| `seed` | 整数；省略或 -1 随机。批量出图时第 i 张用 seed+i |
| `n` | 出图张数 1–4 |
| `negative_prompt` | 负向提示词 |
| `response_format` | `b64_json`（默认，同时写盘）或 `url` |
| `async` / `wait` | `true` / `false` 时立即返回 202 与 `task_id`，不等结果 |

成功 200：`{created, data:[{b64_json 或 url, filename, width, height, seed, ...}], seed, width, height, task_id, model}`。

### 7.3 图生图 `POST /v1/images/edits`

`multipart/form-data`：

```bash
curl -X POST http://127.0.0.1:8765/v1/images/edits \
  -F "image=@fox.png" \
  -F "prompt=把场景改成冬天：积雪、结冰的湖面、飘雪，主体位置不变" \
  -F "strength=0.8" -F "profile=fast" -F "seed=42"
```

| 表单字段 | 说明 |
| --- | --- |
| `image`（也接受 `image[]`） | 必填，恰好 1 张参考图，≤30 MB，PNG/JPEG/WebP 等 Pillow 可解码格式 |
| `prompt` | 必填，改动描述 |
| `strength` | 0.05–0.95，默认 **0.8**；越大改动越大。`0` 以下的非法值会被拒绝 |
| `profile` / `quality` / `size` / `width` / `height` / `steps` / `guidance_scale` / `shift` / `seed` / `n` / `negative_prompt` / `response_format` / `wait` | 同文生图；不传宽高时默认 1:1，建议显式给参考图的宽高比 |

返回结构与文生图相同。

**能力边界（如实说明）**：

- 这是基于参考图 latent 的整图重绘（SDEdit），不是像素级局部编辑，也不做人物身份/面部锁定的精修；强度低更接近原图，强度高更自由。
- 不支持 `mask` 局部重绘（传入 `mask` 返回 400 `mask_not_supported`）；一次只支持 1 张参考图（多张返回 `too_many_references`）。
- 没有独立的负向 embedding / LoRA 训练与加载；图生图复用同一个 Base 模型，不额外占用显存。
- 在 8 GB 显存上 1024px 高步数档位可能很慢甚至 OOM；建议先用 `fast` / `balanced`。OOM 等失败会在任务状态与 HTTP 错误里带回真实原因。

### 7.4 异步任务

- 任何生成接口带 `?wait=false` 或请求体/表单 `wait=false` / `async=true` → HTTP 202：`{task_id, id, status:"queued", status_url, poll_interval_ms}`。
- `GET /v1/tasks/{task_id}`：任务快照，含 `status`、`stage`、`progress`、`result`（成功时含图片数据或 url）、`error`。加 `?format=url` 不返回 base64。
- `DELETE /v1/tasks/{task_id}`：取消排队中或运行中任务（运行中会在下一个安全检查点停止）。
- 同步请求超过 `sync_timeout_seconds` → HTTP 504，body 带 `task_id` 与 `status_url`，任务继续运行。

### 7.5 错误格式

```json
{"error": {"message": "人类可读原因", "type": "类别", "code": "机器可读码"}, "task_id": "task_xxx"}
```

常见 `code`：`invalid_request`、`invalid_api_key`、`invalid_json`、`edit-image-missing`、`edit-image-invalid`、`edit-image-too-large`、`too_many_references`、`mask_not_supported`、`queue_full`、`task_not_found`、`task_already_finished`、`task_running_not_cancellable`。HTTP 状态码与错误语义对应（400/401/404/409/413/429/500/504）。

---

## 8. 扩展新后端 / 换模型

1. 在 `moss_gateway/backends/` 新建模块，实现 `Backend` 并注册：

```python
from .base import Backend, register_backend

@register_backend("my_engine")
class MyEngineBackend(Backend):
    def load(self): ...
    def generate(self, request, progress=None):
        # 返回 BackendResult(images=[...], info={...})
        ...
```

2. 在 `backends/base.py` 的 `create_backend()` 里懒导入你的模块（或改成 entry-point 自动发现）。
3. 配置 `"backend": "my_engine"`，按需添加模块自己的配置字段。

任何 OpenAI 兼容的本地引擎都可以按同样方式接进来；HTTP 协议、Web UI、任务队列与 DSH 调用方保持不变。`REPO_DIR`、`MODEL_DIR` 和所有路径都可以换机器时通过环境变量注入。

---

## 9. 测试

```powershell
# 只用标准库 unittest，不需要 GPU / 不需要下载模型
python -m unittest discover -s tests -t . -v
# 本机实测 33 个用例全部通过（约 14 秒）；TestClient 会打印无害的 ResourceWarning
```

测试覆盖：配置优先级与环境变量、参数解析/档位/尺寸/默认强度 0.8、编辑上传 `image` 与 `image[]`、mask 拒绝、异步任务与取消、任务队列错误、MOSS 后端的纯函数与失败路径、mock 后端出的 PNG 合法性、Gradio 页面挂载、快捷预设解析且强度不超过安全上限 0.8。

真实 GPU 链路在本机做了三层端到端实测（见第 1 节）：OpenAI 兼容 HTTP 直调、DSH `generate_image` / `edit_image` 实际调用、以及无头 Chrome 通过 DevTools Protocol 驱动真实 Web UI（点标签、点下拉预设、上传参考图、点开始并等待出图）。`scripts/ui_capture.mjs` 与 `scripts/ui_e2e_real.mjs` 是可选的浏览器验证脚本，需要 Node ≥ 22、Chrome 以 `--remote-debugging-port=9229` 启动且网关正在运行，不是运行网关的依赖。

---

## 10. 已知限制与排错

- **启动后 `/health` 长时间 `loading`**：正常首次加载约 50 秒；若超过 3 分钟看日志是否在下载权重（`HF_ENDPOINT` 可切镜像）或显存不足。`/health` 的 `queue.preload_error` 会带加载失败原因。
- **显存不足**：把 `offload` 设为 `model` 或 `sequential`，或先用 `fast` 档；关闭其他占用显存的程序。
- **Windows 控制台中文乱码**：启动脚本已设置 UTF-8（`PYTHONUTF8=1`、`chcp 65001`）。
- **CSRF / 跨域**：默认只监听 `127.0.0.1`，不要直接暴露到公网；如需局域网访问，先设置 `api_key` 并自行加反向代理与 TLS。
- **第三方遥测**：导入 Gradio 时其版本检查可能访问 `api.gradio.app`；本网关不向任何服务上传提示词或图片。若环境完全离线，不影响本地生成。
- **Gradio 告警**：`force_upcast` / `MOSSImageScheduler` 的若干无关配置会打印 FutureWarning/警告，属上游管线与 diffusers 版本差异，不影响生成。

---

## 11. 许可

- **本仓库原创代码**：MIT，见 [LICENSE](LICENSE)。
- **改编自上游的单个文件**：`moss_gateway/backends/offload.py` 改编自 [OpenMOSS/MOSS-Image](https://github.com/OpenMOSS/MOSS-Image) 的 `memory_offload.py`（Apache-2.0），保留了混合卸载算法并注明了修改处。许可证全文见 [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt)，来源、修改说明与运行时依赖许可见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
- **模型权重**：本仓库不包含权重。MOSS-Image-Base 的模型卡标注权重与随附推理代码为 Apache-2.0；使用权重、上游代码或生成内容时仍应遵守适用法律及上游条款（本项目不构成法律意见）。
