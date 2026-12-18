# Third-party notices / 第三方许可说明

本项目原创代码以 MIT 许可证发布（见 [LICENSE](LICENSE)）。下列第三方内容随仓库分发或构成运行依赖。

## 随仓库分发的改编代码

### OpenMOSS/MOSS-Image — Apache License 2.0

- **上游项目**：<https://github.com/OpenMOSS/MOSS-Image>
- **被改编文件**：`memory_offload.py`（上游 commit `6be4453024c5acae9dcd0a191e26ee524e743310`）
  - 固定链接：<https://github.com/OpenMOSS/MOSS-Image/blob/6be4453024c5acae9dcd0a191e26ee524e743310/memory_offload.py>
- **本仓库文件**：`moss_gateway/backends/offload.py`（SPDX-License-Identifier: Apache-2.0）
- **许可证**：Apache License, Version 2.0，全文见 [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt)（与上游 `LICENSE` 逐字节一致）。
- **修改说明**：保留上游的混合卸载算法、Accelerate hooks 与 `OffloadedWeightsLoader` 用法；新增类型注解与返回类型、`Path.expanduser()`、显式的重复/缺失 tensor 校验，以及代码格式化。功能仍是在 CPU 内存保留 DiT、按需从 safetensors 读取文本编码器与 VAE 权重。
- 上游仓库在检查时未包含单独的 `NOTICE` 文件。上游的 Apache-2.0 许可证同样适用于其模型卡标注为 Apache-2.0 的权重与随附推理代码；本仓库未提交任何权重文件。

## 运行时依赖（不随本仓库代码再分发）

安装时会由 pip 单独获取，各自遵循其许可证。本机实测版本的主要许可如下：

| 组件 | 实测版本 | 许可证 |
| --- | --- | --- |
| Gradio | 6.31.0 | Apache-2.0 |
| diffusers | 0.42.1 | Apache-2.0 |
| transformers | 5.22.2 | Apache-2.0 |
| accelerate | 1.15.0 | Apache-2.0 |
| safetensors | 0.8.0 | Apache-2.0 |
| huggingface_hub | 2.4.0 | Apache-2.0 |
| python-multipart | 0.0.33 | Apache-2.0 |
| FastAPI | 0.162.2 | MIT |
| pydantic | 2.10.4 | MIT |
| Uvicorn | 0.54.0 | BSD-3-Clause |
| httpx | 0.28.1 | BSD-3-Clause |
| Starlette | 1.10.0 | BSD-3-Clause |
| PyTorch | 2.11.0+cu128 | BSD-3-Clause |
| NumPy | 2.5.4 | BSD-3-Clause（及 bundled 0BSD/MIT/Zlib/CC0-1.0 组件） |
| Pillow | 11.0.0 | MIT-CMU |

对应版本的完整条款见各依赖包自带的许可文件或其发布页。DeepSeek Harness 及其 `dsh-imagegen` 插件只通过 HTTP 与本服务通信，不包含在本仓库中。

## 图片与模型输出

`screenshots/` 中的界面截图与本仓库 README 用图由本项目在本机运行 MOSS-Image-Base 生成，不包含上游展示素材或权重。模型生成内容不适用开源代码许可证；其使用仍需遵守适用法律与上游条款。
