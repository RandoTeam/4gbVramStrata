<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../media/logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="../media/logo-light.svg">
    <img alt="4gbVramStrata" src="../media/logo-dark.svg" width="520">
  </picture>

  <p>在仅配备 4 GB VRAM 的笔记本电脑（Windows 和 Linux，CUDA 13）上本地运行 24B–40B+ Mixture-of-Experts 大语言模型，支持自适应 PCIe 专家缓存、无损 KV 选项和实时遥测 Web UI。</p>

  <p><a href="../../README.md">English</a> · <a href="README.ru.md">Русский</a> · <a href="README.es.md">Español</a> · <a href="README.de.md">Deutsch</a> · <a href="README.fr.md">Français</a> · <strong>简体中文</strong> · <a href="README.ja.md">日本語</a></p>

  <p><strong>v0.1.69</strong> · CUDA 13 (<code>sm_75</code>–<code>sm_120</code>) · Windows 和 Linux · <a href="../../LICENSE">MIT 许可证</a></p>
  <p><a href="#kuaisu-kaishi">快速开始</a> · <a href="#moxing-yu-sudu">模型与速度</a> · <a href="#wendang">文档</a> · <a href="#zhichi">支持</a></p>
</div>

<a id="shishi-shiyan"></a>
## 实时演示

<div align="center">
  <img src="../media/demo-chat-16x9.gif" alt="4gbVramStrata 实时 Basalt Chat UI，在 4 GB VRAM 上运行 Gemma 4 26B-A4B" width="820">
  <p>Gemma 4 26B-A4B QAT-UD-Q4_K_XL 在 RTX 3050 Laptop 4 GB 上本地流式运行。</p>
  <img src="../media/demo-monitor-16x9.gif" alt="4gbVramStrata 实时 Monitor 仪表板，显示 Decode/Prefill 图表和专家缓存热力图" width="820">
  <p>实时 Decode/Prefill 迷你图、VRAM/RAM 用量和六边形专家缓存地图。</p>
</div>

<a id="kuaisu-kaishi"></a>
## 快速开始

> **刚开始使用本地模型？** 请先阅读[新手快速入门指南](../QUICKSTART.md)——无需编程。

| Windows | Linux |
| --- | --- |
| 下载最新 ZIP → 解压 → 双击 `START-HERE.bat` → 打开 [127.0.0.1:8080](http://127.0.0.1:8080/) | 运行 `./setup.sh` → 选择模型 → 运行 `./run-<model>.sh` → 打开 [127.0.0.1:8080](http://127.0.0.1:8080/) |

## 为什么选择 4gbVramStrata

- **在 4 GB VRAM 上运行 MoE：** 自适应 PCIe 未命中拆分、doorbell 重叠、感知拓扑的 CPU 池、AVX2 多 token 内核、CPU 激活预量化，以及针对 `sm_86` 的占用率调优。
- **实时 Basalt Web UI + OpenAI API：** 支持思考开关、每个对话独立采样、附件和 MCP 工具的聊天界面；Monitor 遥测显示 `Decode`、`Prefill`、`Experts` 和 `Logs`；可切换经典 UI；`/v1/chat/completions`。
- **质量优先的准确性：** 默认使用无损 KV——Gemma 4 使用 `FP16`，Inkling 2 Mini 使用 `FP8`——并通过 22 条提示的[质量门槛测试](../QUALITY-4GB.md)验证。
- **Windows 与 Linux 共用一套代码树：** 原生 C++/CUDA 引擎（`_WIN32` + Linux），在 [`RandoTeam/4gbVramStrata`](https://github.com/RandoTeam/4gbVramStrata)（Windows）和 [`RandoTeam/4gbVramStrata-Linux`](https://github.com/RandoTeam/4gbVramStrata-Linux)（Linux）之间同步。

<a id="moxing-yu-sudu"></a>
## 模型与速度

支持 14 个模型系列，并按目标硬件路径分组。量化大小、内存估算和兼容性详情请参阅[完整模型指南](../MODELS-4GB.md)。

**适合 4–6 GB 笔记本日常使用**

Gemma 4 26B-A4B · Clover-35B-A3B · Inkling 2 Mini · Flint 40B-A2.5B · LFM2.5-24B-A2B · Qwen3.6-35B-A3B · Ornith 1.5-35B-A3B · Tiel Coder 35B-A3B · MiniCPM-V 4.7 35B-A3B

**32 GB+ RAM / 工作站或独立引擎**

Qwen4-35B-A3B (`q4_lite` / `qwen4exp`) · Kolibri 1 (78B) · GLM 5.3 Flash (320B) · DeepSeek V4 Flash (284B) · Qwen3.8-Flash-Next (`flash_next`)

### 近似参考结果

RTX 3050 Laptop 4 GB · Ryzen 5 5500U · 30 GB RAM。速度很大程度取决于笔记本的功耗配置：GPU 约 40 W / CPU `powersave` 的自动化运行与满功耗运行不可直接比较。HTTP 聊天和引擎解码属于不同工作负载；Windows 性能自 `v0.1.45-poly.10` 以来尚未重新测量。

| 模型 | 参考状态 | 近似结果 |
| --- | --- | --- |
| Gemma 4 26B-A4B QAT-UD-Q4_K_XL (14.7 GB) | **当前已安装（有效参考）** | Linux HTTP 聊天 `31.3 tok/s`（冻结的 `v0.1.66`）· 引擎解码平均 `37.13 tok/s`（`all9_geom 34.57`，12 月 7 日 Wave 2C-bis，40 W / `powersave`）· 预填充 `471–735 tok/s` · 质量门槛 `21/22` |
| Qwen4-35B-A3B UD-Q3_K_XL | **已安装 — 独立引擎** | 估计需要 30.9 GB RAM / 2.4–3.5 GB VRAM。`q4_lite` / `qwen4exp` 路径：[Qwen4 指南](../QWEN4-4GB.md) |
| Clover-35B-A3B-Preview APEX-I-NANOPLUS (12.6 GB) | **历史参考**（`v0.1.66`） | Linux `39.2 tok/s` · Windows 历史数据 `38.1 tok/s` · 提示处理 `542 tok/s` · 质量门槛 `22/22` |
| Inkling 2 Mini UD-Q4_K_XL (17 GB) | **历史参考**（`v0.1.66`） | Linux `24.1 tok/s` · 提示处理 `214 tok/s` |
| Flint 40B-A2.5B UD-Q3_K_XL (17.2 GB) | **历史参考**（Windows） | Windows 历史数据 `21.9 tok/s` · 提示处理 `331 tok/s` · 质量门槛 `21/22` |

完整的功耗标注测量数据和质量结果：[BENCH-4GB.md](../BENCH-4GB.md) · [QUALITY-4GB.md](../QUALITY-4GB.md)。

<a id="wendang"></a>
## 文档

| 指南 | 内容 |
| --- | --- |
| [新手快速入门](../QUICKSTART.md) | Windows ZIP 与 Linux 安装，分步说明 |
| [模型](../MODELS-4GB.md) | 支持的模型系列、量化方式和兼容性 |
| [基准测试](../BENCH-4GB.md) | 实测性能、设置和功耗配置 |
| [质量门槛](../QUALITY-4GB.md) | 22 条提示的质量检查及结果 |
| [4 GB 上的 Qwen4](../QWEN4-4GB.md) | 独立的 `q4_lite` 引擎路径 |
| [平台](../PLATFORMS.md) | 可编译、可运行和可发布的内容 |
| [开发](../DEVELOPMENT.md) | 仓库工作流程和验证 |
| [发布](../RELEASE.md) | 发布规范和打包 |
| [测试方法](../TESTING-METHODOLOGY.md) | 基准测试、质量和证据规则 |
| [文档索引](../INDEX.md) | 项目文档完整导航 |

<a id="zhichi"></a>
## 支持

<div align="center">
  <p>在一台 4 GB RTX 3050 笔记本电脑上完成构建、调优和基准测试——如果它让你能在本机运行 MoE 模型，欢迎请我们喝杯咖啡：</p>
  <p>
    <a href="https://www.tbank.ru/cf/9YuuZydrQlI"><img src="../media/donate-tbank.svg" alt="通过 T-Bank 捐赠"></a>
    <a href="../../DONATION.md#direct-banking-russia-cis-and-central-asia"><img src="../media/donate-kaspi.svg" alt="通过 Kaspi 捐赠"></a>
    <a href="../../DONATION.md#worldwide-support-direct-cryptocurrency"><img src="../media/donate-crypto.svg" alt="使用加密货币捐赠"></a>
  </p>
  <p><a href="../../DONATION.md">捐赠详情及其他支持方式</a></p>
</div>

## 致谢与许可证

基于 [Strata](https://github.com/Niko1221/Strata)、[PolyStrata](https://github.com/VecSzn/PolyStrata) 和 [Basalt](https://github.com/jesdga95/basalt) 构建。依据 [MIT 许可证](../../LICENSE)授权。
