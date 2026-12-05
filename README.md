# CiteTrace

CiteTrace 是一个可核查来源的多智能体调研工作台。输入课题，审核或修改研究计划，然后查看并行取证、审校和写作进度。成稿保留可跳转的脚注，支持下载带脚注报告、纯正文和引用核查材料。

[查看 Agentic RAG 示例报告](deep-research/reports/eval/reports/gq-agentic-rag.md) · [前端与 API 文档](前端文档.md) · [离线检索实验](deep-research/experiments/recommendation.md)

## 快速开始

准备 Python 3.12 或以上版本、Node.js 22 或以上版本和 npm。以下命令使用 PowerShell，从仓库根目录开始执行。

### 1. 启动后端

```powershell
Set-Location .\deep-research
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[serve,cli]"
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

在 `deep-research/.env` 中填入模型服务的 `DR_DEFAULT_BASE_URL`、`DR_DEFAULT_MODEL` 和 `DR_DEFAULT_API_KEY`。示例配置使用 DeepSeek 的 OpenAI 兼容接口。切换供应商时，请一起检查示例中已填写的 Planner、Researcher、Critic 和 Writer 模型名。清空某个角色的覆盖值可让它继承默认模型。完整选项见 [配置示例](deep-research/.env.example)。

继续在 `deep-research/` 目录运行。SQLite 会将检查点保存在本地文件中，适合单机体验。

```powershell
$env:DR_CHECKPOINT_BACKEND = "sqlite"
$env:DR_ENABLE_LONG_TERM_MEMORY = "false"
.\.venv\Scripts\python.exe -m deep_research.serve --host 127.0.0.1 --port 8000
```

后端提供 [健康检查](http://127.0.0.1:8000/healthz)、[交互式 API 文档](http://127.0.0.1:8000/docs)和[简易调研页](http://127.0.0.1:8000/)。

也可以在同一目录运行 `./.venv/Scripts/python.exe -m deep_research.cli "Agentic RAG 的检索流程"`，在终端审核计划并生成报告。

### 2. 启动新版前端

另开终端，从仓库根目录运行。

```powershell
Set-Location .\front
npm ci
npm run dev -- --host 127.0.0.1
```

打开 [新版调研工作台](http://127.0.0.1:5173/)。如果端口被占用，使用 Vite 在终端显示的地址。开发代理会把 API 和事件流请求转发到 `127.0.0.1:8000`。如需连接其他地址，在启动 Vite 的终端设置 `VITE_BACKEND`。

首次体验可以使用课题「Agentic RAG 和传统 RAG 在检索流程上有什么差异」。在审批页确认子问题后，任务才进入取证。仅体验页面时，可直接启动前端并在左侧选择「模拟」，模拟任务在浏览器中运行，无需模型密钥。

## 一次调研如何完成

```mermaid
flowchart LR
    topic["输入课题"] --> plan["Planner 生成计划"]
    plan --> review{"人工审批"}
    review -->|批准或编辑后批准| research["Researcher 并行取证"]
    review -->|拒绝| stop["结束任务"]
    research --> critic{"Critic 审校证据"}
    critic -->|需要补查且允许继续| research
    critic -->|进入写作| writer["Writer 撰写报告"]
    writer --> delivery["报告、纯正文、引用核查材料"]
```

- **计划可控。** 每个子问题独立取证。Critic 核对证据覆盖情况，联网模式下可对缺口发起补查。
- **出处可查。** 联网证据与工具实际读取的来源匹配。普通网页提供页面地址，arXiv 和 GitHub 根据已取得的链接提供论文编号、仓库或文件索引。本地文档可保留页码或章节。引用核查材料按脚注编号附上可匹配的已保存摘录。
- **任务可续跑。** LangGraph 按任务 ID 持久化进度。刷新页面后可凭原链接打开同一任务。Web 端遇到短时模型断连会从检查点自动续跑，持续失败时可手动继续。未完成的节点可能重新执行。
- **会话可管理。** 新版前端的最近会话和显示名称保存在当前浏览器。任务页确认删除后，服务端移除该任务的检查点和报告。

## 信源与部署

| 模式 | 取证范围 | 配置 |
| --- | --- | --- |
| 联网 | arXiv、GitHub 和普通网页 | `DR_SOURCE_MODE=online`，通过 `DR_MCP_SERVERS` 配置工具 |
| 本地知识库 | 已入库的 Markdown、文本和 PDF | `DR_SOURCE_MODE=offline`，配置 `network=false` 的知识库 MCP 服务 |

在新版前端的新建页选择「联网调研」或「本地知识库」。选定的模式会随任务保存。本地知识库面板会列出当前索引中的文档，支持直接上传有文本层的 PDF 或 UTF-8 Markdown。使用知识库需要 PostgreSQL（pgvector）、Python 的 `pg` 依赖组和可用的嵌入模型。

本地知识库模式约束取证范围。模型、嵌入和精排仍按各自配置使用本地服务或远程接口。入库及检索复现见 [FinanceBench 检索基准](deep-research/docs/检索基准-FinanceBench.md)。

后端支持 SQLite 和 PostgreSQL 检查点。仓库内的 [Docker Compose](deep-research/docker-compose.yml) 提供 FastAPI 和 PostgreSQL（pgvector），并启用长期记忆。Langfuse 追踪可按需配置。React 前端由 `npm run build` 产出到 `front/dist/`，部署时可用同源反向代理转发 `/research` 和 `/healthz`，为 SSE 保持流式转发。当前 Web 执行器按单服务进程运行。接口无登录鉴权，对外部署时应在网关层配置访问控制。

## 评测与复现

| 实验 | 归档结果 | 复现线索 |
| --- | --- | --- |
| 联网调研，26 道题 | 论断与引用来源对齐率为 **96.5%**，使用 LLM judge | [在线评测汇总](deep-research/reports/eval/eval-20261015-214611-merged-26q.md) |
| FinanceBench 子集，21 道题、3 份 10-K | 在一组多语言嵌入、查询扩展和精排配置下，正确证据页进入前 10 的比例为 **61.9%**，进入前 50 的比例为 **90.5%** | [12 组检索配置与端到端对照](deep-research/experiments/recommendation.md) |

这些数字来自归档实验，反映对应题集、配置和评测方法。FinanceBench 对照在这 21 道题上的配对统计检验未见显著差异。评测分别记录来源是否可核验、原文是否支持论断，以及报告覆盖了哪些预期要点。报告和证据库可用于复判，改动评审方法时可以复用已有产物。详见 [评测产物](deep-research/reports/eval/)与[调优记录](deep-research/docs/调优复盘与工程化计划.md)。

本地验证可在 `deep-research/` 中运行，不需要模型密钥。

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[serve,dev]"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts/smoke_test.py
```

在 `front/` 中运行 `npm run build` 检查前端构建。启动前端后，可用 `npm run verify` 运行基于 Microsoft Edge 的模拟场景回归。如果前端地址不同，先设置 `$env:VERIFY_URL` 为实际地址。

## 目录

| 路径 | 内容 |
| --- | --- |
| [`front/`](front/) | React 工作台、SSE 订阅、报告查看与浏览器验证 |
| [`deep-research/src/deep_research/`](deep-research/src/deep_research/) | LangGraph 流程、FastAPI、持久化、报告和评测逻辑 |
| [`deep-research/mcp_servers/`](deep-research/mcp_servers/) | arXiv、GitHub、普通网页和本地知识库工具 |
| [`deep-research/docs/`](deep-research/docs/) | 架构、工程记录与检索基准 |
| [`deep-research/experiments/`](deep-research/experiments/) | 离线检索配置与对照实验 |

项目采用 [MIT 许可证](LICENSE)。
