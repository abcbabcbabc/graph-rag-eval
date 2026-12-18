# Eval-Driven GraphRAG

[English](README.md) | [中文](README.zh-CN.md)

面向 AI Agent 领域问题的评测驱动多智能体 RAG / GraphRAG 问答与评估系统，结合本地混合检索（Chroma 向量 + BM25 + RRF）、确定性引用校验、MCP 实时搜索，以及可复现的五组基线消融实验。

## 项目概览

- **核心流程**：`Planner → Retriever / WebSearch → Writer → Critic`。Critic 先执行无 LLM 的确定性引用校验，失败时通过状态标志与条件边回到 Writer 重试（上限 3 次），超限或 token 预算耗尽时进入保守兜底答案。
- **检索链路**：本地 Chroma 持久化向量库（sentence-transformers 多语言模型）+ BM25（jieba 中文分词）+ 确定性 RRF 融合；另有基于知识图谱的 1–2 跳实体扩展检索。
- **评测基线**：`zero_retrieval`、`vector`、`bm25`、`hybrid`、`graph_hybrid` 五组同场对比，统一使用固定 golden set、固定 rubric 与重复评测。
- **工程约束**：所有业务数据使用 Pydantic v2 模型；引用校验与 RRF 为纯确定性代码；密钥仅从环境变量读取；关键决策写入结构化 trace。

技术栈：

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white) ![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688?style=flat-square&logo=fastapi&logoColor=white) ![LangGraph](https://img.shields.io/badge/LangGraph-orchestration-1C3C3C?style=flat-square) ![Chroma](https://img.shields.io/badge/Chroma-local-FF6F00?style=flat-square) ![sentence-transformers](https://img.shields.io/badge/sentence--transformers-local-4B8BBE?style=flat-square) ![React](https://img.shields.io/badge/React-18-61DAFB?style=flat-square) ![TypeScript](https://img.shields.io/badge/TypeScript-5-3178C6?style=flat-square) ![Vite](https://img.shields.io/badge/Vite-frontend-646CFF?style=flat-square) ![pytest](https://img.shields.io/badge/pytest-tests-0A9EDC?style=flat-square)

### 五组基线说明

| Baseline | 检索方式 | 说明 |
|---|---|---|
| `zero_retrieval` | 无检索 | 仅让 Writer 凭模型知识回答，不提供证据与引用，作为对照组 |
| `vector` | Chroma 向量检索 | 仅使用本地嵌入模型的语义检索 |
| `bm25` | BM25 + jieba | 仅使用关键词检索，中文分词后计算 BM25 分数 |
| `hybrid` | 向量 + BM25 + RRF | 双路召回后按 RRF 融合，作为默认检索链路 |
| `graph_hybrid` | 图谱扩展 + hybrid | 图谱 1–2 跳扩展证据与 hybrid 证据经 RRF 融合后取 top-5 |

> 评测基线由 `eval/eval_runner.py` 统一调度；HTTP API 只暴露 `hybrid`、`graph`、`graph_hybrid`、`web` 四种 `strategy`，二者不要混淆。

## Demo

![Demo](docs/assets/demo.gif)

演示内容为“提问 → 打字机输出 → 鼠标悬停引用查看 chunk 原文”。前端将答案中的 `[[chunk_id]]` 标记渲染为编号引用 chip，悬停可查看来源文件与 chunk 原文片段，证据面板按正文引用编号展示本次检索到的 chunk。

## 快速开始

### 环境要求

- Python 3.11+
- Node.js 20+（前端，与 CI 一致）
- Docker（可选，用于容器化运行）

### 环境变量

复制 `.env.example` 为 `.env` 并填写实际值。**禁止把 `.env` 提交到仓库**；CI 中包含 Gitleaks 密钥扫描。

| 变量 | 用途 | 必需性 |
|---|---|---|
| `OPENAI_API_KEY` | Writer 模型密钥；Judge / KG 未单独配置密钥时的回退 | 后端与评测必需 |
| `LLM_BASE_URL` | Writer 的 OpenAI 兼容接口地址（示例为 DeepSeek） | 后端与评测必需 |
| `LLM_MODEL_WRITER` | Writer 模型名 | 后端与评测必需 |
| `TOKEN_BUDGET_PER_QUERY` | 单次问答 input token 预算，默认 `8000` | 可选 |
| `TAVILY_API_KEY` | `strategy=web` 时 MCP `web_search` 工具密钥 | 使用 web 策略时必需 |
| `LLM_MODEL_JUDGE` | Judge 模型名 | 评测必需 |
| `LLM_API_KEY_JUDGE` / `DASHSCOPE_API_KEY` | Judge 密钥（按优先级回退到 `OPENAI_API_KEY`） | 评测必需其一 |
| `LLM_BASE_URL_JUDGE` / `DASHSCOPE_BASE_URL` | Judge 接口地址；未配置时回退 `LLM_BASE_URL` | 评测推荐显式配置 |
| `WRITER_INPUT_PRICE_PER_1K` / `WRITER_OUTPUT_PRICE_PER_1K` | Writer 计价（USD / 1K tokens） | 评测成本统计 |
| `JUDGE_INPUT_PRICE_PER_1K` / `JUDGE_OUTPUT_PRICE_PER_1K` | Judge 计价（USD / 1K tokens） | 评测成本统计 |
| `LLM_MODEL_KG` | 知识图谱抽取模型名 | 构建 KG 时必需 |
| `LLM_API_KEY_KG` / `DASHSCOPE_API_KEY` / `OPENAI_API_KEY` | KG 抽取密钥（按优先级回退） | 构建 KG 时必需其一 |
| `LLM_BASE_URL_KG` / `DASHSCOPE_BASE_URL` / `LLM_BASE_URL` | KG 抽取接口地址 | 可选 |
| `KG_EXTRACTION_PROMPT` | 自定义 KG 抽取 prompt | 可选 |
| `HF_ENDPOINT` | 嵌入模型下载源；`scripts/rebuild_index.py` 默认设为 `https://hf-mirror.com` | 可选 |
| `HF_HOME` | 嵌入模型缓存目录；脚本默认项目内 `.hf_cache` | 可选 |

`.env.example` 中另含 `LLM_MODEL_CRITIC` 与 `LANGSMITH_*` 占位变量；当前确定性 Critic 与本地 JSON 日志不读取这些变量，保留用于后续扩展。

### GitHub Secrets 配置（评测 workflow）

`.github/workflows/eval.yml` 需要以下 Repository Secrets（Settings → Secrets and variables → Actions）：

| Secret | 用途 |
|---|---|
| `OPENAI_API_KEY` | Writer（及 KG 回退）密钥 |
| `DASHSCOPE_API_KEY` | Judge 密钥 |
| `LLM_API_KEY_KG` | KG 抽取密钥 |
| `TAVILY_API_KEY` | 实时搜索工具密钥 |
| `LLM_MODEL_WRITER` | Writer 模型名 |
| `LLM_MODEL_JUDGE` | Judge 模型名 |
| `LLM_MODEL_KG` | KG 抽取模型名 |

workflow 中已固定 `LLM_BASE_URL`、`LLM_BASE_URL_JUDGE`、`LLM_BASE_URL_KG` 与计价参数（USD / 1K tokens）；若切换模型供应商，需要同步调整 workflow 环境变量。

### 本地运行（后端）

```powershell
python -m pip install -r requirements.txt
# 复制 .env.example 为 .env，并填写上面的必需变量
python scripts/rebuild_index.py
python scripts/build_kg.py
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

说明：

- `scripts/rebuild_index.py` 会删除旧索引，基于 `data/` 下文档重建 Chroma 与 BM25 索引；首次运行会下载约 460MB 的嵌入模型并计算嵌入，耗时较长。脚本默认使用 `HF_ENDPOINT=https://hf-mirror.com`，并把模型缓存到 `.hf_cache`。
- `scripts/build_kg.py` 需要配置 KG 抽取模型与密钥，支持 `--dry-run` 预估 chunk 数量与缓存命中数；重复构建按 chunk 级缓存复用，不会重复调用 LLM。仅使用 `hybrid` 策略时可跳过该步骤，但 `graph` / `graph_hybrid` 请求需要先构建知识图谱。

### 前端

```powershell
cd frontend
npm ci
npm run dev
```

访问 `http://localhost:5173`；Vite 将 `/api` 代理到 `http://localhost:8000`。

### 本地评测

```powershell
python -m eval.eval_runner --limit 40 --repeats 3
python -m eval.make_charts
```

完整评测会调用外部 LLM 并产生费用；中断后可用 `--resume` 继续（仅保留 `status=ok` 的行并重跑缺失/失败项），离线冒烟可用 `--mock`。

## 架构

```mermaid
flowchart LR
 A([START])-->C[cache_lookup]
 C-->|未命中|P[planner]
 C-->|命中|Z([END])
 P-->|strategy=web|W[web_search via MCP]
 P-->|strategy=hybrid 或 graph|R[retriever]
 V[Chroma 向量]-->F[RRF 融合]
 B[BM25 + jieba]-->F
 G[GraphRetriever 证据]-->F
 F-->R
 W-->T[writer]
 R-->T
 T-->K[critic + 确定性引用校验]
 K-->|有效|CW[cache_write]
 K-->|无效且 retry_count < 3|T
 K-->|预算超限或 retry_count >= 3|FB[fallback]
 FB-->CW
 CW-->Z
```

节点职责：

- **Planner**：判断检索策略。显式传入 `retrieval_mode` 的评测/API 路径不会自动路由到 web；`auto` 模式下才根据实时/关系关键词选择 `web`、`graph` 或 `hybrid`，并写入 `planner_reasoning`。
- **Retriever**：Chroma 本地持久化检索（`sentence-transformers` 的 `paraphrase-multilingual-MiniLM-L12-v2`）与 BM25（`jieba` 分词）双路召回，使用确定性 RRF（`score = Σ 1 / (k + rank)`，`k = 60`）融合；切块常量为 `CHUNK_SIZE = 512`、`CHUNK_OVERLAP = 64`，`chunk_id` 由来源名、序号与内容哈希生成。
- **WebSearch**：通过 MCP stdio 调用本地 FastMCP 服务，工具调用超时为 10 秒；超时或失败会降级为空结果并记录状态到 `node_traces`，返回片段截断到 500 字符以内。
- **Writer**：按文档顺序确定性截断上下文（上限 4000 字符），并在 prompt 中给出真实 `chunk_id` 示例，要求输出 `[[chunk_id]]` 标记；重试时注入 Critic 反馈。
- **Critic**：纯确定性校验每条引用是否存在于当前检索文档集合中，不使用 LLM；通过 `citations_valid`、`retry_count` 等状态字段配合条件边路由，不用异常控制流程。
- **Cache**：SQLite 查询缓存，键包含归一化 question 与检索配置指纹；仅缓存 `citations_valid=True` 的结果，缓存命中不覆盖本次 `request_id`。
- **Fallback**：重试超限或 token 预算耗尽时返回保守兜底答案 `无可靠引用，答案为模型常识，仅供参考`，且不写入缓存。

### 状态流转

| 字段 | 含义 | 路由效果 |
|---|---|---|
| `use_web_search` / `retrieval_strategy` | Planner 的策略判断 | 选择 `web_search`、`retriever`（hybrid）或图谱融合路径 |
| `citations_valid` | 确定性引用校验结果 | 通过后走 `cache_write` 结束；否则回到 Writer 重试 |
| `retry_count` | 无效草稿次数 | 达到 3 次后进入 `fallback` |
| `token_used` | 累计模型 token | 预算耗尽时进入 `fallback` |
| `node_traces` | 每节点输入/输出摘要、耗时、token | 用于结构化日志与评测 trace 回溯 |

### GraphRAG

- **离线构图**：`scripts/build_kg.py` 用 LLM 从 chunk 抽取 `Triple(subject, predicate, object, source_chunk_id)`，按 `chunk_id` 哈希做本地缓存；当前 `data/graph_triples.json` 包含 574 条三元组、706 个实体（来自 29 个索引 chunk）。
- **图检索**：`GraphRetriever` 使用纯确定性词汇实体链接与 1–2 跳扩展，禁止在检索路径调用 LLM；每条证据都携带 `source_chunk_id`，未知 chunk 会直接抛出 `GraphRetrievalError`。
- **图融合**：`fuse_graph_and_vector` 复用同一套 RRF 实现，对图谱证据与 hybrid 证据重排后取 top-5。
- 图谱可视化：`docs/assets/kg.png` 为按节点度数截取的 top-60 子图（由 `scripts/render_graph.py` 生成）。

![Knowledge graph](docs/assets/kg.png)

### API

| 方法 | 路径 | 请求模型 | 响应模型 | 说明 |
|---|---|---|---|---|
| POST | `/research` | `ResearchRequest` | `ResearchResponse` | SSE 流，逐字符输出 token 事件，最后发送 `complete` 终止事件 |

请求体：`{"question": "...", "strategy": "hybrid"}`。`question` 必填；`strategy` 可选 `hybrid`、`graph`、`graph_hybrid`、`web`，默认 `hybrid`。

- 参数错误返回 HTTP 400，`detail` 为 `请求参数错误`。
- 引用校验失败返回 HTTP 422，`detail` 为 `草稿引用校验失败，已阻断`。
- 本地索引缺失返回 HTTP 400，`detail` 为 `本地索引未构建，请先运行 scripts/rebuild_index.py`。
- 未配置模型环境变量返回 HTTP 400，`detail` 为 `缺少模型配置环境变量：...`。
- `graph` / `graph_hybrid` 在图谱未构建时返回 HTTP 400，`detail` 为 `KG 未构建，请先运行 scripts/build_kg.py`。
- 终止 `complete` 事件返回 `request_id`、`answer`、`citations`、`documents`、`token_used`；`documents` 为本次检索 chunk 记录，供前端证据面板展示。

## 评测与消融实验（Evaluation / Ablation）

### 评测设置

- **数据规模**：40 题 × 5 baselines × 3 repeats = 600 次运行（`eval/golden_qa.json`）。
- **完整性**：600 行 `status=ok`，0 行失败；600 个 `request_id` 唯一；0 个兜底答案；总 token 2,698,364（约 2.70M），总成本 $1.0656（约 $1.07）。
- **评分方式**：单 LLM Judge，Faithfulness / Relevance / Citation Precision 均为 1–5 分带档位锚点 rubric，每题 3 次重复取均值；Citation Recall 由确定性代码按主题级 expected chunk 集合计算，并用路径无关的 chunk key 保证跨环境一致。
- **异构模型**：评测 workflow 中 Writer 与 Judge 使用不同模型服务（DeepSeek / DashScope，具体模型由 Secrets 注入），避免同模型自评偏差。
- **版本说明**：本次评测为**带档位锚点 rubric 版本**，与历史分数不可直接比较。

### 均值结果

| Baseline | Faithfulness | Relevance | Citation Precision | Citation Recall | Latency (ms) | Cost / query |
|---|---:|---:|---:|---:|---:|---:|
| `zero_retrieval` | 3.708 | 4.942 | 1.000 | 0.000 | 3640 | $0.0008 |
| `vector` | 4.842 | 4.983 | **3.708** | 0.583 | 1987 | $0.0020 |
| `bm25` | 4.875 | 4.942 | 3.600 | 0.646 | 2003 | $0.0020 |
| `hybrid` | **4.892** | **5.000** | 3.650 | **0.654** | **1908** | $0.0020 |
| `graph_hybrid` | 4.825 | 4.975 | **3.708** | 0.558 | 1986 | $0.0020 |

Latency 为单次问答链路耗时的均值（不含 Judge 调用）；Cost / query 按 writer 与 judge 的输入/输出 token 计价。

![基线雷达图](docs/assets/baseline_radar.png)

### 主要结论

1. **`hybrid` 整体最优**：Faithfulness 4.892、Citation Recall 0.654 均为最高；120 次运行全部产生引用（零引用次数 hybrid 0，对比 vector 9、bm25 6、graph_hybrid 9）。Relevance 达到 5.000，但存在明显天花板（120 行全为 5 分），因此不作为主要论据。
2. **GraphRAG 已接入，但本数据集上未观察到增益，召回反而下降**：
   - Citation Recall：`graph_hybrid` 0.558 vs `hybrid` 0.654；按题目配对比较为 0 胜 / 32 平 / 8 负，均值差 −0.096。
   - Faithfulness：4.825 vs 4.892；配对比较 4 胜 / 29 平 / 7 负，均值差 −0.067。
   - Citation Precision：3.708 vs 3.650，均值差 +0.058，属于噪声级。
   - 可解释原因：`fuse_graph_and_vector` 使用 RRF 重排后取 top-5，图扩展引入的跨主题 chunk 会挤占原始主题证据，导致主题级召回被稀释。这是可解释的负结论，不是 bug；平均引用数为 2.19（graph_hybrid）对 2.53（hybrid）。
3. **检索路线存在“引对”与“引全”的取舍**：`vector` 与 `graph_hybrid` 并列 Citation Precision 最高（3.708），但 `vector` 的 Citation Recall 最低（0.583），说明向量检索偏“引对”；BM25 / hybrid 的召回更高（0.646 / 0.654），偏“引全”，体现 RRF 融合的价值。
4. **`zero_retrieval` 符合 rubric 锚点规则**：其 Citation Precision 120 行全为 1.000，对应“无引用必须为 1”的锚点要求；Faithfulness 3.708，与全链路 `hybrid` 的 4.892 相差约 1.18。

### 延迟与成本

检索组平均延迟约 1.91–2.00s，`zero_retrieval` 约 3.64s；检索组单查询成本约 $0.0020，`zero_retrieval` 约 $0.0008，600 次运行总计约 $1.07。成本与延迟分布见下图，完整逐条记录见 [eval_report.csv](eval_report.csv)（含 `request_id`、`trace`、`cited_chunk_ids` 等可审计字段）。

![Cost vs latency](docs/assets/cost_latency_scatter.png)

## Docker

### 构建与运行

```powershell
docker build -t graph-rag-eval:stage6 .
docker run -d --name graph-rag-stage6 -p 8000:8000 --env-file .env graph-rag-eval:stage6
```

- 镜像为 `python:3.11-slim` 多阶段构建（builder 安装依赖，runner 仅保留运行产物），创建 UID 1000 的非 root 用户 `appuser`，暴露 8000 端口，使用 `uvicorn src.api:app --host 0.0.0.0 --port 8000` 启动。
- `.dockerignore` 排除了宿主机的 `chroma_db/`、`kg_cache/`、`data/kg_store.pkl`、`data/graph_triples.json`，这些本地产物不会被打包进镜像。
- 当前 Dockerfile 会在构建期复制 `src/`、`data/`、`scripts/` 与宿主 `.hf_cache/`，并执行 `python scripts/rebuild_index.py` 在镜像内生成 `/app/chroma_db`（使用 `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` 离线复用缓存），因此默认镜像启动后即可直接用 `hybrid` 检索。镜像本身不包含宿主 `chroma_db`；如果重建被跳过、索引缺失或数据变更，请在首次真实检索前执行：

```powershell
docker exec -it graph-rag-stage6 python scripts/rebuild_index.py
```

- **嵌入模型下载**：本地首次执行 `scripts/rebuild_index.py` 会下载约 460MB 的嵌入模型并计算嵌入，耗时较长；脚本已默认使用 `HF_ENDPOINT=https://hf-mirror.com`，网络环境不同也可显式设置为其他镜像源。容器镜像复用构建时复制进来的 `.hf_cache`，运行时无需重新下载。
- **知识图谱**：镜像未打包 KG 文件（`data/kg_store.pkl`、`data/graph_triples.json` 被 `.dockerignore` 排除）。默认 `hybrid` 策略可直接使用；如需 `graph` / `graph_hybrid`，需在容器内构建 KG（镜像需在 `--env-file` 中提供 KG 模型与密钥）：

```powershell
docker exec -it graph-rag-stage6 python scripts/build_kg.py
```

- `.env` 用于 `--env-file` 时必须保持 `KEY=VALUE` 格式，等号两侧不要有空格，值不要加引号。

### 验收与验证

服务启动后访问 `http://localhost:8000/docs` 验证 OpenAPI 文档。真实请求示例（`/research`，请求体字段为 `question`，可选 `strategy`）：

```bash
curl -N -X POST http://localhost:8000/research \
  -H "Content-Type: application/json" \
  -d '{"question":"向量检索和 BM25 关键词检索各自擅长什么？","strategy":"hybrid"}'
```

响应为 SSE 流：逐字符的 `data: {"type":"token","content":"..."}` 事件，最后是 `data: {"type":"complete","request_id":"...","answer":"...","citations":[...],"documents":[...],"token_used":...}`。

当前状态：多阶段镜像构建、容器启动、`/docs` 访问与容器内 `/research` SSE 请求均已在本地 Docker Desktop（镜像 `graph-rag-eval:stage6`，容器 `graph-rag-stage6`）验证通过。

## 可复现性（Reproducibility）

```powershell
# 1. 重建本地索引与知识图谱
python scripts/rebuild_index.py
python scripts/build_kg.py

# 2. 跑完整 600 次评测并重新生成图表
python -m eval.eval_runner --limit 40 --repeats 3
python -m eval.make_charts
```

- `eval/eval_runner.py` 采用逐行增量写入并立即 flush；单条失败只记录 `status=failed` 与 `error`，不中断整轮评测；`--resume` 会清理失败行并跳过已完成组合，避免重复记录。
- `eval/judge.py` 使用固定档位锚点 rubric，解析支持代码围栏、JSON 子串与中文评语中的分数提取，失败最多重试 3 次并注入错误提示。
- `scripts/fill_expected_citations.py` 用纯确定性主题级映射填充 `expected_citations`；`scripts/check_coverage.py` 按 0.12 阈值检查语料覆盖，最近报告见 [eval/coverage_report.md](eval/coverage_report.md)（40/40 通过）。
- 评测运行会真实调用外部 LLM 并计费，完整跑批前请先估算 token 与费用预算；评测路径禁用查询缓存（`cache_hit=false`），保证各 baseline 独立可比。
- CI：`.github/workflows/ci.yml` 执行 Ruff、`mypy --strict src tests eval scripts`、离线 pytest、Gitleaks 与前端构建；`.github/workflows/eval.yml` 仅在 `workflow_dispatch` 或 nightly 触发，缓存 `kg_cache/` 与 `.hf_cache/`，为构图和评测设置超时，并在失败或超时时仍上传 `eval_report.csv`，不阻断合并。

## 工程治理

[`AGENTS.md`](AGENTS.md) 是项目宪法，定义检索、引用校验、评测、安全、图谱、MCP 与部署约定。所有业务数据结构使用 Pydantic v2；核心检索/引用逻辑为确定性代码并有离线 pytest 覆盖。

## 仓库结构

```text
src/                  Agent 图、检索、图谱、API、模型、缓存、MCP 与日志
eval/                 golden set、judge、评测运行器、图表生成与覆盖率报告
scripts/              索引重建、知识图谱构建/渲染、覆盖率检查、expected citations 填充
frontend/             React 18 + TypeScript 5 + Ant Design 5 + Vite 客户端
tests/                离线 pytest 测试套件
data/synthetic/       合成语料（带溯源标记）
docs/assets/          演示 GIF、评测图表与知识图谱可视化
.github/workflows/    CI 与评测 workflow
AGENTS.md             项目宪法
Dockerfile            多阶段容器定义
eval_report.csv       评测逐条记录（可审计、含 request_id 与 trace）
```

## 局限与后续工作（Limitations / Future Work）

- **GraphRAG 仍为负结论**：当前图谱抽取精度、实体链接与融合策略在本数据集上未带来增益，甚至稀释主题级召回。后续方向：提升 KG 抽取精度与实体归一化、限制扩展半径、改进图与 hybrid 证据的融合方式（避免跨主题证据挤占原始 top-5）、按问题类型或多跳问题选择性启用，并补充多跳覆盖评测。
- **检索召回仍有提升空间**：最高 Citation Recall 为 0.654，仍有较多期望主题 chunk 未被引用；可优化切块策略、重排、查询改写或 chunk 级召回评测。
- **Relevance 指标饱和**：`hybrid` 120 次全部为 5 分，rubric 区分度不足；后续需校准 rubric 或补充更难/更具区分度的评测题与成对评测。
- **Judge 偏差**：单 LLM Judge + 3 次重复只能降低单次噪声，不能消除模型偏见；可进一步做 rubric 校准与离线一致性检查，并量化 ceiling 影响。
- **缓存可观测性**：当前评测不启用缓存；后续可记录缓存命中率并增强缓存可观测性。
- **Token 预算与成本控制**：重复评测的预算估算、超限保护与成本报表仍可加强。
- **Docker 与知识图谱打包**：当前镜像依赖宿主 `.hf_cache`（镜像体积约 10.9GB），且未打包 KG 文件；后续可优化镜像体积、提供更轻量的模型缓存方案，并支持在镜像构建阶段可选地打包图谱。

## 排障（Troubleshooting）

| 现象 | 原因与处理 |
|---|---|
| HTTP 400 `请求参数错误` | 请求体不是合法 JSON、缺少 `question` 或 `question` 为空白、`strategy` 不在允许值内 |
| HTTP 400 `本地索引未构建，请先运行 scripts/rebuild_index.py` | `chroma_db/` 或 `chroma_db/bm25_index.pkl` 不存在，先重建索引 |
| HTTP 400 `KG 未构建，请先运行 scripts/build_kg.py` | `graph` / `graph_hybrid` 策略需要 `data/kg_store.pkl` 与 `data/graph_triples.json`；容器内需额外执行构图 |
| HTTP 400 `缺少模型配置环境变量：...` | `.env` 未配置或容器启动时未通过 `--env-file` 传入 `OPENAI_API_KEY`、`LLM_MODEL_WRITER` |
| HTTP 422 `草稿引用校验失败，已阻断` | Writer 在重试上限内未产出可追溯到当前检索文档的 `[[chunk_id]]` 引用，按设计阻断 |
| 嵌入模型下载慢或失败 | `scripts/rebuild_index.py` 默认使用 `HF_ENDPOINT=https://hf-mirror.com`；可显式设置其他镜像源；首次下载约 460MB，耗时较长 |
| `docker build` 在 `COPY .hf_cache` 失败 | 仓库不包含 `.hf_cache/`；请先在本地执行 `python scripts/rebuild_index.py` 生成缓存，或在构建前准备好模型缓存目录 |
| `docker run --env-file` 报变量包含空格 | 确保 `.env` 为 `KEY=VALUE`，等号两侧无空格且值不加引号 |
| Docker 容器内 `graph` 请求返回 400 | 镜像默认未打包 KG；在容器内执行 `docker exec -it graph-rag-stage6 python scripts/build_kg.py`，并确保已提供 KG 抽取模型与密钥 |
| 评测中途中断 | 使用 `python -m eval.eval_runner --limit 40 --repeats 3 --resume` 继续，只重跑未完成或失败项 |

## 许可证

仓库当前未包含许可证文件。
