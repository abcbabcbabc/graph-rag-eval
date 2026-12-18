# Eval-Driven GraphRAG

[English](README.md) | [中文](README.zh-CN.md)

面向 AI Agent 问题的评测驱动多智能体 RAG，结合混合检索、确定性引用校验和可复现的五组基线消融，量化检索链路的价值。

## 评测结果摘要

| Baseline | Faithfulness | Relevance | Citation Precision | Citation Recall | Latency (ms) | Cost / query |
|---|---:|---:|---:|---:|---:|---:|
| `zero_retrieval` | 3.708 | 4.942 | 1.000 | 0.000 | 3640 | $0.0008 |
| `vector` | 4.842 | 4.983 | 3.708 | 0.583 | 1987 | $0.0020 |
| `bm25` | 4.875 | 4.942 | 3.600 | 0.646 | 2003 | $0.0020 |
| `hybrid` | **4.892** | **5.000** | 3.650 | **0.654** | **1908** | $0.0020 |
| `graph_hybrid` | 4.825 | 4.975 | **3.708** | 0.558 | 1986 | $0.0020 |

![基线雷达图](docs/assets/baseline_radar.png)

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

## 演示

计划使用 ScreenToGif 录制一次完整问答和引用悬停高亮。GIF 目标体积不超过 5 MB，放置路径为 `docs/assets/demo.gif`。文件尚未存在，因此暂不插入图片。

## 技术栈

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white) ![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688?style=flat-square&logo=fastapi&logoColor=white) ![LangGraph](https://img.shields.io/badge/LangGraph-orchestration-1C3C3C?style=flat-square) ![Chroma](https://img.shields.io/badge/Chroma-local-FF6F00?style=flat-square) ![sentence-transformers](https://img.shields.io/badge/sentence--transformers-local-4B8BBE?style=flat-square) ![React](https://img.shields.io/badge/React-18-61DAFB?style=flat-square) ![TypeScript](https://img.shields.io/badge/TypeScript-5-3178C6?style=flat-square) ![Vite](https://img.shields.io/badge/Vite-frontend-646CFF?style=flat-square) ![pytest](https://img.shields.io/badge/pytest-tests-0A9EDC?style=flat-square)

## 结果解读

本轮包含 40 个问题、5 组基线和 3 次重复，共 600 条成功记录。总用量为 2.70M tokens，成本为 $1.07。`zero_retrieval` 的 Faithfulness 为 3.708，`hybrid` 为 4.892，差值为 +1.18。由于 rubric 对无引用回答强制赋予 Citation Precision 1.000，零检索结果同时反映检索链路与答案生成能力。

`hybrid` 在 Faithfulness、Relevance 和 Citation Recall 上最强，延迟最低，也是唯一没有零召回运行的检索组。次数为 vector 9、BM25 6、hybrid 0、graph_hybrid 9。Vector 的 Citation Precision / Recall 为 3.708 / 0.583。BM25 为 3.600 / 0.646。RRF 融合后为 3.650 / 0.654。

GraphRAG 在本数据集上是负结果。按题目配对比较 `graph_hybrid` 与 `hybrid`，Citation Recall 为 0 胜、32 平、8 负，均值差 −0.096。Faithfulness 为 4 胜、29 平、7 负，均值差 −0.067。Citation Precision 为 14 胜、16 平、10 负，均值差 +0.058，处于噪声范围内。平均引用数为 2.19 对 2.53。图扩展一到两跳后把邻主题 chunk 带入 top-5，RRF 可能挤掉混合检索本来会引用的证据。我们不声称本数据集存在 GraphRAG recall 提升。

Relevance 已饱和。`hybrid` 的 120 次运行全部为 5.000，因此不把它作为论据。本轮使用当前 1–5 档位锚定 rubric，不能直接与早期报告比较。

成本与延迟图见 [cost_latency_scatter.png](docs/assets/cost_latency_scatter.png)，完整记录见 [eval_report.csv](eval_report.csv)。

## 状态流转

`use_web_search` 选择实时搜索或本地检索。`citations_valid` 记录确定性引用校验结果。`retry_count` 将无效草稿回送 Writer，达到上限后进入 fallback。`token_used` 与模型预算比较。路由使用条件边和状态标志，不用异常控制流程。

| 字段 | 含义 | 路由效果 |
|---|---|---|
| `use_web_search` | Planner 的实时搜索判断 | 选择 `web_search` 或本地检索 |
| `citations_valid` | 引用校验结果 | 通过 `cache_write` 结束或回到 Writer |
| `retry_count` | 无效草稿次数 | 达到 3 次后进入 `fallback` |
| `token_used` | 累计模型 token | 预算耗尽时进入 `fallback` |

## API

| 方法 | 路径 | 请求模型 | 响应模型 | 说明 |
|---|---|---|---|---|
| POST | `/research` | `ResearchRequest` | `ResearchResponse` | SSE 流，包含 token 事件和终止响应 |

请求体为 `{"question": "...", "strategy": "hybrid"}`。`strategy` 可选 `hybrid`、`graph`、`graph_hybrid`、`web`，默认 `hybrid`。

参数错误返回 HTTP 400，`detail` 为 `请求参数错误`。引用校验失败返回 HTTP 422，`detail` 为 `草稿引用校验失败，已阻断`。当 `strategy` 为 `graph` 或 `graph_hybrid` 而知识图谱尚未构建时，返回 HTTP 400，`detail` 为 `KG 未构建，请先运行 scripts/build_kg.py`，因此快速开始中包含 `scripts/build_kg.py` 这一步。

终止 `complete` 事件还会返回 `documents`，即本次检索得到的 chunk 记录，供证据面板展示，同时返回 `answer`、`citations` 和 `token_used`。

## 快速开始

### 后端

使用 Python 3.11 或更高版本。复制 `.env.example` 为 `.env`，填入自己环境所需的变量。

```powershell
python -m pip install -r requirements.txt
python scripts/rebuild_index.py
python scripts/build_kg.py
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

### 前端

```powershell
cd frontend
npm ci
npm run dev
```

Vite 将 `/api` 请求代理到 8000 端口的后端。

### 评测

```powershell
python -m eval.eval_runner --limit 40 --repeats 3
python -m eval.make_charts
```

## 仓库结构

```text
src/                  Agent、检索、图谱、API、模型与缓存
eval/                 golden set、judge、runner 与图表生成
scripts/              索引和知识图谱构建工具
frontend/             React 18 + TypeScript 5 + Vite 客户端
tests/                离线 pytest 测试
docs/assets/          评测图表和未来演示素材
AGENTS.md             项目宪法
Dockerfile            多阶段容器定义
eval_report.csv       评测记录
```

## 工程治理

[`AGENTS.md`](AGENTS.md) 是项目宪法，定义检索、引用、评测、安全和部署约定。CI 执行 Ruff、`mypy --strict`、离线 pytest、Gitleaks 和前端构建。评测 workflow 通过 `workflow_dispatch` 或 nightly 触发，上传报告但不阻断合并。

## 后续工作

- GraphRAG 已接入但当前为负结论。后续提升 KG 抽取精度，限制一到两跳扩展半径，并按问题类型选择性启用。
- 已提供多阶段 Dockerfile。镜像构建和容器内 `/research` 仍需在本地或 CI 验证。
- 记录缓存命中率并增强缓存可观测性。
- 加强重复评测的 token 预算和成本控制。
- 校准单 judge rubric，并通过额外离线检查量化 judge ceiling 影响。

## 许可证

仓库当前未包含许可证文件。
