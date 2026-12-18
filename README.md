# Eval-Driven GraphRAG

[English](README.md) | [中文](README.zh-CN.md)

Eval-driven multi-agent RAG with hybrid retrieval, deterministic citation checks, and a reproducible five-baseline ablation for AI-agent research questions.

## Evaluation at a glance

| Baseline | Faithfulness | Relevance | Citation Precision | Citation Recall | Latency (ms) | Cost / query |
|---|---:|---:|---:|---:|---:|---:|
| `zero_retrieval` | 3.708 | 4.942 | 1.000 | 0.000 | 3640 | $0.0008 |
| `vector` | 4.842 | 4.983 | 3.708 | 0.583 | 1987 | $0.0020 |
| `bm25` | 4.875 | 4.942 | 3.600 | 0.646 | 2003 | $0.0020 |
| `hybrid` | **4.892** | **5.000** | 3.650 | **0.654** | **1908** | $0.0020 |
| `graph_hybrid` | 4.825 | 4.975 | **3.708** | 0.558 | 1986 | $0.0020 |

![Baseline radar](docs/assets/baseline_radar.png)

```mermaid
flowchart LR
 A([START])-->C[cache_lookup]
 C-->|miss|P[planner]
 C-->|hit|Z([END])
 P-->|strategy=web|W[web_search via MCP]
 P-->|strategy=hybrid or graph|R[retriever]
 V[Chroma vector]-->F[RRF fusion]
 B[BM25 + jieba]-->F
 G[GraphRetriever evidence]-->F
 F-->R
 W-->T[writer]
 R-->T
 T-->K[critic + deterministic citation check]
 K-->|valid|CW[cache_write]
 K-->|invalid and retry_count < 3|T
 K-->|budget exceeded or retry_count >= 3|FB[fallback]
 FB-->CW
 CW-->Z
```

## Demo

The planned ScreenToGif recording shows one complete question and citation hover highlighting. Keep it at or below 5 MB and place it at `docs/assets/demo.gif`. The file is not present yet, so the image is intentionally omitted.

## Stack

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white) ![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688?style=flat-square&logo=fastapi&logoColor=white) ![LangGraph](https://img.shields.io/badge/LangGraph-orchestration-1C3C3C?style=flat-square) ![Chroma](https://img.shields.io/badge/Chroma-local-FF6F00?style=flat-square) ![sentence-transformers](https://img.shields.io/badge/sentence--transformers-local-4B8BBE?style=flat-square) ![React](https://img.shields.io/badge/React-18-61DAFB?style=flat-square) ![TypeScript](https://img.shields.io/badge/TypeScript-5-3178C6?style=flat-square) ![Vite](https://img.shields.io/badge/Vite-frontend-646CFF?style=flat-square) ![pytest](https://img.shields.io/badge/pytest-tests-0A9EDC?style=flat-square)

## Results and interpretation

The run contains 40 questions × 5 baselines × 3 repeats, for 600 successful rows. Total usage was 2.70M tokens and $1.07. Faithfulness rises from 3.708 with `zero_retrieval` to 4.892 with `hybrid`, a +1.18 difference. `zero_retrieval` has Citation Precision 1.000 because the rubric assigns that value when no citation is produced, so the ablation measures the retrieval chain as well as answer generation.

`hybrid` is strongest on Faithfulness, Relevance, and Citation Recall, has the lowest latency, and is the only retrieval group with zero zero-recall runs. The counts are vector 9, BM25 6, hybrid 0, and graph_hybrid 9. Vector reaches 3.708 / 0.583 for Citation Precision / Recall. BM25 reaches 3.600 / 0.646. RRF fusion reaches 3.650 / 0.654.

GraphRAG is a negative result. Paired `graph_hybrid` versus `hybrid` gives Citation Recall 0 wins, 32 ties, 8 losses with mean delta −0.096. Faithfulness gives 4 / 29 / 7 with −0.067. Citation Precision gives 14 / 16 / 10 with +0.058, within noise. Average citations are 2.19 versus 2.53. One- to two-hop graph expansion brings neighbouring-topic chunks into the top five and can displace evidence that the hybrid run would cite. We do not claim a GraphRAG recall lift on this dataset.

Relevance is saturated. `hybrid` scores 5.000 on all 120 runs, so it is not used as an argument. Scores use the current anchored 1–5 rubric and are not directly comparable with earlier reports.

See [cost_latency_scatter.png](docs/assets/cost_latency_scatter.png) and [eval_report.csv](eval_report.csv).

## State flow

`use_web_search` selects live search or local retrieval. `citations_valid` records deterministic citation validation. `retry_count` routes invalid drafts back to Writer until the limit. `token_used` is checked against the model budget. Conditional edges and state flags drive routing, without exceptions as control flow.

| Field | Meaning | Routing effect |
|---|---|---|
| `use_web_search` | Planner live-search decision | Selects `web_search` or local retrieval |
| `citations_valid` | Citation check result | Ends through `cache_write` or retries Writer |
| `retry_count` | Invalid-draft attempts | Sends 3 or more attempts to `fallback` |
| `token_used` | Accumulated model tokens | Budget exhaustion sends the run to `fallback` |

## API

| Method | Path | Request model | Response model | Notes |
|---|---|---|---|---|
| POST | `/research` | `ResearchRequest` | `ResearchResponse` | Server-sent events stream with token events and a terminal response |

The request body is `{"question": "...", "strategy": "hybrid"}`. `strategy` accepts `hybrid`, `graph`, `graph_hybrid`, or `web`, and defaults to `hybrid`.

Malformed parameters return HTTP 400 with `detail` `请求参数错误`. Citation validation failure returns HTTP 422 with `detail` `草稿引用校验失败，已阻断`. A `graph` or `graph_hybrid` request before the knowledge graph exists returns HTTP 400 with `detail` `KG 未构建，请先运行 scripts/build_kg.py`, which is why `scripts/build_kg.py` is part of the quick start.

The terminal `complete` event also returns `documents`, the retrieved chunk records used by the evidence panel, alongside `answer`, `citations`, and `token_used`.

## Quick start

### Backend

Use Python 3.11 or newer. Copy `.env.example` to `.env` and fill variables required by your environment.

```powershell
python -m pip install -r requirements.txt
python scripts/rebuild_index.py
python scripts/build_kg.py
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

### Frontend

```powershell
cd frontend
npm ci
npm run dev
```

Vite proxies `/api` to the backend at port 8000.

### Evaluation

```powershell
python -m eval.eval_runner --limit 40 --repeats 3
python -m eval.make_charts
```

## Repository layout

```text
src/                  agent, retrieval, graph, API, models, cache
eval/                 golden set, judge, runner, chart generation
scripts/              index and knowledge-graph utilities
frontend/             React 18 + TypeScript 5 + Vite client
tests/                offline pytest suite
docs/assets/          evaluation charts and future demo media
AGENTS.md             project constitution
Dockerfile            multi-stage container definition
eval_report.csv       evaluated run records
```

## Engineering governance

[`AGENTS.md`](AGENTS.md) is the project constitution for retrieval, citation, evaluation, security, and deployment conventions. CI runs Ruff, `mypy --strict`, offline pytest, Gitleaks, and the frontend build. The evaluation workflow runs on `workflow_dispatch` or nightly and uploads the report without blocking merges.

## Future work

- GraphRAG is integrated but currently produces a negative result. Improve KG extraction precision, limit expansion to one or two hops, and enable it selectively by question type.
- A multi-stage Dockerfile is provided. Image construction and `/research` inside the container still need local or CI verification.
- Measure cache hit rate and improve cache observability.
- Tighten token-budget and cost controls around repeated evaluation runs.
- Calibrate the single-judge rubric and quantify judge ceiling effects with offline checks.

## License

No license file is currently included.
