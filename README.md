# Eval-Driven GraphRAG

[English](README.md) | [中文](README.zh-CN.md)

An eval-driven multi-agent RAG / GraphRAG question-answering and evaluation system for AI-agent research questions, combining local hybrid retrieval (Chroma vectors + BM25 + RRF), deterministic citation validation, MCP live web search, and a reproducible five-baseline ablation.

## Overview

- **Core flow**: `Planner → Retriever / WebSearch → Writer → Critic`. Critic first runs deterministic citation validation without an LLM; failed drafts route back to Writer via state flags and conditional edges (up to 3 retries), and exhausted retries or token budget falls back to a conservative answer.
- **Retrieval**: local persistent Chroma vector store (sentence-transformers multilingual model) + BM25 with jieba Chinese tokenization + deterministic RRF fusion, plus a knowledge-graph retriever with 1–2 hop entity expansion.
- **Evaluation baselines**: `zero_retrieval`, `vector`, `bm25`, `hybrid`, and `graph_hybrid` are evaluated together on a fixed golden set, fixed rubric, and repeated runs.
- **Engineering constraints**: business data uses Pydantic v2 models; citation validation and RRF are pure deterministic code; secrets come only from environment variables; key decisions are recorded in structured traces.

Stack:

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white) ![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688?style=flat-square&logo=fastapi&logoColor=white) ![LangGraph](https://img.shields.io/badge/LangGraph-orchestration-1C3C3C?style=flat-square) ![Chroma](https://img.shields.io/badge/Chroma-local-FF6F00?style=flat-square) ![sentence-transformers](https://img.shields.io/badge/sentence--transformers-local-4B8BBE?style=flat-square) ![React](https://img.shields.io/badge/React-18-61DAFB?style=flat-square) ![TypeScript](https://img.shields.io/badge/TypeScript-5-3178C6?style=flat-square) ![Vite](https://img.shields.io/badge/Vite-frontend-646CFF?style=flat-square) ![pytest](https://img.shields.io/badge/pytest-tests-0A9EDC?style=flat-square)

### Baselines

| Baseline | Retrieval | Description |
|---|---|---|
| `zero_retrieval` | None | Writer answers from model knowledge only, with no evidence or citations; control group |
| `vector` | Chroma vector search | Semantic retrieval with the local embedding model only |
| `bm25` | BM25 + jieba | Keyword retrieval only, scoring jieba-tokenized text with BM25 |
| `hybrid` | Vector + BM25 + RRF | Dual retrieval fused with RRF; the default retrieval path |
| `graph_hybrid` | Graph expansion + hybrid | 1–2 hop graph evidence fused with hybrid evidence via RRF, top-5 |

> Baselines are dispatched by `eval/eval_runner.py`. The HTTP API exposes only `hybrid`, `graph`, `graph_hybrid`, and `web` as `strategy` values; do not confuse the two lists.

## Demo

![Demo](docs/assets/demo.gif)

The demo shows: ask a question → typewriter-style streaming output → hover over a citation to view the original chunk text. The frontend renders `[[chunk_id]]` markers as numbered citation chips; hovering shows the source file and chunk snippet, and the evidence panel lists retrieved chunks ordered by citation number.

## Quick Start

### Requirements

- Python 3.11+
- Node.js 20+ (frontend, matching CI)
- Docker (optional, for containerized runs)

### Environment variables

Copy `.env.example` to `.env` and fill in real values. **Never commit `.env`**; CI includes a Gitleaks secret scan.

| Variable | Purpose | Required |
|---|---|---|
| `OPENAI_API_KEY` | Writer model key; fallback key for Judge / KG when no dedicated key is set | Backend and eval |
| `LLM_BASE_URL` | OpenAI-compatible endpoint for Writer (DeepSeek in the example) | Backend and eval |
| `LLM_MODEL_WRITER` | Writer model name | Backend and eval |
| `TOKEN_BUDGET_PER_QUERY` | Per-query input token budget, default `8000` | Optional |
| `TAVILY_API_KEY` | MCP `web_search` tool key for `strategy=web` | Required for web strategy |
| `LLM_MODEL_JUDGE` | Judge model name | Eval |
| `LLM_API_KEY_JUDGE` / `DASHSCOPE_API_KEY` | Judge key (falls back to `OPENAI_API_KEY`) | One eval key required |
| `LLM_BASE_URL_JUDGE` / `DASHSCOPE_BASE_URL` | Judge endpoint; falls back to `LLM_BASE_URL` | Recommended for eval |
| `WRITER_INPUT_PRICE_PER_1K` / `WRITER_OUTPUT_PRICE_PER_1K` | Writer pricing (USD / 1K tokens) | Eval cost accounting |
| `JUDGE_INPUT_PRICE_PER_1K` / `JUDGE_OUTPUT_PRICE_PER_1K` | Judge pricing (USD / 1K tokens) | Eval cost accounting |
| `LLM_MODEL_KG` | Knowledge-graph extraction model name | Required to build KG |
| `LLM_API_KEY_KG` / `DASHSCOPE_API_KEY` / `OPENAI_API_KEY` | KG extraction key (priority fallback) | One KG key required |
| `LLM_BASE_URL_KG` / `DASHSCOPE_BASE_URL` / `LLM_BASE_URL` | KG extraction endpoint | Optional |
| `KG_EXTRACTION_PROMPT` | Custom KG extraction prompt | Optional |
| `HF_ENDPOINT` | Embedding model download source; `scripts/rebuild_index.py` defaults to `https://hf-mirror.com` | Optional |
| `HF_HOME` | Embedding cache directory; the script defaults to project-local `.hf_cache` | Optional |

`.env.example` also contains `LLM_MODEL_CRITIC` and `LANGSMITH_*` placeholders; the current deterministic Critic and local JSON logging do not read them, and they are kept for future extension.

### GitHub Secrets (evaluation workflow)

`.github/workflows/eval.yml` expects these repository secrets (Settings → Secrets and variables → Actions):

| Secret | Purpose |
|---|---|
| `OPENAI_API_KEY` | Writer (and KG fallback) key |
| `DASHSCOPE_API_KEY` | Judge key |
| `LLM_API_KEY_KG` | KG extraction key |
| `TAVILY_API_KEY` | Live web-search tool key |
| `LLM_MODEL_WRITER` | Writer model name |
| `LLM_MODEL_JUDGE` | Judge model name |
| `LLM_MODEL_KG` | KG extraction model name |

The workflow fixes `LLM_BASE_URL`, `LLM_BASE_URL_JUDGE`, `LLM_BASE_URL_KG`, and pricing parameters (USD / 1K tokens); switching model providers requires updating those workflow environment variables.

### Local backend

```powershell
python -m pip install -r requirements.txt
# Copy .env.example to .env and fill in the required variables above
python scripts/rebuild_index.py
python scripts/build_kg.py
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

Notes:

- `scripts/rebuild_index.py` deletes stale indexes and rebuilds Chroma and BM25 from `data/`. The first run downloads the ~460MB embedding model and computes embeddings, so it takes a while. The script sets `HF_ENDPOINT=https://hf-mirror.com` by default and caches the model under `.hf_cache`.
- `scripts/build_kg.py` requires the KG extraction model and key and supports `--dry-run` to report chunk count and cache hits without calling an LLM. Repeated builds reuse the per-chunk cache. It can be skipped for `hybrid` only, but `graph` / `graph_hybrid` requests need the knowledge graph first.

### Frontend

```powershell
cd frontend
npm ci
npm run dev
```

Open `http://localhost:5173`; Vite proxies `/api` to `http://localhost:8000`.

### Local evaluation

```powershell
python -m eval.eval_runner --limit 40 --repeats 3
python -m eval.make_charts
```

A full evaluation calls external LLMs and incurs cost. After an interruption, use `--resume` (keeps only `status=ok` rows and reruns missing/failed items); use `--mock` for an offline smoke test.

## Architecture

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

Node responsibilities:

- **Planner**: selects the retrieval strategy. Evaluation/API paths with an explicit `retrieval_mode` do not auto-route to web; only `auto` mode selects `web`, `graph`, or `hybrid` from live/relationship keywords and writes `planner_reasoning`.
- **Retriever**: Chroma local persistent retrieval (`sentence-transformers` `paraphrase-multilingual-MiniLM-L12-v2`) and BM25 (`jieba` tokenization), fused with deterministic RRF (`score = Σ 1 / (k + rank)`, `k = 60`). Chunking constants are `CHUNK_SIZE = 512` and `CHUNK_OVERLAP = 64`; `chunk_id` is built from the source stem, ordinal, and content hash.
- **WebSearch**: calls a local FastMCP server over MCP stdio with a 10-second tool timeout. Timeouts or failures degrade to empty results and record status in `node_traces`; returned snippets are truncated to 500 characters.
- **Writer**: deterministically truncates context in document order (4000-character cap) and includes a real `chunk_id` example in the prompt, requiring `[[chunk_id]]` markers. Retries inject Critic feedback.
- **Critic**: pure deterministic validation that every citation exists in the current retrieved document set; no LLM is used. Routing uses `citations_valid`, `retry_count`, and other state fields via conditional edges, never exceptions as control flow.
- **Cache**: SQLite query cache keyed by normalized question plus retrieval-config fingerprint; only `citations_valid=True` results are cached, and cache hits never overwrite the current `request_id`.
- **Fallback**: returns the conservative answer `无可靠引用，答案为模型常识，仅供参考` when retries or token budget are exhausted, and does not write to cache.

### State flow

| Field | Meaning | Routing effect |
|---|---|---|
| `use_web_search` / `retrieval_strategy` | Planner strategy decision | Selects `web_search`, `retriever` (hybrid), or graph fusion |
| `citations_valid` | Deterministic citation check result | Valid drafts go to `cache_write`; invalid drafts retry Writer |
| `retry_count` | Invalid draft attempts | 3 attempts route to `fallback` |
| `token_used` | Accumulated model tokens | Budget exhaustion routes to `fallback` |
| `node_traces` | Per-node input/output summaries, latency, tokens | Structured logs and eval trace reconstruction |

### GraphRAG

- **Offline graph build**: `scripts/build_kg.py` uses an LLM to extract `Triple(subject, predicate, object, source_chunk_id)` from chunks, cached locally by `chunk_id` hash. The current `data/graph_triples.json` contains 574 triples and 706 entities from 29 indexed chunks.
- **Graph retrieval**: `GraphRetriever` uses pure deterministic lexical entity linking and 1–2 hop expansion; no LLM is called on the retrieval path. Every evidence item carries a `source_chunk_id`, and unknown chunks raise `GraphRetrievalError`.
- **Graph fusion**: `fuse_graph_and_vector` reuses the same RRF implementation, reranks graph and hybrid evidence, and keeps top-5.
- Visualization: `docs/assets/kg.png` is a top-60-degree subgraph rendered by `scripts/render_graph.py`.

![Knowledge graph](docs/assets/kg.png)

### API

| Method | Path | Request model | Response model | Notes |
|---|---|---|---|---|
| POST | `/research` | `ResearchRequest` | `ResearchResponse` | SSE stream with token events and a terminal `complete` event |

Request body: `{"question": "...", "strategy": "hybrid"}`. `question` is required; `strategy` accepts `hybrid`, `graph`, `graph_hybrid`, or `web`, defaulting to `hybrid`.

- Malformed parameters return HTTP 400 with `detail` `请求参数错误`.
- Citation validation failure returns HTTP 422 with `detail` `草稿引用校验失败，已阻断`.
- Missing local index returns HTTP 400 with `detail` `本地索引未构建，请先运行 scripts/rebuild_index.py`.
- Missing model environment variables return HTTP 400 with `detail` `缺少模型配置环境变量：...`.
- `graph` / `graph_hybrid` before the knowledge graph exists returns HTTP 400 with `detail` `KG 未构建，请先运行 scripts/build_kg.py`.
- The terminal `complete` event returns `request_id`, `answer`, `citations`, `documents`, and `token_used`; `documents` holds retrieved chunk records for the frontend evidence panel.

## Evaluation / Ablation

### Setup

- **Scale**: 40 questions × 5 baselines × 3 repeats = 600 runs (`eval/golden_qa.json`).
- **Completeness**: 600 rows `status=ok`, 0 failed; 600 unique `request_id` values; 0 fallback answers; 2,698,364 total tokens (~2.70M) and $1.0656 total cost (~$1.07).
- **Scoring**: single LLM judge with an anchored 1–5 rubric for Faithfulness, Relevance, and Citation Precision, averaged over 3 repeats per question. Citation Recall is computed deterministically against topic-level expected chunks using path-independent chunk keys for cross-environment consistency.
- **Heterogeneous models**: Writer and Judge use different model services in the evaluation workflow (DeepSeek / DashScope; exact model names injected via secrets) to reduce same-model self-evaluation bias.
- **Version note**: this evaluation uses the **anchored-rubric version**. Scores are not directly comparable with earlier reports.

### Mean results

| Baseline | Faithfulness | Relevance | Citation Precision | Citation Recall | Latency (ms) | Cost / query |
|---|---:|---:|---:|---:|---:|---:|
| `zero_retrieval` | 3.708 | 4.942 | 1.000 | 0.000 | 3640 | $0.0008 |
| `vector` | 4.842 | 4.983 | **3.708** | 0.583 | 1987 | $0.0020 |
| `bm25` | 4.875 | 4.942 | 3.600 | 0.646 | 2003 | $0.0020 |
| `hybrid` | **4.892** | **5.000** | 3.650 | **0.654** | **1908** | $0.0020 |
| `graph_hybrid` | 4.825 | 4.975 | **3.708** | 0.558 | 1986 | $0.0020 |

Latency is the mean end-to-end answering-path time (excluding the Judge call); Cost / query uses writer and judge input/output token pricing.

![Baseline radar](docs/assets/baseline_radar.png)

### Key findings

1. **`hybrid` is best overall**: highest Faithfulness (4.892) and Citation Recall (0.654); all 120 runs produced citations (zero-citation runs: hybrid 0, vector 9, bm25 6, graph_hybrid 9). Relevance reaches 5.000 but is saturated (all 120 rows score 5), so it is not used as the main argument.
2. **GraphRAG is integrated but shows no gain on this dataset; recall actually drops**:
   - Citation Recall: `graph_hybrid` 0.558 vs `hybrid` 0.654; paired by question: 0 wins / 32 ties / 8 losses, mean Δ −0.096.
   - Faithfulness: 4.825 vs 4.892; paired 4 wins / 29 ties / 7 losses, mean Δ −0.067.
   - Citation Precision: 3.708 vs 3.650, mean Δ +0.058, within noise.
   - Explanation: `fuse_graph_and_vector` reranks with RRF and takes top-5; cross-topic chunks introduced by graph expansion can displace original topic evidence and dilute topic-level recall. This is an explainable negative result, not a bug; average citations are 2.19 (graph_hybrid) vs 2.53 (hybrid).
3. **Retrieval trade-off between precision and coverage**: `vector` ties `graph_hybrid` for the highest Citation Precision (3.708) but has the lowest Citation Recall (0.583), showing vector retrieval favors "citing right"; BM25 / hybrid have higher recall (0.646 / 0.654), favoring "citing more", which demonstrates the value of RRF fusion.
4. **`zero_retrieval` follows the rubric anchor**: its Citation Precision is 1.000 on all 120 rows, matching the "no citations must score 1" anchor; its Faithfulness is 3.708, about 1.18 below full-chain `hybrid` at 4.892.

### Latency and cost

Retrieval groups average about 1.91–2.00s, while `zero_retrieval` averages about 3.64s. Cost per query is about $0.0020 for retrieval groups and $0.0008 for `zero_retrieval`, totaling about $1.07 across 600 runs. See the cost-latency chart below and [eval_report.csv](eval_report.csv) for full per-run records (including `request_id`, `trace`, and `cited_chunk_ids` for auditability).

![Cost vs latency](docs/assets/cost_latency_scatter.png)

## Docker

### Build and run

```powershell
docker build -t graph-rag-eval:stage6 .
docker run -d --name graph-rag-stage6 -p 8000:8000 --env-file .env graph-rag-eval:stage6
```

- The image uses a `python:3.11-slim` multi-stage build (builder installs dependencies; runner keeps runtime artifacts only), creates non-root `appuser` with UID 1000, exposes port 8000, and starts with `uvicorn src.api:app --host 0.0.0.0 --port 8000`.
- `.dockerignore` excludes host `chroma_db/`, `kg_cache/`, `data/kg_store.pkl`, and `data/graph_triples.json`, so these local artifacts are not copied into the image.
- The current Dockerfile copies `src/`, `data/`, `scripts/`, and the host `.hf_cache/` during build, and runs `python scripts/rebuild_index.py` inside the image to generate `/app/chroma_db` (`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` reusing the copied cache), so the default image can serve `hybrid` retrieval immediately after startup. The host `chroma_db/` itself is not packaged; if the build step is skipped, the index is missing, or data changes, run the following inside the container before the first real retrieval:

```powershell
docker exec -it graph-rag-stage6 python scripts/rebuild_index.py
```

- **Embedding model download**: the first local run of `scripts/rebuild_index.py` downloads the ~460MB embedding model and computes embeddings, which is slow. The script defaults to `HF_ENDPOINT=https://hf-mirror.com`; set another mirror explicitly if needed. The image reuses the `.hf_cache` copied at build time and needs no runtime download.
- **Knowledge graph**: the image does not package KG files (`data/kg_store.pkl` and `data/graph_triples.json` are excluded by `.dockerignore`). The default `hybrid` strategy works directly; for `graph` / `graph_hybrid`, build the KG inside the container (the container needs KG model and key via `--env-file`):

```powershell
docker exec -it graph-rag-stage6 python scripts/build_kg.py
```

- When used with `--env-file`, `.env` must use `KEY=VALUE` with no spaces around `=` and no quotes around values.

### Verification

After startup, open `http://localhost:8000/docs` to verify the OpenAPI docs. A real `/research` request example (the body field is `question`; `strategy` is optional):

```bash
curl -N -X POST http://localhost:8000/research \
  -H "Content-Type: application/json" \
  -d '{"question":"向量检索和 BM25 关键词检索各自擅长什么？","strategy":"hybrid"}'
```

The response is an SSE stream: per-character `data: {"type":"token","content":"..."}` events, followed by `data: {"type":"complete","request_id":"...","answer":"...","citations":[...],"documents":[...],"token_used":...}`.

Current status: the multi-stage image build, container startup, `/docs`, and an in-container `/research` SSE request have been verified locally on Docker Desktop (image `graph-rag-eval:stage6`, container `graph-rag-stage6`).

## Reproducibility

```powershell
# 1. Rebuild the local index and knowledge graph
python scripts/rebuild_index.py
python scripts/build_kg.py

# 2. Run the full 600-run evaluation and regenerate charts
python -m eval.eval_runner --limit 40 --repeats 3
python -m eval.make_charts
```

- `eval/eval_runner.py` appends and flushes each row incrementally; a single failure records `status=failed` and `error` without stopping the run; `--resume` drops failed rows and skips completed combinations to avoid duplicates.
- `eval/judge.py` uses the fixed anchored rubric, parses code fences, JSON substrings, and scores embedded in Chinese rationale text, and retries up to 3 times with error hints on invalid output.
- `scripts/fill_expected_citations.py` fills `expected_citations` with a pure deterministic topic-level mapping; `scripts/check_coverage.py` checks corpus coverage at a 0.12 threshold, with the latest report in [eval/coverage_report.md](eval/coverage_report.md) (40/40 passed).
- Full evaluation calls external LLMs and incurs cost; estimate token and cost budgets before running. The evaluation path disables the query cache (`cache_hit=false`) so baselines remain independent and comparable.
- CI: `.github/workflows/ci.yml` runs Ruff, `mypy --strict src tests eval scripts`, offline pytest, Gitleaks, and the frontend build; `.github/workflows/eval.yml` runs only on `workflow_dispatch` or nightly, caches `kg_cache/` and `.hf_cache/`, sets timeouts for KG build and evaluation, and uploads `eval_report.csv` even on failure or timeout without blocking merges.

## Engineering governance

[`AGENTS.md`](AGENTS.md) is the project constitution covering retrieval, citation validation, evaluation, security, knowledge graphs, MCP, and deployment conventions. All business data structures use Pydantic v2; core retrieval and citation logic is deterministic and covered by offline pytest tests.

## Repository layout

```text
src/                  agent graph, retrieval, graph, API, models, cache, MCP, logging
eval/                 golden set, judge, evaluation runner, chart generation, coverage report
scripts/              index rebuild, KG build/render, coverage check, expected-citation filling
frontend/             React 18 + TypeScript 5 + Ant Design 5 + Vite client
tests/                offline pytest suite
data/synthetic/       synthetic corpus with provenance headers
docs/assets/          demo GIF, evaluation charts, knowledge-graph visualization
.github/workflows/    CI and evaluation workflows
AGENTS.md             project constitution
Dockerfile            multi-stage container definition
eval_report.csv       per-run evaluation records (auditable, with request_id and trace)
```

## Limitations / Future Work

- **GraphRAG remains a negative result**: current KG extraction precision, entity linking, and fusion do not help on this dataset and can dilute topic-level recall. Next steps: improve KG extraction precision and entity normalization, bound expansion radius, redesign graph/hybrid evidence fusion so cross-topic evidence does not displace original top-5 evidence, enable graph selectively by question type or multi-hop need, and add multi-hop coverage evaluation.
- **Retrieval recall headroom**: the best Citation Recall is 0.654, leaving expected topic chunks uncited; improve chunking, reranking, query rewriting, or chunk-level recall evaluation.
- **Relevance saturation**: `hybrid` scores 5 on all 120 runs, so the rubric lacks discrimination; calibrate the rubric or add harder, more discriminative questions and pairwise judging.
- **Judge bias**: a single LLM judge with 3 repeats reduces single-run noise but not model bias; further rubric calibration and offline consistency checks are needed to quantify ceiling effects.
- **Cache observability**: evaluation currently disables caching; add cache hit-rate measurement and observability.
- **Token budget and cost control**: strengthen budget estimation, overrun protection, and cost reporting for repeated evaluation runs.
- **Docker packaging**: the image currently depends on host `.hf_cache` (about 10.9GB) and does not bundle KG files; optimize image size, provide a lighter model-cache strategy, and optionally bake the KG during image build.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| HTTP 400 `请求参数错误` | Invalid JSON body, missing/blank `question`, or unsupported `strategy` |
| HTTP 400 `本地索引未构建，请先运行 scripts/rebuild_index.py` | `chroma_db/` or `chroma_db/bm25_index.pkl` is missing; rebuild the index first |
| HTTP 400 `KG 未构建，请先运行 scripts/build_kg.py` | `graph` / `graph_hybrid` needs `data/kg_store.pkl` and `data/graph_triples.json`; build the KG inside the container if using Docker |
| HTTP 400 `缺少模型配置环境变量：...` | `.env` lacks `OPENAI_API_KEY` / `LLM_MODEL_WRITER`, or the container was not started with `--env-file` |
| HTTP 422 `草稿引用校验失败，已阻断` | Writer failed to produce citations traceable to current retrieved documents within the retry limit; blocked by design |
| Slow or failing embedding download | `scripts/rebuild_index.py` defaults to `HF_ENDPOINT=https://hf-mirror.com`; set another mirror if needed; first download is ~460MB and slow |
| `docker build` fails at `COPY .hf_cache` | The repo does not include `.hf_cache/`; run `python scripts/rebuild_index.py` locally first to populate the cache, or prepare the model cache directory before building |
| `docker run --env-file` reports variables containing spaces | Ensure `.env` uses `KEY=VALUE` with no spaces around `=` and no quotes around values |
| HTTP 400 for `graph` inside the container | The image does not bundle the KG by default; run `docker exec -it graph-rag-stage6 python scripts/build_kg.py` with KG model and key configured |
| Evaluation interrupted mid-run | Resume with `python -m eval.eval_runner --limit 40 --repeats 3 --resume`, which reruns only missing or failed items |

## License

No license file is currently included.
