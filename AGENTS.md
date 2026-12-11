# AGENTS.md — Eval-Driven Multi-Agent RAG（项目宪法）

> 本文件是 Codex 执行任何任务前必读的最高准则。所有指令与本文件冲突时，以本文件为准。

> 改动本文件需人工 Review 并单独提交，禁止在功能 PR 中夹带修改。

---

## 1. 项目定位（Goals）

构建一个**评测驱动（Eval-Driven）的多智能体 RAG 系统**，用于回答「AI Agent」领域的问题。

核心差异化能力：**混合检索（向量 + BM25 + RRF）+ 多 Agent 编排（Planner/Retriever/Writer/Critic）+ 带引用校验的答案生成 + 量化评测流水线**。

非目标：不做对话记忆、不做多轮会话、不做用户系统、不做付费墙。

---

## 2. 技术栈（已锁定，禁止随意替换）

| 类别 | 选型 | 说明 |
|---|---|---|
| 语言 | Python 3.11+ | 所有函数必须带类型注解，`mypy --strict` 通过 |
| Agent 编排 | LangGraph | 节点 + 条件边 + 循环，禁止在节点内用 `raise` 做路由 |
| LLM 框架 | LangChain | 仅用于模型调用与工具封装 |
| 向量库 | **Chroma（本地 PersistentClient 模式）** | 见 §4.1，禁止起独立 chroma 服务容器 |
| 嵌入模型 | **sentence-transformers（本地离线）** | 默认 paraphrase-multilingual，禁止用 Chroma 默认 OpenAI 嵌入 |
| 关键词检索 | rank_bm25 + jieba | 中文分词；数据集若为英文则改用默认英文分词，需在 AGENTS.md 同步声明 |
| 实时搜索 | Tavily API（`TavilySearchResults`） | key 仅从环境变量读取 |
| 数据模型 | Pydantic v2 | 所有 state / API 请求响应 / 日志记录统一用 Pydantic，禁止裸 dict 传业务数据 |
| 接口 | FastAPI + `StreamingResponse`（SSE） | 端口 8000 |
| 测试 | pytest | 每个公共函数至少一个用例，异常路径必须覆盖 |
| 容器 | Docker（多阶段）| 非 root 用户运行，见 §9 |
| CI | GitHub Actions | 拆为 lint-test 与 eval 两个 job，见 §7 |

---

## 3. 目标目录结构

Eval-Driven-RAG/

├── AGENTS.md                 # 本文件（最高准则）

├── .env.example              # 占位符，不含真值

├── .gitignore                # 排除 .env / .venv / pycache / .pytest_cache / chroma_db / *.pyc

├── .dockerignore             # 排除 .venv / pycache / .env / .git

├── requirements.txt

├── pyproject.toml            # mypy / pytest / ruff 配置

├── src/

│   ├── models.py             # AgentState、API 请求/响应模型、日志模型

│   ├── ingest.py             # 文档读取 → 切块 → 入库 → 构建 BM25 索引

│   ├── retriever.py          # 双路召回 + 手写 RRF 融合

│   ├── deterministic_check.py# 纯代码引用校验（确定性，无 LLM）

│   ├── agent.py              # LangGraph 图：Planner/Retriever/WebSearch/Writer/Critic

│   ├── agent_loop.py         # 备用：while 循环版（LangGraph 循环边出问题时的降级实现）

│   ├── llm.py                # 模型客户端封装（含 token 计数与预算控制）

│   ├── cache.py              # 查询缓存（SQLite，按 question 哈希）

│   ├── logging_setup.py      # 结构化日志配置

│   └── api.py                # FastAPI：POST /research

├── data/                     # 原始文档（可入库，不入库则放 data_raw/）

├── chroma_db/                # Chroma 本地持久化目录（gitignored）

├── eval/

│   ├── golden_qa.json        # 40 条问答测试集

│   ├── judge.py              # LLM-as-judge

│   └── eval_runner.py        # 评测主入口，输出 eval_report.csv

├── eval_report.csv           # 评测产物（可提交，用于作品集展示）

├── tests/

│   ├── test_retriever.py

│   ├── test_deterministic_check.py

│   └── test_agent.py

├── .github/workflows/

│   ├── ci.yml                # lint + test（每次 push）

│   └── eval.yml              # 评测（手动 / nightly，不阻断合并）

└── Dockerfile

---

## 4. 硬约束（Hard Constraints）—— 违反即拒绝合入

### 4.1 Chroma 模式锁定

- **必须使用本地持久化文件模式**：`chromadb.PersistentClient(path="./chroma_db")`。

- 禁止在 `docker-compose.yml` 中起独立的 chroma server 容器，禁止 api 用 `HttpClient` 连接远端 chroma。

- 理由：单容器部署更简单，数据随镜像卷持久化，避免本地文件模式与 client/server 模式二义性。

### 4.2 嵌入模型锁定

- 必须显式指定 `sentence-transformers` 的本地多语言模型作为 embedding function。

- 禁止依赖 Chroma 的默认嵌入（会静默调用 OpenAI），首次入库前必须断言 `embedding_function` 非默认值。

### 4.3 检索融合（RRF）确定性

- RRF 公式必须为 `score = Σ 1 / (k + rank)`，`k` 默认 60。

- RRF 必须是**纯确定性函数**：相同输入（doc 列表 + rank）必须产生相同输出排序，禁止任何随机或 LLM 参与。

- 用单元测试断言两个数学性质：① 输入相同输出相同；② 融合分数随 rank 单调不增。

### 4.4 切块策略显式化

- `ingest.py` 的切块参数必须用命名常量显式声明（`CHUNK_SIZE=512`, `CHUNK_OVERLAP=64`），禁止魔法数字。

- 每个 chunk 必须生成全局唯一 `chunk_id`，并随元数据存入 Chroma 与 BM25 索引，供 citation 追溯。

### 4.5 Critic 路由禁止抛异常

- Critic 节点**不得**用 `raise` 来触发重试路由（会中断图执行）。

- 正确做法：在 `AgentState` 中设置 `citations_valid: bool` 与 `critic_feedback: str`，通过**条件边**决定回 Writer 还是结束。

- 重试上限：`retry_count == 3` 后进入兜底节点，返回保守答案（明确标注「无可靠引用，答案为模型常识，仅供参考」）。

### 4.6 引用校验：确定性优先于 LLM

- 引用校验分两层：

&#x20; 1. **`deterministic_check.py`（纯代码，无 LLM）**：逐条检查答案中每个 `chunk_id` 是否存在于本次检索到的 `documents` 列表中。不匹配 → 直接标记 invalid，**不调用 LLM**。

&#x20; 2. **Critic（LLM）**：仅在第一层通过后，做语义层面的「引用是否真正支撑该句」判断。

- 确定性校验失败的 citation 不得进入人工/LLM 审核，直接阻断。

### 4.7 Token 预算与成本控制

- 单次查询必须设置**总 Token 预算上限**（默认 8000 input tokens），`llm.py` 每次调用前检查累计用量，超限直接走兜底答案。

- 阶段 4 整轮 eval 前必须先估算总成本（40 题 × 平均调用次数 × 单价），超出预算需人工确认。

### 4.8 API 异常映射

- 引用校验失败（含确定性层）→ **422 Unprocessable Entity**，detail 固定为「草稿引用校验失败，已阻断」，禁止返回 500。

- 请求参数错误 → **400 Bad Request**。

- 所有 API 路由必须定义独立的 Pydantic 请求/响应模型，禁止直接暴露内部 `AgentState`。

### 4.9 密钥与安全

- 所有 API key（Tavily、LLM）**只能从环境变量读取**，禁止硬编码、禁止写入仓库。

- 仓库根必须有 `.env.example`（仅占位符）和 `.gitignore`（排除 `.env`）。

- CI 必须包含 secret 扫描（gitleaks 或等效工具），扫描失败阻断合并。

- 公开仓库提交前必须确认 `.env`、`chroma_db/` 未被跟踪。

### 4.10 可观测性（Trace）

- `AgentState` 必须包含：`planner_reasoning`、`critic_feedback`、`node_traces`（每节点的输入摘要/输出摘要/耗时/token 用量）。

- 每次请求必须落一条结构化日志（JSON），含 `request_id`、各节点 trace、最终状态、token 消耗、耗时。

- eval 产物中必须能通过 `request_id` 回溯到完整决策链路。

### 4.11 查询缓存

- 相同问题（归一化后哈希）命中缓存时直接返回缓存答案，跳过 LLM 调用。

- 缓存键必须包含：归一化 question + 检索配置指纹；缓存值含 answer、citations、来源标记。

---

## 5. 核心架构与状态

### 5.1 Agent 循环

`Planner → [Retriever | WebSearch] → Writer → Critic → (回 Writer | 结束)`，最大重试 3 次。

- **Planner**：判断问题是否需要实时数据 → 写 `use_web_search: bool` + `planner_reasoning: str`。

- **Retriever**：`use_web_search == False` 时调用 `retriever.py`（Chroma + BM25 + RRF）。

- **WebSearch**：`use_web_search == True` 时调用 Tavily，结果统一映射为 `documents`（含伪 `chunk_id` 与来源 URL）。

- **Writer**：基于 `documents` 生成 `answer` + `citations`（每项含 `chunk_id`、`claim`、`source`）。

- **Critic**：先跑 `deterministic_check`，再做语义校验 → 写 `citations_valid` / `critic_feedback`。

### 5.2 AgentState（Pydantic v2，关键字段）

question: str

use_web_search: bool

documents: list[Document]        # Document 含 chunk_id / text / source / score

answer: str | None

citations: list[Citation]        # Citation 含 chunk_id / claim / source

citations_valid: bool

critic_feedback: str

retry_count: int

planner_reasoning: str

node_traces: list[NodeTrace]

token_used: int

request_id: str

---

## 6. 开发阶段与每阶段 DoD（Definition of Done）

> 每个阶段完成的判定标准是**自动化的**，不是「人眼看着差不多」。

### 阶段 0：环境与宪法

- [ ] `git init`，本 AGENTS.md 就位。

- [ ] `.env.example`、`.gitignore`、`.dockerignore` 创建并校验。

- [ ] 虚拟环境 + `requirements.txt` 安装完成，`mypy --strict` 空项目通过。

- [ ] `pyproject.toml` 配置好 mypy / pytest / ruff。

### 阶段 1：数据与检索层（无 LLM）

- [ ] `ingest.py`：切块参数为命名常量，生成全局唯一 `chunk_id`，Chroma 持久化到 `./chroma_db`，BM25 索引落盘。

- [ ] `retriever.py`：双路召回 + 手写 RRF。

- [ ] `tests/test_retriever.py`：覆盖 RRF 确定性（同入同出）、单调性、空结果、两路结果无重叠等边界。

- [ ] `pytest` 全绿 → `git commit -m "feat: hybrid retrieval with RRF"`。

### 阶段 2：多 Agent 编排

- [ ] `models.py` 定义 `AgentState` 及子模型。

- [ ] `deterministic_check.py` 实现纯代码 chunk_id 校验，配套测试（含无效引用抛错的异常路径）。

- [ ] `agent.py` 用 LangGraph 搭图，**Critic 用条件边路由，不抛异常**。

- [ ] `llm.py` 含 token 计数与预算控制。

- [ ] `cache.py` 实现查询缓存。

- [ ] `logging_setup.py` + `node_traces` 全程记录。

- [ ] `tests/test_agent.py`：端到端跑通；覆盖「引用非法 → 重试 → 超限兜底」路径（用 mock LLM，离线可跑）。

- [ ] **若 LangGraph 循环边报错**：立即停止 LangGraph，先在 `agent_loop.py` 写 while 循环版跑通逻辑，再迁移回 LangGraph（禁止在报错状态下盲目乱改）。

### 阶段 3：接口层

- [ ] `src/api.py` 导出 `app = FastAPI(title="...")`。

- [ ] `POST /research` 用 `StreamingResponse` 实现 SSE 逐字输出。

- [ ] 异常映射符合 §4.8（422 / 400）。

- [ ] 独立的 Pydantic 请求/响应模型，不暴露内部 state。

- [ ] 本地启动服务并用 curl 验证 SSE 流。

### 阶段 4：评测流水线

- [ ] `eval/golden_qa.json`：40 条，**生成测试集的 LLM 与 judge 的 LLM 不得相同**（防数据泄露偏差）。

- [ ] `eval/judge.py`：**单 LLM-judge**，Rubric 对 Faithfulness / Relevance / Citation Precision 打 1-5 分；每题跑 3 次取均值降低单次噪声（成本与置信度的折中，见 §11）。

- [ ] 额外指标（必须输出）：Citation Precision、Citation Recall、Latency、单次查询 Cost、Token 消耗。

- [ ] **四组 baseline 必须同场评测**：零检索 / 纯向量 / 纯 BM25 / 全链路，用于对比证明混合检索 + 多 Agent 的价值。

- [ ] 每题跑 **3 次取均值 ± 标准差**（或 bootstrap 置信区间），降低单次噪声。

- [ ] `eval_runner.py` 输出 `eval_report.csv`，并能通过 `request_id` 回溯 trace。

- [ ] 运行并报告平均得分与各 baseline 对比结论。

### 阶段 5：工程交付

- [ ] `Dockerfile` 多阶段构建（builder + runner），`python:3.11-slim`，无 pip 缓存，UID 1000 非 root，暴露 8000，uvicorn 启动 `src.api:app` 绑定 `0.0.0.0`。

- [ ] `.github/workflows/ci.yml`：每次 push 跑 ruff + mypy + 离线 pytest（用 mock，不调外部 API）。

- [ ] `.github/workflows/eval.yml`：**仅 `workflow_dispatch` 或 nightly 触发**，跑完整 eval 并上传 `eval_report.csv` 为 artifact，不阻断 PR 合并。

- [ ] README 含：架构图、状态流转、快速开始、API 端点、评测结果摘要（不含密钥）。

---

## 7. CI 策略

| Workflow | 触发 | 内容 | 是否阻断合并 |
|---|---|---|---|
| `ci.yml` | 每次 push / PR | ruff + mypy --strict + 离线 pytest（mock 外部 API） | 是 |
| `eval.yml` | `workflow_dispatch` / 每日 nightly | 跑 `eval_runner.py`，上传 `eval_report.csv` artifact | 否 |

理由：eval 依赖外部 LLM/Tavily，每次 push 跑既慢又耗额度，故降级为手动/定时。

---

## 8. Git 与提交规范

- 提交信息格式：`type(scope): subject`，如 `feat(retriever): add RRF fusion`、`fix(critic): route via state flag instead of raise`。

- 每个功能完成 + 测试通过后才提交，禁止「半成品 + WIP」堆积。

- 人工 Code Review 用 `git diff` 逐文件检查，重点核对：RRF 公式、Chroma 持久化路径、是否有硬编码 key、Critic 是否抛异常、异常映射是否正确。

- AGENTS.md 的修改必须单独提交，message 以 `docs(constitution):` 开头。

---

## 9. Docker 约束

- 多阶段构建（builder 装依赖，runner 仅拷贝产物）。

- runner 阶段创建 `appuser`（UID 1000），代码与依赖归属该用户，`USER appuser` 启动。

- 暴露 8000，`CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]`。

- `.dockerignore` 排除 `.venv`、`__pycache__`、`.env`、`.git`、`chroma_db`。

---

## 10. 三条铁律（来自工作流，重申）

1. **绝不盲信**：Codex 写的代码再漂亮，也要 `git diff` 过一遍。

2. **测试驱动**：写核心逻辑必须同时写 pytest 并运行；测试不绿不允许提交。

3. **出问题就拆解**：LangGraph 循环边报错时，先写 `agent_loop.py` 的 while 循环版跑通，再迁移，禁止盲目乱改。

---

## 11. 已知陷阱 / Lessons Learned（持续更新）

- Chroma 默认 embedding 会静默调 OpenAI → 必须显式传本地 embedding function。

- LangGraph 节点内 `raise` 会中断图执行，无法用于「重试路由」→ 用状态标志 + 条件边。

- 生成测试集的 LLM 与 judge LLM 相同会产生数据泄露偏差 → 必须用不同模型。

- 单 judge 单次评分噪声大 → 用「单 judge + 多次重复取均值」解决：这是成本与置信度的折中，双模型交叉评分的偏差收益不足以覆盖翻倍调用成本。

- 没有 baseline 的自评分没有说服力 → 必须同场跑四组 baseline（零检索 / 纯向量 / 纯 BM25 / 全链路）。

- `.env` 若曾被 Git 跟踪，仅改 `.gitignore` 无效，需 `git rm -r --cached .env` 并立即轮换密钥。

- 国内拉取 Docker Hub 基础镜像易超时 → 配置 registry 镜像加速器。

## 12. 知识图谱约束

- Triple（subject/predicate/object/source_chunk_id）必须用 Pydantic v2 模型定义。

- 图构建是离线任务：LLM 抽取必须带本地缓存（按 chunk_id 哈希），重复构建禁止重复调用 LLM。

- 图检索必须是纯确定性代码，禁止在检索路径调用 LLM。

- 图检索输出的每条证据必须携带 source_chunk_id，且该 chunk_id 必须存在于已入库文档，禁止凭空节点进入 citations。

## 13. MCP 工具约束

- 所有外部工具（Tavily）必须通过 MCP 协议调用：FastMCP Server + MCP Client，禁止直接 import tavily。

- 工具调用必须设置超时（默认 10s）与失败降级路径，降级结果必须带状态标记写入 node_traces。

## 14. 前端约束

- React 18 + TypeScript 5 + Ant Design 5 + Vite，通过 Vite 代理对接后端。

- 前端禁止展示未通过 Critic 校验的引用；API 交互使用独立的请求/响应模型，禁止直接消费后端内部 AgentState。

## 15. 评测扩展

- 评测方案：**单 LLM-judge**（Faithfulness / Relevance / Citation Precision，1-5 分），**每题跑 3 次取均值 ± 标准差**，不做双模型交叉评分。
- baseline 四组同场评测：零检索 / 纯向量 / 纯 BM25 / 全链路；接入 GraphRAG 后扩为第五组（含 GraphRAG 的全链路 vs 不含），用于量化多跳问题召回提升，消融结论必须写入 README。

- eval 必须产出图表（雷达图 + 成本延迟散点）存入 docs/assets/，README 引用。
