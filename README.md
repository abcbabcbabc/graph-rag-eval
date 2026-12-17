# Eval-Driven GraphRAG

The retrieval pipeline now supports five evaluation groups. `graph_hybrid`
adds deterministic entity linking and one- to two-hop expansion, then fuses
graph evidence with the vector/BM25 result using reciprocal-rank fusion.

Run the offline evaluation with:

```powershell
.\.venv\Scripts\python.exe -m eval.eval_runner --mock --limit 40 --repeats 3
```

The resulting `eval_report.csv` contains `zero_retrieval`, `vector`, `bm25`,
`hybrid`, and `graph_hybrid` rows. Mock artifacts are generated locally only
and are not checked in. The graph retriever rejects any triple whose
`source_chunk_id` is absent from the ingested document set, so every graph
citation remains traceable.

## Evaluation results

Setup: 40-question golden set × 5 retrieval configurations × 3 repeats = 600 runs.
The writer is `deepseek-chat`; the judge is `qwen-max` from a different provider, so the
generator and the judge are never the same model (constitution §11). The judge scores
Faithfulness / Relevance / Citation Precision on an anchored 1–5 rubric. Total spend for
the full run: 2.70M tokens, $1.07. All 600 runs finished with `status=ok`, with no
fallback answers.

Contact-level references in `eval/golden_qa.json` are stored as path-independent
`<topic>-<ordinal>` keys, and citation recall is matched on those keys, so the numbers
reproduce on any operating system or checkout path.

| Baseline | Faithfulness | Relevance | Citation Precision | Citation Recall | Latency (ms) | Cost / query |
|---|---|---|---|---|---|---|
| `zero_retrieval` | 3.708 ± 0.947 | 4.942 ± 0.235 | 1.000 ± 0.000 | 0.000 | 3640 | $0.0008 |
| `vector` | 4.842 ± 0.367 | 4.983 ± 0.129 | **3.708 ± 0.793** | 0.583 | 1987 | $0.0020 |
| `bm25` | 4.875 ± 0.332 | 4.942 ± 0.235 | 3.600 ± 0.749 | 0.646 | 2003 | $0.0020 |
| `hybrid` | **4.892 ± 0.312** | **5.000 ± 0.000** | 3.650 ± 0.774 | **0.654** | **1908** | $0.0020 |
| `graph_hybrid` | 4.825 ± 0.382 | 4.975 ± 0.157 | **3.708 ± 0.749** | 0.558 | 1986 | $0.0020 |

Values are mean ± standard deviation over 120 runs per baseline (40 questions × 3 repeats).
The full record lives in [eval_report.csv](eval_report.csv); every row carries a
`request_id` that traces back to the per-node traces of that run.

![Baseline radar](docs/assets/baseline_radar.png)

### What the numbers say

**1. The harness separates retrieval from generation.** `zero_retrieval` reaches
Faithfulness 3.708 while the full pipeline reaches 4.892 (+1.18), and its Citation
Precision is pinned at exactly 1.000 for all 120 runs because the rubric requires 1 when
no citation is produced. The ablation is therefore measuring the retrieval pipeline, not
just answer fluency.

**2. Hybrid retrieval is the strongest overall configuration.** It leads on Faithfulness,
Relevance and Citation Recall, has the lowest latency, and is the only retrieval group
where every run cited at least one expected chunk (zero-recall runs: `hybrid` 0,
`bm25` 6, `vector` 9, `graph_hybrid` 9).

**3. Vector and BM25 are complementary, which is the justification for RRF.** Pure vector
search has the best Citation Precision among the non-graph groups (3.708) but the weakest
recall (0.583); BM25 is the mirror image (3.600 / 0.646). Fusing the two keeps BM25-level
recall (0.654) while staying close to vector-level precision (3.650), so no single
retriever dominates and the fusion is not cosmetic.

**4. GraphRAG is a negative result, and we report it as such.** Comparing `graph_hybrid`
against `hybrid` per question (3 repeats averaged):

| Metric | graph > hybrid | tie | graph < hybrid | Mean delta |
|---|---|---|---|---|
| Citation Recall | 0 | 32 | 8 | −0.096 |
| Faithfulness | 4 | 29 | 7 | −0.067 |
| Citation Precision | 14 | 16 | 10 | +0.058 |

`graph_hybrid` also cites fewer chunks per answer (2.19 vs 2.53). The precision delta is
inside noise; the recall loss is not. The cause is structural rather than a bug: graph
retrieval expands one to two hops and then fuses the graph evidence with the vector/BM25
list via RRF over a shared top-5 window, so neighbouring-topic chunks pulled in by the
expansion displace evidence that the hybrid run would have cited. We do not claim a
GraphRAG recall lift on this dataset. Tightening KG precision and restricting the
expansion radius is Future Work.

**5. Relevance is saturated, so it is not used as evidence.** `hybrid` scored 5 on all
120 runs (sd 0.000). Faithfulness and Citation Recall carry the ablation argument; between
the two, Citation Recall is the deterministic, LLM-free signal.

### Reproducing

```powershell
.\.venv\Scripts\python.exe scripts\rebuild_index.py
.\.venv\Scripts\python.exe scripts\build_kg.py
.\.venv\Scripts\python.exe -m eval.eval_runner --limit 40 --repeats 3
.\.venv\Scripts\python.exe -m eval.make_charts
```

The score columns are only comparable within this rubric version: the anchored 1–5
rubric (each score level has an explicit description, and an uncited answer forces
Citation Precision to 1) replaced an earlier, looser prompt, so numbers from earlier
reports are not directly comparable.