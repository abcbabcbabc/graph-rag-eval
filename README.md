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

## Ablation result: GraphRAG is currently a negative result

On the 40-question golden set (40 questions × 5 baselines × 3 repeats, real
LLM writer + single LLM judge), the current GraphRAG branch does not improve
citation recall over the hybrid baseline:

- Full pipeline: `hybrid` citation_recall = 0.667, `graph_hybrid` = 0.546;
  `graph_hybrid` produced 18 zero-recall runs (`hybrid`: 0) and was lower on
  9 questions.
- Retrieval-only check after the RRF tie-break and jieba entity-linking fix
  (no LLM calls): hybrid retrieval recall = 0.804, graph_hybrid = 0.633;
  graph-only retrieval recall = 0.108 (9 of 200 graph-retrieved chunks match
  expected citations). Union(hybrid, graph) has the same 0.804 recall as
  hybrid, i.e. graph retrieval currently adds no expected citation that the
  hybrid top-5 does not already cover.
- Root cause: the current KG extraction / entity-linking layer is noisy, and
  fusing graph documents into the top-5 displaces relevant vector/BM25
  documents. Improving KG precision and multi-hop coverage is Future Work.

We therefore do not claim a GraphRAG recall lift on the current dataset.
