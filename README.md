# Eval-Driven GraphRAG

The retrieval pipeline now supports five evaluation groups. `graph_hybrid`
adds deterministic entity linking and one- to two-hop expansion, then fuses
graph evidence with the vector/BM25 result using reciprocal-rank fusion.

Run the offline evaluation with:

```powershell
.\.venv\Scripts\python.exe -m eval.eval_runner --mock --limit 40 --repeats 3
```

The resulting `eval_report.csv` contains `zero_retrieval`, `vector`, `bm25`,
`hybrid`, and `graph_hybrid` rows. Compare `hybrid` with `graph_hybrid` on the
multi-hop questions in `golden_qa.json` using the `citation_recall` column to
quantify the GraphRAG recall lift. Mock artifacts are generated locally only
and are not checked in. The real multi-hop comparison waits for the graph
construction layer to be completed.
The graph retriever rejects any triple whose `source_chunk_id` is absent from
the ingested document set, so every graph citation remains traceable.
