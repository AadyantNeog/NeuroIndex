# NeuroIndex

Hybrid search over 500,000 arXiv computer science and ML abstracts, built stage by stage with
every stage measured. Later stages add a fine-tuned reranker and check each generated sentence
against the papers it cites.

**Status:** stage 1 (search and evaluation) is built and measured. The arXiv question set is
labelled by an AI model, not by hand, and a human check of a sample is still to be done.

## Results

### Does the evaluation setup work?

Both baselines were compared with published SciFact scores before anything else was built.

| nDCG@10 on SciFact | This repo | Published |
|---|---|---|
| BM25 (k1=0.9, b=0.4) | 0.676 | 0.679 (Anserini) |
| bge-small-en-v1.5 | 0.712 | 0.713 (model card) |

### Search quality on test splits

| nDCG@10 | Queries | Documents | BM25 | Dense | Hybrid |
|---|---|---|---|---|---|
| SciFact | 300 | 5,183 | 0.677 | 0.712 | **0.726** |
| NFCorpus | 323 | 3,633 | 0.324 | 0.343 | **0.360** |
| LitSearch | 447 | 64,183 | 0.416 | 0.428 | **0.487** |

| Recall@10 | BM25 | Dense | Hybrid |
|---|---|---|---|
| SciFact | 0.809 | 0.833 | **0.846** |
| NFCorpus | 0.147 | 0.162 | **0.168** |
| LitSearch | 0.556 | 0.565 | **0.622** |

Change in nDCG@10 with 95% paired bootstrap intervals. An interval containing zero means the
gap could be chance.

| | Hybrid vs BM25 | Hybrid vs dense | Tuned vs default merging |
|---|---|---|---|
| SciFact | +0.049 [+0.023, +0.075] | +0.014 [-0.001, +0.031] | +0.007 [-0.005, +0.020] |
| NFCorpus | +0.037 [+0.020, +0.054] | +0.018 [+0.007, +0.029] | -0.001 [-0.008, +0.006] |
| LitSearch | +0.072 [+0.043, +0.099] | +0.059 [+0.039, +0.080] | +0.003 [-0.009, +0.015] |

- Hybrid search beats BM25 on all three benchmarks, and beats dense search on two of them.
  On SciFact its lead over dense search is not statistically clear.
- **Negative result:** tuning the merge settings gave no reliable gain over the usual default.
- **Negative result:** dense search alone is not clearly better than BM25 on NFCorpus or
  LitSearch.

### Search quality on arXiv (10,000 papers, AI-labelled)

50 questions, 887 judged papers. "Strict" counts only papers graded directly relevant.

| nDCG@10 | BM25 | Dense | Hybrid | Hybrid vs BM25 | Hybrid vs dense |
|---|---|---|---|---|---|
| Graded | 0.667 | 0.737 | **0.788** | +0.121 [+0.072, +0.172] | +0.050 [+0.023, +0.078] |
| Strict (48 questions) | 0.541 | 0.620 | **0.671** | +0.130 [+0.064, +0.199] | +0.052 [+0.005, +0.096] |

**How far to trust these labels:**

- Claude Haiku wrote the questions before any search was run on them. Separate Haiku agents graded
  the pooled results in shuffled order, without being told which system found each paper.
- Claude Opus graded a random 60 pairs without seeing Haiku's grades, reading only the title and
  the first 520 characters of each abstract. They agreed on "directly
  relevant or not" for 97% (kappa 0.91), but the line between "partly" and "not relevant" is much
  less reliable (kappa 0.56). That is why the strict row is included.
- Both are AI models from one family and may share blind spots, so this does not replace a human
  check. `scripts/label.py review 50` runs one.
- Only papers found by one of the three systems were judged. Use the scores to compare these
  systems, not as absolute quality, and not against the benchmark tables above.

### Indexing 500,000 papers

| | |
|---|---|
| Vectors (float32) | 768 MB |
| BM25 index | 395 MB |
| Embedding speed | about 690 papers/s |
| BM25 build | 61 s |
| Peak RAM | 3.6 GB |

### Latency at 500,000 papers

Time for one user on a warm process, from query text to merged top 10. It includes query
embedding and excludes reranking and generation. **Target: p95 under 50 ms.**

| Vector search | p95, back to back | p95, 1 s pauses | Finds the true top 100 |
|---|---|---|---|
| Exact, CPU | 56.8 ms | 55.4 ms | 100% |
| Exact, GPU | 15.0 ms | **112.0 ms** | 100% |
| **Approximate (HNSW), CPU** (default) | **13.5 ms** | **23.5 ms** | 97.5% |
| HNSW, no GPU used at all | not measured | 24.8 ms | 97.5% |

- **Exact CPU search narrowly misses the target**, so an approximate index was justified.
- **Exact GPU search looks excellent in a normal benchmark and fails for a real user.** Between
  queries the laptop GPU drops to a low-power state, and scanning 768 MB of vectors then takes
  92 ms instead of 3.5 ms. Back-to-back timing hides this completely.
- **HNSW reads only a small part of the data per query**, so it stays fast after a pause.
- **What HNSW costs:** the final hybrid top 10 is 98.0% the same as with exact search, and the
  first result is the same for 97.3% of 1,000 queries. It takes 54 s to build and about 900 MB.

Where the time goes with HNSW and 1 s pauses (p50 / p95 in ms): query embedding 15.9 / 18.6,
vector search 2.0 / 3.2, BM25 1.5 / 2.5, merging 0.1 / 0.2.

p95 by corpus size, HNSW, back to back: 11.3 ms at 10,000 papers, 11.9 ms at 100,000 and 13.5 ms
at 500,000.

Back-to-back figures use 1,000 queries and the median of three repeats. Paused figures use one
run of 60 queries, so their p95 rests on about three queries and is less certain.
`scripts/latency.py` refuses to run on a busy machine: the first timings were thrown away because
an unrelated job was using most of the RAM.

## How it works

```
query -> BM25 (keywords) ----\
                              merge by rank (RRF) -> top results
query -> embedding search ---/
```

| Choice | Reason |
|---|---|
| BM25 and dense together | BM25 is strong on exact terms, embeddings on paraphrases |
| Merging by rank (RRF) | BM25 and cosine scores are on different scales, so adding them is unsafe |
| Exact vector search first | Gives the ground truth needed to measure what an approximate index loses |
| HNSW for serving, exact for evaluation | Users get speed; scores never depend on index settings |
| Title + abstract as one document | Only 0.04% of a 10,000-paper sample exceeds the model's 512-token limit |
| One setting for all benchmarks | The arXiv corpus has no tuning labels, so it needs a setting that generalises |

## Evaluation rules

- Settings are chosen on dev splits only. Loading a test split requires `final=True`.
- Splits are frozen in `eval_sets/splits.json` and checked by tests. Those checks found 2 SciFact
  and 5 NFCorpus test queries repeated in train or dev; the copies were removed from train and
  dev, and the official test sets were left unchanged.
- LitSearch has no official split, so it was divided into 150 dev and 447 test queries, with
  queries that share a relevant paper kept on the same side.
- Every file in `results/` records its config, package versions and hardware.

## Reproduce

Everything in order, resuming from cached downloads and embeddings:

```
uv sync
uv run python scripts/reproduce.py
```

Or step by step:

```
uv run python -m neuroindex.ingest.download        # about 4 GB, pinned revisions
uv run python -m neuroindex.ingest.arxiv           # clean and store 500,000 papers
uv run python scripts/benchmark.py tune            # dev splits, writes configs/stage1.yaml
uv run python scripts/benchmark.py test            # the tables above
uv run python scripts/index_arxiv.py 500000        # also 10000 and 100000
uv run python scripts/latency.py 500000            # add --pause 1, --search cpu|cuda|hnsw
uv run python scripts/hnsw_effect.py 500000
uv run python scripts/compare_vector_search.py 500000
uv run pytest
```

arXiv question set (questions and labels are in `eval_sets/`):

```
uv run python scripts/label.py score 10000         # the arXiv table above
uv run python scripts/label.py review 50           # check a sample of the AI labels yourself
uv run python scripts/label.py judge 100000        # label by hand at another size
```

## Hardware

HP Victus laptop: Intel i7-13620H, 16 GB RAM, NVIDIA RTX 4060 Laptop (8 GB), Windows 11.

## Limitations

- The corpus is a random 500,000 of 862,916 usable papers whose primary category is `cs.*` or
  `stat.ML`, so some well-known papers are missing.
- The benchmarks are not arXiv. SciFact and NFCorpus are biomedical; LitSearch is the closest.
- BEIR's 300 SciFact test queries are exactly SciFact's 300 public dev claims (checked by a test),
  so the claim verifier must not be tuned on SciFact dev.
- 147 of 300 SciFact test queries, and all 323 NFCorpus ones, share a relevant document with an
  official training query. This must be handled before training the reranker.
- What HNSW costs is measured as agreement with exact search, not relevance. The effect on
  relevance at 500,000 papers needs labels at that size; they exist only for 10,000 so far.
- The best BM25 `k1` (2.0) was at the edge of the range tried. The whole range differed by only
  0.011 on dev, so it was not extended.
- bge-small's training data is not fully listed, so overlap with these benchmarks can't be ruled out.
- LitSearch's dataset page declares no licence. Its data is not redistributed here.

Data: [arXiv metadata snapshot](https://huggingface.co/datasets/librarian-bots/arxiv-metadata-snapshot) (CC0),
[SciFact](https://github.com/allenai/scifact), [BEIR](https://github.com/beir-cellar/beir),
[LitSearch](https://huggingface.co/datasets/princeton-nlp/LitSearch).
