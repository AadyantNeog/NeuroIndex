# NeuroIndex

[![tests](https://github.com/AadyantNeog/NeuroIndex/actions/workflows/tests.yml/badge.svg)](https://github.com/AadyantNeog/NeuroIndex/actions/workflows/tests.yml)

Ask a question about computer science or machine learning. NeuroIndex searches 500,000 arXiv abstracts, writes
an answer that cites a paper for every sentence, and flags sentences their sources may not support. It runs
entirely on one laptop.

![The web demo. A question about batch normalization is answered in five sentences. One is flagged, and opening its source shows that the paper is about weight normalization instead.](docs/demo.gif)

*The answer writer credited batch normalization with a benefit its source claims for weight normalization. The
checker caught it. This question was picked to show a catch; it misses about a third of real mistakes.*

The [full 72-second video](https://github.com/AadyantNeog/NeuroIndex/raw/main/docs/demo.mp4) (3 MB download, no sound) also
shows a question it refuses to answer.

```
question -> keyword search (BM25) ----\
                                       merge by rank -> rerank top 20 -> write a cited answer -> check each sentence
question -> meaning search (vectors) -/
```

## What was measured

Quality is nDCG@10, which rewards putting relevant papers near the top (1 is perfect). Each
experiment read the test sets once, after its settings were fixed on separate data.

| Component | What it adds | What it costs |
|---|---|---|
| **Hybrid search** over BM25 alone | 0.416 to 0.487 on LitSearch, 0.677 to 0.726 on SciFact, 0.324 to 0.360 on NFCorpus | An embedding model and 768 MB of vectors |
| **Fine-tuned reranker** | 0.487 to 0.537 on LitSearch. No clear change on two biomedical sets | About 18 ms on a busy GPU, 200 ms on an idle one |
| **Distilling** the reranker from one 25 times larger | 0.522 to 0.537 on LitSearch | 35 minutes of scoring, once |
| **Approximate index** (HNSW) over exact search | p95 from 57 to 13 ms at 500,000 papers | 2% of the final top 10 changes |
| **Binary vectors** with rechecking | 768 MB down to 24 MB in memory | 1.4% of the true top 10, and 192 MB on disk |
| **Live updates** instead of a rebuild | One paper added in 14 ms | 0.4% of the top 10 differs from a rebuild |
| **Claim checking** by the language model | Catches 6 of 9 mistakes the writer made and 33 of 41 planted ones | 12 to 15 s per answer, 8% false alarms |

Search takes 25 ms at p95 when queries arrive with pauses, inside the 50 ms target. With reranking it is 255 ms.

## What did not work

- **An off-the-shelf reranker, used on its own, did not beat plain hybrid search** on any test set. It was trained on
  web searches.
- **A claim checker that scored 0.73 on its benchmark caught none of the real mistakes** in the first test on
  generated answers. Retraining it on planted mistakes barely helped with real ones. Asking the language model to
  list differences before judging did.
- **Exact GPU search looked fine in the usual back-to-back speed test**, at 15 ms, and took 112 ms for a real user, because an idle
  laptop GPU slows its memory down.
- **Two AI judges agreed with each other far more than a person agreed with one of them.** Kappa, where 0 is chance
  and 1 is perfect, was 0.91 and 0.85 between the AI judges, against 0.34 for the person (50 pairs, 95% interval 0.07
  to 0.58). The person found many of the fields hard to judge, so this does not show who was right. The arXiv scores
  are reported with that doubt, and are not in the table above.

All of it, with intervals and limitations, is in [docs/results.md](docs/results.md). The reasoning behind each
choice is in [docs/design.md](docs/design.md). New to search or machine learning? The
[study guide](docs/study-guide.md) explains every idea from the beginning.

## Try it

This needs the data and models from the next section, and [Ollama](https://ollama.com) with `qwen3.5:4b`.

```
uv run python scripts/serve.py                       # web demo at http://127.0.0.1:8321
uv run python scripts/ask.py "how do polar codes reduce decoding latency"
uv run python scripts/search.py "polar code decoding"     # search only, no Ollama needed
uv run python scripts/update.py add papers.jsonl     # {"id": "...", "title": "...", "abstract": "..."} per line
uv run python scripts/update.py delete 2401.00001
```

The demo is reachable only from your own computer and loads nothing from the internet. It notices added and deleted
papers at the next search.

## Rebuild it

```
uv sync
uv run python scripts/reproduce.py
```

This downloads about 7 GB at pinned versions, trains the models and repeats every measurement. It takes several
hours and an NVIDIA GPU. The individual steps are in [docs/results.md](docs/results.md#reproduce). `uv run pytest`
runs the tests; those that need the data are skipped without it.

Measured on an HP Victus laptop: Intel i7-13620H, 16 GB RAM, RTX 4060 Laptop (8 GB), Windows 11.

## The limits that matter most

- The labels for arXiv relevance and for generated sentences come from AI models. A person checked 50 of the
  first and often disagreed, but was unsure of many. The benchmark results do not depend on them.
- "No issue found" does not mean verified. About a third of the writer's own mistakes were missed, in a small sample
  of 9.
- The reranker helps on computer science questions, not on biomedical ones.
- The corpus is a random 500,000 of 862,916 usable papers, so some well-known ones are missing.
- Only abstracts are searched, not full papers.

## Data and models

[arXiv metadata snapshot](https://huggingface.co/datasets/librarian-bots/arxiv-metadata-snapshot) (CC0),
[SciFact](https://github.com/allenai/scifact), [BEIR](https://github.com/beir-cellar/beir),
[LitSearch](https://huggingface.co/datasets/princeton-nlp/LitSearch) (no licence stated, not redistributed here),
[bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5),
[ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2),
[bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3),
[nli-deberta-v3-small](https://huggingface.co/cross-encoder/nli-deberta-v3-small).

## Licence

The code is under the [MIT licence](LICENSE). The datasets and models above keep their own licences.
