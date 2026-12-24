# NeuroIndex

Hybrid search over 500,000 arXiv computer science and ML abstracts with a fine-tuned reranker,
answers that cite a paper for every sentence, and a checker that flags sentences their sources may
not support. Built stage by stage, with every stage measured.

![The web demo. A question about batch normalization is answered in five sentences, and one is flagged because its source credits weight normalization instead.](docs/demo.jpg)

*The answer writer credited batch normalization with a benefit its source claims for weight
normalization. The checker caught it. This question was picked from the test set to show a catch; see the
results for how often the checker misses.*

**Status:** stages 1 (search and evaluation) and 2 (reranker) are built, measured and usable from the
terminal. Stage 4 (cited answers and claim checking) works end to end: sentences their source may not
support are flagged with a reason. The checker still misses some mistakes: see below. The web demo from
stage 6 runs locally, and papers can be added, edited and deleted while it runs (stage 5). Stage 3
(compression) was done as a study. The arXiv
question set and the answer labels were made by AI models, not by hand.

## Try it

```
uv run python scripts/serve.py                       # web demo at http://127.0.0.1:8321
uv run python scripts/search.py                      # or in the terminal: search only
uv run python scripts/search.py "polar code decoding"
uv run python scripts/ask.py "how do polar codes reduce decoding latency"
```

The web demo shows papers first, then the answer, then each check as it finishes. It is reachable only from
your own computer and loads nothing from the internet.

To change the corpus, give `update.py` one paper per line as JSON. A running demo picks it up at the next
search:

```
uv run python scripts/update.py add papers.jsonl     # {"id": "...", "title": "...", "abstract": "..."}
uv run python scripts/update.py delete 2401.00001
```

`serve.py` and `ask.py` need [Ollama](https://ollama.com) running with `qwen3.5:4b`.

Each result shows where keyword search and meaning-based search ranked it, and its position before
reranking. This needs the data and the trained reranker from the steps under Reproduce; add
`--no-rerank` to search without the reranker.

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

### Reranker on test splits

Test nDCG@10. For the reranker the test splits were read once, after every setting was fixed on
dev data. "Blended" combines the reranker's order with the search order; all rows below it are blended.

| | SciFact | NFCorpus | LitSearch |
|---|---|---|---|
| Hybrid search, no reranker | 0.726 | 0.360 | 0.487 |
| Untuned MiniLM, alone | 0.703 | 0.360 | 0.486 |
| Untuned MiniLM, blended | 0.719 | 0.359 | 0.501 |
| Fine-tuned on right/wrong labels | 0.727 | 0.359 | 0.522 |
| **Fine-tuned by distillation (final)** | 0.730 | 0.361 | **0.537** |
| Teacher, bge-reranker-v2-m3 (25x larger) | 0.743 | 0.360 | 0.542 |

| Change in nDCG@10, 95% interval | SciFact | NFCorpus | LitSearch |
|---|---|---|---|
| Final vs no reranker | +0.004 [-0.017, +0.024] | +0.001 [-0.009, +0.010] | **+0.050 [+0.032, +0.068]** |
| Final vs untuned | +0.011 [-0.007, +0.030] | +0.002 [-0.005, +0.009] | **+0.037 [+0.021, +0.052]** |
| Distillation vs right/wrong labels | +0.003 [-0.012, +0.018] | +0.002 [-0.004, +0.008] | **+0.015 [+0.002, +0.028]** |

- **On LitSearch, the benchmark closest to this project, fine-tuning helped and distillation helped
  again.** The small model shows no clear difference from a teacher 25 times its size.
- **Negative result:** on SciFact and NFCorpus the reranker makes no clear difference. Both are
  biomedical, most of its training queries are about computer science, and NFCorpus was left out of
  training on purpose. The original target, beating both baselines everywhere, is not met.
- **Negative result:** an off-the-shelf reranker used the usual way does not beat hybrid search on
  any of the three.
- **A warning about dev data:** the teacher's gain on NFCorpus was significant on dev (+0.014) and
  vanished on test (+0.000).

| Reranking 20 papers | p95, back to back | p95, 1 s pauses | Same first result as PyTorch |
|---|---|---|---|
| GPU, PyTorch | 21.7 ms | 226 ms | |
| CPU, ONNX float32 (92 MB) | 1,018 ms | 1,010 ms | 100% |
| CPU, ONNX int8 (24 MB) | 711 ms | 711 ms | 96% |

The GPU slows down after a pause here too. Paused figures use 30 queries, so their p95 is rough.
int8 keeps the exact top 10 order for only 33% of queries; its effect on nDCG was not measured.

### Claim checking on SciFact

Given a claim and an abstract, label the claim supported, contradicted or not enough evidence. The
final test was run once: 300 claims and 339 pairs, none used in training or tuning.

| Macro F1 (95% interval) | All pairs | Abstract never seen (123 pairs) |
|---|---|---|
| Off-the-shelf NLI model, whole abstract | 0.428 [0.374, 0.484] | 0.407 [0.304, 0.498] |
| Off-the-shelf, one sentence at a time | 0.505 [0.447, 0.562] | 0.457 [0.353, 0.550] |
| **Fine-tuned (final)** | **0.725 [0.677, 0.770]** | **0.662 [0.575, 0.742]** |

| Final model, all pairs | Precision | Recall | F1 |
|---|---|---|---|
| Supported | 0.784 | 0.761 | 0.772 |
| Contradicted | 0.563 | 0.634 | 0.596 |
| Not enough evidence | 0.824 | 0.792 | 0.808 |

- **Fine-tuning helped a lot:** +0.30 macro F1 over the same model untuned [+0.24, +0.36].
- **0.662 is the fairer figure for new text.** 216 of the 339 pairs use an abstract that also appears in
  training or dev with a different claim, and the model does better on those (0.760).
- **Contradictions are the weak spot.** 44% of its "contradicted" labels are wrong, and 16 of 71 real
  contradictions were called supported, the most harmful kind of mistake here.
- **Negative result:** two richer training recipes did not help on dev, averaged over three seeds.
  Adding annotated evidence sentences changed nothing (0.753 against 0.753). Adding abstracts with the
  evidence removed made it worse (0.699).
- **It reads the abstract rather than guessing from the claim:** given unrelated abstracts, it answers
  "not enough evidence" 93% of the time. It still calls 3% supported.

### Cited answers

A local 4B model (Qwen 3.5) answers from the top 6 papers, in a fixed format that forces sources for
each sentence.

| | |
|---|---|
| arXiv questions answered | 50 of 50 |
| Off-topic questions refused | 10 of 10 |
| Sentences citing a paper that does not exist | 0 of 277 |
| Writing time, p50 / p95 | 5.2 / 6.0 s |

**How well did the first checker, trained on SciFact alone, work?** 80 of the 277 were judged against the full cited
abstracts by Claude Opus, before it saw the checker's verdicts.

| | Count | 95% interval |
|---|---|---|
| Sentences that overreach, among those the checker passed | 3 of 75 (4%) | 1% to 11% |
| Flags that were right | **0 of 5** | 0% to 52% |
| Deliberately false sentences caught | 44 of 54 (81%) | 69% to 91% |

- **Negative result:** on real answers the checker caught nothing useful. All five flags were false
  alarms, and it passed all three sentences that overreached.
- **It catches clear falsehoods,** such as a reversed finding, but misses about one in five. Those it
  missed often swap one technical term, such as "single-depot" for "multiple-depot".
- **The overreach is subtle:** a detail added that the abstract does not state, not a reversed finding.
- The low error rate comes mostly from the writer, which stays close to the abstracts.

### Retraining the checker on computer science

The checker was retrained on SciFact plus about 7,000 examples from 1,493 arXiv papers. Qwen wrote
faithful sentences and near-copies of them, with one unstated detail added or one key term swapped.

Both checkers were then compared on 172 fresh sentences: 100 from answers to 40 new questions, and 72
rewritten by Qwen to be careless or wrong. Claude Opus judged all of them, and the labels were
committed before either checker was run.

| | SciFact only | Retrained |
|---|---|---|
| Planted mistakes caught | 16 of 41 (39%) | **30 of 41 (73%)** |
| **The writer's own mistakes caught** | **0 of 6** | **0 of 6** |
| False alarms on ordinary answer sentences | 2 of 94 (2%) | 3 of 94 (3%) |
| False alarms on rewrites that were still true | 0 of 31 | 7 of 31 |
| SciFact dev macro F1 | 0.746 | 0.728 |

- **Retraining worked on what it was trained for.** It caught 14 mistakes the old one missed and lost
  none (p = 0.0001).
- **Negative result:** it caught none of the 6 mistakes the writer made unprompted in this test. On the 3
  from the first test it caught 2, so 2 of 9 in all. (An earlier version of this page said 0 of 9: that
  counted the old checker on the first test.)
- **Why:** those mistakes are of another kind. The writer credits a true statement to the wrong thing,
  such as giving batch normalization a benefit the abstract claims for weight normalization. The
  training data had added details and swapped terms, but not misattribution.
- **It misses swapped numbers,** such as exchanging the accuracies for two languages.
- **A dev score that did not carry over:** on held-out synthetic sentences it caught 91% of added details
  and 83% of swaps, well above the 73% on fresh ones.

### Asking the language model to check itself

The same Qwen model that writes the answers was asked to check them, with no training. All checkers were
scored on the same 252 judged sentences from both tests.

| | Trained checker | Qwen, asked once | **Qwen, asked twice (default)** |
|---|---|---|---|
| **The writer's own mistakes caught** | 2 of 9 | **6 of 9** | **6 of 9** |
| Planted mistakes caught | 30 of 41 | 35 of 41 | 33 of 41 |
| False alarms on ordinary answer sentences | 5 of 171 (3%) | 24 of 171 (14%) | 13 of 171 (8%) |
| False alarms on rewrites that were still true | 7 of 31 | 3 of 31 | 1 of 31 |
| Gives a reason | no | yes | yes |
| Time to check one answer | well under 1 s | not timed | 12 to 15 s |

- **What made the difference:** asked only for a verdict, Qwen caught 47% of mistakes on held-out
  sentences. Made to copy the closest source text and list the differences first, it caught 85%.
- **Asking twice** flags a sentence only if two differently worded prompts both object. The idea came
  from looking at the judged sentences, so it was confirmed on 223 held-out ones that no prompt had been
  compared on: false alarms fell from 9 to 5 of 150, for one lost catch in 73.
- **Negative result:** telling Qwen that leaving out details is fine did not reduce false alarms.
- **How to read a flag:** mistakes are rare, so of 19 flags on ordinary sentences only 6 were right. A
  flag means "check this one", which is why the reason is shown.
- **9 mistakes is a small sample.** The 95% interval for 6 of 9 runs from 30% to 93%.

### Full search time at 500,000 papers

What a user waits for, from query text to the final list, including fetching the papers.

| p50 / p95 | Back to back | 1 s pauses | 5 s pauses |
|---|---|---|---|
| Search only | 12 / 15 ms | 21 / 25 ms | 21 / 25 ms |
| Search and rerank 20 | 31 / 34 ms | 107 / 221 ms | 220 / 255 ms |

Search alone stays inside the 50 ms target. Reranking takes about 18 ms on a busy GPU and about
200 ms on one that has gone idle, so a real user waits around a quarter of a second. The 5 s row
uses 20 queries, so its p95 is rough.

### Compression

What do smaller vectors cost? int8 keeps one byte per number instead of four; binary keeps one bit. With
**rechecking**, the small vectors pick a shortlist and more precise vectors, read from disk, put it in
order.

![Memory against recall. Binary vectors alone find 36% of the true top 10. With 4,000 papers rechecked they find 99%, in 24 MB instead of 768 MB.](docs/compression.svg)

| At 500,000 papers | Memory | On disk | Finds true top 10 | Finds true top 100 | p95 |
|---|---|---|---|---|---|
| float32, exact | 768 MB | | 100% | 100% | 36 ms |
| int8 | 192 MB | | 98.7% | 98.9% | 192 ms |
| Binary | 24 MB | | 36.2% | 41.2% | 4 ms |
| Binary, exact query against the bits | 24 MB | | 50.0% | 50.2% | 4 ms |
| Binary, 400 rechecked with int8 | 24 MB | 192 MB | 93.2% | 71.6% | 4 ms |
| **Binary, 4,000 rechecked with int8** | **24 MB** | 192 MB | **98.6%** | **96.3%** | **15 ms** |

| nDCG@10 on test splits, hybrid search | SciFact | NFCorpus | LitSearch |
|---|---|---|---|
| float32 | 0.726 | 0.360 | 0.487 |
| int8 | 0.726 | 0.360 | 0.489 |
| Binary | 0.685 | 0.319 | 0.379 |
| Binary, 400 rechecked with int8 | 0.727 | 0.357 | 0.475 [-0.023, -0.002] |

- **32 times less memory for almost the same results,** and faster than the exact search it approximates.
- **At 500,000 papers this is not needed:** 768 MB fits. For all 3.2 million arXiv papers it would be
  about 155 MB instead of 5 GB, which matters on a laptop.
- **Negative result:** int8 saves memory but not time. It was five times slower than float32 with the FAISS
  build used here.
- **A trap in tuning on small benchmarks:** a shortlist of 400 was as good as any on the dev splits, which
  have at most 64,000 papers. At 500,000 it finds only 72% of the true top 100; 4,000 are needed.
- **A trap in the metric:** with 400 rechecked, vector search alone scored the same as float32 on LitSearch,
  but hybrid search lost 0.012. Merging uses the top 100, where binary had lost papers.

The app still uses HNSW over full vectors: compression is a study here, not a change to the system.

### Live updates

The main index never changes. New papers go into a small side index, deleted ones onto a hidden list, and
an edit is both. A search covers the two and merges them.

**Is it as good as rebuilding?** 100,000 papers were given 11,500 changes (10,000 added, 500 rewritten, 1,000
deleted) and compared with an index rebuilt from scratch, over 1,000 queries. 658 of those had an added or
rewritten paper in their top 10.

| Same as a full rebuild | |
|---|---|
| Hybrid top 10 | 99.6% |
| BM25 top 10 | 99.5% |
| Dense top 10 | 99.9% |
| Deleted papers returned | 0 |

**What does it cost at 500,000 papers?** (p50 / p95 in ms, back to back, search without reranking)

| Papers in the side index | Search | Add one | Edit one | Delete one |
|---|---|---|---|---|
| 0 | 11 / 14 | 14 / 19 | 14 / 17 | 3 / 5 |
| 1,000 | 12 / 14 | 14 / 17 | 15 / 17 | 3 / 4 |
| 10,000 | 13 / 15 | 21 / 25 | 21 / 24 | 4 / 4 |
| 50,000 | 22 / 26 | 44 / 49 | 44 / 49 | 6 / 9 |

- Many papers at once go in at about 600 a second, most of it spent on embedding.
- **The hard part was BM25.** It weighs a word by how rare it is in the whole collection, so new papers
  scored on their own could not be compared with old ones. They are scored with the main index's word
  statistics instead: a copy of an existing paper gets the same score in both.
- **The price** is that word rarity is frozen until the next full rebuild, which is the likely cause of the 0.5%
  difference (not tested separately).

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
                              merge by rank (RRF) -> rerank top 20 -> top results
query -> embedding search ---/
```

### How the reranker was trained

1. **Training queries.** A local model (Qwen 3.5 4B) wrote 11,785 usable queries for 4,000 arXiv
   papers. Papers that are in LitSearch or in the arXiv question set were excluded, and only the 402
   SciFact training claims that share no relevant paper with dev or test were used.
2. **Hard negatives.** Each query was paired with papers the search ranked highly that were not its
   source paper.
3. **An error found on dev.** Requests such as "have any research papers suggested..." pulled in
   papers *about* research papers, so 40% of arXiv queries were rephrased as requests.
4. **Distillation.** "One right answer" was often wrong: for plain-language queries the teacher
   preferred a different paper 49% of the time. The final model learns the teacher's graded scores.
5. **Blending.** The final order combines the reranker's ranks with the search ranks, which worked
   better on dev than letting the reranker decide alone.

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
uv run python -m neuroindex.ingest.download        # about 7 GB, pinned revisions
uv run python -m neuroindex.ingest.arxiv           # clean and store 500,000 papers
uv run python scripts/benchmark.py tune            # dev splits, writes configs/stage1.yaml
uv run python scripts/benchmark.py test            # the tables above
uv run python scripts/index_arxiv.py 500000        # also 10000 and 100000
uv run python scripts/rerank_baseline.py           # untuned reranker, dev
uv run python -m neuroindex.rerank.synthetic       # training queries, needs Ollama and qwen3.5:4b
uv run python -m neuroindex.rerank.mine            # hard negatives
uv run python -m neuroindex.rerank.distill check   # teacher on dev
uv run python -m neuroindex.rerank.distill score   # teacher scores, about 35 minutes
uv run python scripts/rerank_tune.py distill-lr5e-5-ep2 choose
uv run python scripts/rerank_test.py               # refuses if results/rerank_test.json exists
uv run python -m neuroindex.rerank.export          # ONNX
uv run python scripts/verify_baseline.py           # claim checker before fine-tuning, dev
uv run python scripts/verify_tune.py plain         # also evidence, evidence-hard
uv run python scripts/verify_test.py               # refuses if results/verify_test.json exists
uv run python scripts/verify_shortcut.py           # unrelated abstracts, dev
uv run python scripts/answer_eval.py generate      # answers, needs Ollama
uv run python scripts/answer_eval.py label         # judge the sampled sentences yourself
uv run python scripts/answer_eval.py score
uv run python -m neuroindex.verify.synthetic --papers 1500   # checker training data, needs Ollama
uv run python scripts/verify_retrain.py train 13 14
uv run python scripts/verify_fresh.py generate     # then edit, sheet, score
uv run python scripts/verify_llm.py dev            # then confirm, test stepwise, double
uv run python scripts/compression.py dev           # then test, scale, sweep
uv run python scripts/compression_plot.py          # docs/compression.svg
uv run python scripts/live_eval.py agree           # live updates against a full rebuild
uv run python scripts/live_eval.py speed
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
  official training query. Those training queries were left out of reranker training.
- What HNSW costs is measured as agreement with exact search, not relevance. The effect on
  relevance at 500,000 papers needs labels at that size; they exist only for 10,000 so far.
- LitSearch marks about 1.1 papers per query as relevant (dev split), so ranking another good
  paper first counts as an error. This understates every system.
- The teacher's training data is not fully listed, so it may have seen these benchmarks, and
  distillation could pass that on.
- Five reranker variants were compared on dev, so dev scores are slightly flattering. Test scores are
  not affected by that choice.
- ONNX Runtime on the GPU was dropped: its memory use grew with varied text lengths until the
  card was full.
- The reranker's effect on the arXiv corpus itself has not been measured: it brings in papers that
  the arXiv question set has no labels for.
- A sentence that `ask.py` marks "[ok]" is not verified. About a third of the writer's own mistakes were
  missed.
- The model that writes the answers also checks them, so the two may share blind spots.
- The prompt used first was chosen on held-out papers before it saw the judged sentences. The second
  prompt was written after reading some of its false alarms there.
- It reads one cited paper at a time, so a sentence that combines two papers can be flagged wrongly.
- All answer sentences were judged by one AI model, and only 9 natural mistakes were found in 180. Two
  labels in the fresh test were recorded under each other's id and corrected after scoring, which
  changed no count. In the first test, 80 sentences were judged and 3 were bad. `answer_eval.py label` lets
  a person judge the same sentences.
- The false sentences were written by the same model as the answers, from sentences the checker had
  accepted. Six of 60 were dropped for not being clearly false.
- The answer prompt was adjusted once on the arXiv questions, so 50 of 50 is slightly flattering.
- It judges whether the abstract backs the claim, not whether the claim is true.
- The checker was trained on 690 pairs and tuned on 227, so small differences between recipes mean
  little.
- The disk reads behind the compression timings came from files Windows had probably already cached in
  memory, so a first search after start-up would be slower. Memory for all of arXiv is calculated, not
  measured.
- Folding the side index into the main one is not automated. Search is still inside its target at 50,000
  changed papers, but beyond that the index should be rebuilt.
- Update speed was measured with copies of existing papers under new ids, because every downloaded paper
  that was stored is already in the index.
- There is no "nothing relevant found" cutoff. A nonsense query still returns papers.
- Indirect wording is still hard. For "making a big model teach a smaller one", five of the first ten
  papers are about knowledge distillation, but the first result is the reverse idea.
- The best BM25 `k1` (2.0) was at the edge of the range tried. The whole range differed by only
  0.011 on dev, so it was not extended.
- bge-small's training data is not fully listed, so overlap with these benchmarks can't be ruled out.
- LitSearch's dataset page declares no licence. Its data is not redistributed here.

Data: [arXiv metadata snapshot](https://huggingface.co/datasets/librarian-bots/arxiv-metadata-snapshot) (CC0),
[SciFact](https://github.com/allenai/scifact), [BEIR](https://github.com/beir-cellar/beir),
[LitSearch](https://huggingface.co/datasets/princeton-nlp/LitSearch).
