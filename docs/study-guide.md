# NeuroIndex study guide

Everything you need to understand this project and explain it to someone else: the ideas, the architecture, the
reason for each choice, how it was measured, and what went wrong. It assumes you can read Python. It does not assume
you know search or machine learning.

[results.md](results.md) has every number and [design.md](design.md) is the short version of the reasoning. This guide
teaches both from the ground up.

**How to use it**

| Time | Read |
|---|---|
| 20 minutes | Parts 1, 20 and 21: what it is, the numbers, and the lessons |
| 2 hours | Add Parts 3 to 9 and 15 to 17: search, reranking and evaluation |
| A weekend | Everything, plus the practice questions and exercises in Parts 23 and 24 |

Cover the answers in Part 23 and say yours out loud. If you can't explain something without the guide, go back to that
part.

**Contents**

1. [The project in one page](#1-the-project-in-one-page)
2. [Background you need](#2-background-you-need)
3. [Architecture](#3-architecture)
4. [The data](#4-the-data)
5. [Keyword search: BM25](#5-keyword-search-bm25)
6. [Search by meaning: embeddings](#6-search-by-meaning-embeddings)
7. [Fast vector search: HNSW](#7-fast-vector-search-hnsw)
8. [Merging two rankings: RRF](#8-merging-two-rankings-rrf)
9. [Reranking](#9-reranking)
10. [Training the reranker](#10-training-the-reranker)
11. [Compression](#11-compression)
12. [Cited answers](#12-cited-answers)
13. [Claim checking](#13-claim-checking)
14. [Live updates](#14-live-updates)
15. [Measuring search quality](#15-measuring-search-quality)
16. [Is the difference real? Statistics](#16-is-the-difference-real-statistics)
17. [Keeping the evaluation honest](#17-keeping-the-evaluation-honest)
18. [Measuring speed](#18-measuring-speed)
19. [Engineering practices and the web app](#19-engineering-practices-and-the-web-app)
20. [The numbers to know](#20-the-numbers-to-know)
21. [What went wrong, and the lessons](#21-what-went-wrong-and-the-lessons)
22. [Limits, alternatives and next steps](#22-limits-alternatives-and-next-steps)
23. [Practice questions](#23-practice-questions)
24. [Exercises](#24-exercises)
25. [Glossary](#25-glossary)
26. [Further reading](#26-further-reading)

---

## 1. The project in one page

**The problem.** Keyword search misses papers that use different words from yours. Language models write fluent answers
that may not be true. NeuroIndex finds relevant papers among 500,000 arXiv abstracts, writes an answer where every
sentence cites a paper, and then checks each sentence against the paper it cites.

**The steps for one question:**

1. **Search twice.** BM25 matches words. An embedding model matches meaning.
2. **Merge** the two lists by rank.
3. **Rerank** the top 20 with a slower, more accurate model.
4. **Write** an answer from the top 6 papers with a local language model, with sources for each sentence.
5. **Check** each sentence against its sources, and flag the doubtful ones with a reason.

**What makes it more than a demo** is that each part was measured against the version without it, on data that was not
used to build it, and the failures are reported too.

**The 30-second version, to say out loud:**

> NeuroIndex answers research questions from half a million arXiv abstracts, on one laptop. It combines keyword and
> embedding search, reranks the results with a small model I distilled from a larger one, and has a local language model
> write an answer with a citation for every sentence. Then it checks each sentence against its source. On LitSearch, the
> benchmark closest to the task, hybrid search raised nDCG@10 from 0.416 to 0.487 and the reranker raised it to 0.537.
> The reranker didn't clearly help on biomedical papers, and the checker still misses about a third of real mistakes.

---

## 2. Background you need

Skip anything you already know.

**Token.** Models do not read letters or words. Text is cut into *tokens*: whole common words, or pieces of rare ones.
Models have a limit on tokens. The embedding model here reads at most 512, enough for almost every title plus abstract.

**Vector.** A list of numbers. Here, each paper becomes 384 numbers.

**Dot product.** Multiply two vectors number by number and add up the results. If both vectors have length 1
(*normalised*), the dot product equals the *cosine similarity*: 1 for the same direction, 0 for unrelated.

**Transformer.** The kind of neural network used by every model in this project. Its key part is *attention*: each token
looks at every other token and decides which ones matter for its own meaning. That is how "bank" can mean something
different next to "river" and next to "loan".

**Encoder and decoder models.** An encoder reads text and outputs numbers, such as an embedding or a score. A decoder
writes text one token at a time. The embedding model, reranker and trained claim checker are encoders. Qwen, which writes
the answers, is a decoder.

**Logits and softmax.** A model's raw scores are *logits*. *Softmax* turns a set of them into positive numbers that add up
to 1, so they can be read as shares of preference:

```
softmax(x_i) = exp(x_i) / sum of exp(x_j) over all j
scores 2.0, 1.5, -1.0   ->   0.604, 0.366, 0.030
```

**Training.** Show the model an example, measure how wrong it is (the *loss*), and nudge its numbers to be less wrong.
One pass over the data is an *epoch*. The size of the nudge is the *learning rate*.

**Fine-tuning.** Continuing to train a model that already works, on a smaller set of examples for your task. Both trained
models here were fine-tuned. None was trained from nothing.

**Cross-entropy.** The usual loss for "pick the right one". It is `-log(probability given to the right answer)`: near 0
when the model is confident and right, large when it is confident and wrong.

**Train, dev and test.** Three separate sets of data. You *train* on the first, choose settings on *dev*, and read *test*
at the end. If you choose settings on test, your score measures how well you fitted the test, not how well the system works.

---

## 3. Architecture

### What happens when you ask a question

```mermaid
flowchart TD
    Q[Question] --> B[BM25: top 100 by words]
    Q --> E[Embedding model]
    E --> H[HNSW: top 100 by meaning]
    B --> F[Merge by rank: RRF]
    H --> F
    F --> R[Cross-encoder reorders the top 20]
    R --> P[Top 10 papers shown]
    R --> G[Qwen writes from the top 6, with sources per sentence]
    G --> C[Qwen checks each sentence against its source]
    C --> A[Answer, with doubtful sentences flagged]
```

This shape is called a **funnel** or *retrieve-then-rerank*. Cheap methods look at everything, and expensive ones look at
what is left:

| Stage | Papers it looks at | Time |
|---|---|---|
| BM25 and vector search | 500,000 | about 25 ms at p95 with the question embedding, after a pause |
| Reranker | 20 | about 18 ms on a busy GPU, about 200 ms on an idle one |
| Writing | 6 | about 5 s |
| Checking | 1 per citation | 12 to 15 s for a whole answer |

A paper that the first stage misses can never come back. That is why the first stage fetches 100 from each method and why
recall matters there, while the order matters more at the end.

### What is built beforehand

```mermaid
flowchart LR
    S[arXiv snapshot: 3.2 M papers] --> I[Clean and filter]
    I --> D[(SQLite: 500,000 papers)]
    D --> K[BM25 index: 395 MB]
    D --> V[Embeddings: 768 MB]
    V --> N[HNSW graph: about 900 MB]
    D --> Y[Qwen writes training queries]
    Y --> T[Teacher scores the candidates]
    T --> M[Small reranker learns from the teacher]
```

Everything slow happens once, in advance. A paper's embedding does not depend on the question, so it can be computed
ahead of time. A reranker's score does, so it can't.

### Where the code is

| Folder | What it does | Start with |
|---|---|---|
| [ingest](../src/neuroindex/ingest) | Download and clean papers | `arxiv.py` |
| [retrieval](../src/neuroindex/retrieval) | BM25, embeddings, HNSW, merging, compression | `bm25.py`, `dense.py`, `fusion.py` |
| [rerank](../src/neuroindex/rerank) | Rerank, and make the training data | `cross_encoder.py`, `mine.py`, `distill.py`, `train.py` |
| [answer](../src/neuroindex/answer) | Write cited answers and combine verdicts | `generate.py`, `check.py` |
| [verify](../src/neuroindex/verify) | The two kinds of claim checker | `llm_checker.py`, `checker.py` |
| [live](../src/neuroindex/live) | Add, edit and delete papers | `index.py`, `store.py` |
| [evaluation](../src/neuroindex/evaluation) | Splits, metrics, timing guard | `datasets.py`, `metrics.py` |
| [web](../src/neuroindex/web) | The demo | `app.py`, `index.html` |
| [search.py](../src/neuroindex/search.py) | Joins the whole search path together | read this first |

`scripts/` runs things, `configs/` holds the chosen settings, `eval_sets/` holds questions, splits and labels, and
`results/` holds every measurement as JSON.

### The models

| Job | Model | Parameters | Trained here? |
|---|---|---|---|
| Embeddings | bge-small-en-v1.5 | 33 M | No |
| Reranker | MiniLM-L6 cross-encoder | 23 M | **Yes**, by distillation |
| Reranker's teacher | bge-reranker-v2-m3 | 568 M | No, used only in training |
| Trained claim checker (optional) | DeBERTa-v3-small, already trained on NLI | 142 M | **Yes** |
| Writing, default checking, writing training data | Qwen 3.5 4B, 4-bit, through Ollama | 4.2 B | No |

### The ideas behind the design

- **Measure before adding.** HNSW was added only after exact search missed the speed target.
- **One search path.** The app, the command line and the timing scripts share the same code, so what is measured is what runs.
- **Everything on one machine.** Half a million vectors fit in memory. A cluster would add failure modes and teach nothing here.
- **Libraries for standard parts.** BM25 scoring, the HNSW graph and the metrics come from tested libraries. The project's
  own code is the parts it studies: merging, training data, checking, updates and evaluation.
- **Fail visibly.** Missing data, a broken model reply or a busy machine gives a clear error or a flag, never a quiet guess.

---

## 4. The data

The source is a public snapshot of arXiv's metadata.

| Step | Papers left |
|---|---|
| Whole snapshot | 3,224,635 |
| Main category is computer science or `stat.ML` | 864,970 |
| After dropping withdrawn papers, very short abstracts and duplicates | 862,916 |
| Stored | 500,000 |

**Cleaning.** Abstracts contain LaTeX. `Erd\H{o}s` becomes `Erdős`, and `$\alpha$-divergence` becomes `alpha-divergence`,
so that people can find them by typing normal words. The untouched abstract is stored next to the cleaned text.

**One document per paper.** The title and abstract are joined. Long documents usually have to be cut into *chunks*.
Abstracts are short enough not to need it.

**Ordering by hash.** Papers are sorted by a hash of their arXiv id, which acts as a fixed random shuffle. This has three
useful effects:

- The first 10,000 papers are a random sample, not the oldest 10,000.
- Every smaller set sits inside every larger one, so results at 10,000 and 500,000 can be related.
- Different jobs can use separate ranges. Reranker training papers come from positions 10,000 to 100,000, and
  checker training papers from 100,000 to 500,000.

**The three public benchmarks** come with questions and with answers judged by people:

| Benchmark | Documents | Test questions | Field |
|---|---|---|---|
| SciFact | 5,183 | 300 | Biomedical claims |
| NFCorpus | 3,633 | 323 | Nutrition and health |
| LitSearch | 64,183 | 447 | Computer science literature search, the closest to this project |

---

## 5. Keyword search: BM25

BM25 scores a paper by the question's words. Three ideas, each fixing a problem with the one before:

1. **Count matches.** More of the question's words is better.
2. **Rare words count more.** Matching "kubernetes" says more than matching "learning".
3. **Repeats count less and less, and long papers are held back.** The tenth "network" adds almost nothing, and a long
   text contains more words by accident.

```
score(question, paper) = sum over the question's words of   rarity(word) * weight(word, paper)

rarity(word)        = ln(1 + (N - n + 0.5) / (n + 0.5))
weight(word, paper) = f / (f + k1 * (1 - b + b * length / average_length))
```

`N` is the number of papers, `n` is how many contain the word, and `f` is how often it appears in this paper.
(Some versions multiply by `k1 + 1`. That scales every score equally, so the order is the same.)

**Rarity in the real index:**

| Word | Papers containing it, of 500,000 | Rarity |
|---|---|---|
| learning | 181,901 | 1.01 |
| network | 124,408 | 1.39 |
| normalization | 14,766 | 3.52 |
| polar | 2,540 | 5.28 |
| kubernetes | 341 | 7.29 |

**Weight in the real index** (`k1 = 2.0`, `b = 0.6`, average length 137 words):

| Times the word appears | Half the average length | Average length | Twice the average length |
|---|---|---|---|
| 1 | 0.417 | 0.333 | 0.238 |
| 2 | 0.588 | 0.500 | 0.385 |
| 5 | 0.781 | 0.714 | 0.610 |
| 20 | 0.935 | 0.909 | 0.862 |

Read down a column to see repeats adding less and less. Read across a row to see the length penalty.

**The two settings.** `k1` controls how fast repeats stop counting: higher means they matter for longer. `b` controls the
length penalty: 0 is none and 1 is full. They were chosen on dev data from 16 combinations, and the whole range differed by
only 0.011, so they are not critical.

**Stemming and stopwords.** "Networks" and "networking" both become `network`. Very common words such as "the" are dropped.

**How it is fast.** The index stores, for each word, the papers containing it. A search only touches the lists for the
question's words. The library used (`bm25s`) also calculates each word's score for each paper in advance and only adds them
up at search time. That detail matters in Part 14.

**Strengths:** exact names, acronyms, rare terms, no training, easy to explain.
**Weakness:** it is blind to meaning. "Car" does not match "automobile".

---

## 6. Search by meaning: embeddings

An embedding model turns text into a point in space, placed so that texts with similar meanings are close together. To
search, embed the question and find the nearest papers.

**How such a model learns.** It is shown pairs that belong together, such as a question and its answer, and pairs that do
not. Training pulls the first kind together and pushes the second apart. This is *contrastive learning*. The project uses
a ready-made model and does not train this part.

**Bi-encoder.** The question and the paper are encoded *separately*. This is what makes search over 500,000 papers
possible: all the papers can be encoded once, in advance. The cost is that the model never compares the two texts
directly, so fine details can be lost.

**Details that matter:**

- **The question prefix.** This model was trained with `Represent this sentence for searching relevant passages: ` in
  front of questions, but not in front of documents. Leaving it out lowers scores with no error message.
- **Normalising.** Every vector is scaled to length 1, so a dot product gives cosine similarity.
- **Pooling.** The model outputs one vector per token. This one uses the first, special token as the summary of the text.
- **Size.** 384 numbers of 4 bytes each is 1,536 bytes per paper, or 768 MB for 500,000.

**Strengths:** paraphrases, everyday wording, related ideas.
**Weaknesses:** can miss an exact name or number, is hard to explain, always returns *something* even for nonsense, and depends
on what it was trained on.

**Neither method wins alone.** Dense search was not clearly better than BM25 on NFCorpus or LitSearch. They fail on
different questions, which is the reason to combine them.

---

## 7. Fast vector search: HNSW

**Exact search** compares the question with every paper: 500,000 × 384, or 192 million multiplications. It is simple and
never misses, but took 57 ms at p95 on the CPU. The target was under 50 ms.

**Approximate nearest neighbour (ANN) search** looks at a small part of the data and accepts a few misses.

**HNSW** (*Hierarchical Navigable Small World*) builds a graph:

- Every vector is linked to some of its near neighbours.
- A few vectors also appear in sparse upper layers, which work like motorways: long jumps first, local roads later.
- A search starts at the top, keeps moving to whichever neighbour is closest to the question, drops down a layer, and
  finishes with a careful search at the bottom.

| Setting | Value | Effect of raising it |
|---|---|---|
| `M`, links per vector | 32 | Better graph, more memory |
| `efConstruction` | 100 | Better graph, slower build |
| `efSearch`, candidates kept during a search | 400 | Fewer misses, slower search |

**What it costs here:** it finds 97.5% of the true top 100, and the final merged top 10 is 98.0% the same as with exact
search. It takes 54 s to build and about 900 MB, which is *more* than the plain vectors. HNSW saves time, not memory.

**Why evaluation still uses exact search.** A quality score should not depend on index settings. The loss from HNSW is
measured separately.

**The laptop surprise.** Exact search on the GPU looked almost as fast as HNSW back to back, at 15 ms against 13 ms, with no
misses at all. With queries a second apart it took 112 ms. See [Part 18](#18-measuring-speed).

---

## 8. Merging two rankings: RRF

**The problem.** BM25 scores have no upper limit. Cosine similarities can't exceed 1. Add them and one drowns out the other.

**Reciprocal Rank Fusion** ignores the scores and uses only positions:

```
score(paper) = sum over the lists of   weight / (k + rank in that list)
```

A paper missing from a list gets nothing from it. `k` softens the lead of the very top ranks. This project uses `k = 30`,
with weight 1 for BM25 and 2 for dense search.

**A real example**, from the question in the demo, "How does batch normalization speed up training?":

| Paper | BM25 rank | Dense rank | Calculation | Score | Merged rank |
|---|---|---|---|---|---|
| Separating the Effects of Batch Normalization... | 13 | 8 | 1/43 + 2/38 | 0.0759 | 4 |
| Weight Normalization... | 1 | 19 | 1/31 + 2/49 | 0.0731 | 6 |
| Batch Normalization in Quantized Networks | 8 | 25 | 1/38 + 2/55 | 0.0627 | 11 |

The first paper wins although it is in neither top 5, because both lists agree that it is good. **RRF rewards agreement.**

**An honest detail.** The usual default is `k = 60` with equal weights. The tuned settings gave no reliable gain over it on
any test set. If asked why these values, the answer is: "they were best on dev by a little, and it doesn't matter much."

---

## 9. Reranking

The merged list is good but not perfectly ordered. A **cross-encoder** reads the question and one paper *together* and
gives a single relevance score. Attention can then link a word in the question to a word in the paper.

| | Bi-encoder (embeddings) | Cross-encoder (reranker) |
|---|---|---|
| Reads the question and paper | Separately | Together |
| Can be computed in advance | Yes | No |
| Cost per question | One short text, then a fast lookup | One full model run per paper |
| Used on | 500,000 papers | 20 papers |

At the measured speed of about 20 papers in 18 ms, scoring all 500,000 would take around 7 minutes per question.

**Blending.** The reranker does not decide alone. Its order is combined with the search order, using the same rank formula:

```
final = 1 / (30 + search rank) + 2 / (30 + reranker rank)
```

A paper at search rank 6 that the reranker puts first gets 1/36 + 2/31 = 0.0923. One at search rank 1 that the reranker
puts sixth gets 1/31 + 2/36 = 0.0878. The reranker counts more, but the search order still has a say. On dev data this beat
trusting the reranker alone. The two make different mistakes, for the same reason that hybrid search works.

**Why only 20?** Time grows with every paper reranked. The rule was to take the shallowest depth within 0.002 of the best dev score.

**The result**, on test data:

| nDCG@10 | SciFact | NFCorpus | LitSearch |
|---|---|---|---|
| Hybrid search | 0.726 | 0.360 | 0.487 |
| With the off-the-shelf reranker, alone | 0.703 | 0.360 | 0.486 |
| With the final reranker, blended | 0.730 | 0.361 | **0.537** |

An off-the-shelf reranker, used the usual way, did not help on any of the three. It was trained on web searches. The fine-tuned one
helped clearly on computer science (+0.050, interval +0.032 to +0.068) and made no clear difference on the biomedical sets.

---

## 10. Training the reranker

This is the main machine learning work in the project, and the best story to tell.

### Step 1: get training questions

There was very little usable public data. After removing every SciFact training claim that shares a relevant paper with the dev or
test sets, 402 were left. So Qwen was given 4,000 arXiv papers and asked for three queries for each:

- a natural **question**
- a **keyword** phrase
- the idea in **plain** everyday words, avoiding the paper's own terms

Queries that copied the title or named the paper's system were rejected, because they are too easy. 11,785 were usable.
Papers that appear in LitSearch, or in the arXiv question set's 10,000-paper sample, were never used.

### Step 2: find hard negatives

A reranker needs wrong answers to learn from. A random wrong paper teaches nothing, since telling robotics from
cryptography is easy. **Hard negatives** are papers that the search ranked highly but that are not the source.

The danger is **false negatives**: a "wrong" paper that answers the query just as well. Two guards:

- skip the top 3 search results
- skip papers whose similarity to the right one is above 0.85

Queries that did not lead back to their own paper in the top 100 were dropped as too vague. That left 9,953 arXiv groups and
402 from SciFact, 10,355 in all.

### Step 3: the first version, with right and wrong labels

Each group has one right paper and 7 wrong ones. The loss is softmax cross-entropy over the group: raise the right paper's
score *compared with the others*. This is a **listwise** loss. It fits the job, which is putting things in order, better
than asking "relevant, yes or no?" about each paper alone.

### Step 4: read the mistakes

On dev data, requests such as "have any research papers suggested..." pulled in papers *about* research papers. The model was
matching the polite wrapper instead of the topic. The fix was to put 40% of the arXiv training queries inside such wrappers.
The same wrapper is compared with every paper in a group, so the model learns that it carries no signal.

### Step 5: distillation

"One right answer" was often false. For the plain-language queries, a much larger reranker preferred a *different* paper 49%
of the time. So the labels themselves were the problem.

**Knowledge distillation** trains a small *student* to copy a large *teacher*. The teacher scored about 15 candidates for
each query, and the student learned the teacher's whole spread of preference instead of a single winner:

| | Paper A (the source) | Paper B | Paper C |
|---|---|---|---|
| Right/wrong label | 1 | 0 | 0 |
| Teacher's preference | 0.446 | 0.544 | 0.010 |
| Student's current preference | 0.604 | 0.366 | 0.030 |

(Made-up scores, real arithmetic.) With the hard label, the student is punished for liking B, although B is a good answer.
With the teacher's *soft* labels, it learns that A and B are both good and C is not. The loss is cross-entropy between the
teacher's shares and the student's.

**The result on LitSearch:** 0.522 with right/wrong labels, 0.537 with distillation, and 0.542 for the teacher itself. The
student is 25 times smaller and shows no clear difference from its teacher there. Scoring the training data took the teacher
about 35 minutes, once. Training the student took about 7 minutes.

**The settings:** learning rate 5e-5, 2 epochs, 8 papers per query, 8 queries per step, and mixed precision to fit in 8 GB. The
learning rate climbs for the first tenth of training (*warm-up*) and then falls to zero.

---

## 11. Compression

This was a study. **The app does not use it.** The question was how much smaller the vectors could be.

| Format | Bytes per number | Per paper | For 500,000 |
|---|---|---|---|
| float32 | 4 | 1,536 | 768 MB |
| int8 | 1 | 384 | 192 MB |
| binary | 1/8 | 48 | 24 MB |

**int8** (*scalar quantisation*) splits each dimension's range into 255 equal steps and stores the step number. For a range
of -0.25 to 0.25, the value 0.12 is stored as 189 and read back as 0.1206.

**Binary** keeps one bit: is this number above that dimension's average? Two binary vectors are compared by counting the bits
that differ (*Hamming distance*), which processors do very quickly. The average is used instead of zero because the values are not
centred on zero.

**Rescoring** repairs the damage. The tiny vectors pick a generous shortlist, then more precise vectors, read from disk, put
the shortlist in order. It is the funnel idea again.

| At 500,000 papers | Memory | Finds the true top 10 | p95 |
|---|---|---|---|
| float32, exact | 768 MB | 100% | 36 ms |
| int8 | 192 MB | 98.7% | 192 ms |
| Binary alone | 24 MB | 36.2% | 4 ms |
| Binary, 4,000 rechecked with int8 | 24 MB, plus 192 MB on disk | 98.6% | 15 ms |

**Three lessons:**

- **Small benchmarks mislead.** On the dev sets a shortlist of 400 was as good as any. At 500,000 papers it found only 72% of
  the true top 100, and 4,000 were needed.
- **The metric can hide damage.** With 400 rechecked, vector search alone scored the same as before on LitSearch, but hybrid search lost 0.012.
  Merging uses the top 100, and that is where papers were missing.
- **Smaller is not always faster.** int8 was five times slower than float32 with this build of the library.

**Why not switch it on?** 768 MB already fits. For all 3.2 million arXiv papers, it would be about 155 MB in memory instead of
5 GB. That is where it would pay off.

---

## 12. Cited answers

**Retrieval-augmented generation (RAG)** means giving a language model relevant documents and asking it to answer from them,
instead of from memory. It gives the model facts it may not know, and it gives the reader something to check.

**How it works here** ([generate.py](../src/neuroindex/answer/generate.py)):

- The top 6 abstracts are numbered and put in the prompt with the question.
- The model must reply in a fixed JSON shape: is it `answerable`, and a list of sentences, each with its `sources`.
- Ollama forces the reply to fit that shape (*structured output*).
- *Temperature* is 0, so the model takes its most likely token each time and the answer is close to repeatable.

**Why JSON and not brackets in prose?** Citations become data. Nothing has to be fished out of a sentence, a citation to a
paper that doesn't exist is easy to spot, and each sentence arrives ready to be checked.

**Refusing.** If the papers are not about the question, the model sets `answerable` to false. All 10 off-topic questions were
refused, and all 50 on-topic ones were answered. (The prompt was adjusted once on those 50, so that figure is slightly flattering.)

**An invented citation and an unsupported sentence are different problems.** None of 277 sentences cited a paper that
doesn't exist. That says nothing about whether the cited paper *supports* the sentence, which is the next part.

**Two safety details.** The prompt says to ignore instructions found inside abstracts (*prompt injection*), which lowers the risk but
does not remove it. And if the model says "answerable" but writes nothing, that is retried and then reported as an error, never shown as a refusal.

---

## 13. Claim checking

**The task.** Given a sentence and the abstract it cites, decide: *supported*, *contradicted*, or *not enough evidence*.

This checks the sentence **against the abstract**. It does not check whether the sentence is true. A correct statement credited to the
wrong paper should be flagged.

### First attempt: a trained model

*Natural language inference (NLI)* is the task of deciding whether one text implies another, contradicts it, or neither.
It matches this job exactly, so an NLI model was fine-tuned on SciFact, where experts labelled scientific claims.

| Macro F1 on SciFact test | |
|---|---|
| Before fine-tuning | 0.428 |
| After | **0.725** |
| After, only on abstracts it had never seen | 0.662 |

Then it was tried on real generated answers. **It caught 0 of the 3 real mistakes, and all 5 of its flags were wrong.**

### Why a good benchmark score meant so little

The mistakes were of a different kind. SciFact's false claims often reverse a finding. A language model that writes from an
abstract rarely does that. Its typical mistake is **misattribution**: a true statement credited to the wrong thing, such as giving batch
normalization a benefit that the abstract claims for weight normalization. This gap between the training data and real use is called
**distribution shift**.

### Second attempt: more training data

The checker was retrained with about 7,000 examples built from 1,493 computer science papers: faithful sentences, copies with one
unstated detail slipped in, and copies with one key term swapped.

It caught 30 of 41 planted mistakes, up from 16. It still caught **0 of 6** of the writer's own mistakes in the fresh test. The new
training data did not contain misattribution either. **It learned what it was shown.**

### Third attempt: ask the language model better

Qwen, the model that writes the answers, was asked to check them. The wording made the difference. On held-out sentences:

| How it was asked | Planted mistakes caught | False alarms |
|---|---|---|
| "Give a verdict" | 47% | 4% |
| "Copy the closest source text, list the differences, then give a verdict" | **85%** | 15% |

Making a model work through the comparison before it commits is a form of *chain-of-thought* prompting. Here each step is a
separate field in the reply, which also gives the reader a reason.

**Asking twice.** A sentence is flagged only if a second, differently worded check also objects. The second check runs only
on sentences the first one doubts, so it costs little. Two prompts rarely misread the same good sentence in the same way.

| All 252 judged sentences | Trained checker | Qwen once | **Qwen twice (default)** |
|---|---|---|---|
| The writer's own mistakes | 2 of 9 | 6 of 9 | **6 of 9** |
| Planted mistakes | 30 of 41 | 35 of 41 | 33 of 41 |
| False alarms on ordinary sentences | 5 of 171 | 24 of 171 | **13 of 171** |

### How to read a flag

Take the last column. There were 180 ordinary sentences: 9 with mistakes and 171 without.

- **Recall:** 6 of 9 mistakes were caught, 67%.
- **False alarm rate:** 13 of 171 good sentences were flagged, 8%.
- **Precision:** 6 of 19 flags were right, 32%.

How can the false alarm rate be only 8% when most flags are wrong? Because mistakes are rare. A small share of many good
sentences outnumbers a large share of a few bad ones. This is the **base rate** effect, the same reason that a good medical test for
a rare disease gives mostly false positives. It is why the app says "check this" and shows a reason, instead of "wrong".

### Combining sources, and failing safely

If a sentence cites several papers, one that supports it is enough, and a contradiction counts only if nothing supports it. A
reply that is cut off or malformed counts as "not enough evidence". A failure must never look like a clean result.

**The weak points to admit:** 9 mistakes is a tiny sample (the interval for 6 of 9 runs from 30% to 93%), an AI model judged
the sentences, and the same model writes and checks, so the two may share blind spots.

---

## 14. Live updates

**The problem.** Rebuilding everything to add one paper is wasteful, and an HNSW graph does not delete cleanly.

**The design:**

```mermaid
flowchart LR
    Q[Question] --> M[Main index: 500,000 papers, never changes]
    Q --> S[Small side index: new papers]
    M --> X[Remove hidden papers]
    X --> C[Combine by score]
    S --> C
    C --> O[Same merging as before]
```

- **Add:** the paper goes into the side index.
- **Delete:** its position goes on a *hidden* list (a **tombstone**). Nothing is removed from the main index.
- **Edit:** hide the old version and add the new one.

Search engines such as Lucene use a similar idea.

**Why BM25 was the hard part.** Rarity depends on the whole collection. If ten new papers are all about Kubernetes and are
scored among themselves, "kubernetes" looks like a *common* word. In the main index it is very rare. The scores would not be
comparable. So new papers are scored with the main index's word counts and average length. A test checks that a copy of an existing
paper gets exactly the same score in both. Embeddings don't have this problem, because a vector does not depend on other papers.

**The price:** word rarity is frozen until the next full rebuild.

**Details worth knowing:**

- **Asking for enough.** If 30 of the top 100 are hidden, 70 are left. The search asks for extra, and doubles the request until it has enough.
- **Snapshots.** An update builds a new version of the side index and swaps it in at the end. A search sees all of an
  update or none of it, and readers never wait for a lock.
- **Crash safety.** A change is saved to SQLite first and becomes searchable second. After a crash the index is rebuilt from the file.
- **Positions are never reused,** so an old result can never point to a different paper.

**The results.** After 11,500 changes to 100,000 papers, the hybrid top 10 was 99.6% the same as after a full rebuild, and no deleted paper was
returned. At 500,000 papers, adding one took 14 ms at the median. With 50,000 changes waiting, search p95 was 26 ms. The side
index compares every vector, so it slows down as it grows. Folding it into the main index is not automated.

---

## 15. Measuring search quality

You need questions, and for each question a list of the relevant papers (*relevance judgements*, or *qrels*).

| Metric | Question it answers |
|---|---|
| **Recall@10** | What share of the relevant papers is in the top 10? |
| **MRR@10** | How high is the *first* relevant paper? Average of 1 / its rank |
| **nDCG@10** | Are the most relevant papers near the top? **The main metric here** |

**nDCG by hand.** A question has two relevant papers: A with grade 2 and B with grade 1. The system returns `x, A, y, B`.

```
DCG    = sum of grade / log2(rank + 1)
       = 2 / log2(3)  +  1 / log2(5)   =  1.262 + 0.431  =  1.693
ideal  = 2 / log2(2)  +  1 / log2(3)   =  2.000 + 0.631  =  2.631     (A first, then B)
nDCG   = 1.693 / 2.631  =  0.643
```

The logarithm is a *discount*: a relevant paper counts for less the lower it sits. Dividing by the ideal order makes 1 the
best possible score for every question. For the same list, Recall@10 is 1.0, because both papers were found, and MRR is 0.5,
because the first relevant paper is second. **The three can disagree because they ask different things.**

**A score has no meaning on its own.** 0.537 on LitSearch is not worse than 0.730 on SciFact. The questions, collections and
labels differ. Only compare systems on the same benchmark.

**Checking the measuring tool.** Before anything was built, both baselines were compared with published scores: BM25 got 0.676
against 0.679, and the embedding model 0.712 against 0.713. If those had not matched, every later number would have been suspect.

**Pooling.** For the project's own 50 arXiv questions, nobody can judge 500,000 papers. The top 10 from every system were combined,
shuffled and judged, without saying which system found which. Papers outside the pool are unjudged, so a system that was not in the pool
can't be scored fairly later.

**Precision, recall and F1**, for the claim checker:

- *Precision:* of the pairs given this label, how many deserved it?
- *Recall:* of the pairs that deserved it, how many got it?
- *F1:* one number that is high only if both are.
- *Macro F1:* the plain average of F1 over the labels, so that a rare label counts as much as a common one. Here
  (0.772 + 0.596 + 0.808) / 3 = 0.725. The average hides that contradictions, at 0.596, are the weak spot.

---

## 16. Is the difference real? Statistics

System B scores 0.03 higher than system A on 300 questions. With another 300 questions, would it still win?

**Paired bootstrap.** Both systems answered the same questions, so take the difference for each one. Draw 300 questions at random
*with replacement*, average their differences, and repeat 10,000 times. The middle 95% of those averages is the interval.

- If it excludes zero, the improvement is unlikely to be luck.
- If it includes zero, **you don't know**. That is not proof that the systems are equal.

*Paired* matters: a hard question is hard for both systems, and taking differences cancels that out.

*Example:* on SciFact, hybrid beats dense search by 0.014 with an interval of -0.001 to +0.031. The project therefore says it beats dense
search on two benchmarks of three, not on all three.

**Resample the right thing.** One SciFact claim can appear in several pairs, and those pairs are not independent. For the claim checker, whole claims
are resampled. Otherwise the intervals would be too narrow.

**Intervals for counts.** For "6 of 9", an *exact binomial interval* gives 30% to 93%. Always say the interval with a number that small.

**McNemar's test** compares two checkers on the same sentences by looking only at where they disagree. The retrained checker caught 14 planted
mistakes that the old one missed, and lost none. If the two were equally good, a 14 to 0 split would have a probability of 2 × 0.5¹⁴ = 0.0001.

**Cohen's kappa** measures agreement between two judges after removing luck. The person and the AI agreed on 35 of 50 pairs, or 70%:

```
person said "relevant" for 40%, the AI for 26%
agreement expected by luck = 0.40 * 0.26 + 0.60 * 0.74 = 0.548
kappa = (0.70 - 0.548) / (1 - 0.548) = 0.34
```

70% sounds good until you see that luck alone would give 55%.

---

## 17. Keeping the evaluation honest

This part is what separates the project from most portfolio work.

**Data leakage** is when information from the test set reaches training. Scores go up, and real performance doesn't. What was done about it:

- **Splits are frozen** in a committed file, and tests check them.
- **Test data needs a deliberate flag.** Loading it without `final=True` raises an error.
- **The reranker, checker and compression test scripts refuse to run twice.** Peeking at the test set and adjusting is leakage too.
- **Repeated questions were removed.** Tests found 2 SciFact and 5 NFCorpus test questions repeated in training or dev data.
- **Shared papers were handled.** LitSearch questions with a relevant paper in common were kept on the same side of the split.
- **A hidden overlap was found.** The 300 SciFact test questions in the BEIR collection are the same as SciFact's own public *dev* claims.
  Anyone who tunes a claim checker on SciFact dev and tests retrieval on BEIR is reusing data.

**Why dev scores can't be trusted alone.** The teacher's gain on NFCorpus was significant on dev, +0.014. On test it was +0.000.
Choose the best of many options on dev, and part of what you choose is luck.

**Blind judging.** Judges did not know which system found a paper, and sentence labels were saved before any checker ran.

### The label problem

Two AI models made and checked nearly all the arXiv relevance labels. They agreed with each other at kappa 0.91 and 0.85. A person who
judged 50 of the same pairs agreed with one of them at only 0.34 (interval 0.07 to 0.58), and found many of the fields hard to judge.

Two things follow:

- **AI judges agreeing is weak evidence.** Models from one family can share the same mistakes.
- **Low agreement doesn't show who was right.** Some of it is the person's uncertainty.

So the labels were redrawn 500 times, as if the person had disagreed at that rate everywhere. "Hybrid beats BM25" survived in 84% of the
draws at 500,000 papers. "Reranked beats hybrid" survived in only 69%. The project therefore claims only the first one for arXiv, and
rests the rest on public benchmarks labelled by people.

**A further caution.** The 500,000-paper index contains the papers whose generated queries trained the reranker. The 50 test questions are
different, but this is one more reason not to lean on the reranker's arXiv score.

---

## 18. Measuring speed

**Percentiles, not averages.** p50 is the middle: half of searches are faster. **p95** is the time that 95% of searches beat. An average hides the slow
ones, and users remember those. The target was p95 under 50 ms for search.

**Measure what the user feels.** Benchmarks usually send queries back to back. People pause.

| p95 | Back to back | One second apart |
|---|---|---|
| Exact search, CPU | 57 ms | 55 ms |
| Exact search, GPU | 15 ms | **112 ms** |
| HNSW, CPU | 13 ms | **24 ms** |

Between queries, an idle laptop GPU drops to a low-power state with slow memory. Exact search has to read all 768 MB, which takes 92 ms in that
state instead of 3.5 ms. HNSW reads very little, so it barely notices. **In a normal benchmark the two look almost the same, and the GPU version never misses a paper, so it would have been the natural choice.**

The reranker runs on the GPU and suffers too: search plus reranking is 34 ms back to back and 255 ms after five-second pauses.

**Other rules:**

- **A guard refuses to time a busy machine.** The first measurements were thrown away because another program was using most of the memory.
- **Warm start.** Models are loaded and used once before timing.
- **Say what is included.** The 25 ms covers embedding the question, both searches, merging and fetching the papers. It excludes reranking and writing.
- **Sample size matters for p95 as well.** With 60 paused queries, p95 rests on about three of them.

---

## 19. Engineering practices and the web app

**The web app** ([app.py](../src/neuroindex/web/app.py)) is a small FastAPI server and one HTML page. Papers take milliseconds, writing takes seconds and checking takes
longer, so the server *streams*: it sends one JSON object per line as each piece is ready.

```
{"type": "papers", ...}   almost at once
{"type": "answer", ...}   after about 5 s
{"type": "check", ...}    one per sentence, as each finishes
{"type": "done", ...}
```

The total time is the same, but the reader has something to read straight away. If the language model is down, the papers still arrive.

**Security basics.** It listens only on `127.0.0.1`, so other computers can't reach it. Text from papers and from the model is inserted as text, never
as HTML, so an abstract can't inject a script.

**Practices worth pointing to:**

- **Reproducibility.** Downloads are pinned to exact versions, packages are locked, random seeds are fixed, and each result file made by the evaluation
  scripts records its settings, code version and hardware.
- **Atomic writes.** Large files are written under a temporary name and renamed at the end. An interrupted run never leaves half a file that looks complete.
- **Resumable jobs.** Embedding runs in chunks and continues where it stopped.
- **Tests aimed at silent failures.** A crash announces itself. A vector attached to the wrong paper doesn't, so the tests cover row order, leaks,
  metrics checked by hand, and replies that are cut off. There are 101 tests. On GitHub, 15 are skipped because they need the data or a GPU.
- **Tuned settings live in files.** Settings chosen on dev data are written to `configs/` by the tuning script and marked "do not edit by hand".

**Memory limits shaped the work.** The laptop has 8 GB of GPU memory. Too large a batch does not crash on Windows: it spills into slow system memory and crawls. Hence
the small batches and mixed precision.

---

## 20. The numbers to know

**Search quality** (nDCG@10, test data):

| | BM25 | Hybrid | Hybrid + reranker |
|---|---|---|---|
| LitSearch | 0.416 | 0.487 | **0.537** |
| SciFact | 0.677 | 0.726 | 0.730 (no clear change) |
| NFCorpus | 0.324 | 0.360 | 0.361 (no clear change) |

**Speed at 500,000 papers** (p95, with pauses): search 25 ms, search and rerank 255 ms. Writing takes about 5 s and checking 12 to 15 s.

**Everything else:**

| | |
|---|---|
| Reranker compared with its teacher | 25 times smaller, no clear difference on LitSearch |
| HNSW | 57 to 13 ms at p95, 98.0% of the final top 10 unchanged |
| Compression study | 768 to 24 MB, finds 98.6% of the true top 10 |
| Live updates | 99.6% of the top 10 same as a rebuild, 0 deleted papers returned |
| Claim checker | 6 of 9 real mistakes, 33 of 41 planted, 8% false alarms |
| Answers | 50 of 50 answered, 10 of 10 off-topic refused, 0 of 277 invented citations |

**Never say a number without its catch:**

| If you say | Also say |
|---|---|
| "29% better than BM25" | On LitSearch. The reranker did not clearly help on the biomedical sets |
| "25 ms search" | Before reranking |
| "24 MB" | A study, and it needs 192 MB on disk |
| "6 of 9" | A small sample, judged by an AI |
| "0.725 macro F1" | On SciFact. It did not carry over to generated answers |

---

## 21. What went wrong, and the lessons

These make better interview answers than the successes.

| What happened | The lesson |
|---|---|
| A claim checker that scored 0.73 on its benchmark caught none of the real mistakes at first | Test on the data you will really see |
| Retraining on planted mistakes barely helped with real ones | A model learns what you show it. Look at real failures before making data |
| The off-the-shelf reranker did not beat hybrid search | "Add a reranker" is a hypothesis, not a fact |
| A gain that was significant on dev vanished on test | Read the test set once, at the end |
| Exact GPU search looked fine in the benchmark and was far too slow for real users | Measure the way people use it |
| A shortlist of 400 was enough on small sets and failed at 500,000 | Check tuning at full size |
| Tuning the merge settings gave nothing reliable | Defaults are often fine. Report that too |
| The first timings were contaminated by another program | Automate the check, don't rely on remembering |
| The search matched "research papers" in polite requests | Read individual errors. An average won't show you |
| 50 human labels were overlooked while the write-up said that none existed | Check your data before you describe it |
| Two AI judges agreed almost perfectly, and a person didn't agree with them | Agreement between similar judges is not accuracy |

---

## 22. Limits, alternatives and next steps

**The limits that matter most:**

- The arXiv relevance labels and all sentence judgements come mostly or entirely from AI models.
- The checker misses about a third of the writer's own mistakes, measured on 9.
- The reranker helps on computer science questions, not on biomedical ones.
- Only abstracts are searched. A detail found only in the full paper can't be found or checked.
- The corpus is a random 500,000 papers, so well-known ones may be missing.
- Search always returns something, even for nonsense. Only the answer writer can refuse.

**What was left out, and why:**

| Alternative | What it is | Why not here |
|---|---|---|
| Vector database (Qdrant, Milvus) | A server that stores and searches vectors | One machine is enough, and it would hide the parts this project studies. A good choice for a team or many users |
| SPLADE | A model that expands text with related words, then searches like BM25 | Another model to run. Hybrid search already covers both kinds of match |
| ColBERT | Keeps one vector per token and compares them all | More accurate than one vector, but needs far more storage |
| Full-paper PDFs | Search the whole text | Needs parsing and chunking, and a larger index |
| A hosted language model | Better writing and checking | It would no longer run on one laptop, and would cost money per question |
| Fine-tuning the embedding model | Adapt the first stage to this field | All 500,000 embeddings would have to be redone. The reranker was the cheaper place to start |

**If it had to serve many users:** put search and the language model on separate machines, keep the GPU busy by batching requests, cache repeated questions,
use a database built for many writers, rebuild the main index on a schedule, and log which flags people agree with.

**What to do next:** more human labels, a different model as the checker, automatic merging of the side index, and a "nothing relevant found" cutoff.

---

## 23. Practice questions

Answer out loud before you open each one.

### Search

<details><summary>Why combine keyword and embedding search?</summary>

They fail on different questions. BM25 is strong on exact terms and blind to synonyms. Embeddings handle paraphrases and can miss exact names. Together they
beat BM25 on all three benchmarks and beat dense search clearly on two. On SciFact the lead over dense search could be chance.
</details>

<details><summary>Why merge by rank instead of adding the scores?</summary>

The scores are on different scales. BM25 has no upper limit and cosine similarity can't exceed 1. Ranks are always comparable, and there is nothing to
calibrate. The cost is that ranks throw away *how much* better one result is than the next.
</details>

<details><summary>What do k1 and b do in BM25?</summary>

`k1` sets how quickly repeated words stop adding score. `b` sets how strongly long documents are penalised. They were tuned on dev data, and the whole range
made a difference of only 0.011.
</details>

<details><summary>How does HNSW work, and what does it cost?</summary>

It is a layered graph linking each vector to near neighbours. A search takes long jumps in the upper layers and finishes with a careful local search. It
costs some misses (2.5% of the true top 100), build time, and more memory than the plain vectors. Raising `efSearch` trades speed for fewer misses.
</details>

<details><summary>Why not use the GPU for vector search?</summary>

Back to back it looked fine: 15 ms, with no misses. With one-second pauses it took 112 ms, because an idle laptop GPU slows its memory down. HNSW took 24 ms. On a server that is always busy, the answer could be
different.
</details>

### Reranking

<details><summary>What is the difference between a bi-encoder and a cross-encoder?</summary>

A bi-encoder encodes the question and document separately, so documents can be encoded in advance. A cross-encoder reads both together, which is more accurate, but
needs one model run per document for every question. So the first searches everything, and the second reorders the top 20.
</details>

<details><summary>What is a hard negative, and what can go wrong with it?</summary>

A wrong answer that looks right, taken from high search results. The risk is a false negative: a paper marked wrong that is really a good answer. The guards were to skip
the top 3 and drop papers too similar to the right one. Distillation then dealt with the ones that remained.
</details>

<details><summary>Why did distillation work better than right/wrong labels?</summary>

The labels assumed one right paper for each query, and for plain-language queries the teacher preferred a different one 49% of the time. Soft scores let several papers be good at once.
LitSearch went from 0.522 to 0.537, with an interval on the gain of +0.002 to +0.028.
</details>

<details><summary>Why did the reranker not help on SciFact and NFCorpus?</summary>

It showed no clear change there. Both are biomedical, and nearly all the training queries were about computer science. NFCorpus was left out of training on purpose. That explanation is likely but was not
tested separately.
</details>

### Answers and checking

<details><summary>How do you stop the model from making things up?</summary>

You can't fully. The project lowers the risk in layers: the model sees only retrieved abstracts, must cite a source for every sentence in a fixed format, can refuse, and each sentence is then
checked. The checker still misses about a third of real mistakes, so the app shows its reasons and says that the checks are not perfect.
</details>

<details><summary>Your checker had a macro F1 of 0.73. Why did you replace it?</summary>

It didn't carry over. On real answers it caught 0 of 3 mistakes, and all 5 flags were false alarms. The writer's typical mistake was crediting a true statement to the wrong method, which
the training data didn't contain. Asking the language model to list the differences before judging caught 6 of 9.
</details>

<details><summary>Only 32% of the flags are right. Isn't that bad?</summary>

Mistakes are rare, about 5% of sentences, so even a low false alarm rate produces more false flags than true ones. A flag means "look at this one", and the reason lets the reader decide in
a few seconds. The alternative is reading every source.
</details>

<details><summary>Isn't it a problem that the same model writes and checks?</summary>

Yes, it may share its own blind spots. It checks one sentence against one source with a different prompt, which is an easier task than writing, and it measured better than the separate trained model. Testing a second model
is one of the next steps.
</details>

### Evaluation

<details><summary>Explain nDCG@10 to someone who doesn't know it.</summary>

It scores a list of ten results. Each relevant result earns points, more if it is more relevant and fewer the lower it sits. The total is divided by the best possible total, so 1 is perfect.
</details>

<details><summary>How do you know the improvement isn't luck?</summary>

A paired bootstrap over the test questions. For the reranker on LitSearch the gain is 0.050, with a 95% interval of 0.032 to 0.068, which excludes zero. Where an interval includes zero, the write-up says so.
</details>

<details><summary>How did you avoid leaking test data?</summary>

Frozen splits, a flag needed to load test data, and test scripts that refuse to run twice from the reranker onwards. Tests look for repeated questions and shared papers. They found seven repeated questions, and that BEIR's SciFact test set is SciFact's public dev set.
</details>

<details><summary>Can you trust labels made by an AI?</summary>

Not on their own. Two AI judges agreed at kappa 0.91, but a person agreed with one of them at only 0.34, and found many topics hard to judge. So the main claims rest on benchmarks labelled by people, and only the most robust arXiv finding
is claimed.
</details>

### Design

<details><summary>Why is updating BM25 harder than updating the vectors?</summary>

A vector depends only on its own paper. A BM25 score depends on how rare each word is in the whole collection. New papers are therefore scored with the main index's statistics, so that the scores can be compared.
</details>

<details><summary>How would you scale this to 100 million papers?</summary>

The vectors alone would be about 154 GB, so compression would matter: binary vectors would take about 5 GB in memory, with a shortlist rechecked from disk. I would split the index over several machines, search the parts in parallel and merge
by score. The shortlist size would have to be tuned again, because the right size grew with the collection here. These are estimates: nothing above 500,000 papers was tested.
</details>

<details><summary>What would you do differently?</summary>

Collect human labels at the start, test the claim checker on real generated sentences before training anything, and time things with pauses from the first day.
</details>

---

## 24. Exercises

The first three need only pen and paper.

1. **RRF.** Paper X is 3rd in BM25 and 40th in dense search. Paper Y is 20th in both. With `k = 30` and weights 1 and 2, which wins?
2. **nDCG.** Take the example in Part 15 and swap `x` and `A`, so that the system returns `A, x, y, B`. What is the new score?
3. **Base rates.** Suppose 20% of sentences had mistakes instead of 5%, with the same recall (67%) and false alarm rate (8%). What share of flags would be right?
4. **Read the code.** In [fusion.py](../src/neuroindex/retrieval/fusion.py), find where ties are broken. Why does that matter for repeatable results?
5. **Break it.** Remove `QUERY_PREFIX` in [dense.py](../src/neuroindex/retrieval/dense.py) and run `python scripts/benchmark.py tune`, which
   uses dev data only. How much does the `dense` line lose? This rewrites `configs/stage1.yaml` and `results/benchmark_dev.json`, so undo everything
   with git afterwards.
6. **Build something.** Add a "nothing relevant found" cutoff. Which score would you use, how would you choose the threshold, and on which data?

<details><summary>Answers to 1 to 3</summary>

1. X = 1/33 + 2/70 = 0.0589. Y = 1/50 + 2/50 = 0.0600. **Y wins, just**: steady agreement beats one high rank.
2. DCG = 2/log2(2) + 1/log2(5) = 2.000 + 0.431 = 2.431. Divided by 2.631, that is **0.924**, up from 0.643.
3. Of 100 sentences, 20 are wrong and 13.4 of those are caught. Of the 80 good ones, 6.4 are flagged. 13.4 / 19.8 = **68%**, up from 32%.
   The checker is the same. Only the base rate changed.
</details>

---

## 25. Glossary

| Term | Meaning |
|---|---|
| **Ablation** | Removing or adding one part at a time to see what it contributes |
| **ANN** | Approximate nearest neighbour search: faster, with a few misses |
| **Attention** | The part of a transformer that lets each token look at the others |
| **Base rate** | How common something is before you test for it |
| **Bi-encoder** | Encodes question and document separately |
| **BM25** | The standard keyword scoring formula |
| **Bootstrap** | Estimating uncertainty by resampling your own data |
| **Contrastive learning** | Training that pulls matching pairs together and pushes others apart |
| **Corpus** | The collection of documents being searched |
| **Cosine similarity** | How closely two vectors point the same way, up to 1 |
| **Cross-encoder** | Reads question and document together and gives one score |
| **Data leakage** | Test information reaching training |
| **Dense search** | Search with embeddings |
| **Dev split** | Data used to choose settings |
| **Distillation** | Training a small model to copy a larger one |
| **Distribution shift** | Real data differing from the training data |
| **Embedding** | A vector that stands for a text's meaning |
| **F1** | One number combining precision and recall |
| **False negative (training)** | A good answer wrongly marked as bad |
| **Hamming distance** | The number of bits that differ |
| **Hard negative** | A wrong answer that looks right |
| **HNSW** | A layered graph for fast vector search |
| **Hybrid search** | Keyword and embedding search together |
| **IDF** | Inverse document frequency: the rarity part of BM25 |
| **Inverted index** | For each word, the documents that contain it |
| **Kappa** | Agreement between judges with luck removed |
| **Listwise loss** | Training on a whole group of candidates at once |
| **Macro average** | An average that counts every class equally |
| **MRR** | Average of 1 / rank of the first relevant result |
| **nDCG** | A ranking score that rewards relevant results near the top |
| **NLI** | Deciding whether one text implies or contradicts another |
| **ONNX** | A file format for running models without their training framework |
| **p95** | The time 95% of requests beat |
| **Pooling (evaluation)** | Judging only the top results of several systems |
| **Precision** | Of what was flagged or returned, how much was right |
| **Qrels** | The list of which documents are relevant to which question |
| **Quantisation** | Storing numbers with fewer bits |
| **RAG** | Writing an answer from retrieved documents |
| **Recall** | Of what should have been found, how much was |
| **Reranker** | A slower model that reorders the first results |
| **Rescoring** | Rechecking a shortlist with more precise vectors |
| **RRF** | Reciprocal Rank Fusion: merging lists by position |
| **Softmax** | Turns scores into shares that add up to 1 |
| **Stemming** | Cutting words down to a common root |
| **Structured output** | Forcing a language model to reply in a fixed format |
| **Temperature** | How random a language model's word choice is |
| **Tombstone** | A mark that says "deleted" without removing the data |

---

## 26. Further reading

In a sensible order. Read the abstract and the main figure first.

- **Transformers:** [Attention Is All You Need](https://arxiv.org/abs/1706.03762) and [BERT](https://arxiv.org/abs/1810.04805)
- **BM25:** Robertson and Zaragoza, *The Probabilistic Relevance Framework: BM25 and Beyond* (2009)
- **Embeddings for search:** [Sentence-BERT](https://arxiv.org/abs/1908.10084) and [C-Pack](https://arxiv.org/abs/2309.07597), the paper behind the bge models
- **HNSW:** [Efficient and robust approximate nearest neighbor search](https://arxiv.org/abs/1603.09320)
- **RRF:** Cormack, Clarke and Büttcher, *Reciprocal Rank Fusion outperforms Condorcet and individual rank learning methods* (2009)
- **Reranking:** [Passage Re-ranking with BERT](https://arxiv.org/abs/1901.04085)
- **Distillation:** [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531)
- **RAG:** [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401)
- **The benchmarks:** [BEIR](https://arxiv.org/abs/2104.08663), [SciFact](https://arxiv.org/abs/2004.14974) and [LitSearch](https://arxiv.org/abs/2407.18940)
