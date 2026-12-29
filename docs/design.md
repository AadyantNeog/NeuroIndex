# Why it is built this way

Each choice, the alternative, and the measurement behind it. Terms are explained where they first appear.

## Search

**Two kinds of search.** *BM25* scores papers by the question's words, counting rare words for more. It is hard to beat
on exact terms and blind to synonyms. *Dense* search turns text into 384 numbers (an *embedding*) placed so that
similar meanings sit close together. It handles paraphrases and can miss an exact name. They fail on different
questions, so together they beat either alone on all three benchmarks (the lead over dense search on SciFact
could be chance).

**Merging by rank, not score.** BM25 scores have no upper limit and embedding similarities do, so adding them lets one
drown out the other. *Reciprocal Rank Fusion* gives each paper `1 / (k + rank)` from each list and adds those.
Tuning `k` and the weights gave no reliable gain over the defaults.

**An approximate index, but only after exact search missed the target.** Comparing a question with all 500,000 vectors
took 57 ms at p95 (the time 95% of searches beat). *HNSW* links each vector to its near neighbours and walks that
graph. It misses 2.5% of the true top 100 and changes 2% of the final top 10. Evaluation still uses exact search, so no
score depends on index settings.

**Measured with pauses.** Back to back, exact search on the GPU took 15 ms and HNSW 13 ms. With one second between queries it
took 112 ms, because an idle laptop GPU lowers its memory speed. HNSW reads little memory, so it stayed at 24 ms.

## Reranking

**A second, slower reader.** The embedding model reads the question and the paper separately. A *cross-encoder* reads them
together, which is more accurate and far too slow for 500,000 papers, so it only reorders the top 20.

**Training data had to be made.** Few public training questions were left once those sharing papers with the test sets were
removed: 402. A local language model wrote about 12,000 more. Each was paired with *hard negatives*, papers that rank
highly but are not the source. Random papers would be too easy.

**Distillation fixed the labels.** Hard negatives assume one right answer. A larger reranker, used as a teacher, preferred a
different paper for 49% of the plain-language questions. The small model now learns the teacher's graded scores, and
shows no clear difference from it on LitSearch at 1/25 of the size.

**The search order still counts.** Combining the reranker's order with the search order worked better on dev data than
trusting the reranker alone.

## Answers and checking

**Citations as data.** The language model must reply with a list of sentences, each with its source numbers, or say that the
papers do not answer the question. Nothing has to be parsed out of prose, and an invented citation is easy to spot. None
appeared in 277 sentences.

**Why not a dedicated checking model?** That was the plan. *Natural language inference* models judge whether one text
supports, contradicts or says nothing about another. Fine-tuned on SciFact, one went from 0.43 to 0.73 macro F1 (the
average over the three labels). On generated answers it caught 0 of 3 mistakes. The writer's mistakes were a kind the
training data did not have: true statements credited to the wrong method.

**What worked was the question, not the model.** Asked only for a verdict, the language model caught 47% of planted mistakes on
held-out papers. Made to copy the closest source text and list the differences first, it caught 85%. Asking twice in
different words, and flagging only when both object, roughly halves the false alarms.

**The reason is always shown.** Mistakes are rare, so most flags are false alarms: 6 of 19 were right on ordinary sentences.
A flag is useful only if the reader can judge it in a few seconds.

## Changing the corpus

**The main index is never edited.** New papers go into a small side index, deleted ones onto a hidden list, and an edit is
both. Search engines such as Lucene use a similar design.

**Keyword scores were the hard part.** BM25 weighs a word by how rare it is in the whole collection. Scored among
themselves, new papers get different weights and cannot be compared with old ones. They are scored with the main index's
statistics instead, and a test checks that a copy of an old paper scores the same in both.

## Compression

**int8 and binary.** int8 stores one byte per number instead of four. Binary stores one bit: above or below average. Binary
alone finds 36% of the true top 10. Rechecking a shortlist of 4,000 with int8 vectors from disk brings that to 98.6%, in 24
MB instead of 768 MB.

**It is not switched on.** 768 MB fits comfortably. The study shows what all 3.2 million arXiv papers would take: about 155 MB in
memory instead of 5 GB.

## Keeping the evaluation honest

- **Each experiment reads the test sets once.** From stage 2 on, the test scripts refuse to run again. A teacher's gain that was significant on dev data
  vanished on test, which is why this matters.
- **Leaks are tested for.** The checks found seven test questions repeated in training or dev data, and showed that BEIR's
  SciFact test questions are SciFact's public dev claims.
- **Intervals come from resampling questions** (a *paired bootstrap*). If the interval includes zero, the difference could be
  chance and is described that way.
- **Judges do not see which system found a paper,** and judge before any checker runs.
- **AI labels are not treated as human ones.** Two AI judges agreed at kappa 0.91 and 0.85, where 0 is chance and 1 is perfect.
  A person agreed with one of them at 0.34 (95% interval 0.07 to 0.58, 50 pairs), and found many of the fields hard to judge.
  Low agreement therefore shows that the labels are uncertain, not that the AI was wrong. When the labels were redrawn at that rate of disagreement, only "hybrid beats keyword search"
  held up well, so the other arXiv findings are not claimed.

## Left out on purpose

SPLADE and ColBERT (other ways to match text), full-paper PDFs, user accounts and anything distributed. No measurement showed
a need for them. A vector database such as Qdrant would have replaced much of the search code, and hidden the parts this
project is meant to examine.

## What I would do next

1. Have two people label the arXiv questions and the generated sentences. This is the weakest part of the evidence.
2. Test a second language model as the checker, so that the writer does not check its own work.
3. Fold the side index into the main one automatically.
4. Add a "nothing relevant found" cutoff for search. The answer writer already refuses.
