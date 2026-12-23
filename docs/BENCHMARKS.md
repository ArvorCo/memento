# Benchmarks

> Retrieval quality and latency are release criteria. A fluent answer cannot
> excuse a missed source.

[← Documentation](README.md) · [Retrieval design](RETRIEVAL.md) ·
[Development](DEVELOPMENT.md) · [Releasing](RELEASING.md)

## Current development baseline

Measured on 2026-08-19 with optimized arm64 macOS binaries against a frozen
snapshot of a private, real-world personal memory corpus:

- 2,869 supported non-empty source documents; 2,868 parsed by the baseline
- 24,563 indexed chunks
- 27,374,503 corpus bytes; SHA-256 `b671a5cf…63b81`
- 30 manually curated English and Portuguese questions
- one complete warm-up pass and five measured observations per question
- CPU-only lexical, metadata, graph, temporal, and spectral signals
- no hosted embedding or LLM call

The before and after runs used the same dataset SHA-256, corpus SHA-256, and
persisted Memento store. `v0.2.0` is commit `321942b`; v0.2.1 contains the
retrieval change described in this document.

| Metric | v0.2.0 | v0.2.1 | Fielded BM25 | v0.2.1 vs v0.2.0 |
| --- | ---: | ---: | ---: | ---: |
| hit@5 | 86.7% | 100% | 73.3% | +13.3 pp |
| mean reciprocal rank | 0.793 | 1.000 | 0.650 | +0.207 |
| result-term recall | 0.940 | 0.980 | 0.947 | +0.040 |
| answer-term recall | 0.747 | 0.760 | n/a | +0.013 |
| query latency p50 | 13.5 ms | 14.8 ms | 1.7 ms | +1.3 ms |
| query latency p95 | 16.2 ms | 17.6 ms | 2.0 ms | +1.4 ms |

Initial ingest took 4.51 seconds for 2,869 files and produced a 38 MiB store.
After restart and a warm query, the daemon used approximately 703 MiB RSS.
RSS is a steady-state observation, not a peak-memory measurement.

These numbers are a regression snapshot, not a universal search claim. Thirty
questions cover known failure classes and remain inadequate for estimating
performance across every vault, language, or query type. Raw cases and reports
stay private because the source corpus is personal.

The final unreleased retrieval build was also rerun on 2026-08-20 against the
live, expanded version of that vault: 2,877 discovered documents, 2,876 parsed
documents, 24,600 indexed chunks, and 27,432,586 corpus bytes (SHA-256
`56259e6b…937e`). On the same 30 questions it retained 100% hit@5 and 0.980
result-term recall, with MRR 0.967, answer-term recall 0.727, 13.5 ms p50, and
15.9 ms p95. Fielded BM25 remained at 73.3% hit@5 and 0.650 MRR. The only
non-top-one result placed the curated Nubank research note second behind the
canonical tier-one targets document. Because the live corpus fingerprint
changed, this run is evidence of current-vault robustness, not a same-corpus
replacement for the frozen comparison above.

## Reproduce the public baselines

The checked-in [public benchmark manifest](../tools/benchmarks/public_benchmarks.json)
pins each upstream dataset to an immutable revision, records its license and
SHA-256, and defines the accepted non-latency metrics plus ranking fingerprints.
One cross-platform command downloads, verifies, builds, runs, and checks a full
track:

```bash
uv run python -m tools.benchmarks.public_benchmarks list
uv run python -m tools.benchmarks.public_benchmarks run longmemeval
uv run python -m tools.benchmarks.public_benchmarks run locomo
```

The runner never redistributes either dataset and refuses to replace a local
file whose SHA-256 differs unless `--force` is explicit. Full runs fail when a
metric or ranking fingerprint differs from the accepted `0.3.0` baseline;
latency is reported but excluded from bit-for-bit verification because it is
hardware-dependent. Use `--limit 10` for a fast plumbing smoke test, or verify
an existing full report without rerunning retrieval:

```bash
uv run python -m tools.benchmarks.public_benchmarks verify locomo \
  --report research/reports/locomo-public.json
```

Datasets and raw reports remain under the ignored `research/` directory. The
manifest contains only public provenance, aggregate expectations, and hashes;
it contains no vault text, questions, or personal paths.

## Public LongMemEval-S baseline

Memento also has a reproducible, CPU-only session-retrieval track for the
[LongMemEval](https://github.com/xiaowu0162/LongMemEval) public benchmark. It
uses `longmemeval_s_cleaned.json` with SHA-256
`d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442`.

Measured on 2026-08-20 with optimized arm64 macOS binaries:

- 500 public questions in the downloaded dataset
- 419 retrieval-scored questions
- 30 abstention questions excluded because they have no relevant session
- 51 questions without a user-side target excluded exactly as the upstream
  flat-retrieval evaluator does
- one fresh Memento store and session corpus per question
- session granularity, user messages only, labeled by `answer_session_ids`
- no embedding model, hosted API, LLM judge, or GPU
- Memento ranking SHA-256:
  `84f92ae9bd4a9986ae792834adb4cf11013726fcf38269e7d630a4bd6c4e0435`

| Metric | Memento | Official-compatible flat BM25 | Delta |
| --- | ---: | ---: | ---: |
| Recall-any@1 | 86.2% | 72.8% | +13.4 pp |
| Recall-any@5 | 98.8% | 90.2% | +8.6 pp |
| Recall-any@10 | 99.3% | 92.8% | +6.4 pp |
| Recall-all@5 | 85.2% | 73.3% | +11.9 pp |
| Recall-all@10 | 93.8% | 80.9% | +12.9 pp |
| nDCG@10 | 0.914 | 0.798 | +0.116 |
| MRR@10 | 0.912 | 0.801 | +0.111 |
| warm query p50 | 2.31 ms | 1.09 ms | +1.22 ms |
| warm query p95 | 3.14 ms | 1.43 ms | +1.71 ms |

The BM25 implementation mirrors LongMemEval's `rank_bm25.BM25Okapi` protocol,
including whitespace tokenization and per-question indexes. Its aggregate
Recall-any@5 and nDCG@10 were independently reproduced with upstream
`rank-bm25==0.2.2` before recording the comparison.

Memento reached 100% Recall-any@5 on knowledge updates, user facts, the small
scoreable assistant subset, preferences, and multi-session questions. Temporal
reasoning reached 96.1%. Preference nDCG@10 was 0.872 versus 0.584 for BM25;
multi-session Recall-all@10 was 91.7% and macro session recall@10 was 97.1%.

The first benchmark-guided fix expanded English conversational stop terms.
This moved preference Recall-any@5 from 56.7% to 70.0% and overall
Recall-any@5 from 94.7% to 95.2%. A second, generic morphology pass groups
singular, plural, and common verb forms; preference Recall-any@5 reached 73.3%
and overall Recall-any@5 reached 96.7%. The sparse eigensolver was also made
deterministic after the benchmark exposed cross-run rank drift: two independent
419-question runs produced zero ranking differences.

The next ablation exposed a runtime bug: learning cached eigenvectors but did
not publish the consolidated sparse matrix required by cached spectral
retrieval, so semantic expansion was silently unavailable after a fresh sync.
Activating it recovered a generic movie request whose memory only mentioned a
stand-up comedy special and a phone-battery question whose memory mentioned a
portable power bank. Unconstrained expansion also displaced good evidence on
counting, comparison, ordering, and relative-time questions because token
association does not model those operators.

The first bounded fusion therefore treats spectral expansion as document-level
recall: it cannot rerank a document with direct evidence, cannot seed graph
propagation, and enters after a protected three-document lexical prefix.
Structured queries skip expansion entirely. Against the prior deterministic
run, exactly those two previous misses changed: preference Recall-any@5 moved
from 73.3% to 80.0%, overall Recall-any@5 from 96.7% to 97.1%, and nDCG@10 from
0.893 to 0.896, without regressing an existing case. A second full run
reproduced all 419 rankings exactly.

The dense comparison then isolated another failure mode: recommendation
questions often contain more conversational scaffolding than subject matter.
Memento now keeps the complete utterance as its primary view and adds a second
corpus-local view containing only subject terms. Semantic scores merge by
maximum. When scaffolding outnumbers subject terms by at least two to one, the
subject receives a bounded `3×` lexical weight; focused questions keep their
established ranking.

This multi-view change recovered recommendations for medical-AI publications
and a cocktail based on prior mixology experience, while moving a show/movie
memory from rank four to rank three. Those were the only three relevant
rankings changed across 419 cases: there were two Recall-any@5 gains and zero
losses. Preference Recall-any@5 moved from 80.0% to 86.7%, overall
Recall-any@5 from 97.1% to 97.6%, and nDCG@10 from 0.896 to 0.899. Two complete
runs reproduced the checksum above exactly.

The remaining failures exposed a category-to-instance gap that a small personal
corpus cannot reliably learn from co-occurrence alone: queries used words such
as `photography accessories`, `siblings`, `musical instruments`, or
`homegrown ingredients`, while the relevant memories named cameras, sisters,
guitars, basil, and tomatoes. Memento now applies a compact directional lexical
ontology at query time. Broad families are context-gated, alternatives count as
one disjunctive concept, and terms absent from the local vocabulary do no work.
It does not rewrite documents or pretend to be a universal thesaurus.

This recovered all four remaining preference misses. Preference Recall-any@5
moved from 86.7% to 100%, nDCG@10 from 0.722 to 0.872, and MRR from 0.588 to
0.672; warm p50 remained 2.79 ms. The same families improved multi-session
coverage for siblings, doctors, instruments, and furniture.

Aggregation questions also receive a bounded local token-graph diffusion. With
restart distribution (r), degree-normalized transition matrix (P), and
restart probability \(\alpha=0.35\), four deterministic steps compute:

\[
x_{i+1}=\alpha r+(1-\alpha)P^Tx_i
\]

Only a bounded frontier survives, stopword hubs are filtered, and the resulting
documents remain in the protected recall-only lane. On 121 multi-session cases,
the combined lexical families and diffusion moved Recall-any@5 from 99.2% to
100%, Recall-all@10 from 86.8% to 91.7%, macro session recall@10 from 93.7% to
97.1%, and nDCG@10 from 0.882 to 0.899. It gained relevant top-ten sessions in
six cases and lost none. Enabling the diffusion for recommendations changed no
ranking while roughly doubling their query cost, so that ablation was rejected.

The final 419-case run improved over the prior multi-view baseline by 1.19
percentage points at Recall-any@5, 2.39 points at Recall-all@10, and 0.0157
nDCG@10. It gained five Recall-any@5 cases with no loss, and gained ten
Recall-all@10 cases with no loss. A complete repeat reproduced both Memento and
BM25 ranking checksums exactly.

### Native timestamp-aware diagnostic

The upstream flat retrieval protocol indexes user text but not session
timestamps. Memento preserves that behavior by default so the public score
remains comparable. A separate `--timestamp-aware` diagnostic encodes
`haystack_dates` as source metadata and supplies `question_date` as an explicit
`reference_date`; the daemon resolves `today`, `yesterday`, `N days/weeks/
months/years ago`, and named weekdays in English and Portuguese.

Across 127 temporal questions, the official flat track reached 96.1%
Recall-any@5, 0.865 nDCG@10, and 0.883 MRR. The native diagnostic reached
96.9%, 0.866, and 0.904 respectively, with p50 moving from 1.45 to 1.52 ms. Its
`Recall-all` is not a replacement public metric: some LongMemEval cases label
the historical sequence used to infer a date, while timestamp-aware retrieval
can correctly promote only the final dated session. Reports therefore record
which side received timestamp metadata and label this track as a diagnostic.

An initial full run found one regression: “How many months ago?” had been
misclassified as a category aggregation and activated token diffusion. The
intent detector now separates elapsed-time questions from aggregation; the case
returned from rank six to its prior rank four before the final baseline was
accepted.

Reproduce the full run through the pinned public manifest:

```bash
uv run python -m tools.benchmarks.public_benchmarks run longmemeval
```

The default report is `research/reports/longmemeval-public.json`. Use the native
`memento-research benchmark longmemeval` command documented by `--help` for a
`--question-type` ablation or `--question-id <id> --keep-work` failure
inspection. Generated corpora, isolated stores, progress logs, and raw reports
remain under the ignored `research/` directory. Every report includes
`memento_ranking_sha256`; identical corpora, queries, and builds must produce
the same digest even though measured latency naturally varies.

Run the separate temporal diagnostic with:

```bash
target/release/memento-research benchmark longmemeval \
  --dataset research/benchmarks/longmemeval/longmemeval_s_cleaned.json \
  --question-type temporal-reasoning \
  --timestamp-aware \
  --top-k 10 \
  --report research/reports/longmemeval-s-temporal-native.json
```

### Optional dense-embedding reference

The same selected cases can be compared with a modern dense retriever without
adding an embedding dependency to Memento itself. The optional runner uses the
384-dimensional [`BAAI/bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5)
model through [FastEmbed](https://qdrant.github.io/fastembed/) and ONNX Runtime's
CPU provider. It encodes user-only sessions with `passage_embed`,
queries with `query_embed`, and performs exact cosine search rather than an
approximate vector index:

```bash
uv run tools/benchmarks/longmemeval_dense.py \
  --dataset research/benchmarks/longmemeval/longmemeval_s_cleaned.json \
  --memento-report research/reports/longmemeval-public.json \
  --report research/reports/longmemeval-s-bge-small.json
```

The Memento report acts as the selection manifest, so the comparator refuses a
different dataset fingerprint and evaluates the exact same question IDs,
session values, relevance labels, and cutoffs. The script pins its inference
dependencies, records the downloaded model revision, and checkpoints vectors by
passage SHA-256 in an ignored SQLite cache. Interrupted runs resume without
re-encoding completed passages; queries are always encoded live for latency
measurement. This baseline is intentionally optional because the model runtime
and weights are research costs, not Memento product dependencies.

The full 419-case comparison was measured on 2026-08-20 on the same arm64
macOS host as the Memento run above. Both systems ranked the same user-only
session values with exact search; BGE truncates each session to its documented
512-token input limit, while Memento indexes the complete session as chunks.

| Metric | Memento | BGE-small, ONNX CPU | Delta |
| --- | ---: | ---: | ---: |
| Recall-any@1 | 86.2% | 83.5% | +2.7 pp |
| Recall-any@5 | 98.8% | 95.9% | +2.9 pp |
| Recall-any@10 | 99.3% | 97.6% | +1.7 pp |
| Recall-all@5 | 85.2% | 84.2% | +1.0 pp |
| Recall-all@10 | 93.8% | 93.1% | +0.7 pp |
| nDCG@10 | 0.914 | 0.882 | +0.032 |
| MRR@10 | 0.912 | 0.890 | +0.022 |
| warm query p50 | 2.41 ms | 2.84 ms | -0.43 ms |
| warm query p95 | 3.10 ms | 4.08 ms | -0.98 ms |

Memento produced 14 exclusive Recall-any@5 hits and BGE produced seven. The
dense ranking SHA-256 was
`ad64914fcb68ef99f0bc9eaef5cfc0c64d6ef397a616fe6c281238c15b45e767`;
a cache-only rerun reproduced it exactly.

The aggregate hides a useful split. Memento led Recall-any@5 on user facts
(100% versus 95.3%), knowledge updates (100% versus 98.6%), temporal reasoning
(96.1% versus 94.5%), multi-session questions (100% versus 98.3%), and
preferences (100% versus 86.7%). The compact contextual ontology also reversed
the previous preference-ordering gap: nDCG@10 is now 0.872 for Memento versus
0.850 for BGE. These BGE values come from the unchanged exact dense ranking over
the same 419 cases; only Memento's benchmark-guided ranking changed.

The cost profile is material. Encoding 14,568 previously uncached unique
sessions took 865 seconds with eight CPU threads; 1,390 vectors had already
been cached by the preference ablation. The repeat loaded all 15,958 vectors
and observed 2.87 GiB peak RSS in the Python comparator, including its runtime
and in-memory corpus. These are comparator measurements, not intrinsic lower
bounds for vector search: the runner favors auditability and exact ranking over
memory optimization, and it deduplicates identical sessions across questions
whereas the isolated Memento protocol creates a fresh store per question.

One benchmark-guided spectral ablation was deliberately rejected. Replacing
the existing projection score with cosine similarity in the conventional
adjacency spectral embedding `U|Λ|¹⁄²` reduced preference Recall-any@5 from
80.0% to 76.7%, losing one case and gaining none. Mathematical plausibility is
not sufficient evidence for a production ranking change.

## Public LoCoMo baseline

The second public track uses the ACL 2024
[LoCoMo](https://github.com/snap-research/locomo) benchmark to test a different
memory shape: ten persistent, very long conversations queried at individual
dialog-turn granularity. The official `locomo10.json` used here has SHA-256
`79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4`.

Measured on 2026-08-20 with optimized arm64 macOS binaries:

- 5,882 public dialog turns across ten isolated conversation stores
- 1,986 annotated questions; 1,982 scored after excluding four without
  evidence labels
- timestamp, speaker, public turn text, and available BLIP image caption
  indexed for each turn
- session dates included in the public turn text and normalized into Memento
  source metadata
- six malformed public evidence strings repaired and parenthesized IDs
  canonicalized, for nine rewritten labels total; three unresolvable fragments
  dropped and recorded
- no LLM reader, embedding model, hosted API, or GPU
- Memento ranking SHA-256:
  `728ae0b2d45e01601b6433db676afb76b4a53406819f63f24cc188f1d253dc9f`

The primary metric is the mean fraction of labeled evidence dialog IDs found
in the first `k` results—the recall accuracy used by LoCoMo's RAG evaluation.

| Metric | Memento | Local BM25 | Published DRAGON dialog |
| --- | ---: | ---: | ---: |
| Evidence R@5 | 66.0% | 48.9% | 56.7% |
| Evidence R@10 | 73.7% | 56.5% | 66.2% |
| Evidence R@25 | 82.8% | 66.0% | 76.7% |
| Evidence R@50 | 87.5% | 73.2% | 82.7% |
| Recall-any@5 | 71.5% | 53.0% | n/a |
| Recall-all@10 | 69.0% | 52.8% | n/a |
| nDCG@10 | 0.556 | 0.428 | n/a |
| MRR@50 | 0.524 | 0.411 | n/a |
| query p50 | 26.1–30.0 ms | 0.18 ms | n/a |

The local BM25 comparison is exact: it receives the same normalized corpus,
questions, evidence, and cutoffs. Memento leads it by 17.0 percentage points at
Evidence R@5, produces 405 exclusive any@5 hits versus 38 for BM25, and gains
0.128 nDCG@10. A complete repeat reproduced every non-latency metric and both
ranking checksums exactly; query p50 was 26.1 and 30.0 ms across the two runs.

The published DRAGON values come from Table 3 of the LoCoMo paper and are a
reference rather than an exact paired run. The paper includes all 1,986
questions and the raw evidence quirks; this adapter excludes empty labels and
normalizes malformed multi-ID strings so impossible labels do not count as
retrieval misses.

| Category | Cases | Memento R@5 | BM25 R@5 | Published DRAGON R@5 |
| --- | ---: | ---: | ---: | ---: |
| Single-hop | 841 | 76.6% | 56.9% | 68.0% |
| Multi-hop | 282 | 27.9% | 14.8% | 35.4% |
| Temporal | 321 | 67.9% | 56.6% | 70.4% |
| Open-domain | 92 | 26.9% | 19.2% | 33.1% |
| Adversarial | 446 | 76.7% | 56.2% | 43.9% |

Memento exceeds the published DRAGON dialog result at every reported cutoff:
by 9.3 points at R@5, 7.5 at R@10, 6.1 at R@25, and 4.8 at R@50. This is still
not an exact paired comparison: DRAGON used the paper's raw 1,986-question
protocol. The largest R@5 category win is adversarial retrieval at +32.8
points. Single-hop now leads by 8.6 points; multi-hop, temporal, and open-domain
remain 7.5, 2.5, and 6.2 points behind respectively at that high-precision
cutoff.

The accepted ranker combines inspectable, CPU-only mechanisms. Atomic files
named with a stable `turn-N` position gain bidirectional sequence edges, so a
reply or pronoun can borrow evidence from an adjacent turn without text
copying. Sparse turn corpora receive context-gated category-to-instance
families for activities, events, careers, relationships, support, identity,
changes, and symbols. A literal lexical ranking is fused with the richer
Memento ranking using weighted reciprocal-rank fusion (`2:1`, rank constant
`5`), allowing exact wording to recover evidence displaced by semantic or graph
signals.

At the deep-recall stage, the first ten results are frozen. Memento
then promotes at most twelve already-bounded graph candidates lying within two
consecutive records of those ten seeds. Immediate following turns come first,
then preceding and distance-two context; a filename gap or changed sequence
prefix is a hard boundary. This passage-window lane originally raised R@25
from 74.9% to 82.7% and R@50 from 81.4% to 87.0% without changing the first ten
results.

Two answer-aware stages then address the split between a conversational prompt
and its evidence-bearing reply. A direct-reply lane preserves the first four
results and promotes replies to question-like records among the first five
seeds. Separately, a rebuildable inverted BM25 index ranks atomic passages made
from each utterance plus its immediately preceding question. Common English
inflections are expanded deterministically, speaker identity is a metadata
bonus, sequence gaps are hard boundaries, and the answer keeps its own source
path. This passage rank is fused with the prior Memento order at `3:1` with
rank constant `60`; at most `max(top_k, 10) × 2` passage documents enter the
bounded candidate pool.

Against the preceding accepted run, answer-aware passage retrieval raised
Evidence R@5 from 58.5% to 66.0%, R@10 from 67.0% to 73.7%, Recall-any@5 from
63.8% to 71.5%, and nDCG@10 from 0.518 to 0.556. R@25 and R@50 also rose to
82.8% and 87.5%. The broad turn ontology and passage index are disabled for
full-session corpora: the final LongMemEval run retained 98.8% Recall-any@5,
93.8% Recall-all@10, 0.914 nDCG@10, 0.912 MRR, and the exact same ranking
checksum after this LoCoMo improvement.

The next quality work should resolve speaker/entity coreference and compose
evidence across non-adjacent turns, especially for the remaining multi-hop and
open-domain R@5 gap, while preserving the exact deep-recall gains.

The dataset is licensed CC BY-NC 4.0, so Memento does not redistribute it.
Run the pinned, fingerprint-verifying public command:

```bash
uv run python -m tools.benchmarks.public_benchmarks run locomo
```

The default report is `research/reports/locomo-public.json`. Use `--limit 20`
on the public runner for a plumbing smoke test, or use the native
`memento-research benchmark locomo` command documented by `--help` for
`--category 1` through `5` ablations. Generated turn corpora, stores, and reports
remain ignored under `research/`.

## What the vault runner compares

```mermaid
flowchart LR
    accTitle: Benchmark comparison design
    accDescr: The same explicit corpus and JSONL cases feed a live Memento daemon and a deterministic fielded BM25 baseline. Their source ranks, term coverage, confidence, stability, and repeated elapsed query times are aggregated into one fingerprinted report.

    cases["JSONL cases"] --> memento["Live Memento daemon"]
    cases --> bm25f["Fielded BM25 baseline"]
    corpus["Explicit corpus"] --> memento
    corpus --> bm25f
    memento --> report["Ranks · recall · confidence · latency"]
    bm25f --> report
```

Both paths use `libmemento` corpus discovery, including `.mementoignore`, built-in
directory exclusions, and supported document types. The runner refuses cases
whose expected source is outside that corpus.

The lexical comparator is an in-process, deterministic BM25F-style inverted
index over title, path, and body fields. It uses `k1 = 1.2`, `b = 0.75`, the
standard Robertson IDF formula, length normalization, and deterministic path
tie-breaking. It is intentionally smaller than Lucene or Tantivy, but no longer
a term-presence toy. See the [Tantivy BM25 implementation](https://github.com/quickwit-oss/tantivy/blob/main/src/query/bm25.rs),
[Lucene similarity reference](https://lucene.apache.org/core/9_3_0/core/org/apache/lucene/search/similarities/package-summary.html),
and Microsoft Research's [BM25F work](https://www.microsoft.com/en-us/research/publication/microsoft-cambridge-at-trec-2004-web-and-hard-track/).

A retrieval change should beat both its prior Memento result and this baseline
for the intended failure class.

## Dataset schema

The runner accepts one JSON object per line:

```json
{"id":"auth-001","query":"What did we decide about authentication?","expected_path":"decisions/auth.md","expected_title":"Authentication decision","expected_terms":["passkeys","offline"],"excerpt":"Use passkeys for the offline-first launch."}
```

| Field | Purpose |
| --- | --- |
| `id` | Stable case identity in reports and regressions |
| `query` | Exact user-like query sent to the daemon |
| `expected_path` | Source path relative to `--corpus`, or a canonical absolute path |
| `expected_title` | Human-readable expected document title |
| `expected_terms` | Facts/terms expected in results and answer |
| `excerpt` | Curator evidence used to justify the case |

The expected path must match the daemon's canonical source path. Term recall is
case- and accent-normalized; it should use distinctive facts, not only generic
query words.

## Metrics

### Hit rate at k

A case is a hit when `expected_path` appears anywhere in the first `k` results:

\[
\operatorname{Hit@k} = \frac{1}{|Q|}\sum_{q \in Q}
\mathbb{1}[\operatorname{rank}_q \le k]
\]

This measures recall of one designated source, not graded relevance of every
returned result.

### Mean reciprocal rank

\[
\operatorname{MRR} = \frac{1}{|Q|}\sum_{q \in Q}
\begin{cases}
1/\operatorname{rank}_q & \text{if found} \\
0 & \text{otherwise}
\end{cases}
\]

MRR rewards moving the expected source toward rank 1.

### Result-term recall

All returned evidence content for a case is concatenated. The metric is the
fraction of `expected_terms` found after text normalization. It measures fact
coverage in retrieval, not source correctness by itself.

### Answer-term recall

The same expected-term fraction is measured over Memento's answer. This catches
cases where the right evidence was retrieved but answer composition omitted a
required fact. The simple baseline has no answer layer.

### Confidence, stability, and latency

The runner records Memento's confidence and whether source rank remained stable
across measured repetitions. Confidence is diagnostic; it is not yet calibrated
as a probability of correctness.

Wall-clock duration is reported as total, average, p50, p95, and p99 using
nearest-rank-style percentile selection. Memento latency includes local IPC and
answer generation. BM25 index construction is reported separately from query
latency. On Unix, IPC uses a Unix socket; on Windows, it uses the same named-pipe
transport as the CLI.

With small suites, tail percentiles remain noisy even with repeated observations.

## Curate a dataset

High-value cases come from real failure modes:

| Failure class | Example case |
| --- | --- |
| Exact identity | Product/project/person with near-duplicate names |
| Complete date | Same event across multiple days or summaries |
| Episodic vs summary | Original daily note should beat a later digest |
| Canonical document | Profile/catalog query should find the maintained source |
| Link traversal | Evidence reachable through a deliberate wikilink |
| Multilingual term | Portuguese query with English source term |
| Conflicting evidence | Old and new decisions with explicit supersession |
| Long document | Expected fact outside the single sharpest passage |

Write the expected source and terms before tuning the ranker. Otherwise the
dataset merely ratifies the output you just produced.

## Generate candidate cases

The research tool can sample Markdown files and derive candidate queries:

```bash
cargo run --release -p memento-research -- benchmark build \
  --vault /absolute/path/to/vault \
  --output /tmp/memento-candidates.jsonl \
  --limit 250
```

Generated cases are seeds, not ground truth. Review each query, source, excerpt,
and expected term. Remove tautological queries that simply repeat a full title
and cases whose source is ambiguous.

## Run a benchmark

Use a release build and an isolated store prepared with the corpus under test:

```bash
export MEMENTO_DATA_DIR=/absolute/path/to/benchmark-store

cargo run --release -p memento-research -- benchmark run \
  --dataset /absolute/path/to/benchmark.jsonl \
  --corpus /absolute/path/to/frozen-corpus \
  --top-k 5 \
  --warmup 1 \
  --repetitions 5 \
  --report /tmp/memento-benchmark.json
```

`--corpus` is mandatory. The runner writes aggregate plus per-case JSON with
dataset and corpus SHA-256 fingerprints, parser counts, baseline build time,
confidence, rank stability, and repeated latency distributions. Use `--limit`
for a quick iteration without changing the dataset.

## Reproducible comparison protocol

For a before/after claim, hold these constant:

- hardware and power mode
- operating system and compiler toolchain
- release profile and feature flags
- exact source corpus and benchmark JSONL
- `MEMENTO_DATA_DIR` content and learned state
- `top-k`
- background workload

Recommended sequence:

1. freeze the source corpus; do not benchmark a live feeder destination
2. create/restore the same benchmark store with scheduler jobs disabled
3. start the release daemon and run the complete suite with warm-up/repetitions
4. retain the JSON report and its two SHA-256 fingerprints
5. apply the change and rebuild in release mode
6. restore the store if the change mutated format or learned state
7. rerun with the exact same dataset, corpus, and options
8. reject the comparison if either fingerprint differs
9. inspect aggregate deltas and every changed rank
10. repeat when latency differences are close to system noise

Do not compare a debug binary with a release binary or a cold start with a warm
run.

## Interpret regressions

| Symptom | Likely investigation |
| --- | --- |
| Hit rate falls | Candidate generation, protected exact recall, source identity |
| MRR falls but hits stay | Rerank weights, query mode, metadata/date bias |
| Result-term recall falls | Evidence bundle selection or chunking |
| Answer recall falls alone | Answer composition, cleaning, evidence cap |
| p50 rises | Hot-path postings, projection, allocation, serialization |
| p95/p99 rises | Large documents, graph expansion, cold caches, contention |
| BM25 baseline wins case | Query normalization or ranking complexity hurting exact search |

A single aggregate can hide offsetting failures. The per-case report is the
first place to look.

## Privacy and publishing

Personal vaults can expose names, plans, credentials, health information, and
private conversations through datasets, paths, misses, excerpts, or reports.

- keep raw personal datasets and reports outside Git
- do not paste absolute private paths into issues
- publish aggregate metrics only when the corpus cannot be shared
- use synthetic fixtures for regression tests in the repository
- review `misses` and `per_case` before attaching a report
- never upload a `.memento` store as debugging evidence

The current corpus is private, so the baseline is reproducible only in method,
not bit-for-bit data. That limitation must accompany the numbers.

## Current gaps

- larger vault-native manually judged suites
- graded vault-native multi-source relevance
- adversarial stale/conflicting/near-duplicate cases
- repeatable cold-start, peak-memory, and ingest scaling curves
- 100,000+ document scaling curves
- multilingual suites beyond curated bridges
- calibrated confidence and factual entailment evaluation

These are roadmap items, not reasons to hide the current baseline.
