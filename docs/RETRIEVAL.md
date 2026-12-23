# Retrieval Design

> Memento retrieves language with exact, structured, graph, and corpus-derived
> signals. Learned similarity expands recall; it never owns the whole search.

[← Documentation](README.md) · [Architecture](ARCHITECTURE.md) ·
[Benchmarks](BENCHMARKS.md) · [CLI reference](CLI.md#memento-query)

## Design thesis

Personal memory has properties generic embedding search routinely underuses:

- exact identifiers, names, and quoted phrases matter
- dates and paths can be stronger than semantic resemblance
- note titles and headings carry disproportionate meaning
- wikilinks represent intentional human structure
- “what did we decide?” and “where is the policy?” are different query modes
- the best passage may need neighboring sections to answer a list or plan question

Memento therefore uses a staged ranker. Cheap, inspectable signals generate a
bounded pool. More contextual signals rerank only that pool.

```mermaid
flowchart LR
    accTitle: Memento retrieval stages
    accDescr: The query is normalized and classified. An inverted index plus metadata creates a bounded candidate set. Learned token relationships, document links, and conversational passages may expand recall. Query-mode-specific scoring and reciprocal-rank fusion rerank documents, bundle evidence, and produce confidence plus an extractive answer.

    q["Question"] --> normalize["Normalize + query mode"]
    normalize --> lexical["BM25-style postings"]
    normalize --> metadata["Path · title · section · date"]
    lexical --> pool["Protected candidate pool"]
    metadata --> pool
    normalize --> passage["Question + reply passage index"]
    pool --> semantic["Co-occurrence / spectral recall"]
    pool --> graphSignal["Wikilink propagation"]
    semantic --> rerank["Mode-aware reranker"]
    graphSignal --> rerank
    passage --> rerank
    rerank --> bundle["Document evidence bundles"]
    bundle --> response["Answer · confidence · provenance"]
```

## 1. Parsing and chunking

Documents are normalized into canonical text and split with structure-aware
rules:

- document sections prefer Markdown headings and paragraphs
- long blocks fall back to overlapping character windows approximating tokens
- sessions prefer conversation turns before sliding windows
- every chunk retains `doc_id`, source path, source-relative chunk index,
  section title, token IDs, and a reference into canonical document text

The default smart chunker used for raw ingest targets 512 tokens with 64-token
overlap. Source parsers can supply stronger structure.

Chunking is not merely a storage concern: candidate generation happens at chunk
granularity, while final ranking and evidence assembly happen at document
granularity.

## 2. Query normalization

The query pipeline:

1. tokenizes Unicode alphanumeric sequences
2. lowercases both original and diacritic-folded forms
3. drops a small list of low-signal English and Portuguese question words from
   ranking terms
4. deduplicates terms and maps known tokens to stable vocabulary IDs
5. groups selected inflections and high-value English/Portuguese translations
   as disjunctions
6. detects absolute or relative calendar dates and classifies query intent

Disjunction groups are important. If `decisão`, `decisions`, and `decision` are
alternatives for one concept, a document does not get triple credit for matching
multiple spellings. This is a deterministic bridge, not a claim of general
machine translation or full morphological analysis.

Direct lexical groups use conservative English inflections because a generated
rare spelling can distort IDF. Corpus-local projection and association seeds
may use a broader family, including common irregular forms, because only forms
already present in the local vocabulary survive. Structured arithmetic,
ordering, and relative-time queries stay on the conservative family.

## 3. Query modes

Memento selects one of three modes from explicit query language:

| Mode | Example | Ranking emphasis |
| --- | --- | --- |
| Document lookup | “Which file contains the launch catalog?” | title/path exactness, entity identity, canonical document |
| Episodic recall | “What did we decide in the sprint?” | dated/session material, temporal match, direct evidence |
| Concept search | “How does local memory persistence work?” | lexical coverage, learned similarity, metadata, graph context |

Mode classification changes weights; it does not switch to a separate index.
When no explicit marker is present, concept search is the default.

## 4. Inverted index and BM25

The rebuildable lexical index stores:

- token → chunk postings with term frequency
- metadata term → chunk postings
- document → token IDs
- document → metadata terms
- document → chunk positions
- source chunk counts and latest date ordinal

For query group \(t\) and chunk \(d\), the lexical core uses standard BM25-like
term saturation:

\[
\operatorname{BM25}(t,d) = \operatorname{IDF}(t)
\frac{tf(t,d)(k_1 + 1)}
{tf(t,d) + k_1(1-b+b\frac{|d|}{\operatorname{avgdl}})}
\]

with \(k_1 = 1.2\), \(b = 0.75\), and:

\[
\operatorname{IDF}(t) = \ln\left(1 +
\frac{N-df(t)+0.5}{df(t)+0.5}\right)
\]

Within a disjunction group, only the strongest alternative contributes. Across
groups, scores accumulate. Candidate lexical score is:

\[
L = 0.72\,\widehat{BM25} + 0.28\,C_{idf}
\]

where \(C_{idf}\) is matched query IDF divided by total query IDF. This gives
rare query coverage an explicit role instead of allowing repeated common words
to dominate.

The expensive rerank pool is bounded to `max(top_k, 10) × 32` chunks. Query
cost therefore follows postings and the candidate budget rather than scanning
every vault document.

## 5. Metadata and exactness

Metadata postings include source path, section title, and document title.
Matches are weighted by document-level rarity:

\[
w(t) = \ln\left(\frac{D+1}{df_{meta}(t)+1}\right)+1
\]

Numeric metadata terms receive a `2.5×` base weight. When the query contains a
complete three-part date and a candidate satisfies every numeric part, that
candidate is protected at the front of the candidate pool.

Additional rerank signals include:

- all-term metadata match bonus
- exact folded query substring in metadata
- filename/stem agreement
- entity/profile match
- explicit complete-date equality
- source compactness, which mildly favors a sharp small source over a huge dump

This is why Memento can retrieve `ADR-0042` or `2026-08-10` without hoping a
neural representation preserved the exact symbol.

## 6. Learned co-occurrence and spectral projections

During ingest, Memento builds a symmetric sparse token co-occurrence matrix
using a five-token sliding window. The center token is paired with each distinct
context token at weight `1/5`; short sequences connect all distinct pairs with
weight `1/length`.

`memento learn` computes a bounded eigendecomposition of that sparse matrix.
The number of requested components adapts to non-zero count:

| Matrix non-zeros | Target components |
| ---: | ---: |
| `≤ 50,000` | 32 |
| `50,001–250,000` | 24 |
| `250,001–1,000,000` | 16 |
| `> 1,000,000` | 12 |

The target is capped below vocabulary size; corpora too small for two components
skip learning.

A token set \(T\) is projected into the learned basis \(V\) by summing its rows
and L2-normalizing:

\[
p(T) = \frac{\sum_{t \in T} V_{t,:}}
{\left\|\sum_{t \in T} V_{t,:}\right\|_2}
\]

Chunks use the same projection, quantized to signed 16-bit values for the
runtime segment. Document projections are means of their chunk projections.
Cosine similarity between query and chunk/document projections becomes one
bounded rerank signal.

Recommendation requests use two query views. The primary view retains the
complete utterance; the subject view removes request scaffolding such as
“can you suggest” and “I'm not sure which one.” Their corpus-local similarities
merge by maximum:

\[
s(q,d)=\max\left(\cos(p(q),p(d)),\cos(p(subject(q)),p(d))\right)
\]

When scaffolding outnumbers subject terms by at least two to one, subject
lexical groups receive a bounded `3×` weight. Focused questions keep their
existing lexical weights. This makes “making a cocktail … which one should I
choose?” behave like a cocktail query without discarding context from ordinary
questions.

The code calls these stored projections “embeddings,” but they are **not**
neural embeddings from an external model. They are corpus-local spectral
coordinates derived from Memento's own sparse co-occurrence matrix.

Learned token relationships also produce at most 32 semantic expansion terms.
Explicit-date and structured arithmetic, comparison, ordering, and
relative-time queries skip this expansion because token association does not
model their operators.

The two recommendation views also merge expansion-term scores by maximum.
Expansion is document-level recall-only: it does not alter a directly matched
document, add a semantic-only sibling chunk to that document, or seed the graph
walk. Semantic-only documents enter the candidate pool after every textual and
metadata candidate. In the final ranking, the first three direct documents are
protected; semantic-only documents can then compete for the remaining result
slots. This bounded lane recovered useful paraphrases in the public benchmark
without letting the order-insensitive spectral signal rewrite the strongest
direct evidence.

> [!NOTE]
> Spectral similarity is useful but not sacred. It is deliberately subordinate
> to exact evidence and must earn its value in benchmarks.

## 7. Contextual lexical families and token diffusion

Small personal corpora frequently contain instances without enough examples to
learn their category relation: a person asks for `musical instruments`, while
the notes say `guitar` and `piano`. Memento carries a compact directional map
for high-value personal-memory families such as siblings, doctors, instruments,
furniture, photography gear, meals, homegrown ingredients, evening activities,
health devices, and food-delivery services.

Corpora containing stable atomic `turn-N` records may additionally expand
activities, events, careers, relationships, support circles, identity terms,
personal changes, and meaningful symbols. These broad families are disabled
for ordinary full-session/document corpora: the LongMemEval ablation showed
that their extra recall can displace complete direct evidence already present
inside a session. Open-ended suggestion language also suppresses generic
activity expansion so preferences, rather than every hobby in the corpus,
drive recommendations.

This map is deliberately narrower than a general ontology:

- broad expansions require query context that establishes the domain
- alternatives form one disjunctive group and cannot inflate query coverage
- only alternatives present in the vault vocabulary create candidates
- documents are never rewritten or permanently tagged by the expansion
- structured time/order questions skip contextual semantics unless they are
  genuine category aggregations

For aggregation and non-structured collection questions, the sparse token graph
also receives a bounded personalized diffusion. Ordering, comparison, and
relative-time operators do not activate this lane. Given query restart mass
(r), degree-normalized token transition matrix (P), and \(\alpha=0.35\),
Memento runs four steps:

\[
x_{i+1}=\alpha r+(1-\alpha)P^Tx_i
\]

Symmetric degree normalization suppresses high-degree stopword hubs. Every step
retains a bounded frontier, low-signal terms are removed, and only the strongest
bounded token set reaches candidate generation. These candidates use the same
recall-only lane and protected direct prefix as spectral expansion. The feature
is not enabled for recommendation queries because its benchmark ablation added
cost without changing a ranking.

## 8. Document graph

Obsidian wikilinks create a directed graph. A written link has weight `1.0`; its
reverse backlink has weight `0.35`. Ambiguous filename stems do not create an
edge.

Atomic transcript or feed files whose names contain a stable `turn-N` position
also receive bidirectional edges of weight `0.70` between consecutive records
sharing the same parent and filename prefix. A gap or changed prefix ends the
sequence. This supplies adjacent-turn context for replies and pronouns without
copying neighboring text into a document or weakening provenance.

The graph is queried locally rather than ranked globally:

1. take up to 64 strong lexical candidates
2. convert their document scores into restart seeds
3. normalize seed mass
4. run three weighted walk steps
5. restart from lexical seeds with probability `0.25` per step
6. normalize and retain a bounded number of graph documents

For transition matrix \(P\), restart distribution \(r\), and
\(\alpha = 0.25\):

\[
x_{i+1} = \alpha r + (1-\alpha)P^T x_i
\]

This is personalized PageRank over a tiny query-relevant neighborhood. It can
surface a linked decision or evidence note with no word overlap while keeping
work bounded.

When sequential records exist, Memento also builds a second, literal lexical
document order without semantic, metadata, or graph scores. The literal and
rich rankings are combined with weighted reciprocal-rank fusion:

\[
RRF(d)=\frac{2}{5+r_{rich}(d)}+\frac{1}{5+r_{literal}(d)}
\]

The rich rank has twice the authority. The scale-free literal vote recovers
exact evidence that a later signal displaced, while candidates from both views
remain bounded by the normal postings budget. Document-lookup queries keep
their exact mode-specific ranking and skip this fusion.

Sequential sources receive one additional bounded passage-window lane. At this
stage the first ten fused results are immutable. From those ten seeds, Memento promotes
at most twelve candidates within a radius of two consecutive records into the
remaining result page. Neighbor order is next, previous, next-plus-two, then
previous-minus-two for each seed; duplicates collapse by first occurrence.
Only documents already admitted by postings or the bounded graph pool can
move, and filename gaps or sequence-prefix changes stop the window. This
improves reply, pronoun, and answer-turn coverage without scanning the corpus
or disturbing the high-precision top ten.

Atomic sequences also receive an answer-aware inverted passage index. Every
record indexes its own utterance; when the immediately preceding record is a
question, its terms are indexed as lower-level context for the answer record.
The answer remains a separate document with its original source path. Sequence
gaps prevent context transfer. The passage index uses BM25 (`k1 = 1.2`,
`b = 0.75`), deterministic English morphology, and an exact speaker metadata
bonus. It touches only postings for query terms plus matching speaker lists.

The passage order and the already-fused Memento order are combined with:

\[
RRF_{passage}(d)=\frac{3}{60+r_{memento}(d)}+
\frac{1}{60+r_{passage}(d)}
\]

Memento therefore remains authoritative while a response supported jointly by
its prompt, speaker, and own text can enter the result page. At most
`max(top_k, 10) × 2` passage documents enter the candidate pool. A separate
direct-reply lane keeps the first four results intact before promoting replies
to question-like records among the first five seeds. All structures are
rebuilt locally from canonical documents; no model or remote service is used.

## 9. Mode-aware reranking

Chunk scoring blends normalized signals with weights chosen for the query mode.
The table summarizes the current 0.3.x emphasis; exact formulas live in
`mementod/src/manager/query_pipeline.rs` and are benchmark-sensitive.

| Signal | Lookup | Recall | Concept |
| --- | ---: | ---: | ---: |
| Lexical chunk score | 0.22 | 0.40 | 0.34 |
| Metadata overlap | 0.16 | 0.15 | 0.15 |
| Metadata exactness | 0.18 | 0.10 | 0.08 |
| Entity score | 0.24 | — | — |
| Learned token expansion | 0.05 | 0.15 | 0.18 |
| Spectral chunk projection | 0.05 | 0.10 | 0.14 |
| Graph score | 0.06 | 0.06 | 0.06 |

Smaller query-coverage and source-compactness terms complete each mixture;
metadata exact-match bonuses are additive. Scores are then aggregated per
document using the best and second-best passages, document-wide lexical
coverage, graph score, specificity, and mode-specific temporal/classification
biases.

Explicit dates receive a strong temporal term only when the complete date
matches. Freshness is contextual: it activates only after adequate lexical
agreement, so a newer irrelevant note does not automatically outrank an older
exact one.

Relative phrases resolve to a calendar day before reranking. Interactive
queries use the machine's current local date; historical API/evaluation callers
may supply a validated `reference_date` in `YYYY-MM-DD` form. Supported phrases
include today/yesterday, named previous weekdays, and bounded day/week/month/
year offsets in English and Portuguese. Elapsed-time questions such as “How
many months ago?” remain operators to answer and do not activate category
diffusion.

## 10. Document-aware evidence bundles

Returning only the sharpest chunk breaks questions about plans, catalogs, and
multi-section decisions. Memento ranks documents, then builds bounded bundles:

- top document: up to 6 chunks
- second and third documents: up to 4 chunks each
- later documents: up to 2 chunks each
- adjacent or strongly supporting chunks are preferred
- remaining capacity samples across the canonical document

Frontmatter and Memento-generated navigation blocks are stripped from evidence
text. The source path and first included chunk index remain attached.

This design improves coverage without reopening the entire document or scanning
the vault at answer time.

## 11. Answer generation

The result set becomes at most five evidence objects. Memento's local generator
selects and composes evidence-bound text using query semantics and the learned
matrix. If semantic generation fails, it falls back to extractive evidence
composition.

There is no hosted LLM requirement. The answer is a convenience layer over
ranked evidence, not a replacement for it. Applications that need strict
evidence can use:

```bash
memento query "your question" --output compact
```

or MCP search with `include_answer = false`.

## 12. Confidence

Reported confidence is:

\[
C = 0.45S_1 + 0.35Q + 0.15M + 0.05C_{matrix}
\]

where:

- \(S_1\): top document score, clamped to `[0, 1]`
- \(Q\): top document query coverage
- \(M\): normalized margin over the second result
- \(C_{matrix}\): query confidence from the co-occurrence matrix

If there is no top result, confidence is zero.

Confidence estimates **retrieval separation and coverage**. It is not a
probability that every answer sentence is true, nor is it calibrated across all
possible corpora. Consumers should inspect evidence and apply their own
thresholds based on a representative evaluation set.

## Complexity model

Let `P(q)` be the postings touched by query groups, `C` the bounded candidate
pool, `k` spectral dimensions, `T_local` the bounded token-diffusion frontier,
and `E_local` the small document-graph neighborhood.

| Stage | Approximate query cost |
| --- | --- |
| Lexical candidates | `O(P(q))` |
| Metadata candidates | `O(metadata postings)` |
| Spectral candidate scoring | `O(C × k)` after cached projections |
| Aggregation token diffusion | `O(4 × T_local)` when activated |
| Graph propagation | `O(3 × E_local)` |
| Rerank and bundle | `O(C log C)` plus bounded document chunks |

The learn step is intentionally off the hot query path. Its eigensolver and
runtime segment publication are CPU work performed after ingest or on demand.

## What Memento does not claim

- The curated bilingual bridges are not universal multilingual NLP.
- Spectral projections are not guaranteed to beat modern neural embeddings on
  every semantic benchmark.
- Confidence is not factual entailment.
- A ten-query private corpus regression suite is not general proof.
- Current weight mixtures are engineering parameters, not timeless constants.

The standard is measured improvement. Retrieval changes should report hit rate,
MRR, term recall, and p50/p95 latency against the same corpus, then add
adversarial cases for the failure they intend to fix.
