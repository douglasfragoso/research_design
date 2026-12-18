# Content Analysis with LLMs and Traditional NLP for Qualitative Social Research

A controlled experiment compares six topic modeling methods on two Brazilian Portuguese corpora, one of
long text (news articles from Folha de S. Paulo) and one of short text (tweets about the 2022 Brazilian
elections). The methods are LDA, NMF, BERTopic, TopicGPT and two published hybrids whose code is public, CPS
and LLMusic. The results guide the design of a hybrid methodology that combines LLMs and traditional NLP
methods, built and evaluated through Design Science Research (DSR), and set the reference it must not fall
below. The hybrid is a hypothesis, not a given: its NLP components are tested one at a time against the base
pipeline.

This README describes **how the experiment will be carried out**: the design, the protocol, the
decision rules, the pipelines of the methods compared (including the hybrids), the libraries and an ideal architecture to run it.

- **Master's program:** PPGEC/UPE, started in 2026.1, expected completion in 2027.2
- **Authors:** Douglas I. F. Ferreira, Fernando B. de Lima Neto (advisor), Luis F. de A. Pessoa (co-advisor)

---

## 1. Objectives, questions and hypotheses

| | |
|---|---|
| **General objective** | Develop a hybrid methodology that combines LLMs with traditional NLP methods, under human supervision, for thematic and content analysis in qualitative social research in Brazilian Portuguese. |
| **SO1** | Review studies that compare topic models, and what they report on evaluation, text length and language. |
| **SO2** | Experimentally evaluate BoW, neural, prompt-based and hybrid approaches on short and long text in Brazilian Portuguese. |
| **SO3** | Guided by the experiment, design the hybrid methodology, testing where traditional NLP components add value to an LLM pipeline, and evaluate it as a DSR artifact in benchmarks and case studies. |
| **RQ** | How can the semantic efficiency of LLMs be combined with the rigor of traditional NLP methods? |
| **Q1** | How does the topic coherence of each method vary between long and short text? |
| **Q2** | What configuration does each method require on each corpus, and at what computational cost? |
| **H1** | BERTopic, TopicGPT and the two published hybrids (CPS and LLMusic) have an advantage over the *bag-of-words* models (LDA, NMF) on short text. |
| **H2** | LDA has an advantage over BERTopic, TopicGPT, CPS and LLMusic on long text. |
| **H3** | The hybrid of this work, in its best configuration on each corpus, is not inferior in coherence, diversity and coverage to the most coherent of these six methods. |
| **H4** | Social researchers find the hybrid of this work useful for their own analyses; assessed qualitatively, in the case studies (§8.6). |

### 1.1 What the literature review showed

The review (SO1) searched SBC OpenLib and Google Scholar for studies published in 2022–2026 that compare topic models on the same corpus. Of 753 results screened, 78 records met the inclusion criteria, which correspond to 72 distinct studies: 61 compare neural with BoW models, and 11 compare a prompt-based method with neural and/or BoW models. The queries, the criteria and the screening data are in a separate link, cited in the paper. The review will be extended to ACL Anthology and Scopus. The gaps found define the protocol of this page:

| Gap in the 72 studies | How this experiment responds |
|---|---|
| the number of keywords used for coherence is declared by 20 | 10 keywords, declared, for every method (§6) |
| the rate of documents without a topic is reported by two, while five remove or reassign them before the evaluation | coverage is reported for every method and is an axis of the BERTopic selection (§5, §6) |
| time is measured by 12, none per stage for all the methods compared | time is measured per stage (§6, §9.2) |
| of the six studies in Portuguese, five use only short text and one only long text, so none contrasts the two | the same protocol on a short and a long corpus (§3) |
| only the long-text study in Portuguese compares the three families, without NMF and with its own GPT-4 prompts | LDA, NMF, BERTopic and TopicGPT with its official prompts, translated (§4) |
| three studies propose a hybrid in which a generative LLM takes part in the modeling, and none contrasts short and long texts or is compared with LDA or NMF | the two with public code, CPS and LLMusic, run on both corpora and enter H1 to H3 (§4.2) |

## 2. Experimental design

A technology-oriented controlled experiment (Wohlin et al., 2012), with a mixed approach:
automatic metrics plus qualitative inspection of the topics.

| Element | In the experiment |
|---|---|
| **Factors** | method (6 levels) and corpus (2 levels) |
| **Treatments** | LDA, NMF, BERTopic, TopicGPT and the two published hybrids, CPS and LLMusic |
| **Objects** | Folha de S. Paulo (long text, formal register), 2022 election tweets (short text, informal register) |
| **Response variables** | coherence (NPMI), diversity (TD), coverage and time per step; C_v and stability across seeds reported as complementary measures, not used in the decision |
| **Held constant** | 10 keywords per topic, same reference text and same dictionary per corpus, same admissible range of K for LDA, NMF and BERTopic, same LLM for TopicGPT, CPS, LLMusic and the hybrid of this work |
| **Fixed before the final runs** | selection rules, the rule for saying one model is ahead of another, seeds (42 for selection; 1 to 10 for comparison) and five runs per corpus for TopicGPT, CPS and LLMusic |

## 3. Corpora

| | Folha de S. Paulo | 2022 election tweets |
|---|---|---|
| Source | Kaggle, public | Zenodo 14834749, public |
| Sample | 5,000 randomly drawn articles, 500 from each of 10 sections (dataset labels: poder, mercado, mundo, cotidiano, ilustrada, esporte, equilíbrio e saúde, ambiente, educação, ciência) | 20,000 randomly drawn tweets, 5,000 per month (Aug., Oct., Nov., Dec.; September does not exist in the raw dataset) |
| Sample period | Aug. 2011 to Feb. 2024, no date cut; 99.8% of the articles are from Jan. 2018 to Feb. 2024 | Aug. 1 to Dec. 31, 2022 |
| Sampling rule | draw within each section (seed 42), before cleaning | uniform subset of 200 thousand of the roughly 7 million tweets, then a draw within each month (seed 42), before cleaning, which keeps 28% to 55% per month |
| Cleaning | removes duplicates, articles with fewer than 30 words and non-Portuguese texts | removes duplicates, tweets with fewer than 3 words and non-Portuguese texts |
| Final corpus | 4,939 documents, median of 716 words (335 lemmas) | 8,811 documents, median of 19 words (9 lemmas) |
| Reference dictionary | 17,331 lemmas | 2,617 lemmas |
| Admissible range of K | 15 to 40 (10 sections, up to about 4 subtopics each) | 10 to 25 (a slice of a single event) |

**Validation set, not a third corpus of the experiment.** The Brazilian funk lyrics released with LLMusic (Yepez Rojas et al., 2026): 805 unique excerpts from 100 songs (median of 25 tokens), 11 topics defined by that study and 723 excerpt × topic pairs validated by three annotators (part labeled by them, part proposed by GPT-4 and kept when they agreed), available in the study's repository (FUNK_JIDM). It is used only to compare the hybrid of this work, BERTopic and NMF with LLMusic on its own data (§8.5). The lyrics are copyrighted and the repository has no license, so this page shows no excerpts: only counts, topics and metrics.

### 3.1 What counts as short and long text

Working definition used in this study, in words per document (separated by spaces, after cleaning):

| Regime | Words per document | In the experiment |
|---|---|---|
| **Short** | up to 50 | tweets: median of 19 words; 98.6% of the documents are in this range and the longest has 88 words |
| **Intermediate** | 51 to 299 | no corpus; 1.4% of the tweets and 6.7% of the articles fall in this range |
| **Long** | 300 or more | Folha: median of 716 words; 93.3% of the documents are in this range and the shortest has 75 words |

- **The regime belongs to the corpus, not to each document.** It is given by the median, and the documents outside the range are kept.
- **Why length matters.** In a short document few words co-occur, so the BoW representation is sparse and topic estimation suffers (Yan et al., 2013). A long document offers more co-occurrence and usually deals with several topics, which LDA represents as a mixture (Blei et al., 2003), while BERTopic assumes a single topic per document (Grootendorst, 2022).
- **Where the cut-offs come from.** They are an operational choice, anchored in the two corpora, which sit at the two extremes of length; they are not a threshold taken from the literature. The review used the same ranges to classify the 72 studies. There, a corpus of intermediate length counted as long, unless the study used a model for short text or treated it as short; by exception, the court decision summaries of Lima et al. (2026), of about 100 to 300 words, counted as short.
- **What the experiment does not answer.** With one corpus per regime, it contrasts the two extremes; it does not estimate at what length the ranking of the methods changes (§11).
- **Why these corpora.** Besides the length, social media and news are among the most frequent types of corpus in the review (31 of the 72 studies).

## 4. Models

| | LDA | NMF | BERTopic | TopicGPT | CPS | LLMusic |
|---|---|---|---|---|---|---|
| Family | probabilistic, *bag-of-words* | algebraic, *bag-of-words* | neural, *embeddings* | generative, LLM via *prompts* | published hybrid, clustering then LLM | published hybrid, LLM then clustering |
| Input | lemmas | lemmas | original text | original text | original text | original text |
| Implementation | gensim `LdaMulticore` | gensim `Nmf` | `qwen3-embedding:8b` (4,096 d) → UMAP (5 d, cosine distance) → HDBSCAN (Euclidean distance) → `reduce_topics` | official prompts translated into Portuguese, `gemma4:31b` or equivalent on Ollama Cloud | public code for clustering and selection, then the TopicGPT pipeline with the same LLM | public code for themes and scores with the same LLM; the condensation step (BERTopic) is implemented from the published configuration |
| K | input parameter | input parameter | output (clustering and reduction) | output (generation and refinement) | output (generation and refinement) | output (condensation of the themes) |
| Keywords | top 10 of the topic | top 10 of the topic | top 10 of c-TF-IDF over the lemmas (BM25-style IDF) | top 10 of classic c-TF-IDF over the lemmas | top 10 of classic c-TF-IDF over the lemmas | top 10 of classic c-TF-IDF over the lemmas |

For lemmatization, spaCy `pt_core_news_lg` keeps only alphabetic tokens, without *stopwords* and
without tokens shorter than 3 characters. The dictionary is filtered in gensim (`no_below = 5`,
`no_above = 0.5`). The other four methods receive the original text, because the encoder and the LLM
depend on the complete sentence, but their keywords come from the same lemmas and the same
dictionary. This way, all metrics share the same basis.

### 4.1 Pipeline flowchart

From the corpus to the 10 keywords of each topic, across the four branches and the six methods, and from
there to the common evaluation.

```mermaid
flowchart LR
    C[/"Clean corpus<br/>Folha or tweets"/]

    subgraph RBOW["Bag-of-words branch"]
        direction LR
        PB["BoW preprocessing<br/>lemmatization → stopwords<br/>→ frequency filter"]
        NMF["NMF<br/>K curve →<br/>kappa × min. probability<br/>coverage ≥ 99.9%"]
        LDA["LDA<br/>K curve →<br/>alpha × eta"]
        SB{"Selection by topic quality<br/>highest NPMI × TD<br/>tie: lowest K"}
        KB["Keywords<br/>top 10 per topic"]
        PB --> NMF & LDA
        NMF & LDA --> SB --> KB
    end

    subgraph REMB["Embeddings branch"]
        direction LR
        PE["Embeddings<br/>qwen3-embedding:8b"]
        BT["BERTopic, structural grid<br/>UMAP → HDBSCAN →<br/>reduce_topics"]
        SP{"Pareto selection<br/>NPMI × TD × coverage<br/>n_raw ≤ 2K<br/>tie: highest coverage,<br/>then lowest K"}
        OU["Outlier reassignment<br/>4 strategies × thresholds<br/>highest NPMI"]
        KE["Keywords<br/>c-TF-IDF (BM25)<br/>over the lemmas, top 10"]
        PE --> BT --> SP --> OU --> KE
    end

    subgraph RPRO["Prompting branch"]
        direction LR
        TG["TopicGPT, generation<br/>gemma4:31b<br/>1,000 documents"]
        RF["Refinement<br/>LLM merges pairs with cosine > 0.5<br/>drops fewer than 10 mentions"]
        ST["Subtopics<br/>(optional)"]
        AT["Assignment of all<br/>documents<br/>+ correction"]
        KT["Keywords<br/>classic c-TF-IDF<br/>over the lemmas, top 10"]
        TG --> RF --> ST --> AT --> KT
    end

    subgraph RHIB["Published hybrids branch"]
        direction LR
        C1["CPS, clustering<br/>TF-IDF → LSA 50d → k-means"]
        C2["Selection<br/>1,000 central and<br/>boundary documents"]
        C3["TopicGPT pipeline<br/>generation, refinement,<br/>assignment, correction"]
        L1["LLMusic, themes<br/>gemma4:31b, random groups,<br/>5 themes, 20 repetitions"]
        L2["Condensation<br/>BERTopic groups the<br/>themes into topics"]
        L3["Assignment<br/>LLM score of 1 to 5 per<br/>document × topic, ≥ 3 = present"]
        KH["Keywords<br/>classic c-TF-IDF<br/>over the lemmas, top 10"]
        C1 --> C2 --> C3 --> KH
        L1 --> L2 --> L3 --> KH
    end

    C --> PB & PE & TG & C1 & L1

    AV["Common evaluation<br/>NPMI, TD, C_v, coverage<br/>same reference per corpus"]
    SE["Seeds 1 to 10 (LDA,<br/>NMF, BERTopic);<br/>5 runs of TopicGPT,<br/>CPS and LLMusic"]
    CP["Comparison, 15 pairs per corpus<br/>P(A>B) ≥ 0.9 and<br/>exact Mann-Whitney<br/>with Holm<br/>+ Welch CI"]
    NM["LLM labeling<br/>gemma2:2b<br/>for reading only"]

    KB & KE & KT & KH --> AV --> SE --> CP
    KB & KE -.-> NM
```

The labels from the naming step (`gemma2:2b-instruct`) serve only for reading the topics and do
not enter any metric. The dashed line indicates that labeling applies only to NMF, LDA and
BERTopic: in the three prompt-based methods, the LLM itself writes the topics or the themes behind them.

### 4.2 Pipelines of the six methods and of the hybrid of this work

The two published hybrids join the experiment and enter H1, H2 and the reference of H3 exactly like the other four methods. The hybrid of this work is a seventh method, tested only against that reference, in H3 (§8.4). The table shows what each method reads, where the topics come from and who assigns the documents. The hybrid of Theocharopoulos et al. (2025) is in the review but is not run, because its code is not public.

| Family | Method | Representation | Where the topics come from | Assignment | Role of the LLM | Code | Texts |
|---|---|---|---|---|---|---|---|
| BoW | **LDA** | lemma counts (gensim) | probabilistic model; each document is a mixture of topics | topic distribution of the document | none | gensim | short, long |
| BoW | **NMF** | lemma counts (gensim) | factorization of the document × term matrix | highest weight of the document | none | gensim | short, long, funk |
| Neural | **BERTopic** | Qwen3-Embedding-8B → UMAP | HDBSCAN, then topic reduction | cluster of the document (outliers reassigned) | none | bertopic | short, long, funk |
| LLM | **TopicGPT** | text | the LLM generates and refines topics from a sample | the LLM, document by document | generates, refines, assigns | official, adapted to PT-BR | short, long |
| Published hybrid: NLP then LLM | **CPS** | TF-IDF → LSA 50d → k-means | the LLM generates and refines topics from central and boundary documents, as in TopicGPT | the LLM, document by document | generates, refines, assigns | [public](https://github.com/Melllitau/Core-Periphery-Sampling) | short, long |
| Published hybrid: LLM then NLP | **LLMusic** | themes from the LLM → BERTopic embeddings | the LLM extracts themes; BERTopic groups the themes | the LLM scores each document × topic pair from 1 to 5 (≥ 3 = present; multilabel) | extracts themes, classifies | [FUNK_JIDM](https://github.com/yepez26/FUNK_JIDM) and [LLMusic](https://github.com/yepez26/LLMusic), notebooks (the BERTopic step is missing) | short, long; funk (original) |
| Hybrid: this work | **Anchors and centroids** | Qwen3-Embedding-8B; in variant (c), TF-IDF, LSA or fusion | the LLM proposes topics and anchor documents from a sample (in variant (a), chosen by CPS) | cosine to the centroid of the labeled documents, with τ, δ and an explicit residue | proposes, labels the sample, judges blind | skill (anonymous link at submission) | short, long, funk |

**LDA and NMF**

1. Lemmatization with spaCy (`pt_core_news_lg`).
2. One gensim dictionary for both models.
3. Grid search over K and the hyperparameters, with the selection rule of §5.
4. Keywords: the 10 terms of highest weight in each topic.

**BERTopic**

1. Embeddings from Qwen3-Embedding-8B.
2. UMAP reduction.
3. HDBSCAN clustering.
4. Topic reduction (`reduce_topics`) and outlier reassignment, with the selection rule of §5.
5. Keywords: top 10 of c-TF-IDF with BM25-style IDF.

**TopicGPT (adapted to PT-BR)**

1. The LLM generates topics from a sample of documents.
2. The LLM refines the topics, merging the redundant ones.
3. The LLM assigns each document to a topic.
4. Prompts translated with the original examples; LLM `gemma4:31b`, or equivalent, on Ollama Cloud.
5. Keywords: top 10 of c-TF-IDF over the same lemmas and dictionary as LDA and NMF.

**CPS (Meira et al., 2026)**

1. TF-IDF with 1,000 unigrams and bigrams, stopwords in PT, EN and ES.
2. LSA with 50 dimensions, L2-normalized.
3. k-means with K between 5 and 40, chosen by the silhouette on a sample of 2,000 documents.
4. Separation score of each document (formula in §8.2).
5. Selection of central (core) and boundary (periphery) documents: 50/50, or 30/70 in dispersed groups (mean intra-group distance above the global one); the quota of each group is proportional to its size.
6. The TopicGPT pipeline above runs on that selection, with the same prompts and the same LLM. The selection has as many documents as the generation sample of TopicGPT (1,000), so that the difference between the two comes only from which documents the LLM reads.
7. Keywords: top 10 of c-TF-IDF over the same lemmas and dictionary.

**LLMusic (Yepez Rojas et al., 2026)**

1. The study splits song lyrics into excerpts; here the unit is the document, a tweet or a news article.
2. Random groups of documents go to the LLM, which proposes 5 themes per group, in 20 repetitions.
3. BERTopic condenses the themes into topics (UMAP 5d, HDBSCAN with at least 7 per group). This step is not in the public code and is implemented from the published configuration.
4. For each document × topic pair, the LLM gives a score from 1 to 5; a score of at least 3 counts as present, so a document can have several topics or none.
5. The LLM is the same as in TopicGPT and CPS, instead of those used in the study.
6. Keywords: top 10 of c-TF-IDF over the same lemmas and dictionary; a document counts in every topic in which it scored at least 3.

**Anchors and centroids (this work)**

1. Random sample n1, sized for 95% confidence.
2. The LLM, the same as in the three prompt-based methods, proposes topics and anchor documents, and labels the sample.
3. The centroid of each topic is the normalized mean of its labeled documents.
4. Each document goes to the nearest centroid by cosine: assigned, ambiguous or residue, by τ and δ.
5. Blind judges from a second LLM, reading the original text, review the topics: they split the broad ones and mark subtopics. Three of them vote by majority, in at most two rounds, with planted controls. Documents far from all centroids are grouped as candidate rare topics.
6. `reduce` lowers τ along the grid without losing the judged NPMI.
7. Keywords: top 10 of c-TF-IDF. Metrics and controls (k-means, random anchors, zero-shot).

## 5. Selection protocol (seed 42)

Selection runs once, with seed 42, on the comparison corpus itself. It therefore measures the
performance of a realistic selection, the one a user would make on their own corpus, and not
performance on unseen data.

**LDA and NMF**, in the same two stages:
1. K curve with 20 passes. On Folha, K ∈ {3, 5, 7, 8, 10, 12, 15, 20, 25, 30, 35, 40, 50}; on the tweets, K ∈ {3, 5, 7, 8, 10, 12, 15, 20, 25, 30}. The highest NPMI × TD within the admissible range is chosen.
2. With that K fixed, a grid of 15 combinations with 10 passes:
   - LDA: `alpha` ∈ {symmetric, asymmetric, 0.01, 0.1, 0.5} × `eta` ∈ {default, 0.01, 0.1}
   - NMF: `kappa` ∈ {0.5, 1, 2, 3, 4} × `minimum_probability` ∈ {0, 0.01, 0.05}; combinations with coverage below 99.9% are discarded first, because leaving documents without a topic improves the metrics by discarding them

In both stages the rule is the topic quality of Dieng et al. (2020), NPMI × TD: the highest product wins and, on a tie, the lowest K. NPMI alone ignores redundant topics, and a Pareto front between NPMI and TD would need another rule to pick one point, since choosing by TD favors the lowest K, because diversity tends to fall as K grows. In relative terms, the product weighs both metrics equally. Candidates with NPMI ≤ 0 are ranked by NPMI alone, because the product changes sign. The final model is trained with the chosen combination and 20 passes.

**BERTopic**, in three steps:
1. **Structural grid** of 336 configurations per corpus: `n_neighbors` ∈ {10, 15, 20} × `min_cluster_size` ∈ {8, 25, 30, 40} × `min_samples` ∈ {5, 15} × EOM or *leaf* × `reduce_topics` target ∈ {10, 15, 20, 25, 30, 35, 40}.
   - Constraints: K within the range and n_raw ≤ 2K. This way, reduction consolidates a structure already present in the clustering, rather than producing it through chained merges.
   - Decision: Pareto front over NPMI × TD × coverage; ties broken by highest coverage and then by lowest K. Here coverage is an axis, not just a constraint, because NPMI tends to rise when the clustering leaves out the hardest documents.
2. **Outlier reassignment sweep** over the chosen configuration: 4 strategies (c-TF-IDF, *embeddings*, *probabilities*, *distributions*), with thresholds from 0 to 0.30 (0 to 0.90 for *embeddings*), including the no-reassignment option. The highest NPMI is chosen. Each corpus runs its own sweep and does not inherit the other's decision.
3. **Fit of the final model** with the chosen structural configuration and reassignment.

**TopicGPT, CPS and LLMusic** have no grid search: they run with the published configuration (§4.2), and K is an
output of the three. In TopicGPT, the original paper does not tune hyperparameters, and the steps and decisions that
play the role of selection, also valid for the TopicGPT stage of CPS, are:
- generation on a sample of 1,000 documents, starting from a seed topic;
- refinement in which the LLM decides whether to merge topic pairs with cosine > 0.5 (up to 5 pairs per call), and which removes those with fewer than 10 mentions (the paper's value for a sample of this size);
- optional second-level subtopics, to refine broad topics; the metrics use the first level;
- assignment of every document in the corpus, with a correction step that redoes invalid answers;
- `gemma4:31b` with thinking disabled and up to 1,000 tokens per response.

CPS replaces the random generation sample by its own selection of the same size, and LLMusic uses the same LLM.

## 6. Evaluation

All metrics use the **10 keywords** of each topic and, as reference, **the lemmatized corpus
itself**, with the same dictionary. The values are meant for comparing the models under the
same conditions; against other works, only the ranking of the models is comparable.

| Metric | What it measures | Detail |
|---|---|---|
| **NPMI** | coherence: how much the keywords co-occur | sliding window of 10 words; average over pairs and then over topics; drives selection and comparison |
| **TD** | diversity: proportion of unique words across topics | BERTopic's topic −1 is excluded |
| **C_v** | the most used coherence measure in the literature, and also the most contested | window of 110 words, larger than any tweet; reported alongside the keywords, complementary, not used in the decision |
| **Coverage** | fraction of documents with a topic | full for LDA, TopicGPT and CPS; varies for NMF (`minimum_probability`) and BERTopic (*outliers*); for the hybrid of this work, assigned plus ambiguous documents; for LLMusic, which is multilabel, documents with at least one score ≥ 3 |
| **Stability** | mean Jaccard between the 10 keywords of topics matched across seeds or runs | greedy matching by highest Jaccard; complementary, not used in the decision |
| **Time** | wall-clock cost per step and, for the methods that use an LLM, the number of calls and tokens | preprocessing, *embeddings*, search, final fit and LLM calls |
| **Label-based metrics** | agreement with known labels | NMI, ARI and purity against the Folha sections; on the funk lyrics, F1 and κ per excerpt × topic pair against the majority of the 3 annotators; complementary, not used in the decision |
| **Assignment precision** | whether the documents belong to the topic they were assigned to | a blind LLM reads the original text of a stratified sample of documents with a topic, without those labeled by the LLM, and answers belongs (1), partially (0.5) or does not (0); in the design cycle, the judges of the pipeline use it to choose the NLP variants (§8.2) |
| **Leave-one-out agreement** | whether the representation separates the topics as the LLM labeled them | share of LLM-labeled documents closest to the centroid of their own topic, recomputed without them; used only for variant (c) (§8.2) |
| **Qualitative inspection** | keywords and representative documents | done by one author |

NPMI is computed on the lemmas, the same ones that TF-IDF and LSA use to group the documents, so it may favor the NLP variants built on them. That is why the variants are chosen by the precision of the blind judges and, for the representation, also by leave-one-out agreement (§8.2); NPMI across representations is only reported.

## 7. Variation across seeds and comparison rule

1. The final LDA, NMF and BERTopic models are refit with the chosen configuration held fixed and seeds **1 to 10** (10 runs), and TopicGPT, CPS and LLMusic run **five times** per corpus. Selection is not redone. Seed 42 is left out of the comparison: the configuration was chosen for being the best on seed 42, so that run would be optimistic.
2. All six methods are compared in pairs within each corpus, that is, 15 pairs per corpus and 30 in total. Of them, 8 test H1 (each of BERTopic, TopicGPT, CPS and LLMusic against LDA and against NMF, on the tweets) and 4 test H2 (LDA against each of the same four, on Folha); the others are reported without a hypothesis.
3. **A is ahead of B on NPMI** when both conditions below hold at the same time:
   - across the run combinations (10 × 10, 10 × 5 or 5 × 5), A beats B in at least 90% of them: P(A > B) ≥ 0.9, with a tie counting as 0.5;
   - the two-sided **exact** Mann-Whitney test gives p < 0.05 after the **Holm correction** over the 30 p-values.

   The samples are **independent**: seed 1 of LDA has no relation to seed 1 of BERTopic, because each number controls the internal randomness of a different algorithm. That is why the test is Mann-Whitney, a non-parametric test that is not paired and assumes no distribution: it ranks the NPMI values of both models and counts, over the n_A × n_B matchups, how many A wins; that count is the U statistic, and U/(n_A·n_B) is P(A > B) itself. Between two models with 10 seeds, at the 90% boundary the exact p is 0.0015, below the strictest Holm threshold (0.05/30 ≈ 0.0017), so the test confirms the criterion. Between a model with 10 seeds and a prompt-based method with 5 runs, the boundary gives p = 0.013, so in those pairs Holm can still block a model that wins 90% of the matchups (§7.1). The mean NPMI difference with its 95% interval from the parametric Welch test is reported as the effect size; it is not a second decision test (§7.1).
4. **TopicGPT, CPS and LLMusic** run five times per corpus and enter the pairs like the other models, with 5 NPMI values instead of 10. Each run requires at least one LLM call per document, and in LLMusic one per document × topic pair (about 1.4 million calls for the two corpora, with 20 topics and five runs), so five is the number of repetitions the cost allows, and the runs are not identical:
   - the original TopicGPT paper sets temperature and top_p to 0 and still reports “slightly different outputs between two runs with identical settings” (Pham et al., 2024, §5.2 and footnote 5 of §4.4); its Table 1 reports single values, without variance or tests, and a run costs about 100 US dollars per dataset, so the five runs measure that variation;
   - among the 11 prompt-based studies of the review, 1 declares a single run (Pham et al., 2024), 2 repeat it (3 runs in Meira et al., 2026, and 10 in Theocharopoulos et al., 2025), 6 do not say, and in 2 the information could not be located.

### 7.1 Statistical analysis, step by step

**Mann-Whitney test (non-parametric).** For each pair of models (A, B) and each corpus, with $n_A$ and $n_B$ NPMI values (10 for the seeded models, 5 for TopicGPT, CPS and LLMusic):

1. **Pool and sort.** Put the $n_A + n_B$ values in a single list, from lowest to highest.
2. **Rank.** Give ranks 1 to $n_A + n_B$; tied values get the mean of the ranks they occupy.
3. **Sum the ranks of A:** $R_A$.
4. **Compute U for A:** $U_A = R_A - \frac{n_A(n_A+1)}{2}$. $U_A$ is the number of the $n_A n_B$ run pairs (100, 50 or 25) in which A beats B, with ties counting 0.5. For B, $U_B = n_A n_B - U_A$.
5. **Effect:** $P(A>B) = U_A / (n_A n_B)$.
6. **Exact p-value, two-sided.** Under the null hypothesis, every split of the ranks into groups of $n_A$ and $n_B$ is equally likely ($\binom{20}{10} = 184{,}756$ splits for 10 × 10, $\binom{15}{5} = 3{,}003$ for 10 × 5, $\binom{10}{5} = 252$ for 5 × 5); p is the share of splits with a U at least as far from $n_A n_B/2$ as the observed one: `scipy.stats.mannwhitneyu(a, b, alternative='two-sided', method='exact')`. The normal approximation is not used: SciPy's default switches to it when n > 8, which would give p ≈ 0.003 at the boundary instead of the exact 0.0015.

**Note on conventions.** Textbooks often write $U_1 = n_1 n_2 + \frac{n_1(n_1+1)}{2} - R_1$, which counts the wins of the *other* group, and take the smaller of $U_1$ and $U_2$ to look up a critical table. That gives the same p-value but discards the direction. The rule here needs to know which model wins, so it uses $U_A$.

**Worked example** (toy, $n_A = n_B = 4$; the real runs use 10): A = 0.12, 0.15, 0.11, 0.14; B = 0.10, 0.13, 0.09, 0.08.

| Sorted value | 0.08 | 0.09 | 0.10 | 0.11 | 0.12 | 0.13 | 0.14 | 0.15 |
|---|---|---|---|---|---|---|---|---|
| Model | B | B | B | A | A | B | A | A |
| Rank | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |

$R_A = 4+5+7+8 = 24$; $U_A = 24 - 10 = 14$ (of 16 pairs); $U_B = 2$; $P(A>B) = 0.875$; exact two-sided p = 0.114. A wins most pairs, but 4 runs per model are not enough evidence. With 10 per model, the 90% boundary ($U_A = 90$ of 100) gives the exact p = 0.0015; with 10 against 5 runs ($U_A = 45$ of 50), p = 0.013.

**Holm correction over the 30 p-values** (15 pairs × 2 corpora). Each test alone accepts a 5% chance of a false positive; with thirty independent tests, the chance of at least one would be about 79%. Holm brings the chance of any false positive back to 5%:

1. sort the p-values from lowest to highest, $p_{(1)} \le \dots \le p_{(30)}$;
2. compare $p_{(1)}$ with $0.05/30$, $p_{(2)}$ with $0.05/29$, …, $p_{(30)}$ with $0.05/1$;
3. stop at the first p above its threshold; that one and all after it are not significant.

Example with invented p-values:

| Order | Pair | p | Threshold | Result |
|---|---|---|---|---|
| 1 | BERTopic × LDA (tweets) | 0.0001 | 0.05/30 = 0.0017 | passes |
| 2 | BERTopic × NMF (tweets) | 0.0002 | 0.05/29 = 0.0017 | passes |
| 3 to 11 | nine other pairs | ≤ 0.0013 | 0.05/28 = 0.0018 to 0.05/20 = 0.0025 | pass |
| 12 | TopicGPT × LDA (tweets) | 0.0013 | 0.05/19 = 0.0026 | passes |
| 13 | CPS × LDA (tweets) | 0.0027 | 0.05/18 = 0.0028 | passes |
| 14 | LLMusic × NMF (tweets) | 0.0047 | 0.05/17 = 0.0029 | stops here |
| 15 | CPS × NMF (tweets) | 0.0127 | 0.05/16 = 0.0031 | not significant |
| 16 to 30 | the remaining pairs | ≥ 0.0127 | 0.05/15 = 0.0033 to 0.05/1 = 0.0500 | not significant |

Between two models with 10 seeds, a pair that meets $P(A>B) \ge 0.9$ already has p ≤ 0.0015, below even the strictest threshold, so Holm does not change the decision. Between a model with 10 seeds and a prompt-based method with 5 runs, the 90% boundary gives p = 0.013, which passes only from the threshold 0.05/3 onward; winning 96% of the 50 matchups gives p = 0.0027, 98% gives p = 0.0013 and all of them, p = 0.0007, and only these last two are below the strictest threshold. Between two prompt-based methods (5 × 5 runs), even winning all 25 matchups gives p = 0.0079, which passes only from 0.05/6 onward. Row 14 shows the effect: LLMusic wins 94% of the matchups against NMF, which meets the 90% criterion, but its p does not pass, so in this example H1 would not hold.

**Decision for each pair:** A is ahead if $P(A>B) \ge 0.9$ and its p passes Holm; B is ahead if $P(A>B) \le 0.1$ and its p passes Holm; otherwise, no difference is declared.

**Effect size (Welch, parametric), reported and not used to decide.** It is computed on the same NPMI values (10 per seeded model, 5 for TopicGPT, CPS and LLMusic), one interval per pair and corpus (30 in total).

1. means $\bar{x}_A, \bar{x}_B$ and sample variances $s_A^2, s_B^2$ (divided by $n-1$);
2. difference $d = \bar{x}_A - \bar{x}_B$ and standard error $SE = \sqrt{s_A^2/n_A + s_B^2/n_B}$;
3. Welch–Satterthwaite degrees of freedom $\nu = \dfrac{(s_A^2/n_A + s_B^2/n_B)^2}{\frac{(s_A^2/n_A)^2}{n_A-1} + \frac{(s_B^2/n_B)^2}{n_B-1}}$;
4. 95% interval $d \pm t_{0.975,\nu}\, SE$: `scipy.stats.ttest_ind(a, b, equal_var=False).confidence_interval(0.95)`.

Why Welch and not Student's t: Student's t assumes both models vary equally across seeds, and they do not (BERTopic, through UMAP and HDBSCAN, tends to vary more than LDA or NMF). Welch uses each model's own variance and adjusts the degrees of freedom.

Worked example with 10 seeds (illustrative values, BERTopic × LDA on tweets). BERTopic: 0.082, 0.095, 0.071, 0.101, 0.088, 0.064, 0.093, 0.079, 0.110, 0.085. LDA: 0.052, 0.047, 0.058, 0.044, 0.050, 0.061, 0.049, 0.055, 0.046, 0.053.

| Step | Formula | Value |
|---|---|---|
| 1. Means | $\bar{x}_{BERTopic}$, $\bar{x}_{LDA}$ | 0.0868; 0.0515 |
| 2. Sample variances | $s^2$ | 0.000189; 0.000029 |
| 3. Difference | $d$ | 0.0353 |
| 4. Standard error | $\sqrt{s_A^2/n_A + s_B^2/n_B}$ | 0.0047 |
| 5. Welch degrees of freedom | $\nu$ | 11.7 |
| 6. Critical value | $t_{0.975,\nu}$ | 2.185 |
| 7. 95% interval | $d \pm t\,SE$ | [0.025; 0.046] |

The same data give $U_A = 100$, $P(A>B) = 1.0$ and exact p ≈ 0.00001.

**How the results will be reported** (one row per pair and corpus):

| Pair (corpus) | P(A>B) | p (Holm) | Decision | NPMI difference [95% Welch CI] |
|---|---|---|---|---|
| BERTopic × LDA (tweets), example | 1.00 | < 0.001 | BERTopic ahead | 0.035 [0.025; 0.046] |

**Why both columns.** P(A>B) and the Holm-corrected p decide; the interval only describes. A model can win 95% of the seed pairs by 0.002 NPMI, with an interval such as [0.001; 0.003]: it is ahead by the rule, but the advantage is negligible in practice. For someone choosing a model for social research, the magnitude tells whether switching is worth it. In H1 Welch only describes; in H3 it decides (§8.4), because the non-inferiority margins are set in the units of each metric.

**Why not other tests.** Wilcoxon signed-rank and Friedman need blocks, the same unit measured under every model; a seed number does not pair different algorithms, however many seeds there are (they would apply if each repetition drew a subsample of the corpus shared by all models). The Wilcoxon rank-sum test is the Mann-Whitney test itself. Kruskal-Wallis is unnecessary because the hypotheses are pairwise and Holm controls the family-wise error. The t test asks how much on average, not how often; with 5 or 10 runs, normality cannot be checked, so Welch only measures magnitude in H1 and H2.

### 7.2 How the tests will run, step by step

This section puts the tests of §7.1 in the order in which they will run. It describes the procedure only; no results are reported here.

**A. Data**

1. The selection with seed 42 fixes the configuration of LDA, NMF and BERTopic on each corpus (§5).
2. Each of the three is refit with seeds 1 to 10, which gives 10 NPMI values per model and corpus. TopicGPT, CPS and LLMusic run five times per corpus and give 5 NPMI values each.

**B. The pairs, two by two.** On each corpus the six methods are compared two by two, that is, 15 pairs per corpus and 30 in total. For each pair (A, B), two calculations are made on the same values, the $n_A$ of A and the $n_B$ of B (10, or 5 for TopicGPT, CPS and LLMusic).

*B1. Mann-Whitney, non-parametric: how often A beats B.* It uses only the order of the values and assumes no distribution.

1. Put the $n_A + n_B$ values in a single list and sort them.
2. Give them ranks 1 to $n_A + n_B$; tied values take the mean of their ranks.
3. Sum the ranks of A: $R_A$.
4. Compute $U_A = R_A - n_A(n_A+1)/2$, the number of the $n_A n_B$ run pairs that A wins, with a tie counting 0.5.
5. Divide by $n_A n_B$: $P(A>B) = U_A/(n_A n_B)$.
6. Compute the exact two-sided p-value.

*B2. Welch, parametric: by how much, on average.* It uses the mean and the variance of each list and assumes that the difference between the means is approximately normal.

1. Compute the mean of the values of A and the mean of the values of B.
2. Take the difference between the means, $d = \bar{x}_A - \bar{x}_B$. This is the effect size, in NPMI units.
3. Compute the standard deviation of each list, which shows how much each model oscillates across the seeds.
4. Combine the two into the standard error of the difference, $SE = \sqrt{s_A^2/n_A + s_B^2/n_B}$. The more a model oscillates, the larger the SE and the wider the interval.
5. Compute the Welch degrees of freedom $\nu$, which also come from the two variances (formula in §7.1).
6. Take the critical value $t_{0.975,\nu}$ for 95%.
7. Form the interval $d \pm t_{0.975,\nu} \cdot SE$.

The result is **one interval, for the difference** between the two models, and not one interval per model. Two separate intervals, one per model, can overlap even when the difference is clearly above zero, so they are not used to compare.

**C. Holm, after the 30 pairs.** With the 30 p-values of B1:

1. sort them from the lowest to the highest;
2. compare them, in that order, with 0.05/30, 0.05/29, …, 0.05/1;
3. stop at the first p above its threshold; that one and all after it are not significant.

**D. Decision for each pair**

- A is ahead of B when $P(A>B) \ge 0.9$ and its p passes Holm.
- B is ahead of A when $P(A>B) \le 0.1$ and its p passes Holm.
- Otherwise, no difference is declared.

The Welch interval goes in the same row and only says by how much:

- entirely above zero: A is higher on average;
- entirely below zero: B is higher on average;
- crossing zero: the interval cannot tell which one is higher.

**E. Reading H1 and H2**

- **H1 (tweets):** BERTopic, TopicGPT, CPS and LLMusic must each be ahead of LDA and of NMF (8 pairs).
- **H2 (Folha):** LDA must be ahead of BERTopic, of TopicGPT, of CPS and of LLMusic (4 pairs).
- Each hypothesis holds only if every pair involved meets the rule of D.

**F. H3, after the hybrid methodology is built** (details in §8.4)

1. On each corpus, the reference is the method with the highest mean NPMI among the six, with its runs from H1 and H2 (10 seeds, or 5 runs for TopicGPT, CPS and LLMusic). The same reference is used for the three metrics.
2. The hybrid, in the configuration chosen in §8.2, is run with seeds 1 to 10, without researcher intervention.
3. For NPMI, TD and coverage, Welch is computed as in B2, but one-sided, with $d$ = hybrid − best and the lower bound $L = d - t_{0.95,\nu} \cdot SE$.
4. On that corpus, the hybrid is not inferior if $L > -s_{best}$ for NPMI, TD and coverage, where $s_{best}$ is the standard deviation of the reference across its runs on that corpus. H3 is accepted if the three conditions hold on both corpora. The test is performed only once.

```mermaid
flowchart TD
    S["Selected LDA, NMF, BERTopic<br/>(seed 42, selection only)"] --> R["Refit with seeds 1 to 10<br/>10 NPMI values per model and corpus"]
    G["TopicGPT, CPS, LLMusic: 5 runs per corpus<br/>5 NPMI values per method"] --> P
    R --> P["For each pair A, B, two by two<br/>(15 per corpus, 30 in total)"]
    subgraph MW["Mann-Whitney (non-parametric): how often A beats B"]
        U1["Pool and rank the n_A + n_B values"] --> U2["U_A = R_A − n_A(n_A+1)/2<br/>P(A>B) = U_A / (n_A·n_B)"] --> U3["Exact two-sided p"]
    end
    subgraph WE["Welch (parametric): by how much, on average"]
        W1["Mean and SD of each list"] --> W2["d = mean(A) − mean(B)<br/>SE = √(s²A/nA + s²B/nB), ν"] --> W3["One 95% interval for the difference<br/>d ± t(0.975, ν)·SE"]
    end
    P --> U1
    P --> W1
    U3 --> H["Holm over the 30 p-values"]
    H --> D{"P(A>B) ≥ 0.9<br/>and p passes Holm?"}
    D -->|yes| A1["A ahead of B"]
    D -->|no| D2{"P(A>B) ≤ 0.1<br/>and p passes Holm?"}
    D2 -->|yes| B1["B ahead of A"]
    D2 -->|no| N["No difference declared"]
    A1 & B1 & N --> T["Results row per pair and corpus<br/>P(A>B) · p (Holm) · decision · d [95% CI]"]
    W3 --> T
```

## 8. After the experiment: hybrid methodology (DSR)

The Design Science Research cycles (Hevner et al., 2004; Hevner, 2007) use the results of the experiment to guide the
design of the artifact and to set the reference it must match:

- **Idea:** an LLM-based pipeline, built as a skill for Claude Code, in which the LLM proposes topics and anchor documents, the documents are placed by cosine similarity to the centroids of the labeled ones, and blind judges from a second LLM review the topics. Where traditional NLP components add value (selecting what the LLM reads, reducing the text, representing the documents) is a **hypothesis to be tested**, one component at a time (§8.2). The researcher approves at the checkpoints.
- **Evaluation, with the same protocol:** on each corpus, the hybrid in its best configuration (§8.2) is run with seeds 1 to 10, without researcher intervention, and compared with the method with the highest mean NPMI among the six (§8.4).
- **H3 is accepted** when the one-sided 95% **Welch** lower bounds of the mean differences to the method with the highest mean NPMI lie **above minus one standard deviation of that method across its runs, for NPMI, TD and coverage**. This is a non-inferiority test on three metrics.
- **Then, in use:** at least two case studies with social science researchers (§8.6). The benchmark on the two corpora (H3) is the synthetic evaluation; the case studies are the naturalistic one.

### 8.1 The three DSR cycles

The controlled experiment is the initial **rigor cycle**: its statistical tests ground the knowledge
(which method works on which corpus profile, and at what cost) that feeds the design of the artifact.

```mermaid
flowchart LR
    subgraph AMB["Environment"]
        direction TB
        A1["Social researchers<br/>thematic and content analysis"]
        A2["PT-BR corpora<br/>short and long text"]
        A3["Problem: too much text<br/>for manual reading; LLMs with<br/>hallucination, little explainability and bias"]
    end

    subgraph PROJ["DSR research"]
        direction TB
        P1["Build<br/>hybrid methodology:<br/>LLM + NLP components,<br/>skill and interface"]
        P2["Evaluate<br/>variants against the base; then,<br/>in a single test, not inferior to<br/>the best of the six methods (H3)"]
        P1 -->|"artifact"| P2
        P2 -->|"adjustments"| P1
    end

    subgraph BASE["Knowledge base"]
        direction TB
        B1["Literature review: LDA, NMF, BERTopic,<br/>TopicGPT, CPS, LLMusic"]
        B2["Metrics: NPMI, TD,<br/>coverage"]
        B3["Controlled experiment<br/>results (H1, H2),<br/>reference for H3"]
    end

    AMB -->|"Relevance cycle<br/>requirements and criteria"| PROJ
    PROJ -->|"Relevance cycle<br/>prototype in use,<br/>≥ 2 case studies"| AMB
    BASE -->|"Rigor cycle<br/>foundations and methods"| PROJ
    PROJ -->|"Rigor cycle<br/>contributions"| BASE
```

| Cycle | In this project |
|---|---|
| **Relevance** | requirements coming from qualitative social research: interpretability, replicability and human oversight; the artifact returns to the environment and is field-tested by social science researchers in at least two case studies (time and checkpoint logs, and a questionnaire) |
| **Design** | build the prototype, test each NLP variant against the base pipeline and adjust it; the resulting configuration then goes to the H3 test, performed only once |
| **Rigor** | draws on the literature and on the statistical tests of the controlled experiment; gives back the comparison under a declared protocol, the evaluated methodology and, for Information Systems, initial design principles for dividing analytical work between LLMs and people, drawn from the decisions recorded at the checkpoints, and an audit trail that supports accountability |

### 8.2 The artifact: how the hybrid methodology works

The hybrid is treated as a hypothesis to be built and tested, not as a given. It is developed as a prototype with two parts: an **agent skill**, a documented workflow that an LLM agent runs step by step in a harness such as Claude Code, and an **interactive visual interface** for the researcher. The pipeline is not fixed: the base version below is the starting point, and each NLP component is a variant to be tested against it. The LLM suggests, the metrics inform and the researcher decides. The final product will be a provider-agnostic platform that can run with any local or online model.

```mermaid
flowchart LR
    C[/"PT-BR corpus"/] --> R["Representations<br/>Qwen3, TF-IDF, LSA, fusion (c)"]
    C --> S1["Random sample n1<br/>Cochran + hypergeometric"]
    C --> SEL["Selection for the proposal<br/>random or CPS (a)"]
    SEL --> TXT["Text the LLM reads<br/>original, TF-IDF sentences<br/>or TF-IDF lemmas (b)"]
    TXT --> PR["LLM proposes topics<br/>and anchor documents"] --> CO["LLM consolidates"]
    S1 --> LB["LLM labels the sample"]
    CO --> LB
    LB --> AN["Centroids, τ and δ<br/>assigned, ambiguous or residue;<br/>far documents: candidate rare topics"]
    R --> AN
    AN --> JU["Blind judges from a second LLM<br/>split broad topics, mark subtopics<br/>original text, planted controls"]
    JU --> RE["reduce: lowers τ<br/>keeping the judged NPMI"]
    RE --> EV["Evaluation<br/>c-TF-IDF, NPMI, TD, coverage, controls"]
    EV --> HU{"Researcher approves, corrects<br/>or rejects the topics?"}
    HU -->|"no, with feedback"| PR
    HU -->|"yes"| FI["Final topics<br/>+ record of every decision"]
```

**Base pipeline**

1. Random sample n1 of the corpus, sized for 95% confidence (formulas below).
2. The LLM (`gemma4:31b`, or equivalent, as in the prompt-based methods) proposes topics and anchor documents from windows of the proposal set, then consolidates them.
3. The LLM labels the sample.
4. The centroid of each topic is the normalized mean of its labeled documents; each document is assigned, ambiguous or residue by cosine, τ and δ, and the documents far from all centroids are grouped as candidate rare topics.
5. Blind judges from a second LLM, reading the original text, review the topics: they split the broad ones and mark subtopics. Three of them vote by majority, in at most two rounds, with planted controls.
6. `reduce` lowers τ along the grid without losing the judged NPMI.
7. Keywords by c-TF-IDF (top 10); NPMI, TD, coverage and controls (k-means, random anchors, zero-shot).
8. The researcher approves, corrects or rejects the topics at checkpoints in the interface; a rejection with feedback returns to the proposal.

**NLP variants, one at a time, each against the base**

| Variant | What changes | Where it runs | Compared with |
|---|---|---|---|
| base | random sample, original text, Qwen3-Embedding | short and long | none |
| (a) selection | TF-IDF+LSA clustering, as in CPS, selects the central and boundary documents from which the LLM proposes topics, instead of a random sample; the random sample is still labeled | short and long | base |
| (b) input | the LLM reads the sentences with the highest TF-IDF, or only the lemmas with the highest TF-IDF weight, without stopwords, in text order, to save tokens | long only | base |
| (c) representation | centroids and cosine in TF-IDF, LSA or a fusion of LSA and Qwen3 | short and long | base |

**Choosing the variants.** The rule is fixed before the runs and applied on each corpus.

- **Every variant** is compared with the base by the **precision of the blind judges**, who read the original text: the variant replaces the base only if its precision is not lower.
- **Variant (c)** must also keep, in all runs, the **leave-one-out agreement** with the LLM labels at least equal to that of the base (Qwen3), a coverage at most 0.05 lower than that of the base, and an NPMI not lower than that of k-means in the same space.
- **NPMI across representations** is only reported, because the c-TF-IDF uses the same lemmas as TF-IDF and LSA. In variant (b), the tokens read by the LLM are also reported, since its purpose is to save them.
- A human reading of the documents that each representation adds or removes completes the analysis.

The design cycle ends here: the adjustments to the prototype are made in this comparison, and the configuration that passes goes to the H3 test, performed only once (§8.4).

**Formulas**

- **Sample size (n1):** the larger of two values.
  - Cochran with finite-population correction: `n0 = z²·p(1−p)/e²`, `n = n0 / (1 + (n0−1)/N)`, with p = 0.5 and e = 0.05.
  - Hypergeometric coverage: the smallest n such that a topic of prevalence `p_min` (2%) has at least `m` (5) documents in the sample with probability at least `c` (95%).
- **Centroid:** `c_t = normalize(mean of the vectors of the documents labeled t)`.
- **Assignment:** with `s1` and `s2` the highest and second-highest cosines, a document is assigned if `s1 ≥ τ` and `s1 − s2 ≥ δ`, ambiguous if `s1 ≥ τ` and `s1 − s2 < δ`, and residue if `s1 < τ`.
- **τ and δ:** τ is the 0.10 quantile of the cosine of each anchor with the centroid of its own topic (leaving the anchor out); δ is the 0.25 quantile of the anchors' margins.
- **Fusion (variant c):** the vector `[√α·Q, √(1−α)·L]`; since the rows are unit vectors, `cos = α·cosQ + (1−α)·cosL`.
- **c-TF-IDF (skill):** `tf = n_term / n_tokens_class`, `idf = log(1 + A / n_term_in_all_classes)`, with A the mean number of tokens per class; top 10 per topic. BERTopic uses the BM25-style variant.
- **Coherence and diversity:** NPMI (gensim, window 10, top 10) and `TD = unique terms / (K·10)`.
- **Coverage:** `(assigned + ambiguous) / N`; for LLMusic, the share of documents with at least one score ≥ 3.
- **CPS separation score:** `s_i = inter_i − intra_i`, the mean distance to the other groups minus the mean distance to the own group.
- **Leave-one-out agreement (variant c):** the share of the LLM-labeled documents whose nearest centroid, recomputed without them, is the one of their own label.
- **Label-based metrics:** NMI, ARI and purity (news × sections; funk × human annotation); on the funk lyrics, F1 per excerpt × topic pair against the majority of the 3 annotators.

### 8.3 Timeline

```mermaid
flowchart LR
    E1["Stage 1 · Controlled experiment<br/>6 methods × 2 corpora"] --> E2["Stage 2 · Analysis<br/>H1, H2, cost per step,<br/>reference for H3"]
    E2 --> E3["Stage 3 · Design cycle<br/>base pipeline + NLP variants (a) to (c),<br/>tested and adjusted"]
    E3 --> E4["Stage 4 · Synthetic evaluation<br/>H3, tested only once,<br/>+ funk validation"]
    E3 -->|"adjustments"| E3
    E4 --> E5["Stage 5 · Case studies<br/>at least 2 uses by social researchers<br/>checkpoints + time + questionnaire"]
    E5 --> E6["Stage 6 · Dissemination<br/>dissertation, public code<br/>and documentation"]
```

The adjustments belong to stage 3. The H3 test is not repeated: if the hybrid does not meet the criterion, the result is reported as it is.

### 8.4 H3, non-inferiority with Welch, step by step

1. **Reference.** On each corpus, the method with the highest mean NPMI among the six (LDA, NMF, BERTopic, TopicGPT, CPS and LLMusic), with its runs from H1 and H2 (10 seeds, or 5 runs for the three prompt-based methods). It is the reference for the three metrics.
2. **Runs.** The hybrid, in the configuration chosen in §8.2, is run with seeds 1 to 10, without researcher intervention.
3. **Difference**, for NPMI, TD and coverage: $d = \bar{x}_{hybrid} - \bar{x}_{best}$, with SE and $\nu$ as in §7.1.
4. **One-sided 95% lower bound:** $L = d - t_{0.95,\nu}\, SE$: `scipy.stats.ttest_ind(h, b, equal_var=False, alternative='greater').confidence_interval(0.95).low`.
5. **Decision:** H3 is accepted on a corpus if $L > -s_{best}$ for NPMI, TD and coverage, where $s_{best}$ is the standard deviation of the reference across its runs on that corpus. The three conditions must hold on both corpora. The test is performed only once.

Because the three conditions must hold together, no correction for multiple tests is needed. If a metric does not vary across the runs of either side, $SE = 0$ and $L = d$. When the reference covers every document, as LDA does, the hybrid must leave fewer than 5% of them without a topic. The topic labels, which NPMI ignores, are assessed by the researchers in the case studies (§8.6).

**What a seed changes.** Each seed draws a new random sample and repeats the whole pipeline: topic proposal, labeling, centroids and blind judges. The variation across seeds therefore includes that of the LLM.

**Margins.** Each margin is one standard deviation of the reference across its runs on that corpus, for each metric. The rule is fixed before the runs, and the values come from the runs of H1 and H2, before the hybrid is tested. A hybrid that falls below the reference by less than the reference's own variation between seeds is indistinguishable from running the reference again. When the reference covers every document, the standard deviation of its coverage is zero, and the 5% rule above applies.

**Power.** Because the margin scales with the reference's standard deviation, the pass rate does not depend on the scale of the metric. In a simulation with equal means and equal standard deviations on both sides, the condition is met on a corpus in about 69% of the cases against a reference with 10 seeds, and in 51% against one with 5 runs; a hybrid that varies more than the reference passes less often. Not meeting the criterion therefore does not show that the hybrid is inferior.

```mermaid
flowchart LR
    S1["Best of the six methods<br/>highest mean NPMI on the corpus<br/>(its runs from H1 and H2)"] --> R["Run the hybrid<br/>seeds 1 to 10<br/>no researcher intervention"]
    R --> D["NPMI, TD and coverage:<br/>d = mean(hybrid) − mean(best)<br/>Welch SE and ν"]
    D --> L["L = d − t(0.95, ν)·SE"]
    L --> Q{"L > −s_best for NPMI,<br/>TD and coverage,<br/>on this corpus?"}
    Q -->|yes| OK["Not inferior on this corpus<br/>(H3 needs both corpora)"]
    Q -->|no| NO["H3 not accepted on that corpus"]
```

### 8.5 Complementary validation on the funk lyrics

This is a complementary validation, outside H1 to H3. CPS and LLMusic are already compared with the other methods on the two corpora of the experiment; here, the hybrid of this work, BERTopic and NMF are compared with LLMusic on the data for which it was created, the Brazilian funk lyrics (§3). This section describes the design only.

| Arm | Tweets and Folha (H1 to H3) | Funk (complementary) |
|---|---|---|
| LDA, TopicGPT, CPS | yes | no |
| NMF, BERTopic | yes | yes |
| LLMusic | yes | topics and scores of the study as reference |
| This hybrid, in the configuration chosen in §8.2 | yes, in H3 | yes |

- **Discovery:** the hybrid, BERTopic and NMF are run on the 805 excerpts and compared with the 11 topics of the original study (NPMI, TD and C_v).
- **Assignment:** the gold standard is the 723 pairs validated by the three annotators, and the comparison is between our assignment and the scores of LLMusic (F1 and κ against the majority of the annotators).
- **Caveats:**
    - part of the gold standard was proposed by GPT-4 and validated by the annotators, which may favor LLMusic;
    - our assignment gives a single label, and the gold standard is multilabel;
    - the repositories have no license and the lyrics are copyrighted, so no excerpt is shown.
- The results are reported descriptively.

### 8.6 Naturalistic evaluation: at least two case studies

After H3, the artifact is evaluated in use (H4), in a multiple-case study with at least two cases (Yin, 2018). This is the test of the relevance cycle.

- **Choice of the cases:** ongoing qualitative research conducted by social science researchers, on heterogeneous material (for example, semi-structured interviews, Instagram and Facebook posts, journalistic material, video and image descriptions). The cases are not defined yet.
- **What the researchers do:** apply the hybrid methodology to their own corpus, approving, correcting or rejecting the topics, with their keywords and documents, at each checkpoint of the interface.
- **Objective measures:** time spent and the decisions recorded at the checkpoints, logged by the interface and compared with the researchers' usual manual workflow.
- **Questionnaire:** asks the researchers whether the topics are interpretable, useful and traceable to the decisions behind them.
- **Analysis:** descriptive, given the few cases. H4 is not supported if most researchers do not rate the topics as useful, no time is saved in relation to the manual workflow or most topics are rejected at the checkpoints.
- **Ethics:** the study will be submitted to a research ethics committee before the case studies.
- **Sensitive data:** for sensitive data, such as interviews, the LLM runs locally (Ollama) instead of the cloud service, so the data do not leave the researcher's machine.

## 9. Ideal experiment architecture

The central idea is a **single output contract**. The six methods and the hybrid of this work produce the same
artifacts per run (topics, assignments and times, plus a copy of the configuration), and everything downstream
(metrics, selection, stability, statistics and report) does not know which model generated the topics. This way,
all of them are measured in exactly the same way.

LLMusic is multilabel, so its assignment lists every topic with a score of at least 3 for each document, and its coverage counts the documents with at least one.

```mermaid
flowchart TB
    CFG[("configs/experiment.yaml<br/>corpora, K ranges, grids,<br/>seeds, top_k = 10")]

    subgraph EXT["External services"]
        direction LR
        OLL["Local Ollama<br/>qwen3-embedding:8b"]
        CLD["Ollama Cloud<br/>gemma4:31b"]
    end

    subgraph DAD["Stage 1 · Data"]
        direction LR
        RAW[("data/raw<br/>source CSV")] --> PRE["preprocessing.py<br/>cleaning, sampling, language,<br/>lemmas, dictionary"]
        PRE --> LIM[("data/clean<br/>corpus, lemmas, dictionary")]
        PRE --> EMB["embeddings.py<br/>resumable cache"] --> NPY[("embeddings .npy")]
    end

    subgraph MOD["Stage 2 · Models: fit(corpus, config, seed)"]
        direction LR
        M1["lda.py"] ~~~ M2["nmf.py"] ~~~ M3["bertopic.py"] ~~~ M4["topicgpt.py"] ~~~ M5["cps.py"] ~~~ M6["llmusic.py"] ~~~ M7["hybrid.py"]
    end

    subgraph CON["Stage 3 · Output contract: runs/date_corpus_model_seed/"]
        direction LR
        T1["topics.json<br/>10 keywords<br/>per topic"] ~~~ T2["assignments.csv<br/>document → topic"] ~~~ T3["timings.csv<br/>seconds per step"] ~~~ T4["config.yaml<br/>copy of the configuration"]
    end

    subgraph AVA["Stage 4 · Model-agnostic evaluation"]
        direction LR
        MET["metrics.py<br/>NPMI, TD, C_v, coverage"] --> SEL["selection.py<br/>K curve, grids,<br/>Pareto, tie-breaks"]
        SEL --> STB["stability.py<br/>seeds 1 to 10 or 5 runs, Jaccard"]
        STB --> EST["statistics.py<br/>P(A>B), exact Mann-Whitney,<br/>Holm, Welch, non-inferiority"]
    end

    REL["report/<br/>tables, figures,<br/>qualitative inspection"]

    CFG -.-> DAD & MOD & AVA
    EMB <--> OLL
    M4 & M5 & M6 & M7 <--> CLD
    LIM --> MOD
    NPY --> M3 & M7
    MOD --> CON
    CON --> MET
    SEL -.->|"selected configuration"| MOD
    STB -.->|"refit per seed"| MOD
    EST --> REL
    T3 --> REL
```

### 9.1 Folder structure

```text
experiment/
├── configs/
│   ├── experiment.yaml         # corpora, K ranges, grids, seeds, top_k = 10
│   └── topicgpt_prompts_ptbr/  # official prompts, translated
├── data/
│   ├── raw/                    # source CSV (not versioned)
│   └── clean/                  # clean corpus, lemmas, dictionary, embeddings (.npy)
├── src/
│   ├── preprocessing.py        # cleaning, sampling, lemmatization, dictionary
│   ├── embeddings.py           # incremental, resumable vector cache
│   ├── models/
│   │   ├── base.py             # interface: fit(corpus, config, seed) -> Result
│   │   ├── lda.py
│   │   ├── nmf.py
│   │   ├── bertopic.py
│   │   ├── topicgpt.py
│   │   ├── cps.py              # CPS selection + the TopicGPT pipeline
│   │   ├── llmusic.py          # themes, condensation with BERTopic, scores
│   │   └── hybrid.py           # hybrid of this work (§8.2)
│   ├── metrics.py              # NPMI, TD, C_v, coverage (same reference for all)
│   ├── selection.py            # K curve, grids, Pareto, tie-break rules
│   ├── stability.py            # repeated runs, Jaccard
│   ├── statistics.py           # P(A>B), exact Mann-Whitney, Holm, Welch CI, non-inferiority, power
│   └── timer.py                # wall-clock time per step -> timings.csv
├── runs/
│   └── <date>_<corpus>_<model>_s<seed>/   # topics.json, assignments.csv, timings.csv, config.yaml
├── report/                     # final tables and figures
└── tests/                      # metrics and decision rules with known cases (incl. the §7.1 examples)
```

### 9.2 Principles

- **Configuration declared before the run.** Each `runs/` folder keeps a copy of the `config.yaml` used, so that no number lacks provenance.
- **Cache invalidated by the configuration.** The cache key includes `top_k`, the K range and the grid, so that a protocol change never reuses old numbers.
- **Metrics outside the models.** The models do not compute their own metric; `metrics.py` does, on top of the output contract.
- **Time measured per step**, not just in total, to separate the cost of *embeddings*, search, fitting and LLM calls.

## 10. Environment and libraries

Environment of the base study, to be kept at the same versions so that the numbers are
comparable. The versions are those installed in the base project's `venv`.

**Machine:** Intel Core i7-11800H, 32 GB of RAM, RTX 3050 with 4 GB. LDA, NMF and BERTopic run
locally; the LLM of TopicGPT, CPS, LLMusic and the hybrid of this work runs on Ollama's cloud.

| Step | Library or model | Version | Use |
|---|---|---|---|
| Base | Python | 3.12.2 | |
| Base | numpy, pandas, PyYAML | 1.26.4, 2.3.3, 6.0.3 | data and configuration |
| Preprocessing | langdetect | 1.0.9 | keeps only Portuguese texts (fixed seed, so detection does not vary across runs) |
| Preprocessing | emoji | 2.15.0 | converts emojis to text (`demojize` in Portuguese) |
| Lemmatization | spaCy + `pt_core_news_lg` | 3.8.4 + 3.8.0 | lemmas, alphabetic tokens, *stopwords* |
| Lemmatization | NLTK | 3.9.1 | Portuguese *stopword* list used in BERTopic |
| BoW and models | gensim | 4.4.0 | dictionary (`no_below`, `no_above`), `LdaMulticore`, `Nmf` |
| Metrics | gensim `CoherenceModel` | 4.4.0 | NPMI and C_v, with `topn = 10` set explicitly (the silent default is 20) |
| *Embeddings* | Ollama + `qwen3-embedding:8b` | Ollama 0.40.1; Python client `ollama` 0.6.1 | 4,096-dimensional vectors, local |
| BERTopic | BERTopic | 0.16.4 | model, `ClassTfidfTransformer` (with `bm25_weighting` for the keywords), `reduce_topics`, `reduce_outliers` |
| BERTopic | umap-learn, hdbscan | 0.5.7, 0.8.40 | reduction and clustering |
| BERTopic | scikit-learn | 1.5.2 | vectorization; pinned to this version because umap-learn 0.5.7 and hdbscan 0.8.40 use a parameter renamed in 1.6 and removed in 1.8 |
| TopicGPT | `topicgpt_python` | 0.2.7, local fork `0.2.7+ptbr` | generation, refinement, assignment and correction; installed with `--no-deps`, because the package declares `vllm`, which does not install on Windows |
| TopicGPT | `openai` SDK | 1.109.1 installed | client for Ollama's OpenAI-compatible endpoint |
| TopicGPT, CPS, LLMusic, hybrid of this work | `gemma4:31b`, or equivalent | Ollama Cloud | LLM of the three prompt-based methods and of the hybrid; thinking disabled |
| TopicGPT | sentence-transformers + `paraphrase-multilingual-MiniLM-L12-v2` | 5.3.0 | refinement similarity (cosine > 0.5); replaces the package's `all-MiniLM-L6-v2`, which only covers English |
| TopicGPT | tiktoken | 0.13.0 | *token* counting |
| Labeling | Ollama + `gemma2:2b-instruct` | local | labels for NMF, LDA and BERTopic, for reading only |
| Published hybrids | CPS (Meira et al., 2026) | public repository, no license | notebook for clustering and selection (TF-IDF, LSA 50d, k-means, separation score); the TopicGPT stage is replaced by the Portuguese adaptation, with the same LLM |
| Published hybrids | LLMusic (Yepez Rojas et al., 2026) | public repository, no license; notebooks only | theme extraction and document × topic scoring; the BERTopic step is not in the repository and is implemented from the published configuration; `gemma4:31b` in place of the LLMs of the study |
| NLP variants | scikit-learn (TF-IDF, LSA, k-means) | 1.5.2, as above | variants (a) to (c), CPS and the k-means control |
| Artifact | Claude Code skill `topic-modeling-skill` | anonymous link at submission | the hybrid pipeline of §8.2 |
| Statistics | SciPy | 1.17.1 | exact Mann-Whitney (`method='exact'`), Welch t and its confidence interval (`ttest_ind(equal_var=False)`) |
| Report | matplotlib, seaborn, plotly, wordcloud, pyLDAvis | 3.10.8, 0.13.2, 6.1.2, 1.9.4, 3.4.1 | figures and visualizations |

## 11. Threats to validity

| Type | Threat | Mitigation |
|---|---|---|
| Conclusion | five runs per corpus for TopicGPT, CPS and LLMusic, fewer than the 10 seeds of the other models, because of the cost of the LLM calls; the original TopicGPT study reports different outputs across runs with identical settings | the five runs measure that variation; Mann-Whitney and Welch accept samples of different sizes; prompts, version and parameters recorded |
| Conclusion | selection with a single seed (42) | refit of the final model with ten other seeds (1 to 10) |
| Conclusion | with 10 × 5 runs, a pair at the 90% boundary has p = 0.013, above the strictest Holm threshold (0.05/30); 6 of the 8 pairs of H1 and 3 of the 4 pairs of H2 are of this kind | declared; such a pair may need to win more than 90% of the matchups to pass Holm, which makes H1 and H2 harder to accept, not easier |
| Conclusion | with 5 × 5 runs (pairs among TopicGPT, CPS and LLMusic), the lowest possible p is 0.0079, so Holm only lets one pass if most of the other pairs passed | declared; none of these pairs belongs to H1 or H2, and the Welch interval is reported for all of them |
| Conclusion / external | few case studies (at least two) | descriptive results only; time and checkpoint logs, and a questionnaire |
| Internal | the methods extract keywords differently: topic weights in LDA and NMF, c-TF-IDF variants in the others | the shared lemmas and dictionary reduce the difference but do not eliminate it |
| Internal | number of processes and document order change the BoW models | fix and record both in every run |
| Internal | the LLM of TopicGPT, CPS and LLMusic is not the one of the original studies, and the condensation step of LLMusic is implemented from its published configuration | the three and the hybrid of this work use the same LLM, so the difference among them comes from the pipeline; substitutions declared |
| Internal | LLMusic was designed for short excerpts and is multilabel, while the other methods assign one topic per document or a dominant one | declared; its coverage counts the documents with at least one score ≥ 3, and its result on long text is read with this caveat |
| Internal | LDA and NMF are selected by NPMI × TD, and BERTopic by a front of NPMI, TD and coverage, while TopicGPT, CPS and LLMusic have no search; since NPMI also decides the comparison, this may favor the three searched models over the prompt-based ones | declared; TD, coverage and C_v are reported alongside |
| Internal | LDA, NMF and BERTopic run locally and the LLM runs in the cloud, so the time of the prompt-based methods also depends on the load of the service | calls and tokens are reported with the time |
| Internal | the labeled neighbors added to small topics and the judge items were chosen in the Qwen3 geometry, which favors it over variant (c) | declared; the criteria are fixed before the runs |
| Internal / external | the variants are chosen on the same corpora where H3 is tested | the criterion is fixed before the runs and the chosen configuration goes once to the H3 test |
| Construct | automatic metrics are not equivalent to human judgment | qualitative inspection and keywords published alongside the metrics |
| Construct | NPMI is computed on the lemmas that TF-IDF and LSA also use, which may favor the variants built on them | the variants are chosen by blind-judge precision on the original text and, for (c), also by leave-one-out agreement; NPMI across representations is only reported |
| Construct | assignment precision, used to choose the NLP variants, comes from an LLM and not from people | the judges are blind, and planted controls measure their accuracy; in the case studies, the researchers judge the topics |
| External | one corpus per text length, none of intermediate length, and the two corpora also differ in genre and register | stated as a limitation; the protocol allows repeating it on other corpora |
| External | the LLMusic and CPS repositories have no license, and the funk lyrics are copyrighted | no excerpt is published; only counts, topics and metrics |

## 12. Status

- [x] Literature review (72 studies)
- [x] Preparation of the two corpora
- [x] Selection and evaluation protocol
- [ ] Experiment with the six methods (selection, repeated runs, comparison), under development
- [ ] Analysis (H1, H2) and qualitative inspection
- [ ] Hybrid methodology: base pipeline and NLP variants (a) to (c), under development
- [ ] Evaluation of the hybrid (H3) and complementary validation on the funk lyrics
- [ ] Case studies with social science researchers (H4, naturalistic evaluation)
