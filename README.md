# LDA, NMF, BERTopic and TopicGPT in Brazilian Portuguese

A controlled experiment that compares four topic modeling approaches on two Portuguese
corpora, one of long text (news articles from Folha de S. Paulo) and one of short text (tweets
about the 2022 Brazilian elections). The results then guide a hybrid methodology combining LLMs
and traditional methods, built and evaluated through Design Science Research (DSR).

This README describes **how the experiment will be carried out**: the design, the protocol, the
decision rules, the libraries and an ideal architecture to run it.

- **Master's program:** PPGEC/UPE, started in 2026.1, expected completion in 2027.2
- **Authors:** Douglas I. F. Ferreira, Fernando B. de Lima Neto (advisor), Luis F. de A. Pessoa (co-advisor)

---

## 1. Objectives, questions and hypotheses

| | |
|---|---|
| **General objective** | Develop an adaptive hybrid *framework* that integrates LLMs with traditional NLP methods, with rigor and human methodological oversight, for thematic analysis in qualitative social research in Brazilian Portuguese. |
| **SO1** | Review related work. |
| **SO2** | Experimentally compare the four approaches on short and long text. |
| **SO3** | Build, from the results, a new hybrid methodology as a DSR artifact. |
| **Q1** | How does the topic coherence of each method vary between long and short text? |
| **Q2** | What configuration does each method require on each corpus, and at what computational cost? |
| **H1** | BERTopic and TopicGPT outperform the *bag-of-words* models (LDA, NMF) on short text. |
| **H2** | LDA has the advantage on long text. |
| **H3** | A hybrid methodology, combining LLMs and traditional methods, is not inferior to the best individual method on each corpus. |

## 2. Experimental design

A technology-oriented controlled experiment (Wohlin et al., 2012), with a mixed approach:
automatic metrics plus qualitative inspection of the topics.

| Element | In the experiment |
|---|---|
| **Factors** | method (4 levels) and corpus (2 levels) |
| **Treatments** | LDA, NMF, BERTopic, TopicGPT |
| **Objects** | Folha de S. Paulo (long text, formal register), 2022 election tweets (short text, informal register) |
| **Response variables** | coherence (NPMI, C_v), diversity (TD), coverage and time per step; stability across seeds as a complementary measure |
| **Held constant** | 10 keywords per topic, same reference text and same dictionary per corpus, same admissible range of K |
| **Fixed before the runs** | selection rules, the rule for saying one model is ahead of another, seeds |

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

## 4. Models

| | LDA | NMF | BERTopic | TopicGPT |
|---|---|---|---|---|
| Family | probabilistic, *bag-of-words* | algebraic, *bag-of-words* | neural, *embeddings* | generative, LLM via *prompts* |
| Input | lemmas | lemmas | original text | original text |
| Implementation | gensim `LdaMulticore` | gensim `Nmf` | `qwen3-embedding:8b` (4,096 d) → UMAP (5 d, cosine distance) → HDBSCAN (Euclidean distance) → `reduce_topics` | official prompts translated into Portuguese, `gpt-oss:120b` on Ollama Cloud |
| K | input parameter | input parameter | output (clustering and reduction) | output (generation and refinement) |
| Keywords | top 10 of the topic | top 10 of the topic | top 10 of c-TF-IDF over the lemmas (BM25-style IDF) | top 10 of classic c-TF-IDF over the lemmas |

For lemmatization, spaCy `pt_core_news_lg` keeps only alphabetic tokens, without *stopwords* and
without tokens shorter than 3 characters. The dictionary is filtered in gensim (`no_below = 5`,
`no_above = 0.5`). BERTopic and TopicGPT receive the full text, because the encoder and the LLM
depend on the complete sentence, but their keywords come from the same lemmas and the same
dictionary. This way, all metrics share the same basis.

### 4.1 Pipeline flowchart

From the corpus to the 10 keywords of each topic, across the three branches, and from there to
the common evaluation. The diagram follows the paper's `pipeline.png` and adds the evaluation
steps.

```mermaid
flowchart LR
    C[/"Clean corpus<br/>Folha or tweets"/]

    subgraph RBOW["Bag-of-words branch"]
        direction LR
        PB["BoW preprocessing<br/>lemmatization → stopwords<br/>→ frequency filter"]
        NMF["NMF<br/>K curve →<br/>kappa × min. probability<br/>coverage ≥ 99.9%"]
        LDA["LDA<br/>K curve →<br/>alpha × eta"]
        SB{"Lexicographic selection<br/>1st highest NPMI<br/>2nd highest TD<br/>3rd lowest K"}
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
        TG["TopicGPT, generation<br/>gpt-oss:120b<br/>1,000 documents"]
        RF["Refinement<br/>LLM merges pairs with cosine > 0.5<br/>drops fewer than 10 mentions"]
        ST["Subtopics<br/>(optional)"]
        AT["Assignment of all<br/>documents<br/>+ correction"]
        KT["Keywords<br/>classic c-TF-IDF<br/>over the lemmas, top 10"]
        TG --> RF --> ST --> AT --> KT
    end

    C --> PB & PE & TG

    AV["Common evaluation<br/>NPMI, TD, C_v, coverage<br/>same reference per corpus"]
    SE["Refit with<br/>seeds 1 to 9<br/>LDA, NMF, BERTopic"]
    CP["Comparison<br/>P(A>B) ≥ 0.9 and<br/>Mann-Whitney with p<br/>below 0.05<br/>+ Jaccard"]
    NM["LLM labeling<br/>gemma2:2b<br/>for reading only"]

    KB & KE & KT --> AV --> SE --> CP
    KB & KE -.-> NM
```

The labels from the naming step (`gemma2:2b-instruct`) serve only for reading the topics and do
not enter any metric. The dashed line indicates that labeling applies only to NMF, LDA and
BERTopic: TopicGPT already writes the label of each topic.

## 5. Selection protocol (seed 42)

Selection runs once, with seed 42, on the comparison corpus itself. It therefore measures the
performance of a realistic selection, the one a user would make on their own corpus, and not
performance on unseen data.

**LDA and NMF**, in the same two stages:
1. K curve with 20 passes. On Folha, K ∈ {3, 5, 7, 8, 10, 12, 15, 20, 25, 30, 35, 40, 50}; on the tweets, K ∈ {3, 5, 7, 8, 10, 12, 15, 20, 25, 30}. The highest NPMI within the admissible range is chosen.
2. With that K fixed, a grid of 15 combinations with 10 passes:
   - LDA: `alpha` ∈ {symmetric, asymmetric, 0.01, 0.1, 0.5} × `eta` ∈ {default, 0.01, 0.1}
   - NMF: `kappa` ∈ {0.5, 1, 2, 3, 4} × `minimum_probability` ∈ {0, 0.01, 0.05}; combinations with coverage below 99.9% are discarded first, because leaving documents without a topic improves the metrics by discarding them

In both stages the rule is lexicographic: highest NPMI; on a tie, highest TD and then lowest K. A
Pareto front between NPMI and TD would tend to pick the lowest K in the range, because diversity
tends to fall as K grows. The final model is trained with the chosen combination and 20 passes.

**BERTopic**, in three steps:
1. **Structural grid** of 336 configurations per corpus: `n_neighbors` ∈ {10, 15, 20} × `min_cluster_size` ∈ {8, 25, 30, 40} × `min_samples` ∈ {5, 15} × EOM or *leaf* × `reduce_topics` target ∈ {10, 15, 20, 25, 30, 35, 40}.
   - Constraints: K within the range and n_raw ≤ 2K. This way, reduction consolidates a structure already present in the clustering, rather than producing it through chained merges.
   - Decision: Pareto front over NPMI × TD × coverage; ties broken by highest coverage and then by lowest K. Here coverage is an axis, not just a constraint, because NPMI tends to rise when the clustering leaves out the hardest documents.
2. **Outlier reassignment sweep** over the chosen configuration: 4 strategies (c-TF-IDF, *embeddings*, *probabilities*, *distributions*), with thresholds from 0 to 0.30 (0 to 0.90 for *embeddings*), including the no-reassignment option. The highest NPMI is chosen. Each corpus runs its own sweep and does not inherit the other's decision.
3. **Fit of the final model** with the chosen structural configuration and reassignment.

**TopicGPT** has no grid search, because the original paper does not tune hyperparameters. The
steps and decisions that play the role of selection are:
- generation on a sample of 1,000 documents, starting from a seed topic;
- refinement in which the LLM decides whether to merge topic pairs with cosine > 0.5 (up to 5 pairs per call), and which removes those with fewer than 10 mentions (the paper's value for a sample of this size);
- optional second-level subtopics, to refine broad topics; the metrics use the first level;
- assignment of every document in the corpus, with a correction step that redoes invalid answers;
- `gpt-oss` reasoning at the medium level, because it cannot be turned off, with 1,000 tokens per response, raised up to 4,000 when reasoning exhausts the limit.

## 6. Evaluation

All metrics use the **10 keywords** of each topic and, as reference, **the lemmatized corpus
itself**, with the same dictionary. The values are meant for comparing the models under the
same conditions; against other works, only the ranking of the models is comparable.

| Metric | What it measures | Detail |
|---|---|---|
| **NPMI** | coherence: how much the keywords co-occur | sliding window of 10 words; average over pairs and then over topics; drives selection and comparison |
| **TD** | diversity: proportion of unique words across topics | BERTopic's topic −1 is excluded |
| **C_v** | the most used coherence measure in the literature, and also the most contested | window of 110 words, larger than any tweet; reported alongside the keywords |
| **Coverage** | fraction of documents with a topic | full for LDA and TopicGPT; varies for NMF (`minimum_probability`) and BERTopic (*outliers*) |
| **Stability** | mean Jaccard between the 10 keywords of topics matched across seeds | greedy matching by highest Jaccard |
| **Time** | wall-clock cost per step | preprocessing, *embeddings*, search, final fit and LLM calls |
| **Qualitative inspection** | keywords and representative documents | done by one author |

## 7. Variation across seeds and comparison rule

1. The final LDA, NMF and BERTopic models are refit with the chosen configuration held fixed and seeds **42 and 1 to 9** (10 runs). Selection is not redone.
2. Model pairs are compared within each corpus: LDA × NMF, LDA × BERTopic and NMF × BERTopic, that is, 3 pairs per corpus and 6 in total.
3. **A is ahead of B on NPMI** when both conditions below hold at the same time:
   - across the 10 × 10 seed combinations, A beats B in at least 90% of them: P(A > B) ≥ 0.9, with a tie counting as 0.5;
   - the two-sided Mann-Whitney test gives p < 0.05.

   The samples are **independent**: seed 1 of LDA has no relation to seed 1 of BERTopic, because each number controls the internal randomness of a different algorithm. That is why the test is Mann-Whitney, which is neither paired nor assumes normality: it ranks the 20 NPMI values and counts, over the 10 × 10 matchups, how many A wins; that count is the U statistic, and U/100 is P(A > B) itself. With 10 seeds, the 90% criterion already implies p < 0.01 (at the boundary, p ≈ 0.003): the test confirms the criterion and is reported by convention. Optionally, the Holm correction is applied to the 6 p-values.
4. **TopicGPT** is left out of this analysis and compared descriptively. Each run requires one LLM call per document, and the original paper itself reports slightly different outputs across runs with the same configuration, partly due to the non-determinism of the LLM API.

## 8. After the experiment: hybrid methodology (DSR)

The Design Science Research cycle (Hevner, 2007) uses the results of the experiment to build
the artifact:

- **Idea:** choose the model by corpus profile and refine the hyperparameters with an LLM. The LLM suggests, the metrics decide and the researcher approves.
- **Evaluation, with the same protocol:** on each corpus, the hybrid methodology and the individual method with the highest mean NPMI are refit with 10 seeds each.
- **H3 is accepted** when the one-sided 95% lower bound of the mean NPMI difference (hybrid − best individual) lies **above −0.01**. This is a non-inferiority test with a margin of 0.01.

### 8.1 The three DSR cycles

The controlled experiment is the initial **rigor cycle**: it produces the knowledge (which
method works on which corpus profile, and at what cost) that feeds the design of the artifact.

```mermaid
flowchart LR
    subgraph AMB["Environment"]
        direction TB
        A1["Social researchers<br/>qualitative thematic analysis"]
        A2["PT-BR corpora<br/>social media, government, news"]
        A3["Problem: too much volume<br/>for manual reading; LLMs with<br/>hallucination, little explainability and bias"]
    end

    subgraph PROJ["DSR research"]
        direction TB
        P1["Build<br/>hybrid methodology"]
        P2["Evaluate<br/>same protocol,<br/>10 seeds,<br/>non-inferiority"]
        P1 -->|"artifact"| P2
        P2 -->|"adjustments"| P1
    end

    subgraph BASE["Knowledge base"]
        direction TB
        B1["Theory: LDA, NMF,<br/>BERTopic, TopicGPT"]
        B2["Metrics: NPMI, TD,<br/>C_v, coverage"]
        B3["Controlled experiment<br/>results (H1, H2)"]
    end

    AMB -->|"Relevance cycle<br/>requirements and criteria"| PROJ
    PROJ -->|"Relevance cycle<br/>artifact in use"| AMB
    BASE -->|"Rigor cycle<br/>foundations and methods"| PROJ
    PROJ -->|"Rigor cycle<br/>contributions"| BASE
```

| Cycle | In this project |
|---|---|
| **Relevance** | requirements coming from qualitative social research: interpretability, replicability and human oversight; the artifact returns as a tool for the researcher |
| **Design** | build the hybrid methodology and evaluate it against the best individual method, iterating until it meets the H3 criterion |
| **Rigor** | draws on the literature and the controlled experiment's results; gives back the comparison under a declared protocol and the evaluated methodology |

### 8.2 The artifact: how the hybrid methodology works

Planned flow, to be refined in the design cycle. Choosing the model by text length anticipates
H1 and H2 and depends on the experiment's results. The LLM **suggests**, the metrics **decide**
and the researcher **approves**: no configuration is accepted without passing all three.

```mermaid
flowchart TD
    C["New PT-BR corpus"] --> P["Corpus profile<br/>size, median length,<br/>register, sparsity"]
    P --> M{"Model choice<br/>based on the experiment's evidence"}
    M -->|"short text"| MC["BERTopic or TopicGPT"]
    M -->|"long text"| ML["LDA"]
    MC --> S["LLM suggests hyperparameters<br/>and K range"]
    ML --> S
    S --> F["Fit and metrics<br/>NPMI, TD, coverage"]
    F --> D{"Do the metrics improve<br/>within the protocol's rules?"}
    D -->|"no"| S
    D -->|"yes"| H{"Does the researcher approve<br/>keywords and documents?"}
    H -->|"no, with feedback"| S
    H -->|"yes"| R["Final topics<br/>+ record of every decision"]
```

### 8.3 Timeline

```mermaid
flowchart LR
    E1["Stage 1 · Controlled experiment<br/>4 methods × 2 corpora"] --> E2["Stage 2 · Analysis<br/>H1, H2, cost per step"]
    E2 --> E3["Stage 3 · Artifact design<br/>choice rules + LLM"]
    E3 --> E4["Stage 4 · Evaluation<br/>H3: non-inferiority"]
    E4 -->|"failed"| E3
    E4 -->|"passed"| E5["Stage 5 · Dissemination<br/>dissertation and public code"]
```

## 9. Ideal experiment architecture

The central idea is a **single output contract**. The four methods produce the same three
artifacts per run, and everything downstream (metrics, selection, stability, statistics and report) does
not know which model generated the topics. This way, all four are measured in exactly the same
way.

```mermaid
flowchart TB
    CFG[("configs/experiment.yaml<br/>corpora, K ranges, grids,<br/>seeds, top_k = 10")]

    subgraph EXT["External services"]
        direction LR
        OLL["Local Ollama<br/>qwen3-embedding:8b"]
        CLD["Ollama Cloud<br/>gpt-oss:120b"]
    end

    subgraph DAD["Stage 1 · Data"]
        direction LR
        RAW[("data/raw<br/>source CSV")] --> PRE["preprocessing.py<br/>cleaning, sampling, language,<br/>lemmas, dictionary"]
        PRE --> LIM[("data/clean<br/>corpus, lemmas, dictionary")]
        PRE --> EMB["embeddings.py<br/>resumable cache"] --> NPY[("embeddings .npy")]
    end

    subgraph MOD["Stage 2 · Models: fit(corpus, config, seed)"]
        direction LR
        M1["lda.py"] ~~~ M2["nmf.py"] ~~~ M3["bertopic.py"] ~~~ M4["topicgpt.py"]
    end

    subgraph CON["Stage 3 · Output contract: runs/date_corpus_model_seed/"]
        direction LR
        T1["topics.json<br/>10 keywords<br/>per topic"] ~~~ T2["assignments.csv<br/>document → topic"] ~~~ T3["timings.csv<br/>seconds per step"] ~~~ T4["config.yaml<br/>copy of the configuration"]
    end

    subgraph AVA["Stage 4 · Model-agnostic evaluation"]
        direction LR
        MET["metrics.py<br/>NPMI, TD, C_v, coverage"] --> SEL["selection.py<br/>K curve, grids,<br/>Pareto, tie-breaks"]
        SEL --> STB["stability.py<br/>seeds 1 to 9, Jaccard"]
        STB --> EST["statistics.py<br/>P(A>B), Mann-Whitney,<br/>Holm, non-inferiority"]
    end

    REL["report/<br/>tables, figures,<br/>qualitative inspection"]

    CFG -.-> DAD & MOD & AVA
    EMB <--> OLL
    M4 <--> CLD
    LIM --> MOD
    NPY --> M3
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
│   │   └── topicgpt.py
│   ├── metrics.py              # NPMI, TD, C_v, coverage (same reference for all)
│   ├── selection.py            # K curve, grids, Pareto, tie-break rules
│   ├── stability.py            # multi-seed refit, Jaccard
│   ├── statistics.py           # P(A>B), Mann-Whitney, Holm, non-inferiority
│   └── timer.py                # wall-clock time per step -> timings.csv
├── runs/
│   └── <date>_<corpus>_<model>_s<seed>/   # topics.json, assignments.csv, timings.csv, config.yaml
├── report/                     # final tables and figures
└── tests/                      # metrics and decision rules with known cases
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
locally; TopicGPT runs on Ollama's cloud.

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
| TopicGPT | `gpt-oss:120b` | Ollama Cloud | LLM for generation, refinement and assignment, medium reasoning level |
| TopicGPT | sentence-transformers + `paraphrase-multilingual-MiniLM-L12-v2` | 5.3.0 | refinement similarity (cosine > 0.5); replaces the package's `all-MiniLM-L6-v2`, which only covers English |
| TopicGPT | tiktoken | 0.13.0 | *token* counting |
| Labeling | Ollama + `gemma2:2b-instruct` | local | labels for NMF, LDA and BERTopic, for reading only |
| Statistics | SciPy | 1.17.1 | Mann-Whitney |
| Report | matplotlib, seaborn, plotly, wordcloud, pyLDAvis | 3.10.8, 0.13.2, 6.1.2, 1.9.4, 3.4.1 | figures and visualizations |

## 11. Threats to validity

| Type | Threat | Mitigation |
|---|---|---|
| Conclusion | one TopicGPT run per corpus, with a model different from the original (same GPT family) | descriptive comparison; prompts, version and parameters recorded |
| Conclusion | selection with a single seed (42) | refit of the final model with nine more seeds |
| Internal | number of processes and document order change the BoW models | fix and record both in every run |
| Construct | automatic metrics are not equivalent to human judgment | qualitative inspection and keywords published alongside the metrics |
| External | one corpus per text regime, and the corpora differ in more than length | stated as a limitation; the protocol allows repeating it on other corpora |

## 12. Status

- [x] Literature review
- [x] Preparation of the two corpora
- [x] Selection and evaluation protocol
- [ ] Running the experiment (selection, multi-seed refit, comparison)
- [ ] Analysis and qualitative inspection
- [ ] Construction and evaluation of the hybrid methodology (DSR)
#   r e s e a r c h _ d e s i g n  
 