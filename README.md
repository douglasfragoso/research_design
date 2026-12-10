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
| **General objective** | Develop an adaptive hybrid *framework* that integrates LLMs with traditional NLP methods, with rigor and human methodological oversight, for thematic and content analysis in qualitative social research in Brazilian Portuguese. |
| **SO1** | Review related work. |
| **SO2** | Experimentally compare the four approaches on short and long text. |
| **SO3** | Build, from the results, a new hybrid methodology as a DSR artifact, evaluated in use by social science researchers. |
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
| **Response variables** | coherence (NPMI), diversity (TD), coverage and time per step; C_v and stability across seeds reported as complementary measures, not used in the decision |
| **Held constant** | 10 keywords per topic, same reference text and same dictionary per corpus, same admissible range of K |
| **Fixed before the runs** | selection rules, the rule for saying one model is ahead of another, seeds (42 for selection; 1 to 10 for comparison) |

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
    SE["Refit with<br/>seeds 1 to 10<br/>LDA, NMF, BERTopic"]
    CP["Comparison<br/>P(A>B) ≥ 0.9 and<br/>exact Mann-Whitney<br/>with Holm<br/>+ Welch CI"]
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
| **C_v** | the most used coherence measure in the literature, and also the most contested | window of 110 words, larger than any tweet; reported alongside the keywords, complementary, not used in the decision |
| **Coverage** | fraction of documents with a topic | full for LDA and TopicGPT; varies for NMF (`minimum_probability`) and BERTopic (*outliers*) |
| **Stability** | mean Jaccard between the 10 keywords of topics matched across seeds | greedy matching by highest Jaccard; complementary, not used in the decision |
| **Time** | wall-clock cost per step | preprocessing, *embeddings*, search, final fit and LLM calls |
| **Qualitative inspection** | keywords and representative documents | done by one author |

## 7. Variation across seeds and comparison rule

1. The final LDA, NMF and BERTopic models are refit with the chosen configuration held fixed and seeds **1 to 10** (10 runs). Selection is not redone. Seed 42 is left out of the comparison: the configuration was chosen for being the best on seed 42, so that run would be optimistic.
2. Model pairs are compared within each corpus: LDA × NMF, LDA × BERTopic and NMF × BERTopic, that is, 3 pairs per corpus and 6 in total.
3. **A is ahead of B on NPMI** when both conditions below hold at the same time:
   - across the 10 × 10 seed combinations, A beats B in at least 90% of them: P(A > B) ≥ 0.9, with a tie counting as 0.5;
   - the two-sided **exact** Mann-Whitney test gives p < 0.05 after the **Holm correction** over the 6 p-values.

   The samples are **independent**: seed 1 of LDA has no relation to seed 1 of BERTopic, because each number controls the internal randomness of a different algorithm. That is why the test is Mann-Whitney, a non-parametric test that is not paired and assumes no distribution: it ranks the 20 NPMI values and counts, over the 10 × 10 matchups, how many A wins; that count is the U statistic, and U/100 is P(A > B) itself. With 10 seeds, at the 90% boundary the exact p is 0.0015, below the strictest Holm threshold (0.05/6), so the test confirms the criterion. The mean NPMI difference with its 95% interval from the parametric Welch test is reported as the effect size; it is not a second decision test (§7.1).
4. **TopicGPT** is left out of this analysis and, for H1, positioned descriptively within the ten-seed NPMI distributions of the other models. Each run requires one LLM call per document, and a second run would not be a comparable replicate:
   - the original paper sets temperature and top_p to 0 and still reports "slightly different outputs between two runs with identical settings" (Pham et al., 2024, §5.2 and footnote 5 of §4.4); its Table 1 reports single values, without variance or tests, and a run costs about 100 US dollars per dataset;
   - in the screening (sheet "Estudos", with the study characteristics), of the 12 studies that run an LLM by prompting, 1 declares a single run (Pham et al.), 3 repeat it 3 to 5 times (Meira et al., 2026; Theocharopoulos and Anagnostou, 2025; Doi et al., 2024) and 8 do not say (4 of them read only through the abstract).

### 7.1 Statistical analysis, step by step

**Mann-Whitney test (non-parametric).** For each pair of models (A, B) and each corpus, with $n_A = n_B = 10$ NPMI values (seeds 1 to 10):

1. **Pool and sort.** Put the 20 values in a single list, from lowest to highest.
2. **Rank.** Give ranks 1 to 20; tied values get the mean of the ranks they occupy.
3. **Sum the ranks of A:** $R_A$.
4. **Compute U for A:** $U_A = R_A - \frac{n_A(n_A+1)}{2}$. $U_A$ is the number of the $n_A n_B = 100$ seed pairs in which A beats B, with ties counting 0.5. For B, $U_B = n_A n_B - U_A$.
5. **Effect:** $P(A>B) = U_A / (n_A n_B) = U_A/100$.
6. **Exact p-value, two-sided.** Under the null hypothesis, every split of the 20 ranks into two groups of 10 is equally likely ($\binom{20}{10} = 184{,}756$ splits); p is the share of splits with a U at least as far from 50 as the observed one: `scipy.stats.mannwhitneyu(a, b, alternative='two-sided', method='exact')`. The normal approximation is not used: SciPy's default switches to it when n > 8, which would give p ≈ 0.003 at the boundary instead of the exact 0.0015.

**Note on conventions.** Textbooks often write $U_1 = n_1 n_2 + \frac{n_1(n_1+1)}{2} - R_1$, which counts the wins of the *other* group, and take the smaller of $U_1$ and $U_2$ to look up a critical table. That gives the same p-value but discards the direction. The rule here needs to know which model wins, so it uses $U_A$.

**Worked example** (toy, $n_A = n_B = 4$; the real runs use 10): A = 0.12, 0.15, 0.11, 0.14; B = 0.10, 0.13, 0.09, 0.08.

| Sorted value | 0.08 | 0.09 | 0.10 | 0.11 | 0.12 | 0.13 | 0.14 | 0.15 |
|---|---|---|---|---|---|---|---|---|
| Model | B | B | B | A | A | B | A | A |
| Rank | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |

$R_A = 4+5+7+8 = 24$; $U_A = 24 - 10 = 14$ (of 16 pairs); $U_B = 2$; $P(A>B) = 0.875$; exact two-sided p = 0.114. A wins most pairs, but 4 runs per model are not enough evidence. With 10 per model, the 90% boundary ($U_A = 90$) gives the exact p = 0.0015.

**Holm correction over the 6 p-values** (3 pairs × 2 corpora). Each test alone accepts a 5% chance of a false positive; with six tests, the chance of at least one rises to about 26%. Holm brings the chance of any false positive back to 5%:

1. sort the p-values from lowest to highest, $p_{(1)} \le \dots \le p_{(6)}$;
2. compare $p_{(1)}$ with $0.05/6$, $p_{(2)}$ with $0.05/5$, …, $p_{(6)}$ with $0.05/1$;
3. stop at the first p above its threshold; that one and all after it are not significant.

Example with invented p-values:

| Order | Pair | p | Threshold | Result |
|---|---|---|---|---|
| 1 | LDA × NMF (tweets) | 0.0012 | 0.05/6 = 0.0083 | passes |
| 2 | LDA × NMF (Folha) | 0.0015 | 0.05/5 = 0.0100 | passes |
| 3 | LDA × BERTopic (Folha) | 0.0040 | 0.05/4 = 0.0125 | passes |
| 4 | NMF × BERTopic (Folha) | 0.0210 | 0.05/3 = 0.0167 | stops here |
| 5 | LDA × BERTopic (tweets) | 0.0300 | 0.05/2 = 0.0250 | not significant |
| 6 | NMF × BERTopic (tweets) | 0.0600 | 0.05/1 = 0.0500 | not significant |

With 10 seeds, a pair that meets $P(A>B) \ge 0.9$ already has p ≤ 0.0015, below even the strictest threshold, so Holm rarely changes a decision; it makes the control of the family-wise error explicit.

**Decision for each pair:** A is ahead if $P(A>B) \ge 0.9$ and its p passes Holm; B is ahead if $P(A>B) \le 0.1$ and its p passes Holm; otherwise, no difference is declared.

**Effect size (Welch, parametric), reported and not used to decide.** It is computed on the same 10 NPMI values per model, one interval per pair and corpus (6 in total). TopicGPT has a single run, hence no variance and no interval.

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

**Why both columns.** P(A>B) and the Holm-corrected p decide; the interval only describes. A model can win 95% of the seed pairs by 0.002 NPMI, with an interval such as [0.001; 0.003]: it is ahead by the rule, but the advantage is negligible in practice. For someone choosing a model for social research, the magnitude tells whether switching is worth it. In H1 Welch only describes; in H3 it decides (§8.4), because the non-inferiority margin is itself in NPMI units.

**Why not other tests.** Wilcoxon signed-rank and Friedman need blocks, the same unit measured under every model; a seed number does not pair different algorithms, however many seeds there are (they would apply if each repetition drew a subsample of the corpus shared by all models). The Wilcoxon rank-sum test is the Mann-Whitney test itself. Kruskal-Wallis is unnecessary because the hypotheses are pairwise and Holm controls the family-wise error. The t test asks how much on average, not how often; with n = 10, normality cannot be checked, so Welch only measures magnitude in H1.

### 7.2 How the tests will run, step by step

This section puts the tests of §7.1 in the order in which they will run. It describes the procedure only; there are no results yet.

**A. Data**

1. The selection with seed 42 fixes the configuration of LDA, NMF and BERTopic on each corpus (§5).
2. Each of the three is refit with seeds 1 to 10, which gives 10 NPMI values per model and corpus. TopicGPT runs once per corpus and gives a single NPMI value.

**B. The pairs, two by two.** On each corpus the three models are compared two by two (LDA × NMF, LDA × BERTopic and NMF × BERTopic), that is, 3 pairs per corpus and 6 in total. For each pair (A, B), two calculations are made on the same 20 values, the 10 of A and the 10 of B.

*B1. Mann-Whitney, non-parametric: how often A beats B.* It uses only the order of the values and assumes no distribution.

1. Put the 20 values in a single list and sort them.
2. Give them ranks 1 to 20; tied values take the mean of their ranks.
3. Sum the ranks of A: $R_A$.
4. Compute $U_A = R_A - 55$, the number of the 100 seed pairs that A wins, with a tie counting 0.5.
5. Divide by 100: $P(A>B) = U_A/100$.
6. Compute the exact two-sided p-value.

*B2. Welch, parametric: by how much, on average.* It uses the mean and the variance of each list and assumes that the difference between the means is approximately normal.

1. Compute the mean of the 10 values of A and the mean of the 10 values of B.
2. Take the difference between the means, $d = \bar{x}_A - \bar{x}_B$. This is the effect size, in NPMI units.
3. Compute the standard deviation of each list, which shows how much each model oscillates across the seeds.
4. Combine the two into the standard error of the difference, $SE = \sqrt{s_A^2/10 + s_B^2/10}$. The more a model oscillates, the larger the SE and the wider the interval.
5. Compute the Welch degrees of freedom $\nu$, which also come from the two variances (formula in §7.1).
6. Take the critical value $t_{0.975,\nu}$ for 95%.
7. Form the interval $d \pm t_{0.975,\nu} \cdot SE$.

The result is **one interval, for the difference** between the two models, and not one interval per model. Two separate intervals, one per model, can overlap even when the difference is clearly above zero, so they are not used to compare.

**C. Holm, after the 6 pairs.** With the 6 p-values of B1:

1. sort them from the lowest to the highest;
2. compare them, in that order, with 0.05/6, 0.05/5, …, 0.05/1;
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

- **H1 (tweets):** BERTopic must be ahead of LDA and of NMF. TopicGPT is placed by where its single value falls within the 10-seed distributions of the other three, with no test.
- **H2 (Folha):** LDA must be ahead of NMF and of BERTopic.

**F. H3, after the hybrid methodology is built** (details in §8.4)

1. On each corpus, the best individual method is the one with the highest mean NPMI among LDA, NMF and BERTopic.
2. The standard deviation of its 10 values goes into the power analysis, which gives the number of seeds, at least 10 and at most 30.
3. The hybrid methodology and the best method are refit with that number of seeds.
4. Welch is computed as in B2, but one-sided, with $d$ = hybrid − best and the lower bound $L = d - t_{0.95,\nu} \cdot SE$.
5. On that corpus, the hybrid is not inferior if $L > -0.01$. H3 is accepted if this holds on both corpora.

```mermaid
flowchart TD
    S["Selected LDA, NMF, BERTopic<br/>(seed 42, selection only)"] --> R["Refit with seeds 1 to 10<br/>10 NPMI values per model and corpus"]
    R --> P["For each pair A, B, two by two<br/>(3 per corpus, 6 in total)"]
    subgraph MW["Mann-Whitney (non-parametric): how often A beats B"]
        U1["Pool and rank the 20 values"] --> U2["U_A = R_A − 55<br/>P(A>B) = U_A / 100"] --> U3["Exact two-sided p"]
    end
    subgraph WE["Welch (parametric): by how much, on average"]
        W1["Mean and SD of each list of 10"] --> W2["d = mean(A) − mean(B)<br/>SE = √(s²A/10 + s²B/10), ν"] --> W3["One 95% interval for the difference<br/>d ± t(0.975, ν)·SE"]
    end
    P --> U1
    P --> W1
    U3 --> H["Holm over the 6 p-values"]
    H --> D{"P(A>B) ≥ 0.9<br/>and p passes Holm?"}
    D -->|yes| A1["A ahead of B"]
    D -->|no| D2{"P(A>B) ≤ 0.1<br/>and p passes Holm?"}
    D2 -->|yes| B1["B ahead of A"]
    D2 -->|no| N["No difference declared"]
    A1 & B1 & N --> T["Results row per pair and corpus<br/>P(A>B) · p (Holm) · decision · d [95% CI]"]
    W3 --> T
    G["TopicGPT, 1 run per corpus"] --> Q["Descriptive: position within<br/>the 10-seed distributions"]
```

## 8. After the experiment: hybrid methodology (DSR)

The Design Science Research cycle (Hevner, 2007) uses the results of the experiment to build
the artifact:

- **Idea:** choose the model by corpus profile and refine the hyperparameters with an LLM. The LLM suggests, the metrics decide and the researcher approves.
- **Evaluation, with the same protocol:** on each corpus, the hybrid methodology and the individual method with the highest mean NPMI among LDA, NMF and BERTopic are refit with seeds 1 to 10, or more if the power analysis requires it (§8.4).
- **H3 is accepted** when the one-sided 95% **Welch** lower bound of the mean NPMI difference (hybrid − best individual) lies **above −0.01**. This is a non-inferiority test with a margin of 0.01.
- **Then, in use:** two case studies with social science researchers (§8.5). The controlled experiment and H3 are the artificial evaluation; the case studies are the naturalistic one.

### 8.1 The three DSR cycles

The controlled experiment is the initial **rigor cycle**: its statistical tests ground the knowledge
(which method works on which corpus profile, and at what cost) that feeds the design of the artifact.

```mermaid
flowchart LR
    subgraph AMB["Environment"]
        direction TB
        A1["Social researchers<br/>thematic and content analysis"]
        A2["PT-BR corpora<br/>short and long text"]
        A3["Problem: too much volume<br/>for manual reading; LLMs with<br/>hallucination, little explainability and bias"]
    end

    subgraph PROJ["DSR research"]
        direction TB
        P1["Build<br/>hybrid methodology"]
        P2["Evaluate<br/>same protocol,<br/>seeds 1 to n (n ≥ 10),<br/>Welch non-inferiority (H3)"]
        P1 -->|"artifact"| P2
        P2 -->|"adjustments"| P1
    end

    subgraph BASE["Knowledge base"]
        direction TB
        B1["Theory: LDA, NMF,<br/>BERTopic, TopicGPT"]
        B2["Metrics: NPMI, TD,<br/>coverage"]
        B3["Controlled experiment<br/>results (H1, H2)"]
    end

    AMB -->|"Relevance cycle<br/>requirements and criteria"| PROJ
    PROJ -->|"Relevance cycle<br/>artifact in use,<br/>2 case studies"| AMB
    BASE -->|"Rigor cycle<br/>foundations and methods"| PROJ
    PROJ -->|"Rigor cycle<br/>contributions"| BASE
```

| Cycle | In this project |
|---|---|
| **Relevance** | requirements coming from qualitative social research: interpretability, replicability and human oversight; the artifact returns to the environment and is field-tested by social science researchers in two case studies (time and checkpoint logs) |
| **Design** | build the hybrid methodology and evaluate it against the best individual method, iterating until it meets the H3 criterion |
| **Rigor** | draws on the literature and on the statistical tests of the controlled experiment; gives back the comparison under a declared protocol and the evaluated methodology |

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
    E4 -->|"passed"| E5["Stage 5 · Case studies<br/>2 uses by social researchers<br/>checkpoints + time"]
    E5 --> E6["Stage 6 · Dissemination<br/>dissertation and public code"]
```

### 8.4 H3, non-inferiority with Welch, step by step

1. **Number of seeds (power analysis, before the hybrid runs).** Take $\sigma$, the standard deviation of NPMI across the 10 seeds of the best individual method in H1 (highest mean NPMI among LDA, NMF and BERTopic). With margin $m = 0.01$, one-sided α = 0.05, power 0.80, and assuming no true difference, $n = \left\lceil 2\,(z_{0.95} + z_{0.80})^2\, \sigma^2 / m^2 \right\rceil$, then $n_{final} = \min(\max(10, n), 30)$. Examples: σ = 0.005 gives 4, so 10 seeds; σ = 0.01 gives 13; σ = 0.02 gives 50, capped at 30, with the lower power declared as a threat.
2. **Runs.** Refit the hybrid methodology and the best individual method with seeds $1, \dots, n_{final}$.
3. **Difference:** $d = \bar{x}_{hybrid} - \bar{x}_{best}$, with SE and $\nu$ as in §7.1.
4. **One-sided 95% lower bound:** $L = d - t_{0.95,\nu}\, SE$: `scipy.stats.ttest_ind(h, b, equal_var=False, alternative='greater').confidence_interval(0.95).low`.
5. **Decision:** H3 is accepted on a corpus if $L > -0.01$. It must hold on both corpora.

```mermaid
flowchart LR
    S1["σ of the best individual method<br/>(10 seeds of H1)"] --> N["Power analysis<br/>n = ⌈2(z0.95+z0.80)²σ²/0.01²⌉<br/>n_final = min(max(10, n), 30)"]
    N --> R["Refit hybrid and best method<br/>seeds 1..n_final"]
    R --> D["d = mean(hybrid) − mean(best)<br/>Welch SE and ν"]
    D --> L["L = d − t(0.95, ν)·SE"]
    L --> Q{"L > −0.01<br/>on this corpus?"}
    Q -->|yes| OK["Not inferior on this corpus<br/>(H3 needs both corpora)"]
    Q -->|no| NO["H3 not accepted on that corpus"]
```

### 8.5 Naturalistic evaluation: two case studies

After H3, the artifact is evaluated in use, in a multiple-case study with two cases (Yin, 2018). This is the test of the relevance cycle.

- **Choice of the cases:** ongoing qualitative research conducted by social science researchers, on heterogeneous material (for example, semi-structured interviews, Instagram and Facebook posts, journalistic material, video and image descriptions). The cases are not defined yet.
- **What the researchers do:** apply the hybrid methodology to their own corpus, approving or rejecting the keywords and documents at each checkpoint.
- **Objective measures:** time spent and the decisions recorded at the checkpoints, logged by the tool and compared with the researchers' usual manual workflow.
- **Analysis:** descriptive, given the few cases. The use evaluation is unfavourable if the time with the methodology is not lower than the manual workflow or most keywords and documents are rejected at the checkpoints.
- **Ethics:** the case data are submitted to a research ethics committee before the case studies.
- **Sensitive data:** for sensitive data, such as interviews, the LLM runs locally (Ollama) instead of the cloud service, so the data do not leave the researcher's machine.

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
        SEL --> STB["stability.py<br/>seeds 1 to 10, Jaccard"]
        STB --> EST["statistics.py<br/>P(A>B), exact Mann-Whitney,<br/>Holm, Welch, non-inferiority"]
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
| Statistics | SciPy | 1.17.1 | exact Mann-Whitney (`method='exact'`), Welch t and its confidence interval (`ttest_ind(equal_var=False)`) |
| Report | matplotlib, seaborn, plotly, wordcloud, pyLDAvis | 3.10.8, 0.13.2, 6.1.2, 1.9.4, 3.4.1 | figures and visualizations |

## 11. Threats to validity

| Type | Threat | Mitigation |
|---|---|---|
| Conclusion | one TopicGPT run per corpus, as in the original study, which reports different outputs across runs with identical settings; model different from the original (same GPT family) | descriptive comparison; prompts, version and parameters recorded |
| Conclusion | selection with a single seed (42) | refit of the final model with ten other seeds (1 to 10) |
| Conclusion | H3 capped at 30 seeds when the NPMI variance is high | power analysis declared before the runs; achieved power reported |
| Conclusion / external | only two case studies | descriptive results only; time and checkpoint logs |
| Internal | number of processes and document order change the BoW models | fix and record both in every run |
| Construct | automatic metrics are not equivalent to human judgment | qualitative inspection and keywords published alongside the metrics |
| External | one corpus per text regime, none of intermediate length, and the corpora differ in more than length | stated as a limitation; the protocol allows repeating it on other corpora |

## 12. Status

- [x] Literature review
- [x] Preparation of the two corpora
- [x] Selection and evaluation protocol
- [ ] Running the experiment (selection, multi-seed refit, comparison)
- [ ] Analysis and qualitative inspection
- [ ] Construction and evaluation of the hybrid methodology (DSR)
- [ ] Case studies with social science researchers (naturalistic evaluation)
