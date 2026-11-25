# Text-specific, label-free internal quality metrics for document clustering

Scope: choosing among ~153 DEKM + FP-Max + K-Prototypes configurations on REUTERS-10K / RCV1-10K / 20NEWS (~2000 sampled docs, tf-idf rows and vocabulary available) without labels. Cosine silhouette on tf-idf is ~0.024 and does not separate the configurations.

Source access note: I read the full text of Zhao & Karypis (UMN TR 01-040, 2001; the journal version is Machine Learning 2004) and Grootendorst (2022). The Röder et al. (2015) PDF would not download (connection reset twice), so its per-measure correlation numbers are **not verified** here. Mimno 2011, Newman 2010 and Lau 2014 were confirmed only at the bibliographic level. Their formulas below come from standard knowledge and are flagged as such.

---

## Q1. Which text-specific internal metric best correlates with NMI/ACC on news datasets like Reuters/20NEWS?

### Takeaway
I found no source that directly compares topic coherence, Zhao–Karypis criteria and silhouette as predictors of NMI/ACC on Reuters or 20NEWS. The strongest evidence is indirect:
- Zhao & Karypis show that cosine-based I2 (Σ‖D_r‖) and H2 = I2/E1 are the best *objectives* on 15 text datasets, including two Reuters sets, judged by entropy and purity.
- A 2025 preprint finds that a cosine "Cohesion Ratio" (mean within-cluster similarity ÷ mean global similarity) has the highest Spearman correlation with NMI among intrinsic metrics on text embeddings, including 20 Newsgroups.

Topic coherence (NPMI, C_V) was validated against *human interpretability*, not against NMI.

### Cited Findings
- **Zhao & Karypis study design.** Zhao & Karypis compared seven or eight criterion functions (I1, I2, I3 = SSE, E1, H1, H2, G1, G2) on 15 document datasets. The datasets include re0 (Reuters-21578; 1504 docs, 13 classes) and re1 (Reuters-21578; 1657 docs, 25 classes), plus TREC, WebACE and OHSUMED. Quality was measured by entropy and purity — [Zhao & Karypis, "Criterion Functions for Document Clustering: Experiments and Analysis", UMN TR 01-040, 2001](https://conservancy.umn.edu/handle/11299/215490). Journal version: Zhao & Karypis, "Empirical and Theoretical Comparisons of Selected Criterion Functions for Document Clustering", *Machine Learning* 55:311–331, 2004 — [DTIC copy](https://apps.dtic.mil/sti/pdfs/ADA439425.pdf) (it returned 403 to my fetch, so the 2004 numbers are unverified).
- **Best criteria with direct k-way clustering.** "the I2 and the H2 criterion functions lead to the best solutions irrespective of the number of clusters or the measure used." Both were best or within 2% of the best. H1 came next, within 2%. I1, I3 (the SSE / K-means criterion) and G2 were consistently worse: 19–35% worse in entropy and 8–15% worse in purity — [Zhao & Karypis TR 01-040](https://conservancy.umn.edu/handle/11299/215490).
- **Overall conclusion.** The authors conclude that I2 (the vector-space / spherical K-means criterion) gives "reasonably good results", G1 and G2 perform worse, and "the H2 criterion function achieving the best overall results" — [same](https://conservancy.umn.edu/handle/11299/215490).
- **Caveat on the Zhao–Karypis evidence.** These results come from criteria used as *optimization objectives* within one algorithm family. They do not show that the criterion *value* correlates with external quality across partitions produced by different algorithms. Zhao & Karypis themselves show that I1, I2 and I3 all yield unbalanced solutions. I1 and I3 do so by producing "a mixture of large, loose clusters and small, tight clusters" — [same](https://conservancy.umn.edu/handle/11299/215490).
- **Cohesion Ratio study.** Neveditsin, Lingras & Mago (arXiv 2511.19350, 2025 preprint) define ρ_C = μ_I/μ_G using cosine similarity:
  - μ_I is the mean pairwise similarity within clusters.
  - μ_G is the mean pairwise similarity over all pairs.
  - Singleton clusters are assigned μ_G.

  They test six short-text datasets, including 20 Newsgroups (11,314 docs, 20 classes), expanded to 62 variants. Cohesion Ratio "has the highest correlation among intrinsic metrics with NMI and Homogeneity". Silhouette also correlates strongly and positively. Negated Davies–Bouldin correlates negatively. The correlations are shown only as a heatmap, with no numbers in the text — [Neveditsin et al. 2025](https://arxiv.org/html/2511.19350).
- **Correlations for the Cohesion Ratio study are in embedding space.** That paper clusters *sentence embeddings*, not tf-idf. Silhouette there is "typically Euclidean" — [same](https://arxiv.org/html/2511.19350).
- **Clustering vs. topic models (NPMI, C_V, TU).** Zhang, Fang, Chen & Namazi-Rad (NAACL 2022) report NPMI, C_V and topic diversity (TU) on the top 10 words. They find that clustering good contextual embeddings (SBERT, SimCSE) plus a good topic-word selection method yields more coherent and diverse topics than LDA or neural topic models. They do **not** report correlation of coherence with NMI — [Zhang et al. 2022, arXiv 2204.09874](https://arxiv.org/abs/2204.09874v1); [ACL Anthology 2022.naacl-main.285](https://aclanthology.org/2022.naacl-main.285.xml).
- **Older internal-vs-external text studies.** Ingaramo et al. (2008) correlate internal validity measures with F-measure on short-text corpora. Balbi et al. (JADT 2016) compare 15 validation measures on 13 corpora. I saw only search snippets, not the full text — [Ingaramo et al. 2008 (Springer, via unpaywall)](https://unpaywall.org/10.1007%2F978-3-540-78135-6_48); [Balbi et al., JADT 2016](https://www.iris.unina.it/retrieve/e268a72e-41c1-4c8f-e053-1705fe0a812c/jadt2016.pdf).

### Inferences
- **Recommended primary candidates:**
  - **I2 normalized:** I2/n = mean cosine of each doc to its cluster centroid.
  - **H2 = I2/E1.**
  - **Cohesion Ratio** (closely related to I1/I2 with a global baseline).

  Compute all three on L2-normalized tf-idf (or LSA) rows. They are the cosine/tf-idf-native analogues of compactness and separation, and the only metrics with text-clustering evidence linking them to external quality.
- **Why silhouette fails here.** On sparse tf-idf, pairwise cosines are near 0 for most pairs, so a ≈ b and silhouette collapses to about 0.02. Centroid-based I2 and E1 aggregate over the whole cluster (‖D_r‖), so they are much less noisy. This is my reasoning, not a cited result.
- **Use coherence as a secondary interpretability check.** NPMI or C_V over c-TF-IDF top terms, combined with topic diversity, is a check on topic quality, not a primary NMI proxy. No source found ties it to NMI.
- **Validate before selecting.** Because no source directly answers Q1 for our setup, the selection metric should be validated on our own data. We have labels for these benchmarks, so compute the Spearman/Kendall correlation of each candidate metric with NMI/ACC across the 153 configurations per dataset. Then pick the metric to use label-free; ideally choose it on one dataset and test it on the others.

### Gaps
- No published head-to-head comparison of NPMI/C_V coherence vs. I2/H2 vs. silhouette as NMI predictors on Reuters/20NEWS/RCV1 was found.
- Numeric correlation values from Neveditsin et al. are not given in the text (heatmap only).
- I could not obtain the 2004 Machine Learning version's tables. The numbers above come from the 2001 technical report, which uses the same authors and the same methodology.

---

## Q2. How to compute each metric concretely from a tf-idf matrix X (n×V, rows L2-normalized) and labels y?

### Takeaway
All Zhao–Karypis criteria reduce to cluster composite vectors D_r = Σ_{i∈S_r} d_i, so they cost O(nnz) to compute. Coherence needs per-cluster top-N terms and term co-occurrence statistics from a reference corpus; the 2000 docs themselves, or the full dataset, can serve as that corpus.

### Cited Findings
- **Composite vectors.** D_r = Σ_{d_i∈S_r} d_i and C_r = D_r/n_r. D is the composite vector of the whole collection. With unit-length d_i, Σ_{i,j∈S_r} cos(d_i,d_j) = ‖D_r‖² — [Zhao & Karypis TR 01-040](https://conservancy.umn.edu/handle/11299/215490).
- **Criterion formulas** (all from [Zhao & Karypis TR 01-040](https://conservancy.umn.edu/handle/11299/215490)):
  - **I1** (maximize) = Σ_r ‖D_r‖²/n_r. This includes self-similarities and corresponds to group-average similarity.
  - **I2** (maximize) = Σ_r Σ_{d_i∈S_r} cos(d_i, C_r) = Σ_r ‖D_r‖. This is the spherical K-means criterion.
  - **I3** (minimize) = Σ_r Σ_i ‖d_i − C_r‖² (SSE).
  - **E1** (minimize) = Σ_r n_r cos(C_r, C) ∝ Σ_r n_r D_rᵀD/‖D_r‖. It is described as "actually a hybrid", because the ‖D_r‖ term brings in within-cluster tightness.
  - **H1** = I1/E1 and **H2** = I2/E1, both maximized.
  - **G1** (MinMaxCut, cosine form, minimize) = Σ_r D_rᵀ(D−D_r)/‖D_r‖².
- **c-TF-IDF** (for cluster top terms): concatenate all documents of a cluster into one "class document". Then W_{t,c} = tf_{t,c} · log(1 + A/tf_t), where:
  - tf_{t,c} is the term frequency of t in class c;
  - A is the average number of words per class;
  - tf_t is the frequency of t across all classes.

  The +1 keeps values positive — [Grootendorst 2022, arXiv 2203.05794](https://arxiv.org/abs/2203.05794).
- **Topic diversity** (Dieng et al. 2020, as used by BERTopic) is the percentage of unique words among the top words of all topics. It lies in [0, 1], where 0 means redundant topics. BERTopic uses the top 25 words for diversity — [Grootendorst 2022](https://arxiv.org/abs/2203.05794). The top-25 detail comes from my reading of the paper's evaluation section. The extracted text says "percentage of unique words for all topics".
- **NPMI coherence.** BERTopic computes coherence as NPMI (Bouma 2009), with range [−1, 1]. It cites Lau et al. (2014) for NPMI's reasonable agreement with human judgment — [Grootendorst 2022](https://arxiv.org/abs/2203.05794); [Lau, Newman & Baldwin, EACL 2014](https://aclanthology.org/E14-1056/).
- **gensim implementation.** `gensim.models.CoherenceModel` supports `u_mass`, `c_v`, `c_uci` and `c_npmi`:
  - `u_mass` uses a bag-of-words corpus. The other three need tokenized `texts`.
  - Default window sizes: c_v 110; c_uci and c_npmi 10.
  - Default `topn` is 20.
  - Custom topics can be passed as `topics=[[w1, w2, ...], ...]` together with a `dictionary`. This is how to score K-Prototypes clusters.
  - The pipeline follows Röder et al.'s segmentation → probability estimation → confirmation → aggregation framework.

  — [gensim CoherenceModel docs](https://radimrehurek.com/gensim/models/coherencemodel.html)
- **C_V.** C_V computes cosine similarities between NPMI context vectors of the top words — [survey, arXiv 2401.15351](https://arxiv.org/pdf/2401.15351). The source paper is Röder, Both & Hinneburg, WSDM 2015, pp. 399–408 — [Paderborn record](https://ris.uni-paderborn.de/record/50761).
- **UMass.** Mimno, Wallach, Talley, Leenders & McCallum, "Optimizing Semantic Coherence in Topic Models", EMNLP 2011, pp. 262–272 — [ACL Anthology D11-1024](https://aclanthology.org/D11-1024/). From standard knowledge (not re-verified from the PDF): C_UMass = Σ_{m=2..M} Σ_{l<m} log[(D(w_m, w_l) + 1) / D(w_l)], using document co-occurrence counts D(·) in the training corpus itself.

### Inferences — concrete recipe (Python/scipy)
1. **Normalize.** `Xn = normalize(X)` (L2 rows). Build a one-hot cluster matrix `M` (n×k). Then `Dr = M.T @ Xn` (k×V), `nr = M.sum(0)` and `D = Xn.sum(0)`.
2. **Criteria.**
   - `I2 = norm(Dr, axis=1).sum()`, and report the normalized form `I2/n`.
   - `I1 = (norm(Dr, axis=1)**2 / nr).sum()`.
   - `E1 = (nr * (Dr @ D.T) / norm(Dr, axis=1)).sum()`.
   - `H2 = I2/E1` (higher is better).
3. **Cohesion ratio.** Mean within-cluster pairwise cosine is (‖D_r‖² − n_r)/(n_r(n_r−1)), which excludes self-pairs. Mean global pairwise cosine is (‖D‖² − n)/(n(n−1)). Then ρ_C = μ_I/μ_G, with μ_I averaged over clusters by pairs or by size.
4. **Top terms.** Per cluster, sum the raw term counts (or tf-idf) of member docs to get class tf. Apply c-TF-IDF and take the top N, for example N = 10.
5. **Coherence.** Score the top-term lists with gensim `CoherenceModel(topics=..., texts=tokenized_docs, dictionary=..., coherence='c_npmi'` or `'c_v')`. Average over clusters, ideally weighted by size, and report the per-cluster distribution as well.
6. **Diversity.** Topic diversity = |∪ top-N| / (k·N). Report it together with coherence, because coherence alone rewards repeated generic words (see Q4).
7. **Shared features.** Because DEKM/FP-Max columns differ across configurations, compute all of these on the **same fixed tf-idf representation** for every configuration. That way the score depends only on the partition (see Q3).

### Gaps
- The exact Röder et al. C_V configuration was not re-verified from the paper (the PDF failed to load). gensim's c_v default window of 110 is documented: [gensim](https://radimrehurek.com/gensim/models/coherencemodel.html). The configuration itself, from standard knowledge, is a boolean sliding window of 110, one-set segmentation, indirect cosine over NPMI vectors, and arithmetic mean.

---

## Q3. Evaluating clusters in a reduced neutral space (LSA/SVD, normalized tf-idf, sentence embeddings)

### Takeaway
Internal indices computed in each model's own learned embedding are not comparable across configurations, and raw high-dimensional input suffers from dimensionality effects. The defensible approach is to score every configuration's labels in one fixed space, or to aggregate over several agreeing spaces. Candidates are L2-normalized tf-idf (for I2/H2/cohesion), LSA/SVD of tf-idf, or a frozen sentence-embedding model.

### Cited Findings
- Wang & Ye (arXiv 2403.14830; 2024, revised 2026; preprint, not peer-reviewed as far as the page shows) argue that traditional internal validation measures (a) suffer from the curse of dimensionality on high-dimensional input and (b) give unreliable comparisons across embeddings from different spaces. Different training procedures and parameters produce different spaces.
- Wang & Ye propose detecting groups of embedding spaces that agree in how they rank partitions, then weighting index values across those spaces. They report better alignment with external measures, but the abstract page gives no numbers — [Wang & Ye, "Deep Clustering Evaluation: How to Validate Internal Clustering Validation Measures"](https://arxiv.org/abs/2403.14830).
- Neveditsin et al. compute intrinsic metrics (cosine Cohesion Ratio) on frozen pretrained sentence embeddings, and find Cohesion Ratio and silhouette track NMI there — [arXiv 2511.19350](https://arxiv.org/html/2511.19350).
- Zhang et al. (NAACL 2022) show that clustering contextual sentence embeddings (SBERT/SimCSE, with UMAP) gives coherent topics. This supports frozen sentence embeddings as a semantically meaningful neutral space for news text — [arXiv 2204.09874](https://arxiv.org/abs/2204.09874v1).
- Zhao & Karypis criteria are defined on unit-length tf-idf vectors with cosine similarity, so normalized tf-idf is their native space — [Zhao & Karypis TR 01-040](https://conservancy.umn.edu/handle/11299/215490).

### Inferences
- **Do not use DEKM's own latent space, or the concatenated [embedding | FP-Max binary] space, as the evaluation space.** Both change across the 153 configurations, which is exactly Wang & Ye's "different spaces" failure. Use a fixed space for every configuration:
  - (i) L2-normalized tf-idf → I2/n, H2, cohesion ratio;
  - (ii) LSA (TruncatedSVD to about 100–300 dimensions on tf-idf, then re-normalized) → silhouette (cosine), Calinski–Harabasz, I2;
  - (iii) optionally, a frozen sentence encoder (e.g. SBERT) if raw text is available.

  Agreement of the ranking across (i)–(iii) is a robustness check in the spirit of Wang & Ye.
- **Expected effect of LSA.** LSA should raise silhouette above about 0.02, because it de-sparsifies the data. Whether this improves its correlation with NMI is untested here and should be measured.
- **Caveat on LSA citation.** LSA itself (Deerwester et al. 1990) was not fetched in this session. It is cited from standard knowledge only.

### Gaps
- No source found that specifically benchmarks "LSA-space silhouette vs tf-idf-space I2" for NMI correlation on news data.
- Wang & Ye's numeric results were not accessed.

---

## Q4. Known biases and pitfalls, and how to control them

### Takeaway
The main biases are:
- cluster-size and balance effects in cosine criteria;
- coherence's sensitivity to the number of top words N and to the reference corpus;
- coherence ignoring redundancy across clusters;
- weak validation of automated coherence against humans for modern, non-LDA models;
- the fact that a metric validated for "interpretability" is not validated for "agreement with labels".

Control them with:
- fixed N and a fixed reference corpus;
- reporting coherence together with diversity;
- size-weighted averaging and inspection of cluster-size distributions;
- rank-correlation validation against NMI on labeled benchmarks.

### Cited Findings
- **Cluster balance in the Zhao–Karypis criteria.**
  - All internal criteria (I1, I2, I3) produce unbalanced solutions. I1 and I3 produce at least one very large, poor cluster of mixed categories, and the remaining clusters are pure and tight.
  - I2 avoids the single huge poor cluster.
  - Relative performance depends on sensitivity to clusters of differing tightness and on the ability to yield balanced solutions.
  - G1 (MinMaxCut), despite its balancing intent, often gives quite unbalanced solutions.

  — [Zhao & Karypis TR 01-040](https://conservancy.umn.edu/handle/11299/215490)
- **Number of top words N.** Lau & Baldwin (NAACL-HLT 2016, pp. 483–487) show that N is usually chosen arbitrarily, and that agreement of automatic coherence with human ratings falls steadily as N grows (N = 5, 10, 15, 20 tested). Aggregating over several N values improves robustness — [Lau & Baldwin 2016, ACL Anthology N16-1057](https://aclanthology.org/N16-1057/).
- **Coherence is not validated for neural/embedding models.** Hoyle et al. (NeurIPS 2021 spotlight) find a "validation gap": automated coherence, developed for classical models, has not been validated against humans for neural models. Automated metrics can declare models significantly different when human evaluations do not. They also find a "standardization gap" in how benchmarks are computed — [Hoyle et al. 2021, arXiv 2107.02173](https://arxiv.org/abs/2107.02173).
- **BERTopic's own caveats.** Grootendorst calls coherence and diversity "proxies of what is essentially a subjective evaluation", "just that, an indication". Citing Hoyle et al., he notes that the NPMI–human correlation may hold only for classical models — [Grootendorst 2022](https://arxiv.org/abs/2203.05794).
- **Topic-word selection matters.** In clustering-as-topic-modeling, the method used to select top words for a cluster strongly affects coherence and diversity scores — [Zhang et al., NAACL 2022](https://arxiv.org/abs/2204.09874v1).
- **Reference corpus.** gensim's sliding-window measures (c_v, c_npmi, c_uci) estimate probabilities from whatever `texts` are passed, and u_mass uses the corpus. Scores therefore depend on the choice of reference corpus and window size (110 vs 10) — [gensim docs](https://radimrehurek.com/gensim/models/coherencemodel.html). Röder et al.'s evaluation used external reference data; the commonly cited Palmetto setup uses Wikipedia — [survey arXiv 2401.15351](https://arxiv.org/pdf/2401.15351).

### Inferences (control strategies for our setup)
- **Generic and large-cluster bias.** If one cluster absorbs most documents, its c-TF-IDF top words become high-frequency generic news terms ("said", "pct", "year", "mln" in Reuters). These co-occur everywhere and score high on NPMI or UMass, so coherence can reward degenerate partitions. Controls:
  - strict stop-word, min_df and max_df filtering before extracting top terms;
  - c-TF-IDF rather than raw centroid weights (it down-weights terms frequent across clusters);
  - reporting topic diversity together with coherence (e.g. a product, or Pareto selection);
  - penalizing or flagging partitions whose largest-cluster share or size entropy deviates strongly.

  This is my reasoning: no source quantified it for news.
- **Choice of N and reference corpus.** Fix N (e.g. 10) and average over N ∈ {5, 10, 15}, following Lau & Baldwin. Use the same reference texts for every configuration: the full dataset, not the 2000-doc sample, to reduce sparse co-occurrence counts. Use NPMI with the standard window of 10, or document-level co-occurrence.
- **Dependence on k.** If all 153 configurations share k, then I2, H2 and coherence are comparable directly. If k varies, I2 rises with k (trivially, toward n), so use H2 or the Cohesion Ratio and check against a random-partition baseline at the same size distribution, i.e. a permutation z-score. This is an inference, not a cited result.
- **Optimization circularity.** If a configuration's clustering objective resembles the metric (e.g. spherical K-means ≈ I2), the metric favors that configuration. K-Prototypes on [DEKM | FP-Max] is not cosine-based, so this risk is moderate.
- **Final validation.** Since the benchmark labels exist, report Spearman ρ and Kendall τ between each candidate metric and NMI/ACC across the 153 configurations for each dataset. Also report top-1 regret (the NMI gap between the metric-selected configuration and the best configuration). Select the metric on held-out datasets.

### Gaps
- I found no empirical study that quantifies how much NPMI or C_V favors large or generic clusters in *clustering* (as opposed to LDA) settings. The size and generic bias above is reasoned, not cited.
- Röder et al.'s exact per-measure human-correlation numbers (often quoted as C_V being best) could not be verified from the primary PDF in this session. Secondary sources state that C_V agrees most closely with human judgment: [survey arXiv 2401.15351](https://arxiv.org/pdf/2401.15351). Treat this as secondary.
- Newman et al. 2010 (C_UCI, PMI on Wikipedia; "Automatic Evaluation of Topic Coherence", NAACL-HLT 2010) was not fetched. It is cited from standard knowledge only.
