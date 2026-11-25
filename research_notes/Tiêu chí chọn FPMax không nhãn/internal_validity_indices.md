# Internal cluster validity indices (CVIs) as label-free selection criteria for FP-Max configurations (sparse text + mixed numeric/binary)

Context: DEKM 10-d embedding + appended binary FP-Max indicator columns, clustered with K-Prototypes; ~153 FP-Max configurations to rank without labels; current criterion = cosine silhouette on raw tf-idf (~0.024), which fails to track ACC/NMI/ARI.

Source-verification legend: items marked **[verified]** were read in full text or full abstract during this session; items marked **[secondary]** come from a search snippet or a review that summarizes the paper; items marked **[not verified this session]** are from background knowledge, with a real DOI/URL given, and should be checked before citing in a paper.

## Q1. Why does cosine silhouette on tf-idf give near-zero values and low discriminative power?

### Takeaway
On sparse tf-idf, pairwise distances concentrate (nearest ≈ farthest) and kNN graphs develop hubs, so the within-cluster mean distance a(i) and the nearest-other-cluster mean distance b(i) are almost equal for most documents; silhouette = (b−a)/max(a,b) therefore collapses toward 0 for any partition, good or bad. scikit-learn's own 20-Newsgroups example reports silhouette ≈ 0.007 on raw tf-idf and ≈ 0.030 after LSA, even for partitions with ARI 0.2–0.34, so the ~0.024 observed in this project is the expected regime, not a bug.

### Cited Findings
- **Distance concentration.** Under broad conditions on the data and query distributions, the distance to the nearest data point approaches the distance to the farthest data point as dimensionality grows. **[secondary: abstract/snippet]** — [Beyer, Goldstein, Ramakrishnan & Shaft, "When Is 'Nearest Neighbor' Meaningful?", ICDT 1999, LNCS 1540:217–235](https://link.springer.com/chapter/10.1007/3-540-49257-7_15)
- Meaningfulness of L_k norms in high dimensions depends on k: L1 is "consistently more preferable" than L2, and fractional norms (k<1) can improve k-means. **[secondary]** — [Aggarwal, Hinneburg & Keim, "On the Surprising Behavior of Distance Metrics in High Dimensional Space", ICDT 2001, LNCS 1973](https://link.springer.com/chapter/10.1007/3-540-44503-X_27)
- Concentration is formalized as the ratio of spread to magnitude of distances tending to 0: relative contrast RC = (max D − min D)/min D, relative variance RV = std(D)/E(D) (theorem attributed to François et al., TKDE 2007). **[verified: slides]** — [Tomašev & Radovanović, "Clustering Evaluation in High-Dimensional Data", in Celebi & Aydin (eds.), *Unsupervised Learning Algorithms*, Springer 2016; EDML'19 slides](https://imada.sdu.dk/Research/EDML/Radovanovic-ClusteringEvaluation.pdf)
- **Hubness.** The distribution of k-occurrences N_k(x) becomes strongly skewed as dimensionality increases, producing hubs. This is described as an inherent property of high-dimensional distributions rather than a sample artifact, and it affects distance-based supervised and unsupervised methods. **[verified: abstract]** — [Radovanović, Nanopoulos & Ivanović, "Hubs in Space: Popular Nearest Neighbors in High-Dimensional Data", JMLR 11:2487–2531, 2010](https://jmlr.org/papers/v11/radovanovic10a.html)
- On 50 real datasets (Euclidean or cosine as appropriate), hubness depends on **intrinsic** dimensionality, and hubs lie near cluster centers. **[verified: slides]** — [Tomašev & Radovanović 2016 slides](https://imada.sdu.dk/Research/EDML/Radovanovic-ClusteringEvaluation.pdf)
- Hubs "can cluster poorly by lowering between-cluster distance (esp. when K is high)". This was shown for the Silhouette index in Radovanović et al. JMLR'10 and Tomašev et al. TKDE'14. **[verified: slides]** — [Tomašev & Radovanović 2016 slides](https://imada.sdu.dk/Research/EDML/Radovanovic-ClusteringEvaluation.pdf); related: [Tomašev, Radovanović, Mladenić & Ivanović, "The Role of Hubness in Clustering High-Dimensional Data", PAKDD 2011 / IEEE TKDE 26(3) 2014](https://www.springerprofessional.de/en/the-role-of-hubness-in-clustering-high-dimensional-data/3634966)
- **Silhouette is dimension-sensitive.** In synthetic Gaussian experiments with d from 2 to 300, Silhouette, simplified silhouette, Dunn, Davies-Bouldin, Hubert's Γ, PBM and point-biserial changed their average score with dimensionality (all on ground truth). For K-means partitions, silhouette scores *decreased* with dimension even though ARI and Fowlkes-Mallows showed K-means doing *better* in high dimensions. In other words, silhouette moved opposite to external quality. **[verified: slides]** — [Tomašev & Radovanović 2016](https://imada.sdu.dk/Research/EDML/Radovanovic-ClusteringEvaluation.pdf)
- **Direct text evidence (scikit-learn 20NG example).** About 0.7% of tf-idf entries are non-zero. "On sparse high-dimensional data such as text … k-means can initialize centroids on extremely isolated data points." Silhouette was 0.007 on raw tf-idf (ARI 0.203) and 0.030 on LSA (ARI 0.317). Quote: "In all cases we obtain values close to 0 (even if they improve a bit after using LSA) because its definition requires measuring distances." **[verified]** — [scikit-learn, "Clustering text documents using k-means"](https://scikit-learn.org/stable/auto_examples/text/plot_document_clustering.html)
- A document-clustering paper argues that distance-based validation measures struggle in high-dimensional text spaces and proposes a cosine-based internal measure. **[secondary: snippet only]** — [JADT 2016 paper, Univ. Napoli repository](https://www.iris.unina.it/retrieve/e268a72e-41c1-4c8f-e053-1705fe0a812c/jadt2016.pdf)
- Deep-clustering perspective: "Traditional clustering validation measures, designed for low-dimensional spaces, are problematic for deep clustering". They suffer from "the curse of dimensionality when applied to the high-dimensional input data". **[verified: abstract]** — [Wang & Ye, "Deep Clustering Evaluation: How to Validate Internal Clustering Validation Measures", arXiv:2403.14830, 2024 (preprint)](https://arxiv.org/abs/2403.14830)
- Contrasting view: an appraisal of 18 cluster quality indices reports that "the overwhelming majority of indices have improved or stable sensitivity in high dimensions". **[secondary: snippet; preprint]** — [Powell, arXiv:2201.05214, 2022](https://arxiv.org/pdf/2201.05214.pdf)

### Inferences
- Mechanism for this project: with ~2000 docs × thousands of terms and cosine distance, most pairwise cosine distances sit in a narrow band near 1. For any document, a(i) ≈ b(i) ≈ 0.95–0.99, so s(i) is about 0 ± 0.03. Differences between FP-Max configurations (which typically relabel a small fraction of points) move the *mean* silhouette by roughly 1e-3. That is below the run-to-run noise of K-Prototypes initialization, which explains the low discriminative power.
- Silhouette's per-point b(i) uses the *nearest* other cluster. Hubs near cluster centers shrink b(i) for many points, which further compresses the range.
- The contradiction with Powell (2022) is probably due to synthetic Gaussian data with an informative structure in every dimension. Tf-idf has low intrinsic dimensionality embedded in very high ambient dimensionality, plus extreme sparsity. That is the regime where concentration and hubness bite. This is an inference, not a tested claim.

### Gaps
- No peer-reviewed benchmark was found that measures silhouette's Spearman correlation with ARI/NMI specifically on REUTERS/RCV1/20NG tf-idf across many partitions.
- Full text of Tomašev et al. TKDE 2014 (hubness and silhouette) was not read this session. Only the slide summary was.

## Q2. Which internal indices correlate best with external indices (ARI/NMI) in benchmark studies, especially on text?

### Takeaway
Across large benchmarks there is no universal winner. Silhouette, Calinski-Harabasz (VRC), and in recent work Point-Biserial, WB, Wemmert-Gancarski and DBCV are consistently among the best. Dunn and Davies-Bouldin are consistently weak. Under increasing dimensionality, Tomašev & Radovanović find G+, Tau (and partly the isolation index) the most stable. All major benchmarks are on synthetic or low-dimensional UCI data, and no text-specific CVI benchmark of comparable rigor was found. The repeated recommendation is to use a *set* of reliable indices rather than one.

### Cited Findings
- **Arbelaitz et al. 2013.** 30 CVIs were compared over many synthetic and real datasets with controlled characteristics (dimensionality, noise, overlap, density). Pattern Recognition 46(1):243–256, DOI 10.1016/j.patcog.2012.07.021. **[secondary: bibliographic record + review summary]** — [bibbase record](https://bibbase.org/network/publication/arbelaitz-gurrutxaga-muguerza-prez-perona-anextensivecomparativestudyofclustervalidityindices-2013); [ADDI/EHU repository](https://addi.ehu.es/handle/10810/71526?show=full)
- A 2025 review summarizing Arbelaitz et al. says: no index consistently outperforms all others, Silhouette frequently achieves strong results, noise and cluster overlap hurt accuracy most, and some indices do better in harder settings such as higher dimensionality. **[secondary]** — [Cluster validity indices for automatic clustering: a comprehensive review, PMC11787482](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11787482/)
  - Background recollection, **[not verified this session]**: the paper's overall top group was Silhouette, Davies-Bouldin* (a variant), Calinski-Harabasz, generalized Dunn, COP and S_Dbw. Arbelaitz et al. also criticized "predict the true K" evaluation and used a methodology comparing CVI choice against the partition best by external index. Verify in the PDF before citing.
- **Vendramin, Campello & Hruschka 2010.** Relative criteria were compared across five clustering algorithms and 1080 datasets, with a complexity analysis. *Statistical Analysis and Data Mining* 3(4):209–235, DOI 10.1002/sam.10080. Their methodology correlates each internal criterion with an external index (Jaccard/ARI) over many candidate partitions. **[secondary: abstract; full text paywalled]** — [USP repository record](https://repositorio.usp.br/item/001944308); [JCU record](https://researchonline.jcu.edu.au/46794/)
  - Background recollection, **[not verified this session]**: in that study, Silhouette (and simplified silhouette), Calinski-Harabasz (VRC) and PBM were among the best, and Dunn variants and point-biserial-type indices among the worst.
- **Simpson, Campello & Stojanovski 2025 (arXiv:2511.05983, "Benchmarking of Clustering Validity Measures Revisited")** **[verified: full HTML read]** — [arXiv](https://arxiv.org/html/2511.05983)
  - The study covers 26 internal indices and 6 external references (Jaccard, Sokal-Sneath 3, ARI, NMI, Powers, NID) aggregated by rank, with **Spearman** correlation. Algorithms: K-means, 4 hierarchical linkages, HDBSCAN*, EM-GMM and spectral clustering. Data: 972 + 16,177 synthetic datasets, up to 200 dimensions, with overlap, noise and imbalance. There is **no text data**.
  - Best across all three scenarios: "DBCV, Point-Biserial, Silhouette, VRC, WB and Wemmert-Gancarski". For a fixed number of clusters, they recommend "Wemmert-Gancarski, WB, VRC, DBCV and PBM".
  - Dunn and Davies-Bouldin: there is no scenario in which either should be preferred. DB shows "intermediate to low performance in most evaluation scenarios".
  - VRC "performed better in datasets with higher dimensionality". Point-Biserial was "frequently negatively correlated" with external indices on 2-d/4-d data.
  - Methodological warnings: the internal–external relation can be non-linear or have discontinuous regions (VRC shows two regimes split at the true K). Ratkowsky-Lance had a high Pearson correlation (0.93) only through a monotonic artefact. Their advice: "it is good practice to rely on a collection of more reliable indexes rather than on a single one", and "an index should not be recommended over others without considering the nature of the clustering problem".
- **Liu, Li, Xiong, Gao, Wu (ICDM 2010; extended IEEE T-Cybernetics 43(3):982–994, 2013, DOI 10.1109/TSMCB.2012.2220543).** The study covers 11 internal measures for crisp clustering against five aspects (monotonicity, noise, density, subclusters, skewed distributions), finds limitations for each, and proposes the kNN-based CVNN. **[secondary: bibliographic record + abstract]** — [dblp](https://dblp.uni-trier.de/rec/journals/tcyb/LiuLXGWW13.html); [BUAA record](https://research.buaa.edu.cn/en/publications/understanding-and-enhancement-of-internal-clustering-validation-m/)
  - Background recollection, **[not verified this session]**: the ICDM 2010 paper concluded that S_Dbw was the only one of the 11 that performed well on all five aspects, and that silhouette failed mainly on the subcluster aspect.
- **Dimensionality-specific study (Tomašev & Radovanović 2016)**, 17 internal indices, d = 2…300, K = 2–20, N = 10,000 **[verified: slides]** — [slides](https://imada.sdu.dk/Research/EDML/Radovanovic-ClusteringEvaluation.pdf)
  - On ground truth, the indices robust to dimensionality were the C index, C√K, Calinski-Harabasz, G+ complement, isolation, RS and Tau. The sensitive ones were Silhouette, simplified silhouette, Dunn, DB, Hubert's Γ, PBM and point-biserial.
  - On K-means partitions, C√K and CH "give better scores to low-dimensional configurations". Silhouette decreases with d, and point-biserial and Hubert's Γ are U-shaped.
  - Conclusion: "G+, Tau and (to a lesser extent) isolation index showed best (in)sensitivity and stability across the board, w.r.t. dimensionality". Also: "For meaningful cross-index comparison, data dimensionality needs to be taken into account, otherwise results can simply be an artifact of dimensionality", and "All indexes are sensitive to the number of clusters".
- **Text / embedding evidence (weaker; preprints).** For short-text *embedding* clustering, Spearman correlations across clustering configurations show Silhouette correlating strongly with most external metrics. A proposed "Cohesion Ratio" correlates best with NMI and Homogeneity, and Davies-Bouldin may suit dense text embeddings poorly. **[secondary: snippet; arXiv preprint]** — [arXiv:2511.19350](https://arxiv.org/pdf/2511.19350)
- General critique: Gagolewski et al. ask "Are Cluster Validity Measures (In)valid?" and find that many CVIs disagree with expert-labelled partitions. **[secondary: title/snippet only]** — [arXiv:2208.01261](https://arxiv.org/pdf/2208.01261)

### Inferences
- For this use case (fixed K, the same algorithm, candidates differing by a feature block), the relevant benchmark scenario is "fixed number of clusters". There, the recommended set is WG, WB, VRC (CH), DBCV, PBM and Point-Biserial (Simpson et al.), plus Silhouette. G+ and Tau are the dimension-robust choices (Tomašev & Radovanović).
- WB = SSW/SSB·K is a monotone transform of CH at fixed K and N, so it adds no information beyond CH when K is fixed. Inference from the definitions: CH = [SSB/(K−1)]/[SSW/(N−K)].
- Since K is fixed across all 153 configurations, the "sensitivity to number of clusters" problem drops out. The remaining issue is sensitivity to *representation*, which is Q4.
- Because no benchmark covers sparse tf-idf, the project should run its own *meta-validation*: on one dataset, compute the Spearman correlation between each candidate CVI and ARI/NMI over the 153 configurations (plus seeds). Choose the CVI on dev datasets, then apply it frozen to the others. This is the standard benchmark methodology (Vendramin et al.; Simpson et al.) applied locally, and it should be reported transparently as a protocol choice.

### Gaps
- No peer-reviewed, large-scale CVI-versus-external-index benchmark on tf-idf text corpora (Reuters/RCV1/20NG) was found. This is the biggest evidence gap.
- The exact rankings in Arbelaitz 2013, Vendramin 2010 and Liu 2010 could not be read in full text (paywalled), so the specific top-index claims are flagged above.

## Q3. CVIs for mixed numeric + categorical/binary data (Gower silhouette, K-Prototypes cost, category utility) and their weaknesses

### Takeaway
Standard practice is to plug a mixed-type dissimilarity (Gower, or the K-Prototypes distance d = ‖x_num − μ_num‖² + γ·Hamming(x_cat, μ_cat)) into a distance-based CVI such as silhouette, Dunn or Gamma. Every such index inherits an arbitrary weighting between the numeric and binary blocks (Gower's range normalization or K-Prototypes' γ). It also changes when the binary block changes, so comparing configurations with *different* binary blocks via a mixed-type CVI is not a like-for-like comparison. The K-Prototypes objective itself is a cost, not a validity index, and decreases or increases mechanically with the number and sparsity of binary columns.

### Cited Findings
- Aschenbruck & Szepannek study the transfer of CVIs (Gamma, Average Silhouette Width, Dunn, etc.) to mixed-type data, noting that many R implementations are unsuitable for mixed data. They use a Gower-similarity-based distance. **[secondary: snippet; the article page could not be fetched]** — [Aschenbruck & Szepannek, "Cluster Validation for Mixed-Type Data", Archives of Data Science Series A (KIT), 2020](https://publikationen.bibliothek.kit.edu/1000120412)
- Silhouette needs pairwise distances, so for mixed data it is computed either after FAMD reduction or with Gower distance. **[secondary]** — [PretopoMD, arXiv:2512.03071](https://arxiv.org/pdf/2512.03071)
- A weighted Gower distance (feature-importance weights) is proposed so that numeric and categorical features contribute equally. This implies that unweighted Gower does not do so. **[secondary]** — [BMC Medical Research Methodology, Dec 2024 (DOAJ record)](https://doaj.org/article/6589c04fed2447699aa9feba854cedc6)
- CUBOS combines the silhouette paradigm with a categorical distance. Its authors note that defining distance between categorical values is what makes categorical CVIs difficult. **[secondary]** — [hrcak.srce.hr record](https://hrcak.srce.hr/219541)
- An entropy-based CVI for mixed data (modified BK index) outperformed CH, Dunn and silhouette at identifying the true K in one thesis study. **[secondary; thesis]** — [Yang, "A Hierarchical Clustering and Validity Index for Mixed Data", Iowa State Univ. ETD](https://dr.lib.iastate.edu/etd/12534)
- Background, **[not verified this session]**:
  - Gower similarity: per-feature similarities (range-normalized |x−y| for numeric; match/mismatch for categorical; asymmetric "both-present" handling for binary) averaged with weights. Gower 1971, *Biometrics* 27(4):857–871. [doi:10.2307/2528823](https://doi.org/10.2307/2528823). The asymmetric-binary option matters for sparse itemset indicators: joint absences (0/0) are ignored, as in Jaccard.
  - K-Prototypes cost: Σ_l Σ_i [‖x_i^num − μ_l^num‖² + γ Σ_j δ(x_ij^cat, q_lj^cat)], with γ the user-set balance weight. Huang 1998, *Data Mining and Knowledge Discovery* 2:283–304. [doi:10.1023/A:1009769707641](https://doi.org/10.1023/A:1009769707641)
  - Category utility (Gluck & Corter 1985; used in COBWEB). For categorical data, Mirkin showed category utility is equivalent to a within-cluster sum-of-squares criterion on dummy-coded variables. Mirkin 2001, "Reinterpreting the category utility function", *Machine Learning* 45:219–228. [doi:10.1023/A:1017933728958](https://doi.org/10.1023/A:1017933728958)

### Inferences
- **K-Prototypes cost is not a valid cross-configuration criterion.** Adding m binary columns adds γ·(mismatches) ≥ 0 to the cost. Configurations with fewer or sparser itemset columns trivially get lower cost, and the baseline (m = 0) has the lowest cost of all. It measures model fit within a fixed representation, not cluster quality across representations. This is the Dy & Brodley dimension-bias issue (Q4) in its starkest form.
- **Gower or K-Prototypes-distance silhouette on the full mixed space is self-favoring** (Q4): the binary columns being judged are part of the distance. Because frequent-itemset indicators are strongly co-occurring by construction, appending them can create tight "itemset-defined" groups. That inflates silhouette without improving topic recovery.
- Category utility evaluated on *only* the binary block is meaningless for the baseline, which has no such block. So it cannot rank the baseline against FP-Max configurations.
- Mixed-type CVIs are therefore most useful *within* a fixed feature block (e.g., tuning γ for one FP-Max configuration), not *across* configurations with different blocks.

### Gaps
- No benchmark was found that measures how well Gower-silhouette or other mixed-type CVIs correlate with ARI/NMI. Aschenbruck & Szepannek's full results could not be fetched (host unreachable).
- No literature was found specifically on CVIs for "dense embedding + sparse binary itemset indicator" hybrids.

## Q4. Pitfalls: self-favoring bias when the scoring space contains candidate features; comparing an index across feature spaces; fairness to a baseline lacking the extra features

### Takeaway
This is a well-documented problem in unsupervised feature selection. Criteria such as scatter separability and likelihood are biased with respect to the number of features. scikit-learn explicitly warns not to compare silhouette across spaces of different dimension. Tomašev & Radovanović state that same-representation and same-distance are implicit assumptions of all CVIs. The accepted remedies are: (i) score every candidate partition in **one fixed, neutral representation** that contains none of the candidate features; (ii) Dy & Brodley's **cross-projection normalization**; or (iii) aggregate over several representations (Wang & Ye 2024). This project's current choice (score on raw tf-idf, with no FP-Max columns) already satisfies (i) in principle. The problem is the poor sensitivity of that particular space and metric, not unfairness.

### Cited Findings
- **Dimension bias of criteria (Dy & Brodley 2004, JMLR 5:845–889)** **[verified: full text]** — [JMLR](https://jmlr.org/papers/v5/dy04a.html)
  - Scatter separability trace(S_w⁻¹S_b): "the scatter separability criterion increases with dimension assuming the clustering assignments remain the same. This means that even if the new feature does not facilitate finding new clusters, the criterion function increases."
  - Maximum likelihood: "in feature subset selection, ML prefers lower dimensions." Corollary 4.1: adding feature block Y raises ML iff its conditional generalized variance is below roughly (0.06)^{d_Y}. The criterion changes even "when the subsets reveal the same clusters".
  - Section 5, **cross-projection normalization**: normalizedValue(S1,C1) = CRIT(S1,C1)·CRIT(S2,C1), and normalizedValue(S2,C2) = CRIT(S2,C2)·CRIT(S1,C2). Choose S_i if its normalized value is larger, with ties going to the lower-dimensional subset. Product ≈ geometric mean (for likelihoods); sum ≈ arithmetic mean (for log-likelihoods). If C1 = C2, the normalized values are equal (Proposition 1). "Since the clusters are projected on both feature subsets, the bias due to data representation and dimension is diminished."
  - They also note that dividing by a dimension penalty "requires specification of a different magic function for each criterion".
- scikit-learn: "one should not compare the Silhouette Coefficient between spaces of different dimension, due to the different notions of distance they imply." **[verified]** — [scikit-learn text clustering example](https://scikit-learn.org/stable/auto_examples/text/plot_document_clustering.html)
- CVIs used to compare configurations assume the "same data set (i.e. feature representation)" and the "same distance measure". "For cluster configuration selection over different feature subspaces, stability w.r.t. dimensionality and representation is a strict requirement." **[verified: slides]** — [Tomašev & Radovanović 2016](https://imada.sdu.dk/Research/EDML/Radovanovic-ClusteringEvaluation.pdf)
- Deep clustering: internal measures give "unreliable comparison of clustering results when applied to embedded data from different embedding spaces". The proposed fix is to identify embedding spaces with "high agreement in ranking partitioning outcomes" and to weight index values across those spaces, which "aligns better with external measures". **[verified: abstract; preprint]** — [Wang & Ye, arXiv:2403.14830](https://arxiv.org/abs/2403.14830)

### Inferences
- **Self-favoring bias:** scoring in DEKM ⊕ FP-Max space (or Gower over it) rewards partitions that split along the very itemset columns being evaluated. Higher dimensionality of the binary block also mechanically shifts silhouette and CH (Dy & Brodley; Tomašev & Radovanović). Candidates with more or denser itemset columns would be systematically favored or disfavored regardless of topic recovery. Avoid this.
- **Baseline-favoring bias (the mirror image):** scoring in the DEKM 10-d embedding *alone* is not neutral either. The baseline partition is (near-)optimal for K-means-type objectives in exactly that space, since DEKM is trained to be K-means friendly. Any partition perturbed by FP-Max columns will look worse there by construction, especially with SSE-based indices (CH, WB). Embedding-space scoring is therefore biased toward "FP-Max never helps".
- **Neutral fixed space = the fair comparison.** A representation that (a) contains no FP-Max columns and (b) was not the space optimized by the clusterer treats the baseline and all 153 configurations identically: same points, same distance, only the labels differ. Raw tf-idf satisfies this, and so does an LSA projection of tf-idf. This is exactly the setting in which all CVI benchmarks operate (fixed data, varying partitions).
- **Cross-projection adaptation for this project:** for candidate c with partition C_c and baseline partition C_0, compute CRIT in both the baseline space S_0 = DEKM and the candidate space S_c = DEKM ⊕ FP_c. Then compare CRIT(S_c,C_c)+CRIT(S_0,C_c) against CRIT(S_c,C_0)+CRIT(S_0,C_0). Use z-scored or rank-normalized CRIT values so the two spaces are on comparable scales. This is a pairwise (candidate vs baseline) test, which suits the "does FP-Max beat the baseline?" question. It is an adaptation, not a published recipe for this exact setting.
- **Selection-induced optimism:** picking the best of 153 configurations by a noisy criterion is a max-of-noise selection. Even a mildly correlated CVI will often pick a configuration whose ARI gain is noise. Use seed-averaged CVIs, require a margin over the baseline (e.g., a paired test across seeds), and validate the selection rule on held-out datasets. Inference based on general multiple-comparison reasoning; no CVI-specific source was found.

### Gaps
- No published paper was found that addresses exactly "CVI-based selection among feature-augmentation configurations versus a baseline without those features". Recommendations here are adapted from unsupervised feature selection (Dy & Brodley) and from evaluating deep embeddings across spaces (Wang & Ye).

## Q5. Alternatives: scoring in the embedding space or in a neutral reduced space (LSA/SVD); concrete computation recipes

### Takeaway
The best-supported alternative is a **neutral reduced space**: LSA of the tf-idf, via TruncatedSVD (~100 components) followed by L2 re-normalization. It contains none of the candidate features, partially removes distance concentration, and in scikit-learn's 20NG example improves every external metric for k-means. In that space, compute a small panel of benchmark-endorsed indices: Silhouette, CH, and G+/Tau (dimension-robust), optionally WG and DBCV. Combine them by rank, and validate the panel's Spearman correlation with ARI/NMI on dev datasets. Embedding-space scoring should be avoided as the *primary* criterion because of baseline-favoring bias. It can be included as one view in a multi-space consensus (Wang & Ye 2024).

### Cited Findings
- LSA recipe: `TruncatedSVD(n_components=100)` then `Normalizer(copy=False)`, because "SVD results are not normalized, we redo the normalization to improve the KMeans result. Using SVD to reduce the dimensionality of TF-IDF document vectors is often known as latent semantic analysis (LSA)." Explained variance was only 18.4%, yet KMeans improved from ARI 0.203 to ARI 0.317 (n_init=1) and silhouette rose from 0.007 to 0.030. Quote: "the overall scores improve when using LSA". **[verified]** — [scikit-learn text clustering example](https://scikit-learn.org/stable/auto_examples/text/plot_document_clustering.html)
- Hubness depends on intrinsic rather than embedding dimensionality, and dimensionality reduction is discussed as a way to affect hubness. **[verified: abstract + slides]** — [Radovanović et al., JMLR 2010](https://jmlr.org/papers/v11/radovanovic10a.html)
- Dimension-robust indices: G+, Tau and isolation; also C index, C√K and CH on ground truth. **[verified: slides]** — [Tomašev & Radovanović 2016](https://imada.sdu.dk/Research/EDML/Radovanovic-ClusteringEvaluation.pdf)
- Best-performing set at fixed K: WG, WB, VRC/CH, DBCV, PBM and Point-Biserial, plus Silhouette overall. Use a collection of indices rather than one. **[verified]** — [Simpson, Campello & Stojanovski, arXiv:2511.05983](https://arxiv.org/html/2511.05983)
- Multi-space aggregation: weight index values computed across embedding spaces that agree in how they rank partitions. **[verified: abstract]** — [Wang & Ye, arXiv:2403.14830](https://arxiv.org/abs/2403.14830)
- Calibrating and aggregating several CVIs to compare clusterings is a published approach. **[secondary: title only]** — [Akhanli & Hennig, "Comparing clusterings and numbers of clusters by aggregation of calibrated clustering validity indexes", arXiv:2002.01822](https://arxiv.org/pdf/2002.01822)
- Embedding-space vs raw-space scoring for deep clustering is unreliable across spaces. **[verified: abstract]** — [Wang & Ye 2024](https://arxiv.org/abs/2403.14830)

### Inferences — concrete computation recipes
Note: the formulas below are standard textbook definitions (Milligan 1981; Rousseeuw 1987; Caliński & Harabasz 1974; Hubert & Levin 1976). They were not re-verified line-by-line this session, except where sklearn functions are used.

**Common setup (one time per dataset, shared by baseline and all 153 configurations):**
1. X = the same ~2000-row tf-idf sample used for clustering, with identical row order for all candidates.
2. Z = Normalizer(TruncatedSVD(n_components=r, random_state=fixed).fit_transform(X)), with r ∈ {50, 100}. Freeze Z. On L2-normalized rows, Euclidean distance² = 2(1 − cos), so Euclidean on Z is a monotone transform of cosine.
3. For each candidate c (including baseline c = 0) and each seed s, take labels L_{c,s} from K-Prototypes on DEKM ⊕ FP_c. Score L_{c,s} on Z only.

**Silhouette (sklearn):** `silhouette_score(Z, L, metric="euclidean")`. Definition: s(i) = (b(i) − a(i))/max(a(i), b(i)), where a(i) is the mean distance to the point's own cluster and b(i) is the minimum mean distance to another cluster. Range [−1, 1]. The cost is O(N²), which is fine for N = 2000.

**Calinski-Harabasz / VRC (sklearn):** `calinski_harabasz_score(Z, L)` = [tr(B)/(K−1)] / [tr(W)/(N−K)], higher is better. Compare only at fixed K and in fixed Z (Dy & Brodley's dimension bias does not apply because Z is fixed).

**Davies-Bouldin (sklearn, low priority):** `davies_bouldin_score(Z, L)`, lower is better. Include only as a sanity check, since benchmarks rate it intermediate to low.

**G+ (lower is better) and Baker-Hubert Gamma / Tau (higher is better)**, from the vector of pairwise distances D over all N(N−1)/2 pairs (≈2.0M for N = 2000), split into within-cluster pairs W (size n_w) and between-cluster pairs B (size n_b):
- s⁻ = #{(w, b) : w ∈ W, b ∈ B, d_w > d_b} (discordant); s⁺ = #{d_w < d_b} (concordant).
- Compute efficiently by sorting the B distances and running `np.searchsorted` for each W distance, in O(P log P) with P ≈ 2M. Never form the n_w × n_b matrix.
- G+ = 2·s⁻ / (N_t(N_t − 1)), with N_t = N(N−1)/2.
- Gamma = (s⁺ − s⁻)/(s⁺ + s⁻).
- Tau = (s⁺ − s⁻) / sqrt[(N_t(N_t−1)/2 − t)·(N_t(N_t−1)/2)], with t = n_w(n_w−1)/2 + n_b(n_b−1)/2 (the tie correction for the binary within/between variable). Exact tie handling of distances is a minor detail; flag it if implemented.

**Point-Biserial:** the Pearson correlation between D and the indicator 1[pair is between-cluster], computed in O(P). Higher is better.

**Wemmert-Gancarski (optional):** for each point, R(i) = ‖z_i − μ_own‖ / min_{k≠own} ‖z_i − μ_k‖. Then J_k = max(0, 1 − mean_{i∈C_k} R(i)) and WG = (1/N) Σ_k n_k J_k. Higher is better. Definition as given in the clusterCrit R package documentation (Desgraupes), **[not verified this session]**.

**DBCV (optional):** density-based. Implementations exist (e.g., `hdbscan.validity.validity_index`). It is mainly valuable for non-convex clusters, and the K-means-type partitions here are convex, so it is low priority.

**Aggregation and selection rule:**
1. For each candidate, average each index over seeds.
2. Convert each index to a rank across the 154 candidates (153 + baseline), flipping signs so higher is better.
3. Consensus score = mean rank (Borda), or a median-rank variant for robustness.
4. Select argmax only if it beats the baseline in a paired comparison across seeds (e.g., Wilcoxon on per-seed index values). Otherwise keep the baseline.

**Meta-validation of the panel (to justify it in a paper):** on one or two dev datasets with labels, compute the Spearman ρ between each index (and the consensus) and ARI/NMI across the 154 × seeds partitions. Report ρ and the "regret" (ARI of the CVI-chosen configuration minus ARI of the oracle-best configuration). Freeze the index choice and apply it unchanged to the remaining datasets. This mirrors the Spearman-based methodology of Simpson et al. 2025.

**Optional robustness variants:**
- Repeat with r ∈ {50, 100, 200} LSA components and check that the ranking is stable. Tomašev & Radovanović warn that results can be "an artifact of dimensionality".
- Hubness reduction before scoring (mutual-proximity or local scaling) is suggested by the hubness literature, but no source was found that validates it specifically for CVIs. Treat it as exploratory.
- Cross-projection (Q4) as a secondary, pairwise "candidate vs baseline" check.
- Multi-space consensus: score in Z (LSA), raw tf-idf-cosine and the DEKM embedding, and keep only the spaces whose candidate rankings agree (Kendall/Spearman between the space-wise rankings), following Wang & Ye 2024. Because the DEKM embedding favors the baseline, it should not dominate.

**Why this addresses the failure mode:** raw tf-idf cosine silhouette already uses a neutral space, so fairness was not the problem. The problem is that concentration and hubness compress the score range to about 0.02 ± noise. LSA re-normalized space plus dimension-robust, rank-based indices (G+/Tau use only the *ordering* of distances, not their magnitudes) is the literature-supported way to increase discriminative power without introducing self-favoring bias. This is an inference. Whether it actually raises the Spearman correlation with ARI on REUTERS/RCV1/20NG must be measured, and the literature gives no guarantee.

### Gaps
- No source was found that directly validates "LSA-space CVIs correlate better with ARI than raw tf-idf CVIs" across many partitions. The scikit-learn example shows better clustering and a higher silhouette in LSA space for one partition each, not a correlation study.
- No source was found that validates hubness-reduced distances for CVI computation.
- The definitions of WG, Tau tie-handling and DBCV implementation details were taken from background knowledge or package documentation not fetched this session. Verify against the clusterCrit documentation (Desgraupes) or Milligan (1981) before implementation.
