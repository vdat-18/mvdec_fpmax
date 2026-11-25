# Unsupervised model and hyperparameter selection in deep clustering (for choosing among ~153 FP-Max configurations without labels)

Scope note: the brief named "ACE: Ensemble selection for deep clustering / Unsupervised model selection for deep clustering (Lin et al., ~2023-2024)". Searches did not find a paper with that title by an author named Lin. The paper that matches the description (ACE, deep clustering, unsupervised model selection via an ensemble over embedding spaces) is **Wang & Ye (2024), "Deep Clustering Evaluation: How to Validate Internal Clustering Validation Measures", arXiv:2403.14830**, which calls its method ACE (Adaptive Clustering Evaluation). The notes below treat that paper as "ACE". If a separate paper by Lin et al. exists, it was not found here, so treat that attribution as unverified.

## Q1. What does ACE (or similar) do step by step, and how could it be applied to choosing among feature-configuration candidates?

### Takeaway
ACE (Wang & Ye 2024) scores each candidate partition in **every** candidate's embedding space, not only in its own. It keeps only the spaces that are clusterable (Dip test), groups spaces whose index rankings agree, and weights spaces by PageRank over a graph of significantly positive rank correlations. The final score is a weighted average over the best group. This can be applied directly to FP-Max configurations: treat each configuration's feature matrix as a "space" and each configuration's K-Prototypes partition as a "partition", then score all partitions in all spaces.

### Cited Findings
- Paper identity: "Deep Clustering Evaluation: How to Validate Internal Clustering Validation Measures", Zeya Wang and Chenglong Ye (Department of Statistics, University of Kentucky), arXiv:2403.14830 [stat.ML], v1 dated 21 March 2024. No peer-reviewed venue is listed on arXiv/DBLP. — [arXiv abs](https://arxiv.org/abs/2403.14830); [DBLP](https://dblp.uni-trier.de/rec/journals/corr/abs-2403-14830.html)
- Motivation in the abstract: traditional internal indices fail in deep clustering because of (i) the curse of dimensionality when applied to raw data and (ii) unreliable comparison of clustering results across different embedding spaces. — [arXiv abs](https://arxiv.org/abs/2403.14830)
- ACE inputs: M clustering trials on the same task. Each trial m gives an embedding space Z_m and a partition ρ_m, plus one chosen internal index π. — [arXiv HTML](https://arxiv.org/html/2403.14830v1)
- Step 1, multimodality test: run the Dip test on each embedding space, correct for multiple testing (Holm-Bonferroni), and keep only significantly multimodal ("clusterable") spaces. — [arXiv HTML](https://arxiv.org/html/2403.14830v1)
- Step 2, space screening and grouping: for each retained space, compute the vector of index scores of all M partitions evaluated in that space. Compute pairwise rank correlations between those vectors, then use density-based stage-wise grouping (HDBSCAN-like) to split spaces into groups and then into subgroups with similar score scales. — [arXiv HTML](https://arxiv.org/html/2403.14830v1)
- Step 3, ensemble analysis: within each subgroup, build a graph whose nodes are spaces. Keep an edge only when the rank correlation is significantly positive (multiple-testing correction, non-positive null). Run link analysis (PageRank, compared against HITS) to weight spaces, so that "hub" spaces that agree with many others get higher weight. The subgroup score of each partition is the weighted sum of its scores across the subgroup's spaces. The subgroup with the highest average score is chosen as the output. — [arXiv HTML](https://arxiv.org/html/2403.14830v1)
- Baseline "pooled" score: the plain average of a partition's index over all embedding spaces. "Paired" score: each partition evaluated only in its own embedding space. "Raw" score: evaluated on the input data. — [arXiv HTML](https://arxiv.org/html/2403.14830v1)
- Tasks evaluated: hyperparameter tuning (JULE: learning rate and unfolding rate; DEPICT: learning rate and balancing parameter), cluster-number selection (10 values of K), and checkpoint selection (DeepCluster, 20 checkpoints, appendix). Grids gave 42 JULE and 18 DEPICT combinations. Datasets: COIL-20, COIL-100, USPS, MNIST-test, UMist, FRGC-v2.0, CMU-PIE, YTF (all image data; no text data). — [arXiv HTML](https://arxiv.org/html/2403.14830v1)
- Code: the parts of the paper that were read list only the baseline repositories (DEPICT, JULE, DeepCluster). No official ACE repository was found. — [arXiv HTML](https://arxiv.org/html/2403.14830v1)
- Stated limitations: ACE can struggle when there are too few admissible spaces, typically when few models are compared. Some dataset/metric combinations produced negative correlations for every score, which suggests no admissible space exists. Failed trials were dropped. — [arXiv HTML](https://arxiv.org/html/2403.14830v1)
- Related pseudo-label and agreement approaches:
  - Selective Pseudo-label Clustering (Mahon & Lukasiewicz) treats a point as confident only when all ensemble members agree on its label after alignment. — [arXiv 2107.10692](https://arxiv.org/pdf/2107.10692)
  - fMBN-E weights base models by their agreement with consensus pseudo-labels, which is unsupervised selection of network structure. — [arXiv 2107.02071](https://arxiv.org/pdf/2107.02071)
  - SPICE picks among clustering heads by a label-free loss on the whole set and reports that the selected head is close to the ground-truth best head. — [arXiv 2103.09382](https://arxiv.org/pdf/2103.09382)
- Stability-based model selection (classic, not deep-specific): Lange, Roth, Braun & Buhmann, "Stability-Based Validation of Clustering Solutions", Neural Computation 16(6):1299-1323, 2004. It measures how reproducible a clustering is on resampled data, interpreted as a classification risk. — [DBLP](https://dblp.uni-trier.de/rec/journals/neco/LangeRBB04.html); [MLAnthology](https://mlanthology.org/neco/2004/lange2004neco-stabilitybased)

### Inferences
- Mapping to the FP-Max setting, with M ≈ 153 candidates:
  - Each candidate c has a feature space S_c = [DEKM 10-dim embedding | binary itemset columns of c] and a partition ρ_c from K-Prototypes.
  - Build the M x M score matrix A[s, p] = index(ρ_p evaluated in S_s). The index should suit mixed data, for example a K-Prototypes cost-based silhouette, or a silhouette using the same mixed distance K-Prototypes uses.
  - Then apply the ACE steps: clusterability screen, rank-correlation grouping of rows, PageRank weighting, and choosing the best group.
  - The simplest robust variant is the "pooled" score (column mean of the rank-normalised A). In Wang & Ye it already beat "paired" scoring by a wide margin.
- All FP-Max candidates share the same DEKM 10-dim block, so a natural "common reference space" exists. Scoring every partition in the shared DEKM embedding only is a degenerate one-space version of pooled scoring. It avoids comparing across spaces but cannot reward itemset columns that add information outside the embedding.
- The Dip test is designed for (near-)continuous data. Applying it to spaces with many binary columns is questionable. One option is to screen on the continuous part, or on a projection such as the distance distribution, instead.
- With 153 candidates, the O(M²) cross-scoring needs about 23k index evaluations on 10k points. A silhouette over all points is O(n²) each, so subsampling (e.g., 2-3k points) or a simplified/centroid silhouette would be needed.
- Pseudo-label agreement offers another route. Compute the consensus partition (co-association or ARI-medoid) over the 153 partitions, then rank each candidate by its ARI/NMI to the consensus or to the top-k agreeing partitions. This is in the spirit of fMBN-E and SPC. It inherits the bias toward "typical" configurations.

### Gaps
- No paper titled "ACE: Ensemble selection for deep clustering" by Lin et al. was found. The attribution in the brief may be a mix-up with Wang & Ye 2024, or with Fern & Lin's earlier cluster-ensemble selection work ([Fern & Lin PDF](https://web.engr.oregonstate.edu/~xfern/ensem_select.pdf)). Not verified.
- No official ACE code repository was located.
- ACE has not been tested on text data, on DEC/IDEC/DEKM, or on spaces that mix continuous and binary features.

## Q2. Which label-free proxies have shown the highest rank correlation with ACC/NMI in deep clustering?

### Takeaway
In the only systematic deep-clustering study found (Wang & Ye 2024), indices computed on raw data correlate poorly with NMI/ACC (and sometimes negatively). Indices computed only in each model's own embedding ("paired") are moderate. Silhouette, Calinski-Harabasz and CCC that are pooled or ACE-weighted across embedding spaces reach average Spearman correlations of about 0.77-0.91. Davies-Bouldin, SDbw, CDbw, Dunn and C-index are much less reliable. DBCV was not evaluated in that study. Separately, the deep-clustering literature warns that silhouette or reconstruction loss in a model's own embedding can be maximised by degenerate, collapsed embeddings.

### Cited Findings
- Average Spearman r_s with NMI for hyperparameter tuning (raw / paired / pooled / ACE), Wang & Ye 2024, Table 1. — [arXiv HTML](https://arxiv.org/html/2403.14830v1)

  | Method | Index | Raw | Paired | Pooled | ACE |
  |---|---|---|---|---|---|
  | JULE | Calinski-Harabasz | 0.02 | 0.29 | 0.77 | 0.79 |
  | JULE | Davies-Bouldin | −0.66 | 0.16 | −0.03 | 0.22 |
  | JULE | Silhouette (cosine) | 0.30 | 0.54 | 0.69 | 0.79 |
  | JULE | Silhouette (Euclidean) | 0.30 | 0.49 | 0.69 | 0.77 |
  | DEPICT | Calinski-Harabasz | 0.12 | 0.67 | 0.79 | 0.87 |
  | DEPICT | Davies-Bouldin | 0.20 | 0.73 | 0.35 | 0.90 |
  | DEPICT | Silhouette (cosine) | 0.60 | 0.76 | 0.90 | 0.91 |
  | DEPICT | Silhouette (Euclidean) | 0.47 | 0.69 | 0.89 | 0.90 |

- Same study, average Spearman r_s with ACC:
  - JULE Silhouette (cosine): raw 0.34, paired 0.47, pooled 0.70, ACE 0.81.
  - JULE Calinski-Harabasz: raw 0.03, paired 0.20, pooled 0.77, ACE 0.79.
  - JULE Davies-Bouldin: raw −0.65, paired 0.09, pooled −0.05, ACE 0.24.
  - DEPICT Silhouette (cosine): paired 0.74, pooled 0.91, ACE 0.89.
  - DEPICT Calinski-Harabasz: paired 0.64, pooled 0.79, ACE 0.86.

  — [arXiv HTML](https://arxiv.org/html/2403.14830v1)
- Other indices, NMI, average r_s, JULE:
  - CCC: paired 0.60, pooled 0.77, ACE 0.82.
  - Dunn: raw 0.19, pooled 0.47, ACE 0.41.
  - C-index: pooled 0.48, ACE 0.39.
  - SDbw: raw −0.51, ACE 0.10.
  - CDbw (density-based): pooled 0.22, ACE 0.23.

  CDbw correlated well only on non-convex datasets (UMist, COIL-20/100). — [arXiv HTML](https://arxiv.org/html/2403.14830v1)
- Cluster-number selection, NMI, DEPICT:
  - Silhouette (cosine): raw 0.42, paired −0.12, pooled 0.59, ACE 0.86.
  - Davies-Bouldin: paired −0.17, ACE 0.82.

  Paired scoring can be anti-correlated here. — [arXiv HTML](https://arxiv.org/html/2403.14830v1)
- Theorem 1 in Wang & Ye: on high-dimensional raw data, distances concentrate and distance-based indices tend toward 0 as dimension grows. — [arXiv HTML](https://arxiv.org/html/2403.14830v1)
- Leiber, Miklautz, Plant & Böhm (2025), "An Introductory Survey to Autoencoder-based Deep Clustering", arXiv:2504.02087:
  - The survey calls unsupervised evaluation "a major issue when optimizing the hyperparameters of DC methods". It says silhouette-type metrics are "less meaningful in the embedding of an AE".
  - On MNIST with IDEC, λ₁=0 (DEC-like) gives SIL 99.35% with a huge reconstruction loss (2445.40) through a collapsed embedding. λ₁=1 gives the best ACC (88.38%) and REC 7.18. "The best ACC result ... is not the same as the best result when considering the unsupervised metrics."

  — [arXiv 2504.02087 HTML](https://arxiv.org/html/2504.02087v2)
- Saha, Krotov, Zaki & Ram (2026), "Deep Clustering with Associative Memories", arXiv:2601.00963, select hyperparameters by maximising the Silhouette Coefficient subject to relative reconstruction loss ≤ 10% of the pretrained AE loss. This guards against collapse. — [arXiv 2601.00963 HTML](https://arxiv.org/html/2601.00963)
- General (non-deep) CVI benchmark: Arbelaitz et al. (2013), "An extensive comparative study of cluster validity indices", Pattern Recognition 46, compared 30 indices. Secondary sources report that Silhouette, Davies-Bouldin* and Calinski-Harabasz were among the best overall, with no index dominating everywhere. Not verified against the primary text. — [search summary; primary not fetched; see e.g. Gagolewski et al. "Are Cluster Validity Measures (In)valid?" arXiv 2208.01261](https://arxiv.org/pdf/2208.01261)
- DBCV: Moulavi, Jaskowiak, Campello, Zimek & Sander, "Density-Based Clustering Validation", SIAM SDM 2014.
  - DBCV is a relative index in [−1, 1] for arbitrarily shaped, density-based clusters, built on density-contour ideas, and it takes no parameters. — [DBCV PDF (LMU)](https://www.dbs.ifi.lmu.de/~zimek/publications/SDM2014/DBCV.pdf)
  - It is reported to handle noise labels poorly (it penalises noise points). — [Beer et al., DISCO, arXiv 2503.00127](https://web3.arxiv.org/pdf/2503.00127)
  - A 2025 PeerJ CS comparison found DBCV better than DCSI/CDbw/VIASCKDE for concave clusters. — [Chicco et al. 2025](https://www.boa.unimib.it/retrieve/7829d81a-9b6c-4d4f-8e95-dc817fd61451/Chicco-2025-PeerJ%20Computer%20Science-VoR.pdf)
- Selection by label-free training loss: SPICE chooses the clustering head with the lowest classification loss over the dataset and reports performance close to the ground-truth best head. — [arXiv 2103.09382](https://arxiv.org/pdf/2103.09382)

### Inferences
- For a centroid-type method (K-Prototypes on a DEKM embedding), the best-supported proxies are the cross-space-aggregated silhouette and Calinski-Harabasz. They are in the same family Wang & Ye found best, and they match the convex-cluster assumption of k-means/K-Prototypes. Davies-Bouldin, SDbw and CDbw are poor default choices.
- DBCV suits density-based clusterers (HDBSCAN). K-Prototypes partitions are Voronoi-like and contain no noise, so DBCV's density assumptions do not match them. There is no deep-clustering evidence for DBCV.
- A silhouette of 0.024 on raw tf-idf (cosine) is consistent with Theorem 1 (distance concentration in high dimensions). The raw space is the wrong place to evaluate, which matches Wang & Ye's "raw" column with its weak or negative correlations.
- Silhouette in each candidate's own space ("paired") is vulnerable to degenerate solutions. For FP-Max, adding many sparse binary columns, or columns nearly constant within clusters, could inflate within-space separation without improving agreement with labels.
- A rank-aggregation of several CVIs (e.g., Borda over silhouette, CH and a stability score) is a reasonable hedge, but no deep-clustering paper evaluating CVI rank-aggregation against ACC/NMI was found.

### Gaps
- No study was found that reports rank correlation of DBCV with ACC/NMI on deep-clustering embeddings.
- No deep-clustering study was found that evaluates rank aggregation of several CVIs against ACC/NMI.
- No evidence is specific to text benchmarks (REUTERS-10K, RCV1-10K, 20NEWS) or to DEC/IDEC/DEKM.
- Wang & Ye's checkpoint-selection results and the exact definition of how "pooled" handles index scale differences across spaces were not fully extracted.

## Q3. What is recommended when candidates live in different feature spaces? (pitfalls, including circularity)

### Takeaway
Do not compare each candidate's index computed in its own space ("paired" scores). Wang & Ye prove that consistency within each space does not give correct cross-candidate rankings, and their experiments show that paired scores can be weak or even negatively correlated with NMI. Evaluate every candidate partition in a common set of spaces (pooled or ACE-weighted), screen out unclusterable spaces, and add sanity constraints against degenerate representations (reconstruction-loss cap, t-SNE inspection). The literature also explicitly flags label-based tuning as leakage.

### Cited Findings
- Theorem 2 (Wang & Ye): even if an index is consistent within each space, comparing partitions through their own paired embedding spaces does not guarantee rankings that match the truth. — [arXiv HTML](https://arxiv.org/html/2403.14830v1)
- Theorem 3 / Corollary 1: if an index is admissible (success probability ≥ 0.5) in two spaces, its scores there are rank-correlated with probability ≥ 0.5. Full-ranking agreement becomes less likely as the number of partitions M grows, unless the index is fully consistent. These results are asymptotic (n → ∞). — [arXiv HTML](https://arxiv.org/html/2403.14830v1)
- Empirically, paired scoring is outperformed by pooled scoring, and pooled by ACE, for most indices. Under cluster-number selection, paired silhouette even reached r_s = −0.12 (DEPICT). — [arXiv HTML](https://arxiv.org/html/2403.14830v1)
- Practices implied by Wang & Ye: test clusterability (Dip + Holm-Bonferroni), prefer pooled or ACE scores over paired or raw, and check t-SNE plots alongside scores. — [arXiv HTML](https://arxiv.org/html/2403.14830v1)
- Collapse pitfall: an AE embedding can be transformed so the result "looks almost perfect" by SIL while not capturing useful structure. The clustering loss must be balanced by reconstruction loss to prevent "a trivial embedding in which each point is mapped to its center". — [Leiber et al. 2025](https://arxiv.org/html/2504.02087v2)
- Label-leakage critique: "it is critical to ensure that NMI/ARI/ACC (or any other label-dependent metric) is not utilized for hyperparameter selection", because that "leaks supervision into the unsupervised task". The authors also note that for many reported results it is unclear how hyperparameters were chosen. — [Saha et al. 2026, arXiv 2601.00963](https://arxiv.org/html/2601.00963)
- Counter-position: some clustering papers openly use labels for tuning and argue this is "fair" because every method gets the same label-guided search. Example: an AAAI paper in the search results; the exact paper was not verified. — [AAAI OJS](https://ojs.aaai.org/index.php/AAAI/article/view/20747/20506)
- Leiber et al. call automatic selection of deep-clustering hyperparameters "one of the most pressing issues". — [Leiber et al. 2025](https://arxiv.org/html/2504.02087v2)
- Survey context: Zhou et al., "A Comprehensive Survey on Deep Clustering: Taxonomy, Challenges, and Future Directions", arXiv:2206.07579 (2022). The journal version is reported in ACM Computing Surveys 57(3), Article 69, 2025. It is easy to confuse with Ren et al., "Deep Clustering: A Comprehensive Survey", arXiv:2210.04142. — [arXiv 2206.07579](https://arxiv.org/abs/2206.07579); [Macquarie record](https://researchers.mq.edu.au/en/publications/a-comprehensive-survey-on-deep-clustering-taxonomy-challenges-and/); [arXiv 2210.04142](https://arxiv.org/pdf/2210.04142.pdf)

### Inferences
- For FP-Max, every candidate's space differs by its binary block, and the number of columns varies across configurations. Paired silhouette or CH would then be confounded by dimensionality and by the weight K-Prototypes gives the categorical part (γ). Recommended options:
  - (a) Cross-score all 153 partitions in all 153 spaces and aggregate after per-space rank normalisation (pooled), optionally ACE-weighted.
  - (b) At minimum, score all partitions in one fixed reference space, such as the shared DEKM embedding, and additionally in a fixed "union" space or a few representative spaces.
  - (c) Add a partition-agreement or stability criterion, such as ARI to the consensus partition or bootstrap stability in the style of Lange et al. 2004. This does not depend on any single geometry.
- Circularity: K-Prototypes optimises a cost in exactly the candidate's own space. A within-space index largely rewards how well the optimiser fit that space, and rewards spaces that are easy to cut, such as near-constant or low-entropy binary columns. It does not reward agreement with latent classes. This is the FP-Max analogue of the DEC-collapse pitfall. A guard analogous to the reconstruction-loss cap would be a constraint such as "itemset block must not dominate the distance", or a requirement that the partition stays reasonably consistent with the DEKM-only partition (e.g., ARI ≥ threshold).
- Because ACE's weighting rewards hub spaces that agree with many others, it selects toward the consensus of the candidate family. If most FP-Max configurations are poor, consensus may be poor as well. Wang & Ye's "no admissible space" cases show this failure mode.
- Validation of the selection rule itself: since labels exist for the benchmark datasets, report post hoc how the chosen proxy's rank correlates with ACC/NMI across the 153 configurations, and the regret (best ACC − ACC of the selected configuration). Use labels only for this reporting, never for the choice, in line with the leakage critique.

### Gaps
- No paper was found that specifically studies model selection when candidates differ in **input features** (feature-set selection) rather than network hyperparameters within deep clustering. Wang & Ye's spaces differ because of training hyperparameters, not appended features.
- No paper was found on CVIs for mixed numeric+binary spaces in deep clustering. The adaptation to K-Prototypes distance is an inference, not established practice.
- The full text of Lange et al. 2004 and Arbelaitz et al. 2013 was not read; claims rely on bibliographic and secondary summaries.
