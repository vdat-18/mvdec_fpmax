# Stability-, consensus- and agreement-based label-free criteria for selecting among clusterings (incl. across feature representations)

Context for the reader: REUTERS-10K, K-Prototypes on a 10-D DEKM embedding plus 0-177 binary FP-Max itemset columns; one partition per FP-Max setting per seed (3 embedding seeds); geometric indices (silhouette, CU, normalized cost) catch catastrophic settings but cannot rank the few settings with small (<1-3 pt) ACC gains above the baseline. Target: a label-free score that rises with ACC/NMI.

## Q1. Bootstrap / subsample stability, prediction strength, instability, Clest: how they work and do they track ARI/NMI?

### Takeaway
All resampling-stability methods share one recipe: perturb the data (subsample, bootstrap, half-split), recluster, and measure how reproducible the partition is (pairwise co-membership agreement, Jaccard, ARI, or a transfer-classification risk). They were designed and validated almost exclusively for choosing the number of clusters k, not for choosing among feature sets, and the theory (Ben-David et al. 2006; von Luxburg 2010) shows that for large n, stability reflects whether the objective has a unique optimum, not whether the partition is correct. Direct evidence that stability tracks ARI/NMI across representations is thin.

### Cited Findings
- **Lange, Roth, Braun, Buhmann (Neural Computation 16(6):1299-1323, 2004).** Stability is the reproducibility of a clustering solution on a second sample, framed as a classification risk. Sketch: split the data into X1 and X2, cluster both, train a classifier φ on (X1, labels1), predict on X2, and compute the disagreement with labels2 minimized over label permutations. The result is normalized by the instability of random labelings with the same k so that different k are comparable. The paper uses it for model-order (k) selection and reports competitive performance against other methods. — [dblp](https://dblp.uni-trier.de/rec/journals/neco/LangeRBB04.html); [mlanthology](https://mlanthology.org/neco/2004/lange2004neco-stabilitybased); [NIPS 2002 precursor](https://proceedings.nips.cc/paper_files/paper/2002/file/37d097caf1299d9aa79c2c2b843d2d78-Paper.pdf)
- The NIPS 2002 version notes that the stability measure gives an upper bound to cross-validation in the supervised case and extends to unsupervised problems. — [NIPS 2002 metadata/paper](https://proceedings.neurips.cc/paper_files/paper/2002/file/37d097caf1299d9aa79c2c2b843d2d78-Metadata.json)
- **Ben-Hur, Elisseeff, Guyon (PSB 2002).** The method clusters pairs of subsamples, computes a similarity between their partitions on the overlapping points, and plots the distribution of the similarity for each k. Their proposed criterion is to choose the k where the distribution is concentrated near 1. A secondary source describes the setup as 100 subsample pairs with average-link clustering, and the method is implemented in the Bioconductor package clusterStab. Tibshirani & Walther criticize it as lacking theoretical justification and say it can mislead when k is smaller than the true k. — [paper PDF](https://pages.cs.wisc.edu/~nathanae/cdistrefs/benhur__subsampling_and_jaccard.pdf); [clusterStab](https://bioconductor.statistik.tu-dortmund.de/packages/3.18/bioc/manuals/clusterStab/man/clusterStab.pdf)
- **Tibshirani & Walther, prediction strength (JCGS 14:511-528, 2005).** Split the data into halves A and B and cluster each with k. Assign the points of A to B's centroids. For each A-cluster, compute the fraction of within-cluster pairs that are also co-assigned under B's centroids, and take PS(k) as the minimum over clusters. Choose the largest k with PS above 0.8-0.9 (fpc's default cutoff is 0.8). Two-fold CV gives a downward bias because of the reduced sample size. — [paper PDF](https://sites.stat.washington.edu/wxs/Stat592-w2011/Literature/tibshirani-walther-prediction-strength-2005.pdf); [fpc::prediction.strength](https://search.r-project.org/CRAN/refmans/fpc/html/prediction.strength.html)
- **Fang & Wang (CSDA 56(3):468-477, 2012).** Clustering instability is estimated by bootstrap: draw two bootstrap samples, cluster each, extend both clusterings to all points, and measure the proportion of pairs on which the two extended clusterings disagree about co-membership. k is chosen to minimize mean instability. The authors suggest B = 20-50 bootstrap replicates is adequate. The method is implemented as fpc::nselectboot. — [IDEAS/RePEc](https://ideas.repec.org/a/eee/csdana/v56y2012i3p468-477.html); [fpc::nselectboot](https://search.r-project.org/CRAN/refmans/fpc/html/nselectboot.html)
- **Haslbeck & Wulff (Computational Statistics 2020).** Raw instability, in both Fang & Wang's model-based form and Ben-Hur's model-free form, depends on the distribution of cluster sizes and gives wrong k when the candidate range is not small. They normalize instability by its value for a trivial or random clustering with the same size profile (R package cstab). — [arXiv 1608.07494](https://arxiv.org/abs/1608.07494v4); [Springer](https://link.springer.com/article/10.1007/s00180-020-00981-5); [cstab](https://cran.r-project.org/web/packages/cstab/refman/cstab.html)
- **Hennig, clusterboot (CSDA 2007).** This is a cluster-wise rather than partition-wise measure. For each original cluster, it takes the maximum Jaccard similarity to any cluster of the resampled clustering, averaged over B resamples (bootstrap, subsetting, jittering, or noise replacement). Rules of thumb: a mean Jaccard of 0.75 or more indicates a valid, stable cluster; 0.85 or more is highly stable; 0.5 or less means the cluster has dissolved. The docs warn that stability is not the only validity criterion, since very inflexible methods can be stable without being valid. — [fpc::clusterboot](https://search.r-project.org/CRAN/refmans/fpc/html/clusterboot.html)
- **von Luxburg (Foundations & Trends in ML 2(3):235-274, 2010)** surveys the protocols (subsampling vs. bootstrap vs. noise, the comparison measures, normalization) and the theory, which centers on k-means. — [arXiv 1007.1075](https://arxiv.org/pdf/1007.1075); [MPG](https://is.mpg.de/publications/6333)
- Clest (Dudoit & Fridlyand 2002) was not fetched in this session. It appears as a standard comparator, alongside consensus clustering, FOM, Gap, and ME, in a BMC Bioinformatics benchmark of k-estimation for microarrays. — [BMC Bioinformatics 9:462](https://link.springer.com/content/pdf/10.1186/1471-2105-9-462.pdf)

### Inferences
- Every one of these methods is evaluated on recovering the true k, not on correlation with ARI/NMI across competing feature sets at fixed k. In our problem k is fixed (k = 4) and the representation changes, so their published validation does not transfer directly.
- Cheap adaptation to K-Prototypes and our setting: for each FP-Max setting s and seed, draw B ≈ 20 subsamples of 80% (or bootstraps), refit K-Prototypes with k = 4 on the subsample, extend the result to all points by nearest prototype (same mixed cost), and compute the mean pairwise ARI between extended partitions, or Fang-Wang instability = 1 - pairwise co-membership agreement. This costs B refits per setting and seed. Normalize as Haslbeck-Wulff suggest when settings produce very different cluster-size profiles, because degenerate settings with one giant cluster look "stable".
- Prediction strength transfers cleanly: K-Prototypes prototypes are the "centroids", and the assignment uses the same Euclidean + γ·Hamming cost.

### Gaps
- No source found that measures rank correlation between bootstrap stability and ARI/NMI across feature representations at fixed k. All validation found is for k-selection.
- I did not read the Clest original or the full Lange et al. text, so exact formulas above are summaries, not quotes.

## Q2. Consensus / agreement criteria: agreement with other partitions (seeds, settings, ensemble), ANMI, restart agreement

### Takeaway
The two standard agreement criteria are ANMI (average NMI of a partition to all other members of an ensemble, from Strehl & Ghosh 2002) and NMI to a consensus partition. Both can be computed for free from saved labels, and one paper uses them explicitly for hyperparameter and algorithm selection. Their validity rests on an implicit "wisdom of the crowd" assumption: most ensemble members are noisy versions of the truth. The best external evidence that agreement tracks accuracy comes from supervised deep learning, where disagreement between two SGD runs predicts test error. No published clustering study I found shows ANMI tracking ACC at the 1-3 point resolution we need.

### Cited Findings
- **Strehl & Ghosh, Cluster Ensembles (JMLR 3:583-617, 2002).** The paper combines partitions without accessing features. The objective is the consensus labeling λ* that maximizes ANMI(λ, Λ) = (1/r) Σ_q NMI(λ, λ^(q)) over the r ensemble members, with NMI normalized by the geometric mean of entropies. Consensus functions include CSPA, HGPA, MCLA, and a supra-consensus that picks the best by ANMI. — [JMLR page](https://jmlr.org/papers/v3/strehl02a.html); [PDF](https://jmlr.org/papers/volume3/strehl02a/strehl02a.pdf)
- **Helfmann, von Lindheim et al., "On Hyperparameter Search in Cluster Ensembles" (arXiv 1803.11008).**
  - Strategy 1 picks the configuration with maximum ANMI to the rest of the ensemble.
  - Strategy 2 builds a consensus C* (co-association/Hamming distance plus Ward clustering with k*) and picks argmax_s NMI(C(s), C*). The algorithm itself is treated as a hyperparameter.
  - The authors report that the selected clustering was always at least as good as the consensus. Results were robust to k* ≥ 10 on one dataset.
  - Caveats: results were never validated against ground truth (only against C* and by eye), the datasets were small (300-2,300 points), the consensus is distorted when many ensemble members are unreasonable, and the consensus step costs O(n² log n).
  — [arXiv HTML](https://arxiv.org/html/1803.11008)
- **Vinh & Epps (2009)**, as cited by Vinh, Epps & Bailey (JMLR 2010), proposed a stability-based model selection that averages pairwise distances between all clusterings obtained under perturbation, which needs an information-theoretic comparison measure. — [summary via HKU notes](https://i.cs.hku.hk/fyp/2019/fyp19006/file/Information%20Theoretic%20Measures.pdf)
- **Label-free subspace clustering (Kopriva, arXiv 2411.17291)** scores each hyperparameter value by the ACC/NMI between pseudo-labels at neighbouring hyperparameter values, assuming smoothness, then refines promising sub-intervals. This is a local-agreement criterion across settings. — [arXiv 2411.17291](https://arxiv.org/abs/2411.17291)
- **DeepCluster (Caron et al. 2018)** monitors NMI between assignments at consecutive epochs as a stability diagnostic, used for analysis and not for model selection. — [arXiv 1807.05520](https://arxiv.org/pdf/1807.05520)
- **Supervised analogue: Jiang, Nagarajan, Baek, Kolter, "Assessing Generalization of SGD via Disagreement" (ICLR 2022).** Test error is estimated by the disagreement rate between two independently trained SGD runs on unlabeled data. The authors attribute the effect to ensemble calibration. — [arXiv 2106.13799](https://arxiv.org/abs/2106.13799?context=cs); [ICLR](https://iclr.cc/virtual/2022/poster/6300)

### Inferences
These are concrete criteria computable from our saved partitions with zero refits. For a setting s, seed j, and partition π_{s,j}, with k = 4 on the same 10K documents:
1. **Cross-seed reproducibility.** R(s) = mean over seed pairs j<j' of ARI(π_{s,j}, π_{s,j'}), or NMI. This is the clustering analogue of Jiang et al.'s disagreement. It is meaningful because the documents are identical across seeds even though the embeddings differ. Only 3 pairs exist per setting, so it is noisy.
2. **Within-seed ANMI over settings.** A_j(s) = mean over s'≠s of NMI(π_{s,j}, π_{s',j}). This rewards the setting closest to the "centre" of all FP-Max partitions. Bias: settings with few itemset columns sit near the baseline and the baseline sits near everyone, so ANMI will tend to favour the baseline. This is the same failure as the geometric indices, unless the ensemble is restricted, e.g. to non-catastrophic settings.
3. **NMI to a cross-seed, cross-setting consensus.** Build a co-association matrix over all (s, j) partitions (10K×10K is too big to cluster with Ward, so use the Strehl-Ghosh MCLA-style hypergraph method or k-means on the stacked one-hot labels, i.e. the ~4·S·3 dimensional indicator matrix). Then score C(s) = mean_j NMI(π_{s,j}, C*). Pooling over 3 seeds gives each setting a consensus that does not depend on one embedding.
4. **Restart agreement.** Mean pairwise ARI of K-Prototypes over R random initialisations on fixed features (s, j). This is a cheap refit (R≈10) and measures objective-landscape uniqueness, not correctness (see Q4).
- Expected signal: criteria 1 and 3 are the most promising for detecting small gains, because a setting whose itemsets add real signal should give partitions that are more reproducible across embedding seeds than the baseline is. The baseline's cross-seed ARI is a natural reference line, and setting-minus-baseline differences can be paired by seed pair.
- Before trusting any criterion, compute its Spearman/Kendall correlation with ACC/NMI across settings per seed, as ACE does. That is an offline check on our labelled study, not a selection step.

### Gaps
- No clustering study found that reports correlation between ANMI/consensus-NMI and ground-truth ACC across many candidate partitions. Helfmann et al. explicitly did not validate against labels.
- The supervised disagreement result depends on calibration. Whether an analogous property holds for K-Prototypes partitions is untested.

## Q3. Using stability/agreement for feature or representation selection and for deep-clustering model selection

### Takeaway
There is precedent for stability-driven feature selection in clustering (Roth & Lange 2003; consensus-guided UFS) and one strong recent paper on selecting among deep clustering outputs that live in different embedding spaces (ACE, Wang & Ye 2024). ACE's key insight transfers directly to our problem: a single internal index computed in each partition's own feature space ("paired" scoring) is unreliable and can even be negatively correlated with NMI. Scoring every candidate partition in a common set of spaces and aggregating ("pooled", or ACE's weighted pooled) correlates much better with NMI/ACC. ACE is cross-space agreement rather than resampling stability.

### Cited Findings
- **ACE, Wang & Ye, "Deep Clustering Evaluation: How to Validate Internal Clustering Validation Measures" (arXiv 2403.14830, 2024).**
  - *Theory.* Paired scoring (the index computed on each model's own embedding) can mis-rank partitions even when every embedding is ideal (Thm 2). A space is called "admissible" if the index's rankings in that space agree with external measures with probability at least 0.5. Scores in admissible spaces are rank-correlated with one another (Thm 3).
  - *Method.*
    - (1) A Dip test for multimodality on each embedding space, with multiple-testing control, keeps only spaces that show cluster structure.
    - (2) For each retained space m, score all M partitions with the index. Compute pairwise rank correlations between spaces and group the spaces with HDBSCAN.
    - (3) Within each group, build a graph with edges only for significantly positive correlations. Weight the spaces by PageRank, aggregate the scores as π(ρ) = Σ_m w_m π(ρ|Z_m), and pick the group with the highest mean score.
  - *Evidence (JULE hyperparameter tuning, mean Spearman/Kendall with NMI).* Calinski-Harabasz scores raw 0.02/0.01, paired 0.29/0.22, pooled 0.77/0.62, ACE 0.79/0.64. Silhouette (cosine) scores paired 0.54/0.40, pooled 0.69/0.55, ACE 0.79/0.66.
  - *Evidence (DEPICT, choosing k).* Silhouette (cosine) paired is -0.12/-0.02, pooled 0.59/0.52, ACE 0.86/0.80.
  - *Limitations.* ACE needs admissible spaces, and pooling may be preferable when M is small or no space passes the Dip test. It was evaluated on JULE and DEPICT only, with image datasets.
  — [arXiv HTML](https://arxiv.org/html/2403.14830v1); [ar5iv](https://ar5iv.labs.arxiv.org/html/2403.14830)
- **Roth & Lange, "Feature Selection in Clustering Problems" (NIPS 2003).** A Gaussian mixture with Bayesian relevance determination in the M-step. The only free parameter is chosen by resampling-based stability analysis, which makes stability the model-selection criterion for a feature-selection clustering. — [NeurIPS](https://papers.neurips.cc/paper_files/paper/2003/hash/bb03e43ffe34eeb242a2ee4a4f125e56-Abstract.html)
- **Consensus-Guided Unsupervised Feature Selection (Liu, Shao, Fu, AAAI 2016).** Consensus clustering over many runs yields pseudo-labels that guide sparse feature selection. — [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/10221)
- **Unsupervised feature selection via weight stability (FS-MWK++, Zhang & de Amorim, 2025).** Ranks features by the stability of their Minkowski-weighted k-means weights across exponents. — [arXiv 2506.06114](https://arxiv.org/html/2506.06114v2)
- **Unsupervised feature selection with ensemble learning** builds a consensus over clusterings on random feature subspaces. Attribution was not verified. — [typeset record](https://typeset.io/pdf/unsupervised-feature-selection-with-ensemble-learning-v17m3gd6dk.pdf)
- **Cluster Stability Selection (arXiv 2201.00494)** applies stability-selection weights to clusters of features. — [arXiv 2201.00494](https://arxiv.org/pdf/2201.00494)
- One deep clustering paper stresses that using NMI, ARI, or ACC for hyperparameter selection leaks supervision, and that many published results do not say how hyperparameters were chosen. — [arXiv 2601.00963](https://arxiv.org/pdf/2601.00963)

### Inferences
- **ACE adapted to our setting.** Our "spaces" are the feature matrices [Z_j | I_s] (the embedding of seed j plus the itemset columns of setting s). Paired scoring, where each setting's partition is scored with silhouette, CU, or cost in its own feature space, is exactly what failed for us, consistent with ACE's Theorem 2.
- **Pooled cross-space scoring.** Instead, score every candidate partition π_{s',j} in a common set of spaces and average:
  - the plain embedding Z_j;
  - all three seed embeddings Z_1..Z_3, which works because the documents are aligned;
  - optionally all non-catastrophic [Z_j | I_s] spaces.
  Feature-space size effects then cancel out, because all candidates are measured on the same ruler.
- **Cost.** Silhouette needs O(n²) per space and partition, so use a subsample of about 2,000 points. Cheaper alternatives in a fixed space are Calinski-Harabasz or the K-Prototypes cost of the partition's induced prototypes.
- **Dip test.** It is cheap and could screen the spaces.
- **Hybrid with stability.** Cross-seed pooled scoring turns "agreement across representations" into a usable index. A partition that looks good in all 3 independent DEKM embeddings is more likely to be right than one that looks good only in its own augmented space.

### Gaps
- ACE was validated on image deep clustering (JULE, DEPICT), not on text, not on mixed numeric-plus-binary features, and not with K-Prototypes. Its performance at distinguishing partitions that differ by 1-3 ACC points is not reported. Its correlations are averages over wide hyperparameter grids, where most of the signal may come from bad configurations.
- No paper found that does stability-based selection among discretization or itemset-feature augmentations specifically.

## Q4. Known failure modes: stable but wrong

### Takeaway
Stability measures whether the clustering objective has a unique, well-separated optimum on this data. That is different from whether the optimum matches the labels. Inflexible or degenerate solutions (too few clusters, one giant cluster, a partition dominated by a strong but irrelevant feature block) can be very stable. Consensus criteria additionally inherit majority bias. For our problem, the main danger is that the baseline (no itemsets) or low-itemset settings will look most stable and central, simply because the 10-D embedding dominates the cost.

### Cited Findings
- **Ben-David, von Luxburg, Pál, "A Sober Look at Clustering Stability" (COLT 2006).** For large samples, stability is fully determined by the behaviour of the objective function the algorithm minimizes. If the objective has a unique global minimizer, the algorithm is stable for any k, including the wrong one. Instability arises from symmetries of the data, which may be unrelated to the clustering parameters. Proofs cover center-based and spectral clustering. — [MPG summary](https://is.mpg.de/publications/4109); [PDF](https://cs.uwaterloo.ca/~shai/sober.pdf); [mlanthology](https://mlanthology.org/colt/2006/bendavid2006colt-sober)
- **von Luxburg's survey** summarizes these theoretical results for k-means, including that stability behaves differently in the large-sample limit than in practice with local optima. — [arXiv 1007.1075](https://ar5iv.labs.arxiv.org/html/1007.1075)
- **Hennig / fpc docs.** Very inflexible clustering methods can be stable without being valid, so stability is not the only validity criterion. — [fpc::clusterboot](https://search.r-project.org/CRAN/refmans/fpc/html/clusterboot.html)
- **Haslbeck & Wulff.** Raw instability depends on the cluster-size distribution, which biases selection when candidates differ in balance. Unnormalized instability methods mis-estimate k over wide candidate ranges. — [arXiv 1608.07494](https://arxiv.org/abs/1608.07494v4)
- **Tibshirani & Walther** note that Ben-Hur-style stability can be misleading for k smaller than the true k. — [prediction strength PDF](https://sites.stat.washington.edu/wxs/Stat592-w2011/Literature/tibshirani-walther-prediction-strength-2005.pdf)
- **Consensus distortion.** Helfmann et al. report that many unreasonable clusterings in the ensemble can distort the consensus, so the method depends on ensemble composition. — [arXiv 1803.11008](https://arxiv.org/html/1803.11008)
- **ACE limitation.** Agreement across spaces is only informative when admissible spaces exist (rank agreement with external measures at least 0.5). Without them, consensus across spaces can converge on a wrong ranking. — [arXiv 2403.14830](https://arxiv.org/html/2403.14830v1)

### Inferences
Concrete risks for our setting:
- **(a) Restart and bootstrap stability favour the baseline.** The 10-D DEKM embedding is already well clustered by construction (DEKM optimizes k-means structure). The baseline therefore likely has a near-unique K-Prototypes optimum and high stability. Itemset columns add Hamming terms that can create near-ties, which lowers stability even when ACC rises slightly.
- **(b) Binary columns can create spurious stable splits.** Itemset columns can produce a split that is stable but irrelevant, for example one cluster equal to "documents containing itemset X". This would look stable and wrong.
- **(c) ANMI over settings is biased toward the median setting.** The median setting is close to the baseline.
- **(d) Seed-level confounding.** The DEKM seed determines most of the partition, so cross-seed ARI may be dominated by embedding variance rather than by the setting.

Mitigations:
- Compare each setting to the baseline in paired fashion within the same seed pairs.
- Normalize stability by a size-matched random baseline (Haslbeck-Wulff).
- Exclude catastrophic settings from consensus ensembles, which the geometric indices already flag.
- Validate offline: compute Spearman/Kendall correlation of each criterion with ACC/NMI over our existing labelled results, and require a positive correlation on held-out seeds before using a criterion.

### Gaps
- No empirical study found that quantifies how often stability or consensus picks a stable-but-wrong representation at fixed k.
- No evidence found either way on whether stability criteria can resolve sub-3-point ACC differences. Every published validation uses ranges with large quality spreads. This is likely the decisive question for our use, and it can only be answered empirically on our saved partitions.
