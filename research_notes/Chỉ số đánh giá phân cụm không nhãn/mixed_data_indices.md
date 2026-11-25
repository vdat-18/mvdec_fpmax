# Internal (label-free) clustering validity indices for mixed numeric + categorical data (K-Prototypes)

Context for the report writer: the use case is REUTERS-10K clustered with K-Prototypes on a 10-D DEKM embedding (numeric) plus 0..177 binary FP-Max itemset columns (categorical). The number of categorical columns differs between settings, so partitions are compared across different feature spaces. Already tried without success: K-Prototypes-distance silhouette, Gower silhouette, Category Utility on itemsets, normalized K-Prototypes cost, and embedding-only silhouette (Spearman 0.86 with ACC, but it always picks the no-itemset baseline).

## Q1. Which validity indices were proposed specifically for mixed data / K-Prototypes?

### Takeaway
The mixed-data CVI literature is thin. Most of it is (a) pairwise-distance indices ported to the K-Prototypes distance d = sq. Euclid + lambda*mismatch (clustMixType: Cindex, Dunn, Gamma, Gplus, McClain, Ptbiserial, Silhouette, Tau); (b) entropy / category-utility indices (Liang et al. 2012; Yang 2012); and (c) stability indices (clustMixType `stability_kproto`). None of them was designed or validated for comparing partitions computed in feature spaces of different dimensionality. Of these families, only stability indices and calibrated/standardized indices (Akhanli & Hennig) give values that are naturally on a comparable scale.

### Cited Findings
**Distance-based indices ported to mixed data (Aschenbruck & Szepannek 2020, Archives of Data Science A 6(1)), implemented in clustMixType >= 0.2-1 as `validation_kproto(method=...)`:**
- They use d_MT(X,Y) = sum_numeric (x_j - y_j)^2 + lambda * sum_categorical delta(x_j, y_j), with simple matching delta. The paper states that the choice of lambda "strongly influences the distances" but leaves it out of scope and uses package defaults. — [Aschenbruck & Szepannek 2020 PDF](https://publikationen.bibliothek.kit.edu/1000120412/79692380)
- Definitions. N_w and N_b are the numbers of within and between pairs; S_w and S_b are the sums of within and between distances; S_min and S_max are the sums of the N_w smallest and N_w largest of all pairwise distances; N_t = n(n-1)/2.
  - Cindex = (S_w - S_min)/(S_max - S_min), in [0,1], minimize.
  - McClain = (S_w/N_w)/(S_b/N_b), minimize.
  - Ptbiserial = (mean S_b - mean S_w) * sqrt(N_w N_b / N_t^2) / sd(all distances), maximize. This is the point-biserial correlation between distance and the between-cluster indicator.
  - Gamma = (s+ - s-)/(s+ + s-), maximize, where s+ (s-) counts concordant (discordant) within-vs-between distance comparisons.
  - Gplus = s-/N_D, minimize, with N_D = N_t(N_t - 1)/2.
  - Tau = (s+ - s-)/sqrt((N_D - t) N_D), maximize.
  - Dunn = min inter-cluster single-link distance / max diameter, maximize.
  - Silhouette (ASW), maximize.
  - Source: [Aschenbruck & Szepannek 2020](https://publikationen.bibliothek.kit.edu/1000120412/79692380)
- The paper says CH, Duda, Friedman, Pseudot2, CCC, SDindex and SDbw were not transferred because they depend on dispersion matrices or variances. It calls mixed-data versions of these "a subject of further research" and names the Dindex and Hubert statistic as transferable but not yet done. — [Aschenbruck & Szepannek 2020](https://publikationen.bibliothek.kit.edu/1000120412/79692380)
- Simulation: n = 200/400; 2 or 4 true clusters; 1, 2 or 4 numeric plus the same number of binary features; 10 repetitions; k from 2 to 10. The task is recovering the true k, not correlation with ARI.
  - Dunn breaks down (NA) when clusters contain identical objects, which the authors say "becomes more likely to occur for categorical features".
  - Ptbiserial and Tau were always right with 2 clusters but "almost never" right with 4.
  - Overall, Silhouette, Gamma and Gplus performed best, and ASW was recommended for runtime plus accuracy. McClain is the fastest but "often misleading".
  - Source: [Aschenbruck & Szepannek 2020](https://publikationen.bibliothek.kit.edu/1000120412/79692380)
- The clustMixType docs confirm the method list (cindex, dunn, gamma, gplus, mcclain, ptbiserial, silhouette, tau) and the usage `validation_kproto(method, object = kproto(..., keep.data=TRUE))` or with `data`, `k`. — [clustMixType validation_kproto docs](https://search.r-project.org/CRAN/refmans/clustMixType/html/validation_kproto.html)

**Stability indices for K-Prototypes (Aschenbruck, Szepannek & Wilhelm, IFCS 2022 proceedings, 2023):**
- The paper "investigates several stability-based validation methods" for choosing k with k-prototypes. — [Springer chapter 10.1007/978-3-031-09034-9_6](https://link.springer.com/chapter/10.1007/978-3-031-09034-9_6)
- `stability_kproto(object, method = c("rand","jaccard","fowlkesmallows","luxburg"), B = 100)` returns `kp_stab` (overall) and `kp_bts_stab` (per bootstrap). It references von Luxburg (2010) and Ben-Hur, Elisseeff & Guyon (2002). — [clustMixType stability_kproto docs](https://search.r-project.org/CRAN/refmans/clustMixType/html/stability_kproto.html)
- Stability compares partition labels (Rand, Jaccard, FM between the original and bootstrap clusterings). The value depends only on the partitions, not on the feature scale or the number of columns. This is an inference from the definition; the docs do not state it. — [stability_kproto docs](https://search.r-project.org/CRAN/refmans/clustMixType/html/stability_kproto.html)

**Entropy / CU-based indices for mixed data:**
- Liang, Zhao, Li, Cao & Dang (2012), "Determining the number of clusters using information entropy for mixed data", Pattern Recognition 45(6): 2251-2265.
  - It builds within-cluster and between-cluster entropy to find the "worst" cluster.
  - It defines a mixed-data validity index based on category utility, with a numeric CU part and a categorical CU part (higher is better).
  - It modifies the k-prototypes dissimilarity.
  - It was evaluated with CU and ARI on synthetic and UCI data.
  - The full formula was not retrieved (paywalled).
  - Sources: [CityU Scholars record](https://scholars.cityu.edu.hk/en/publications/determining-the-number-of-clusters-using-information-entropy-for-/); [record summary](https://ersearch2.cvtisr.sk/vufind/SummonRecord/FETCH-LOGICAL-c369t-690209f5b089f3708c9c7c13e6b0cb8c19b448a2f47280b173adc404c160f2d73/Description)
- Rui Yang (2012), Iowa State PhD thesis "A Hierarchical Clustering and Validity Index for Mixed Data".
  - It proposes an entropy-based validity index for hierarchical partitions using a co-occurrence distance.
  - It proposes a BK index modified for mixed data, which "outperforms" Calinski-Harabasz, Dunn and Silhouette at identifying the true number of clusters.
  - Source: [Iowa State DR](https://dr.lib.iastate.edu/etd/12534)

**General-dissimilarity composite indices (Hennig; fpc package), applicable to any mixed dissimilarity:**
- Akhanli & Hennig (2020), Statistics and Computing 30(5): 1523-1544. Their indices are "defined for general dissimilarity data", so they work with Gower or K-Prototypes dissimilarities. — [arXiv 2002.01822](https://arxiv.org/abs/2002.01822)
- The individual indices include:
  - I_ave.wit: average within-cluster dissimilarity.
  - I_widest.gap: largest within-cluster gap.
  - I_sep.index: average of the smallest between-cluster dissimilarities.
  - PearsonGamma = rho(d, c), the Pearson correlation between the vector of pairwise dissimilarities and the 0/1 "different-cluster" indicator (Hubert & Schultz).
  - I_entropy: uniformity of cluster sizes.
  - Prediction strength (PS) and bootstrap stability (I_Boot).
  - Source: [Akhanli & Hennig PDF](https://arxiv.org/pdf/2002.01822)
- Calibration: each raw index is Z-scored against the mean and sd of index values from "random clusterings" (stupid K-centroids and stupid nearest-neighbour clusterings) plus the proper clusterings on the same data. Calibration can pool all K together or be done per K. The paper presents this as what makes indices with different value ranges aggregatable. — [Akhanli & Hennig PDF](https://arxiv.org/pdf/2002.01822)
- Recommended composites, with equal weights:
  - A1 = I_ave.wit + I_PearsonGamma + I_Boot (homogeneity-oriented).
  - A2 = I_sep.index + I_widest.gap + I_Boot (separation-oriented).
  - Results: for simulated scenarios where homogeneity matters, A1 had mean ARI 0.962 (PearsonGamma second at 0.928). For separation scenarios, A2 had mean ARI 0.907 (Dunn second at 0.857).
  - "No method is universally good". CH, ASW, Dunn, PS, Bootstab and CVNN each failed in some scenarios.
  - I_Boot worked slightly better than PS as the stability component.
  - Source: [Akhanli & Hennig PDF](https://arxiv.org/pdf/2002.01822)

### Inferences
- Every clustMixType index uses the same d_MT whose categorical part grows with the number of categorical columns (0..177 here). So, like the silhouette already tested, Cindex, Gamma, Gplus, Tau, Ptbiserial and McClain are not comparable across FP-Max settings. The rank-based ones (Gamma, Gplus, Tau, Cindex) are invariant to monotone rescaling of d, but not to changes in the composition of d across feature spaces.
- PearsonGamma and the Ptbiserial index are both correlations between d and the cluster indicator. They are scale-free in d, which is the closest thing in this family to cross-space comparability. However, the d itself still changes with the number of itemset columns.
- Stability indices (bootstrap ARI/Jaccard/FM) and prediction strength output partition-agreement numbers in [0,1], independent of the feature dimensionality. They are the most defensible "cross-feature-space" internal criteria found. Caveat: stability rewards reproducibility, not correctness, and a degenerate but stable partition can score high.
- Akhanli-Hennig Z-score calibration is per-dataset. With a different feature space per FP-Max setting, one would calibrate each setting against its own random clusterings, which gives a "how much better than random in this space" score. That is plausibly comparable across spaces, but the paper does not test this use.

### Gaps
- I found no published mixed-data Davies-Bouldin or Calinski-Harabasz variant designed for K-Prototypes. Aschenbruck & Szepannek explicitly list CH/DB-type indices as not transferred. A 2025 survey (Guerard & Djebali, arXiv 2512.03070) computes CH and DB on a FAMD Euclidean embedding and silhouette on Gower, rather than defining mixed-data versions. — [arXiv 2512.03070](https://arxiv.org/pdf/2512.03070)
- The exact Liang et al. (2012) mixed index formula, and Ahmad & Dey's work (known for a mixed k-means distance, not a CVI), could not be verified from open sources in this pass.
- The results of the IFCS 2022 stability paper (which stability index works best for k-prototypes) were behind a Springer login.
- No index found here was explicitly validated for comparability across feature spaces of different dimensionality.

## Q2. Which categorical/binary indices exist, and how do they behave as the number of attributes changes?

### Takeaway
The standard categorical CVIs are entropy E, the k-modes objective F, category utility CU (and CU/k), CLOPE, CDCS, and the newer CUBAGE = AGE/E (Bai & Liang 2015; MDPI Algorithms 2018). All of them sum over attributes without normalizing by m. They are meant for ranking partitions of the same attribute set, so raw values cannot be compared when the number of itemset columns varies. CUBAGE and CU/k tracked NMI best in the one benchmark found.

### Cited Findings
- Bai & Liang (2015), "Cluster validity functions for categorical data: a solution-space perspective", DMKD 29: 1560-1597. It notes that the three most-used categorical validity functions (the k-modes objective, CU, and information entropy) use only within-cluster information, and it generalizes them to account for between-cluster information. — [MDPI Algorithms 11(11):177 citing it](https://www.mdpi.com/1999-4893/11/11/177); [DOI 10.1007/s10618-014-0387-5](https://unpaywall.org/10.1007%2Fs10618-014-0387-5)
- Formulas, with p(a_j(i)|C_l) the in-cluster frequency of value i of attribute j:
  - Entropy E = -sum_j sum_l sum_i p(a_j(i), C_l) log p(a_j(i)|C_l), minimize.
  - k-modes F = sum_l sum_j |C_l| (1 - max_i p(a_j(i)|C_l)), minimize.
  - CU = sum_l p(C_l) sum_j sum_i [p(a_j(i)|C_l)^2 - p(a_j(i))^2], with CU/k as the averaged version, maximize.
  - CDCS R = intra/inter, where intra = (1/m) sum_l p(C_l) sum_j [max_i p(a_j(i)|C_l)]^3.
  - AGE = (1/k) sum_l [H(V) - p(C_l) H(V|C_l) - p(U-C_l) H(V|U-C_l)]. This is a one-vs-rest information gain, i.e. the separation term.
  - CUBAGE = AGE * E^-1, maximize.
  - Source: [Understanding and Enhancement of Internal CVIs for Categorical Data, Algorithms 2018](https://www.mdpi.com/1999-4893/11/11/177)
- Attribute-count dependence: E, F and CUBAGE are not normalized by m, and H(V) grows with m. The paper's footnote says that m and n are constant across compared partitions, so constant factors do not change rankings. Only CDCS (1/m) and CLOPE (n*m) carry explicit m factors. — [Algorithms 2018](https://www.mdpi.com/1999-4893/11/11/177)
- Benchmark: 8 UCI categorical sets (Voting, Breast Cancer, Mushroom, Soybean-small, Car, Heart, Dermatology, Zoo), hierarchical clustering at 2-10 layers, with the partition picked by each CVI then scored by NMI.
  - Average NMI: CUBAGE 0.542 and CU/k 0.532 (both average rank 1.875), Clope3 0.486, Clope2 0.433, Clope1 0.420, -F/-E 0.412, CDCS 0.411.
  - With k-modes, CUBAGE was best on most datasets and CU/k second when k was unknown.
  - "No single index consistently won" across datasets and criteria.
  - Source: [Algorithms 2018](https://www.mdpi.com/1999-4893/11/11/177)

### Inferences
- The poor result with CU on itemsets (anti-correlated with ACC) is consistent with this literature. Raw CU sums over attributes, so settings with more itemset columns mechanically change CU regardless of quality. CU/k fixes the dependence on k but not on m.
- A per-attribute normalization is a natural, unpublished adaptation: divide CU, E or AGE by m, or use mean normalized mutual information between cluster labels and each itemset column. It is still not a quality measure comparable across spaces, because adding more informative or less informative columns shifts the average.
- For binary itemset indicators, the AGE term reduces to the mutual information between the one-vs-rest cluster indicator and each binary column. This measures how well itemsets separate clusters, which is circular when those itemsets were used to build the clusters.

### Gaps
- The "new condensation criterion" for categorical data could not be located in this pass.
- No study was found that measures how categorical CVIs drift as the number of attributes grows within one dataset.

## Q3. Benchmarks: which indices best track external measures (ACC/NMI/ARI)?

### Takeaway
The evidence is fragmented, and no mixed-data benchmark correlates CVIs with ACC/NMI across many settings. On mixed data, ASW, Gamma and Gplus recover the true k best (simulation). On categorical data, CUBAGE and CU/k track NMI best. For general dissimilarities, calibrated composites A1/A2 (homogeneity + PearsonGamma + bootstrap stability) beat CH, ASW, Dunn and PS on average ARI, but each fails in some scenarios.

### Cited Findings
- Mixed data, true-k recovery: Silhouette, Gamma and Gplus were best overall. Dunn, Cindex, Ptbiserial and Tau were poor with 4 clusters. — [Aschenbruck & Szepannek 2020](https://publikationen.bibliothek.kit.edu/1000120412/79692380)
- Categorical data, NMI of the selected partition: CUBAGE 0.542 > CU/k 0.532 > CLOPE > E/F 0.412 > CDCS 0.411. — [Algorithms 2018](https://www.mdpi.com/1999-4893/11/11/177)
- General dissimilarity, ARI: A1 had mean ARI 0.962 on homogeneity scenarios and A2 had 0.907 on separation scenarios. ASW failed in 2 of 6 scenarios and CH was weak in 3 of 6. — [Akhanli & Hennig 2020](https://arxiv.org/pdf/2002.01822)
- Modified BK index (mixed data) outperformed CH, Dunn and Silhouette at identifying the true k (thesis abstract only). — [Yang 2012](https://dr.lib.iastate.edu/etd/12534)
- Liang et al. 2012 report that their entropy/CU approach detects the right k "more effectively" than competitors, judged by CU and ARI (abstract level). — [CityU record](https://scholars.cityu.edu.hk/en/publications/determining-the-number-of-clusters-using-information-entropy-for-/)
- Practice in a 2025 mixed-data survey: CH and DB are computed on FAMD coordinates (a common Euclidean space with the same dimensionality as the input) and silhouette on Gower. This uses a common re-embedding to make indices computable for mixed data. — [Guerard & Djebali, arXiv 2512.03070](https://arxiv.org/pdf/2512.03070)

### Inferences (for the FP-Max use case)
- **Common-space evaluation** is the only route that makes indices strictly comparable across settings: score every partition in one fixed space, independent of the FP-Max setting. Options are the 10-D DEKM embedding (already tried: Spearman 0.86 but biased toward the baseline), a FAMD or TF-IDF space of the original documents, or a fixed full itemset matrix. The bias toward the baseline is expected, because the baseline partition is optimized for exactly that embedding geometry.
- **Partition-only criteria** are dimension-free because they never look at feature values:
  - Bootstrap stability (`stability_kproto`, Ben-Hur et al. 2002, von Luxburg 2010).
  - Prediction strength.
  - Agreement with a consensus partition across seeds/settings (ARI/NMI to the ensemble).
  - Given that FP-Max gains are under 1 ACC point, these are unlikely to resolve differences that small, but they are worth testing as tie-breakers.
- **Z-score calibration against random clusterings** (Akhanli & Hennig), done within each setting's own feature space, puts different-space indices on a "standard deviations above random" scale. It is the most principled published mechanism for cross-space comparison, although it is not validated for this purpose.
- **Scale-free correlation indices** (PearsonGamma, Ptbiserial) computed with a fixed distance on the numeric block only would equal the "embedding-only" family already tested. With the full d_MT, they reintroduce the column-count dependence.

### Gaps
- No published benchmark reports Spearman/Kendall correlation between mixed-data CVIs and ACC/NMI across many partitions. All mixed-data evidence is about recovering the true k.
- Large numeric-data CVI benchmarks (e.g. Arbelaitz et al. 2013; Gagolewski et al. 2022, "Are Cluster Validity Measures (In)valid?") were not reviewed in this pass. They are numeric-only, and their findings are not cited here.
- The fpc `cluster.stats` index list (e.g. pearsongamma, wb.ratio, ch, entropy, dunn2, widestgap, sindex) is the implementation of the Hennig indices. It accepts any dissimilarity matrix, but the docs page was not fetched in this pass.
