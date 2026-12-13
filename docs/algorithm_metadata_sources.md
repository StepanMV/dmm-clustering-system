# Sources for additional algorithm-table rows

The original comparison-table rows remain transcribed from `paper_with_a_table.pdf`.
The supplementary rows describe the algorithms **as exposed by this application**.
Boolean suitability flags and Low/Middle/High grades are qualitative classifications,
not performance guarantees or measurements from the cited papers. Numerical inputs
can always have more dimensions than those for which a method is practically suitable.
“Handles noise” means explicit noise rejection or a density threshold, not merely
an objective that is less sensitive to outliers. “Streaming” means the underlying
estimator has an incremental update API; it does not mean this application's runs
consume a live stream. “Spatial” identifies spatial/density-oriented methods, not
whether arbitrary numerical coordinates can be passed to an estimator.

Publication years identify the cited foundational publication. For variants without
a single established origin, the year identifies the cited reference, not a claim
of priority. Parameter counts refer to principal method settings rather than the
number of editable controls. Complexity expressions describe the current batch
implementation or its main computational kernel; they exclude optional image
subsampling and prediction. They are not guarantees for every linkage/metric.

| Row | Reference and interpretation |
| --- | --- |
| Agglomerative | Ward, *Hierarchical Grouping to Optimize an Objective Function*, 1963. [Ward method](https://en.wikipedia.org/wiki/Ward%27s_method), [SciPy linkage](https://docs.scipy.org/doc/scipy/reference/generated/scipy.cluster.hierarchy.linkage.html). Default Ward clustering is variance-oriented, batch-only and noise-sensitive. SciPy documents quadratic time/space for Ward, single, complete and average linkage. Single linkage can recover nonconvex shapes, unlike the default Ward setting. |
| BallTree wrapper | Omohundro, *Five Balltree Construction Algorithms*, 1989, [reference](https://en.wikipedia.org/wiki/Ball_tree). The date names the indexing family only. **This wrapper does not construct a BallTree**: it computes `pdist` and runs SciPy linkage. Its quadratic matrix cost, low scalability and default Ward shape limitations take precedence over tree-search properties. Principal settings: cluster count and linkage. |
| HDBSCAN | Campello, Moulavi and Sander, *Density-Based Clustering Based on Hierarchical Density Estimates*, 2013. [scikit-learn guide](https://scikit-learn.org/stable/modules/clustering.html#hdbscan). Density hierarchy, arbitrary shapes, explicit noise. Typical tree-accelerated low-dimensional time is O(n log n), with quadratic worst cases and metric/dimension-dependent degradation. Principal settings: minimum cluster size, minimum samples, selection epsilon. |
| K-medians | Jain and Dubes, *Algorithms for Clustering Data*, 1988, [reference](https://en.wikipedia.org/wiki/K-medians_clustering), [backend implementation](https://raw.githubusercontent.com/annoviko/pyclustering/master/pyclustering/cluster/kmedians.py). The date is this reference's year, not an invention claim. Assignment costs O(n k d); the backend sorts coordinate values to find medians, bounded by O(d n log n) per iteration. No explicit noise class. Principal settings: cluster count and tolerance. |
| MBSAS | Theodoridis and Koutroumbas, *Pattern Recognition*, 2009 edition, cited by the [backend](https://raw.githubusercontent.com/annoviko/pyclustering/master/pyclustering/cluster/mbsas.py). The date is the cited edition, not an invention claim. Two-pass, order-sensitive sequential partitioning, O(n k d); not an online streaming estimator. Principal settings: maximum clusters and distance threshold. |
| MiniBatch K-Means | Sculley, *Web-Scale K-Means Clustering*, 2010. [scikit-learn guide](https://scikit-learn.org/stable/modules/clustering.html#mini-batch-k-means). Incremental mini-batch updates and `partial_fit` support large datasets/streams; random/order-dependent, no noise rejection, centroid-based shapes. Main batch-update cost O(t b k d). Principal settings: cluster count and batch size. |
| Spectral biclustering | Kluger et al., *Spectral Biclustering of Microarray Data: Coclustering Genes and Conditions*, 2003, [DOI](https://doi.org/10.1101/gr.648603), [guide](https://scikit-learn.org/stable/modules/biclustering.html). High-dimensional checkerboard/matrix structure, not arbitrary spatial clusters or explicit noise. Dense full-SVD bound O(n d min(n,d)); truncated randomized SVD can cost less. Randomized SVD/K-means make order independence an unsafe guarantee. Principal settings: row/column cluster counts. |
| VP-tree wrapper | Uhlmann, *Satisfying General Proximity/Similarity Queries with Metric Trees*, 1991, [reference](https://en.wikipedia.org/wiki/Vantage-point_tree). Date names the indexing family only. **This implementation does not build a VP-tree**: it constructs every pairwise divergence and calls SciPy linkage, hence O(n² d) matrix work and quadratic storage, not logarithmic nearest-neighbor search. Default Ward restrictions apply; some offered divergences are not metrics. Principal settings: cluster count and divergence. |
| WaveClustering | Sheikholeslami, Chatterjee and Zhang, *WaveCluster: A Multi-Resolution Clustering Approach for Very Large Spatial Databases*, 1998, [paper](https://www.vldb.org/conf/1998/p428.pdf). Grid/wavelet density processing supports arbitrary connected shapes and low-density rejection. Local implementation projects >3 features to 2, so it is not marked high-dimensional. Work includes O(n d) quantization plus a g^d grid; O(n) alone assumes fixed grid/dimension. Principal settings: grid size and density threshold; wavelet/levels are additional exposed controls. |
| X-means | Pelleg and Moore, *X-means: Extending K-means with Efficient Estimation of the Number of Clusters*, ICML 2000, [paper](https://www.cs.cmu.edu/~dpelleg/download/xmeans.pdf), [backend](https://raw.githubusercontent.com/annoviko/pyclustering/master/pyclustering/cluster/xmeans.py). Repeated K-means fitting and split-model selection, bounded by cluster limit. Large-data-oriented but initialization-sensitive, no noise class/nonconvex-shape guarantee. O(s t n k d) represents split rounds and inner Lloyd iterations. Principal settings: initial cluster count, maximum clusters and split criterion. |
| Robust Single-Linkage | Chaudhuri and Dasgupta, *Rates of Convergence for the Cluster Tree*, 2010. [API and citation](https://hdbscan.readthedocs.io/en/latest/api.html#robustsinglelinkage). Mutual reachability, MST cut and minimum-component filtering; arbitrary shapes/noise. This implementation materializes dense pairwise matrices: quadratic memory and at least quadratic work, so not marked large-data/high-dimensional. Four method settings: k, alpha, cut and gamma. |

Symbols: n = sample count, d = feature count, k = cluster cap/count,
t = iterations, b = mini-batch size, s = split rounds, g = grid resolution.
Index-family dates on the BallTree and VP-tree rows are not publication dates for
these custom clustering wrappers. Ties can affect hierarchical partitions even
when the method is marked order-independent in the ordinary, no-tie sense.
