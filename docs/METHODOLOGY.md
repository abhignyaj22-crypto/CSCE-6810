# Mathematical protocol

## Fixed target and support

Let X_ig be integer counts in the frozen 5,001-gene panel. For radius r∈{0,30,64} µm let A_r(i) include the eligible anchor and neighbors (r=0 is the anchor alone). C_irk=sum_{j∈A_r(i),g∈G_k} X_jg for five disjoint atomic programs; D_ir is total panel counts on that support. Y_irk=log(1+10^4 C_irk/D_ir). Union Wnt/CAM-DR sums the two numerators before the log. Zero denominator is undefined; nested counts are nondecreasing. This is relative abundance, not pathway activity, absolute expression or drug response.

The preserved cache uses assay centroids, original QC (>=60 transcripts, >=50 expressed genes), cap 2,048 anchors per biopsy, registered fields 27/60/128 µm and source hashes. Reviewed identities and registration are externally supplied. These are paired-assay conditions, not independent image-only deployment. The separate 336-panel grid experiment uses image-selected 128 µm regions and eligible child support at coarse scales.

## Matched program benchmark

Let X=image, S=geometry, C=target-excluded RNA composition proxies. Compare constant, S, C, X, (C,S), (X,C,S), and within-training-group permuted morphology. C is privileged diagnostic information, not independent lineage measurement or deployment input. Target exclusion reduces direct circularity but not correlated expression or selection effects.

Weight rows inversely to training group size. Standardize using weighted training statistics, fit unweighted PCA on training embeddings only (max 16 PCs). Ridge minimizes sum_i w_i||Y_i-BX_i-b||²+alpha||B||²; clip to valid log-fraction range. Six outputs fit separately, no joint compositional guarantee. Weighted training median is the absolute-error reference. Five outer folds, four inner folds, seeds 7/8/9, alpha grid in YAML; select by training-only primary-union patient-balanced MAE. Report Pearson, Spearman, MAE, mean-centered MAE, paired contrasts and descriptive group bootstrap. Constant correlations undefined. Seeds are not independent biological replicates. Incremental (C,S) versus (X,C,S) predictive risk is not causal or conditional mutual information. X versus C and X versus S address original controls. Within-group permutation is an engineering negative control, not a valid spatial null. Synthetic tests only; human result missing.

## Preserved geometric and generative models

The geometric-field branch retains biological registry, group-balanced nuisance fitting, training-only PCA, cross-fitted residuals, diffusion-wavelet features and shell coherence. For diffusion P, P^a H-P^b H describes spatial frequencies. Cross-fitted g(C,S) gives residual Y-g(C,S). The branch reconciles nested shells through nonnegative common count-field fitting; inspect raw support and verification constraints before use. No human performance for this branch is claimed.

MarrowFlow uses symmetric contrastive alignment, compositional decoding and conditional MeanFlow. For residual b, Gaussian e, z_t=(1-t)b+t e, v=e-b, stopped target v-(t-r)JVP(u;(v,0,1)) trains average velocity u(z_t,r,t,h); sample e-u(e,0,1,h). Interpolation t is not biological time. Human quantitative and uncertainty baselines failed. MarrowField studies centered fields; centered mean squared error equals 1/n² times the sum of unordered squared residual differences. It cannot infer the unknown held-out intercept.

## SODT marginal law

For ordered same-specimen pairs at distance d, z=Y_i-Y_j. Symmetrize a patient-balanced training empirical law to P0. For predicted direction s define dP_eta(z|s)=[1+eta sign(s)sign(z)]dP0(z), 0<=eta<1. Symmetry ensures normalization, nonnegative weights, preservation of |z| law and zero mass, reversal equivariance. Given z nonzero and positive s, P(z>0)=(1+eta)/2. Ties use P0. This is an empirical sign tilt, not learned optimal transport or coherent joint field. Sensitivities eta=.1/.2/.3. CRPS=E|Z-y|-(1/2)E|Z-Z'| for independent Z,Z'~F; lower is better. Patient-balanced aggregation avoids treating pairs as independent patients. Primary retrospective marker: MZB1, 128 µm support and distance, eta=.2.

## Reliability and stopping

Complementary transcript splits estimate technical count-thinning repeatability, not independent replicate assays or prediction ceiling. Preserve all baseline failures, calibration and uncertainty. Original success requires both composition and coordinate controls and across-seed consistency. Independent confirmation requires locked target/model/analysis before independent data access. No longitudinal or causal response claim is identifiable. No further development-cohort tuning.
