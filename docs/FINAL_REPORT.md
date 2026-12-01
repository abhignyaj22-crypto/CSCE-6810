# Morphological recoverability of resistance-associated spatial gene programs in multiple myeloma

## Abstract

The submitted proposal asks whether morphology predicts resistance-associated programs in held-out patients beyond composition and coordinates. We consolidate paired DAPI and Xenium experiments from GSE299193. Original fixed Wnt/adhesion results across 21 specimen identifiers show median Pearson r=0.1375 at cell level versus 0.2392 for composition, and r=0.3384 at 30 µm versus 0.1534 for composition. All 21 neighborhood gains are positive, but cohort normalization, seven-fold evaluation and absent matched coordinate controls preclude the proposed claim. Subsequent ten-NDMM marker experiments demonstrate technical repeatability and limited ordinal information without improved quantitative estimation. A conservative ordinal correction reduces MZB1 difference CRPS by 0.78% at 128 µm. The 336-gene panel lacks all original Wnt-core genes. We distinguish technical measurability, spatial association, quantitative prediction and probabilistic recoverability. Independent confirmation and clinical resistance inference are not established.

## Proposal alignment and data

GSE299193: 21 trephines (4 controls, 2 MGUS, 5 SMM, 10 NDMM). Paired DAPI, Xenium integer counts, assay centroids and physical registration. The 5,001-gene panel measures 15/18 original Wnt/adhesion genes; shared 336 measures 3/18 and 0/10 Wnt-core genes. Missing genes are not observed zeros. The primary endpoint remains the fixed Wnt/CAM-DR proxy; stress survival, exhaustion and cytotoxicity are secondary. Original protocol: patient-grouped five-fold validation with composition and coordinate controls and three seeds. The count target in the later branch explicitly amends the original standardized Scanpy score; these estimands are distinct. Stage is cross-sectional, not time. Ten NDMM specimens are a subset of the 21, not independent replication. Identity and registration require independent review.

## Chronological evidence ledger

| Experiment | Outcome | Boundary |
|---|---|---|
| Original pilot inspired by SpatialCOC | Reported 98,783 cells; primary image r=.005, stress .023, exhaustion .021, cytotoxicity .035 | Pilot controls not final; measured-omics integration is not image-only prediction |
| V3 learned factor | r=.478; no neighbors .358; composition .153; oracle .591; alignment .494 | Globally fitted dictionary, one stable backbone gene HNRNPA1L2; not validated Wnt; calibration, robustness and parity failed |
| V3 fixed target | Cell .1375 vs .2392; neighborhood .3384 vs .1534 | Spatially augmented model; seven folds; cohort normalization; missing matched geometry control |
| Resistance candidate | Nine-gene worst-grid split rho=.3055; 0/10 >=.5; one of two lineage contrasts replicated | Weak repeatability and replication |
| Molecular transfer | GSE9782 APEX n=71 AUROC=.61324, p=.05141; GSE148715 n=36 rho=-.15715, p=.8214 | Provisional linkage, no confirmed resistance association |
| Composition audit | 583,198/942,035 cells annotated (61.91%); coverage-depth rho=1; gains 20/26 over availability | RNA-derived partial labels, correlated missingness |
| Phase 10 | 7,708 image-selected 128 µm regions, 7,680 measured; split rho MZB1 .8001, IRF4 .5985, SLAMF7 .5476, TNFRSF17 .5272; 0/28 mean absolute or centered MAE gains; 271/280 rank-displacement gains | Repeatability not ceiling; dependent comparisons |
| MarrowFlow | 469,504 prediction rows; 0/32 generative CRPS comparisons beat empirical law; MZB1 MAE 1.0118 vs 1.0040 | Undercoverage; no conditional generative advantage |
| MarrowField | 184,992 predictions; native/reduced local centered MAE changes <0.1%; 0/80 mean difference-MAE gains | Relative ranking; TNFRSF17 centered gain exploratory, interval includes zero |
| SODT | 996 aggregate, 9,960 specimen comparisons; MZB1 CRPS .585223 vs .589845 empirical and .591854 geometry | 0.78% and 1.12% gains; reused cohort |
| Full-panel research branches | Biology, contrastive, MeanFlow, multiscale and geometric implementations | No verified full-panel human result supplied for these implementations |

## Newly recomputed historical results

The fixed-target extract comprises two models × two scales × 21 identifiers. Median paired gain: cell -0.1113, descriptive specimen bootstrap interval [-.1504,-.0645], 3/21 improved; 30 µm +.1574 [.0904,.1725], 21/21 improved. Intervals condition on archived predictions, omit training variation and cannot correct normalization, missing controls or repeated development use. Difference of marginal medians is not median paired difference. All fixed program correlation summaries and exact extracts accompany the report. The learned factor is historical, not a validated Wnt factor.

SODT uses direction to tilt a training-only symmetric empirical difference law without trusting predicted magnitude. At eta=.2, 128 µm support and distance, 8/10 improved over empirical and 10/10 over geometry. This is a marginal pair law, not a coherent joint random field or calibrated patient-specific magnitude distribution.

## Conclusion

Original primary hypothesis: NOT ESTABLISHED. Neighborhood Wnt/adhesion and ordinal marker results are exploratory positive evidence, not interchangeable endpoints. A matched full-panel amended benchmark is implemented and synthetic-tested only; no new human results. Freeze the development investigation; no additional tuning on this cohort. Independent registered image–expression specimens, independent composition labels and treatment-outcome linkage are needed for confirmation. Historical Phase 10 and clinical-transfer summaries are source-traceable, not rerun from raw assays. See provenance JSON, `verification/final` and the original marker-study release.
