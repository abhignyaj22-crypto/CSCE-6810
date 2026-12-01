# Literature and design decisions

The supplied bibliography is preserved unchanged. Targeted methodological review, not exhaustive systematic review or reproduction of all published models. No third-party source copied, no claim of authorship by named researchers.

| Literature | Implication |
|---|---|
| Yip et al., Blood 146(15), 1837 (2025), [paper](https://ashpublications.org/blood/article/146/15/1837/546149/Profiling-the-spatial-architecture-of-multiple), [GSE299193](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE299193) | Paired marrow cohort and measured panel; DAPI and actual image metadata, not assumed H&E. |
| Ohlstrom et al., [myeloma spatial niche research](https://www.biorxiv.org/search/Ohlstrom%20myeloma) | Resistance-associated niche motivation, not proof of clinical response prediction. |
| Li et al., [SpatialCOC, Nature Communications 2026](https://doi.org/10.1038/s41467-026-71882-2) | Coordinate-to-omics implicit neural representations, reconstructive autoencoders, correction objective and canonical correlation align measured modalities. Not equivalent to predicting unseen assays from morphology. |
| Gao, Wolf & Hirn, [Geometric Scattering for Graph Data Analysis, ICML 2019](https://proceedings.mlr.press/v97/gao19e.html) | Diffusion-scale descriptors motivate spatial frequency comparisons, not proof of biological interaction. |
| Radford et al., [CLIP, ICML 2021](https://proceedings.mlr.press/v139/radford21a.html) | Symmetric contrastive matching; image–RNA adaptation not pretrained text CLIP. |
| Geng et al., [Mean Flows for One-step Generative Modeling](https://arxiv.org/abs/2505.13447) | Average-velocity JVP objective; adaptation is not invention of MeanFlow. |
| [GHIST](https://pubmed.ncbi.nlm.nih.gov/?term=GHIST+gene+expression+histology), [sCellST](https://pubmed.ncbi.nlm.nih.gov/?term=sCellST) | Morphology, cell type and neighborhood context motivate expression prediction; other-tissue H&E results do not validate DAPI marrow. |
| Scalable Generation of Spatial Transcriptomics via Whole-Slide Flow Matching (ICML 2025); SPATIA (ICML 2026), [proceedings](https://proceedings.mlr.press/) | Existing spatial-generation and multilevel methods constrain claims of novelty from stacking graph, alignment and flow. Not reproduced here. |
| Gneiting & Raftery, [Strictly Proper Scoring Rules](https://doi.org/10.1198/016214506000001437) | Evaluate CRPS against empirical probability baselines, not coverage alone. |
| [GSE345302](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE345302) | External feasibility depends on modality, eligible cases and coverage; shared336 cannot test original Wnt. |
| [GSE9782](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE9782), [GSE148715](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE148715) | Separate molecular response cohorts, not independent spatial image–RNA prediction. Negative transfer retained. |

SpatialCOC is the origin; the contribution is controlled separation of information sources, target feasibility and recoverable direction versus magnitude. Prior methods are not a leaderboard without matched modalities, supports, folds and endpoints. Additional references in `studies/recoverability/docs/LITERATURE.md`.
