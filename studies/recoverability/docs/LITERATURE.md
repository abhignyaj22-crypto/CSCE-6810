# Targeted literature evidence and scope

The supplied bibliography is retained verbatim in supplied_bibliography.txt. It includes many references on vision, video, security, federated learning, LLMs and generic neural architectures. Not every full text was retrieved/read; do not label this a systematic review. The existing frozen/source/marrowflow/docs/RESEARCH.md retains the previous targeted map. The following official pages were rechecked for this release, at abstract/record level unless otherwise indicated. None of these papers' methods is claimed as an exact reproduction.

| Source | Implication for final design |
|---|---|
| [Yip et al., Blood (2025), GSE299193](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA1273065) | Xenium bone marrow trephines; disease stages are not longitudinal patient trajectories. |
| [Gao et al., ICML 2019](https://proceedings.mlr.press/v97/gao19e.html) | Geometric scattering supplies multiscale graph inductive bias; earlier code uses diffusion-inspired differences, not full scattering. |
| [Tong et al., ICML 2020](https://proceedings.mlr.press/v119/tong20a.html) | Dynamic OT controls paths between cellular distributions; temporal observations necessary for a defensible time model here. |
| [Radford et al., ICML 2021](https://proceedings.mlr.press/v139/radford21a.html) | Paired contrastive learning; earlier method uses DAPI–RNA rather than image–language pretraining. |
| [Geng et al., NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/6d13e085b79d454da5910e4ca82a3d9d-Abstract-Conference.html) | Average velocity permits one-step generation; earlier JVP model does not imply biological time. |
| [Huang et al., ICML 2025](https://proceedings.mlr.press/v267/huang25t.html) | Whole-slide flow matching for histology-to-ST is direct prior art; combining flow and spatial generation is not novel. |
| [Kong et al., ICML 2026](https://proceedings.mlr.press/v306/kong26d.html) | SPATIA uses multilevel multimodal spatial phenotype prediction and confidence-aware flow; direct competitor. |
| [PSSD, Bioinformatics 2026](https://doi.org/10.1093/bioinformatics/btag598) | Progressive spatial-semantic decoupling and flow-based prediction; direct competitor. |
| [GHIST, Nature Methods 2025](https://doi.org/10.1038/s41592-025-02795-z) | Cell-level histology-derived prediction; not equivalent to single-channel DAPI texture. |
| [Benchmark, Nature Communications 2025](https://doi.org/10.1038/s41467-025-56618-y) | Evaluate generalization, downstream utility and multiple baselines; do not equate within-cohort accuracy with utility. |
| [Comprehensive assessment 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC13445978/) | Assess out-of-domain performance and foundation encoders; modality transfer remains unverified. |
| [Gneiting and Raftery, JASA 2007](https://doi.org/10.1198/016214506000001437) | Strictly proper CRPS and probabilistic forecast scoring; use exact empirical scores and calibration diagnostics. |

### Supplied concept families

ViT, deformable attention, VPT, MaPLe, adapters, LoRA, BLIP-2, Mamba/SSD, latent diffusion and segmentation may be justified with appropriate pretrained fluorescence models, independent data and matched comparisons. They are not indispensable to identifying whether a weak ordering signal can improve a probability law. Tracking, optical flow (RAFT/MemFlow), video grounding, depth estimation, SAM2 video memory and time-series algorithms do not identify biological dynamics from a static section. General security, adversarial ML, FL and language model references are outside the direct scientific comparison for this task. No algorithms from these families are claimed implemented unless documented in the frozen code. No plagiarism or unreviewed copying from third-party repositories.

Future independent protocol, not a request for another run: lock endpoint, margin, scale, model, eta, assay/registration, morphology and composition controls, and external cohort before inspecting outcomes. Reproduce appropriate modality-matched competing methods before claiming method novelty. Do not cite the targeted literature map as exhaustive review.
