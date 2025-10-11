# BRCA PAM50: Elastic Net vs Conditional VAE

Last updated: 2025-10-11

This summary compares our Elastic Net baseline using Hallmark ssGSEA pathways with the best Conditional VAE (CVAE) trained and selected via validation.


## Models

- Elastic Net: `outputs/elastic_net_pathways_ssgsea_en_broad`

- Best CVAE: `outputs/cvae_sweeps/b0.2_cw1.0`


## Test metrics

- Elastic Net (ssGSEA):

  - macro F1: 0.884

  - AUROC (OvR): 0.985

  - Balanced accuracy: 0.898

- Best CVAE:

  - macro F1: 0.829

  - AUROC (OvR): 0.975

  - Balanced accuracy: 0.813


## Artifacts

- Data: `data/processed_pathways_ssgsea_true/`

- Elastic Net: `outputs/elastic_net_pathways_ssgsea_en_broad`

- CVAE: `outputs/cvae_sweeps/b0.2_cw1.0`

- CVAE calibration: `outputs/cvae_sweeps/b0.2_cw1.0/calibration`


## External validation (GSE96058)

- Method: ssGSEA on MSigDB Hallmark (file: `data/external/MSigDB/h.all.v2025.1.Hs.symbols.gmt`), features aligned to Elastic Net coefficients with alias matching.
- Evaluator: `scripts/evaluate_external.py`
- Output folder: `data/external/GSE96058/results_ssgsea_fixed3_debug`

Predicted subtype counts (n = 3409):

- Normal-like: 1917
- Luminal B: 1462
- HER2-enriched: 30

Notes:

- Alignment diagnostics reported 50/50 Hallmark features matched (after alias normalization of name variants such as TNF-alpha/TNFA and Peroxisome/Pperoxisome). Non-zero variance across pathways confirms informative features.
- Dominance of Normal-like and Luminal B suggests domain shift relative to TCGA; consider probability calibration on this cohort and/or evaluating the CVAE classifier head for robustness. If ground-truth labels are available for any subset, we can compute accuracy/F1 and calibrate probabilities (temperature scaling).

### CVAE on GSE96058

- Evaluator: `scripts/evaluate_external_cvae.py`
- Model: `outputs/cvae_sweeps/b0.2_cw1.0` (latent_dim inferred = 16)
- Output folders:
  - ssGSEA: `data/external/GSE96058/cvae_ssgsea`
  - mean‑z: `data/external/GSE96058/cvae_meanz`

Predicted subtype counts (ssGSEA, n = 3409):

- Normal-like: 3285
- HER2-enriched: 123
- Luminal B: 1

Alignment diagnostics: 50/50 features matched, non-zero variance across all 50 features; checkpoint `best.pt` loaded.

Sanity check (mean‑z, n = 3409):

- Basal-like: 1868
- Luminal A: 695
- Normal-like: 590
- Luminal B: 206
- HER2-enriched: 50

Interpretation:

- The ssGSEA run yields a highly skewed distribution, while the mean‑z run produces a more balanced pattern closer to the Elastic Net evaluator’s ssGSEA distribution. This suggests ssGSEA NES scaling sensitivity under cross-cohort conditions for this CVAE. As next steps, consider using mean‑z features for external CVAE inference, applying temperature scaling on external logits, or re-fitting the classifier head on EN-aligned features.
- Distributions CSV: `outputs/external_eval/GSE96058_distributions.csv`
 - HTML report: `reports/external/GSE96058/index.html`

## External validation (METABRIC)

- Source: cBioPortal bundle (METABRIC, 2012 & 2016). Converted `data_mrna_illumina_microarray.txt` → `data/external/METABRIC/expr.csv` (1980 × 20385).
- Hallmark library: `data/external/MSigDB/h.all.v2025.1.Hs.symbols.gmt`

Primary comparison

- EN (ssGSEA), n=1980 → `data/external/METABRIC/en_ssgsea`
  - HER2-enriched: 1067
  - Luminal B: 425
  - Normal-like: 290
  - Luminal A: 198
  - Alignment diagnostics: 50/50 features matched; nonzero features per sample median=50

- CVAE (mean‑z), n=1980 → `data/external/METABRIC/cvae_meanz`
  - Basal-like: 664
  - Normal-like: 586
  - Luminal A: 523
  - Luminal B: 171
  - HER2-enriched: 36
  - Alignment diagnostics: 50/50 features matched; healthy per-feature variance

Additional runs (completeness)

- CVAE (ssGSEA), n=1980 → `data/external/METABRIC/cvae_ssgsea`
  - Luminal B: 851
  - Normal-like: 458
  - Luminal A: 356
  - HER2-enriched: 304
  - Basal-like: 11

- EN (mean‑z), n=1980 → `data/external/METABRIC/en_meanz`
  - Basal-like: 1127
  - Normal-like: 517
  - Luminal A: 214
  - HER2-enriched: 98
  - Luminal B: 24

Notes:

- As with GSE96058, CVAE with mean‑z features shows a more balanced subtype distribution across METABRIC than ssGSEA. ssGSEA-based distributions (both EN and CVAE) exhibit cohort/platform sensitivities (likely related to NES/ES scaling and microarray platform).
- Without ground-truth PAM50 labels, we report distributions only. If labels become available, we can compute macro‑F1, balanced accuracy, and calibrate probabilities (temperature scaling) for both models.
- Distributions CSV (all four runs): `outputs/external_eval/METABRIC_distributions.csv`
 - HTML report: `reports/external/METABRIC/index.html`
