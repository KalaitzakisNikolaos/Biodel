# BRCA PAM50: Pathway features vs baselines

This note compares recent runs on the fixed splits and sample set (n_test=142).

## Models compared
- Gene-level Logistic Regression (L2)
- Gene-level Elastic Net (SAGA)
- Nearest Centroid baseline
- Pathway features (50 Hallmark, mean-z)
- Pathway features (50 Hallmark, ssGSEA)
	- Elastic Net variant (SAGA)

## Headline metrics (test)
- Gene L2: macro-F1 0.902, bal-acc 0.899, AUROC 0.987
- Gene Elastic Net: macro-F1 0.913, bal-acc 0.912, AUROC 0.990
- Nearest Centroid: macro-F1 0.737, bal-acc 0.774, AUROC 0.937
- Pathways mean-z: macro-F1 0.884, bal-acc 0.893, AUROC 0.986
- Pathways ssGSEA (L2): macro-F1 0.870, bal-acc 0.863, AUROC 0.986
- Pathways ssGSEA (Elastic Net): macro-F1 0.865, bal-acc 0.859, AUROC 0.986

Notes:
- Mean-z and ssGSEA both compress to 50 features and are close to gene-level AUROC while slightly lower on F1/balanced-acc.
- ssGSEA underperforms mean-z here by ~1.5 pts macro-F1 with L2; Elastic Net is slightly lower than L2 on this setup but increases sparsity (per-class ~39–45 nonzero pathways).

## Survival overlays
- Kaplan–Meier plots saved to `reports/survival_km/` (true vs predicted subtypes) using the ssGSEA run predictions.

## Pathway interpretability
- Heatmap of coefficients and per-class top-10 barplots saved to `reports/pathway_importance_ssgsea/`.
- Example patterns to inspect: Hypoxia/EMT positive for Basal-like; Estrogen responses for Luminal; OXPHOS/MYC for Luminal B; Immune/Interferon for Normal-like.

## Next steps
- Try Elastic Net on pathways (SAGA + l1_ratio sweep) to encourage sparsity and sharpen pathway importances.
- Calibrate ssGSEA scaling (z-score per pathway across samples before LR) and evaluate.
- Bootstrap stability of pathway coefficients.
- Proceed to pathway-aware VAE prototype using these 50 features as supervision targets.
