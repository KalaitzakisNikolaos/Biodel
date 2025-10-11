# BRCA PAM50 Subtype Classification: Elastic Net vs Conditional VAE

**Last updated:** October 11, 2025

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## 🌐 Interactive Project Website

**[→ View the complete project showcase](reports/index.html)** (Open in browser)

Explore:
- 📊 Project overview with detailed methodology
- 🤖 Model architectures, hyperparameters, and test metrics
- 🔬 External validation on GSE96058 (n=3,409) and METABRIC (n=1,980)
- 📈 Figures gallery with distribution panels, confidence KDEs, entropy plots
- 💾 All downloadable artifacts (models, predictions, distributions CSVs)

---

## 🎯 Project Overview

Build and compare **interpretable** and **deep learning** approaches for PAM50 breast cancer subtype classification from RNA-Seq expression data, with rigorous external validation across independent cohorts.

### Key Features
- ✅ **Interpretable baseline:** Elastic Net on MSigDB Hallmark pathway features
- ✅ **Deep latent model:** Conditional Variational Autoencoder (CVAE) with classifier head
- ✅ **Pathway-based features:** ssGSEA and mean-z normalized enrichment scores
- ✅ **External validation:** Tested on GSE96058 (microarray) and METABRIC (Illumina)
- ✅ **Robust alignment:** Alias-based feature matching across platforms
- ✅ **Interactive reports:** Auto-generated HTML with figures and distribution tables

---

## 🏆 Key Results

### Test Set Performance (TCGA BRCA)

| Model | Macro F1 | AUROC (OvR) | Balanced Accuracy |
|-------|----------|-------------|-------------------|
| **Elastic Net (ssGSEA)** | **0.884** | **0.985** | **0.898** |
| Best CVAE (β=0.2, cw=1.0) | 0.829 | 0.975 | 0.813 |

### External Validation

| Cohort | Samples | Platform | Models Evaluated |
|--------|---------|----------|------------------|
| **GSE96058** | 3,409 | GEO microarray (GPL570) | EN (ssGSEA), CVAE (ssGSEA, mean-z) |
| **METABRIC** | 1,980 | Illumina HT-12 v3 | EN (ssGSEA, mean-z), CVAE (ssGSEA, mean-z) |

**Key findings:**
- Elastic Net shows strong interpretability with pathway coefficients
- CVAE provides latent embeddings for downstream UMAP visualization
- Mean-z normalization more stable than ssGSEA for CVAE cross-cohort inference
- Feature alignment: 50/50 Hallmark pathways matched across all cohorts

📊 [View detailed results in interactive reports](reports/external_validation.html)

---

## 📁 Repository Structure

```
Biodel/
├── data/
│   ├── processed_pathways_ssgsea_true/    # TCGA pathway features (ssGSEA)
│   └── external/                          # External cohorts
│       ├── GSE96058/                      # GEO microarray cohort
│       ├── METABRIC/                      # cBioPortal METABRIC
│       └── MSigDB/                        # Hallmark gene sets (local GMT)
│
├── outputs/
│   ├── elastic_net_pathways_ssgsea_en_broad/  # Trained EN model
│   ├── cvae_sweeps/                           # CVAE hyperparameter sweep
│   │   └── b0.2_cw1.0/                        # Best CVAE checkpoint
│   └── external_eval/                         # Distribution CSVs
│
├── scripts/
│   ├── train_elastic_net.py                   # Elastic Net trainer
│   ├── sweep_cvae.py                          # CVAE hyperparameter sweep
│   ├── evaluate_external.py                   # EN external evaluator
│   ├── evaluate_external_cvae.py              # CVAE external evaluator
│   ├── build_external_report.py               # HTML report generator
│   ├── export_external_distributions.py       # Distribution CSV exporter
│   ├── convert_cbio_to_expr.py                # cBioPortal converter
│   └── plot_external_results.py               # Plotting utilities
│
├── reports/
│   ├── index.html                             # Main website homepage
│   ├── overview.html, models.html, ...        # Website pages
│   ├── external/                              # Interactive cohort reports
│   │   ├── METABRIC/index.html
│   │   └── GSE96058/index.html
│   └── summary.md                             # Detailed text summary
│
├── requirements.txt                           # Python dependencies
├── run_all.ps1                                # Full pipeline runner (Windows)
└── README.md                                  # This file
```

---

## 🚀 Quick Start

### 1. Installation

```powershell
# Clone repository
git clone <repository-url>
cd Biodel

# Create virtual environment (recommended)
python -m venv venv
.\venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

**Dependencies:**
- Python 3.8+
- PyTorch, scikit-learn, pandas, numpy
- gseapy (for ssGSEA pathway enrichment)
- umap-learn (for latent visualizations)
- matplotlib, seaborn (plotting)

### 2. View Results (No Training Required)

Open the interactive website to explore all results:

```powershell
cd reports
start index.html
```

Or run a local server:
```powershell
cd reports
python -m http.server 8000
# Open http://localhost:8000 in your browser
```

### 3. Reproduce Training (Optional)

**Train Elastic Net on Hallmark pathways:**
```powershell
python .\scripts\train_elastic_net.py `
  --in-dir .\data\processed_pathways_ssgsea_true `
  --out-dir .\outputs\elastic_net_pathways_ssgsea_en_broad `
  --mode elasticnet `
  --grid_C 0.05 0.1 0.25 0.5 1.0 2.0 `
  --grid_l1 0.05 0.1 0.2 0.3 0.5 0.7 `
  --selection_split val `
  --class_weight balanced `
  --max_iter 5000
```

**Train CVAE with hyperparameter sweep:**
```powershell
python .\scripts\sweep_cvae.py `
  --pathway-scores .\data\processed_pathways_ssgsea_true\X.parquet `
  --labels .\data\processed_pathways_ssgsea_true\y.csv `
  --splits .\data\processed_pathways_ssgsea_true\splits.csv `
  --label-col pam50_subtype `
  --out-root .\outputs\cvae_sweeps `
  --latent-dim 16 `
  --epochs 80 `
  --batch-size 64 `
  --lr 0.001 `
  --betas 0.1 0.2 0.5 `
  --cls-weights 1.0 2.0 3.0
```

**Or run the full pipeline:**
```powershell
.\run_all.ps1
```

---

## 🔬 External Validation Workflow

## Pipeline (High-level)
1. Download & document data provenance (`src/data/download_tcga.py`).
2. Preprocess expression (`src/data/preprocess_expression.py`): filtering, TPM, log2.
3. Compute pathway activity scores (`src/features/compute_gsva.py`).
4. Train Elastic Net (`src/training/train_classifier.py`).
5. Stability selection (`src/models/stability_selection.py`).
6. Enrichment (planned future: fgsea on ranked coefficients/SHAP).
7. Train Pathway-VAE (`src/training/train_vae.py`).
8. Latent evaluation: clustering, survival (`src/evaluation/survival_analysis.py`).
9. Orchestrate steps: `run_pipeline.py` (skeleton).

## Directory Structure
```
 data/
   raw/            # Original downloaded files
   processed/      # Preprocessed matrices (parquet)
   external/       # External cohorts
 src/
   data/           # Download & preprocessing scripts
   features/       # Pathway / feature engineering
   models/         # Model definitions (Elastic Net, VAE, stability)
   training/       # Training scripts
   evaluation/     # Evaluation & survival utilities
   utils/          # (future helpers)
 reports/
   figures/        # Generated plots
 configs/
   config.yaml     # Central configuration
 run_pipeline.py   # Orchestrator
```

## Configuration
See `configs/config.yaml` for:
- Preprocessing thresholds (CPM, splits)
- Model grids (Elastic Net l1_ratio, C)
- Stability selection parameters
- VAE architecture & training hyperparameters

## Metrics
- Classification: Macro-F1 (primary), Balanced Accuracy, AUROC (one-vs-rest)
- Stability: Selection frequency, Jaccard overlap (future)
- Clustering: Adjusted Rand Index (vs PAM50), Silhouette
- Survival: Log-rank p-value, (C-index optional)
- External Generalization: % performance drop (Δ Macro-F1)

## Phase B → Phase A Rationale
Start with a transparent sparse model to identify stable pathway/gene signals; then learn latent structure to test if a lower-dimensional, pathway-informed representation improves subtype discrimination and reveals prognostic clusters.

## Planned Figures
1. Subtype distribution bar chart
2. Confusion matrix (baseline vs latent classifier)
3. Feature stability frequency plot
4. Pathway enrichment bar plot
5. UMAP: Raw vs VAE latent
6. ARI vs β scatter
7. Kaplan-Meier survival curves
8. External validation performance bar chart
9. Ablation table

## Bi-Weekly Milestones
### Week 0–2
- Repo scaffold (DONE)
- Config system (DONE)
- Preprocessing skeleton (DONE)
- GSVA skeleton (DONE)
- Elastic Net + stability selection code skeleton (DONE)
- Train script + evaluation skeleton (DONE)
- VAE skeleton (DONE)
- Survival & pipeline orchestrator skeleton (DONE)
- Next: Acquire real data & run first preprocessing + baseline.

### Week 2–4
- Real data ingestion & provenance log
- Finalize preprocessing & pathway scores
- Elastic Net tuning + training
- Stability selection (100 bootstraps) & frequency plot
- Initial enrichment analysis

### Week 4–6
- VAE training (β & latent sweep)
- Linear probe classification metrics
- Latent visualization (UMAP)

### Week 6–8
- Clustering & ARI / NMI
- Survival curves & log-rank test
- Latent-pathway correlation heatmap

### Week 8–10
- External validation (GEO cohorts)
- Batch correction (ComBat) comparison
- Ablations & final result tables
- Draft manuscript sections

## Reproducibility Practices
- All random seeds centralized in config.
- Version pinning in `requirements.txt`.
- Intermediate artifacts stored in parquet for determinism & speed.
- Provenance JSON for data acquisition (timestamps, hashes) planned.

## Next Immediate Action Items (Week 0–2)
- [ ] Acquire TCGA-BRCA counts & clinical metadata
- [ ] Map Ensembl IDs → gene symbols
- [ ] Run preprocessing script on a subset for quick sanity check
- [ ] Implement enrichment (fgsea) utility (future)
- [ ] Implement bootstrap summary (Jaccard) (future)

## Citation Placeholders (to fill with BibTeX later)
- PAM50: Parker et al., 2009
- Elastic Net: Zou & Hastie, 2005
- Stability Selection: Meinshausen & Bühlmann, 2010
- GSVA: Hänzelmann et al., 2013
- Hallmark: Liberzon et al., 2015
- VAE: Kingma & Welling, 2013/2014; Way & Greene, 2018
- ComBat: Johnson et al., 2007

## Disclaimer
This repository currently contains skeleton code and no actual TCGA data. User must ensure compliance with data usage policies.

## Usage (baseline trainer)

With processed data in `data/processed` (produced by `scripts/preprocess_and_split.py`):

- Quick L2 logistic regression (fast):

```powershell
python .\scripts\train_elastic_net.py --in-dir .\data\processed --out-dir .\outputs\elastic_net --mode quick --n_jobs 1
```

- Elastic-net grid (slower):

```powershell
python .\scripts\train_elastic_net.py --in-dir .\data\processed --out-dir .\outputs\elastic_net --mode elasticnet --grid_C 0.5 1.0 2.0 --grid_l1 0.3 0.5 --n_jobs 1
```

Artifacts written to `outputs/elastic_net/`:
- `metrics.json` (macro-F1, balanced accuracy, AUROC OvR, sizes)
- `confusion_matrix.csv`
- `coefficients.csv`

## Quickstart: reproduce current results

With processed pathway data in `data/processed_pathways_ssgsea_true/`:

1) Train Elastic Net on ssGSEA pathways (validation selection and class balancing)

```powershell
python .\scripts\train_elastic_net.py --in-dir .\data\processed_pathways_ssgsea_true --out-dir .\outputs\elastic_net_pathways_ssgsea_en_broad --mode elasticnet --grid_C 0.05 0.1 0.25 0.5 1.0 2.0 --grid_l1 0.05 0.1 0.2 0.3 0.5 0.7 --n_jobs 1 --max_iter 5000 --selection_split val --class_weight balanced
```

2) Train CVAE with validation and early stopping (best run found via sweep)

```powershell
python .\scripts\sweep_cvae.py --pathway-scores .\data\processed_pathways_ssgsea_true\X.parquet --labels .\data\processed_pathways_ssgsea_true\y.csv --splits .\data\processed_pathways_ssgsea_true\splits.csv --label-col pam50_subtype --out-root .\outputs\cvae_sweeps --latent-dim 16 --epochs 80 --batch-size 64 --lr 0.001 --betas 0.1 0.2 0.5 --cls-weights 1.0 2.0 3.0
```

3) Calibrate the best CVAE logits (example: β=0.2, cls_weight=3.0)

```powershell
python .\scripts\calibrate_cvae.py --logits .\outputs\cvae_sweeps\b0.2_cw3.0\logits.parquet --labels .\data\processed_pathways_ssgsea_true\y.csv --splits .\data\processed_pathways_ssgsea_true\splits.csv --label-col pam50_subtype --outdir .\outputs\cvae_sweeps\b0.2_cw3.0\calibration
```

4) Generate UMAP for best CVAE embeddings

```powershell
python .\scripts\plot_vae_embeddings.py --embeddings .\outputs\cvae_sweeps\b0.2_cw3.0\embeddings.parquet --labels .\data\processed_pathways_ssgsea_true\y.csv --label-col pam50_subtype --outdir .\reports\vae_embeddings_cvae_best
```

5) Generate comparison summary

```powershell
python .\scripts\generate_summary.py --en-dir .\outputs\elastic_net_pathways_ssgsea_en_broad --cvae-sweep .\outputs\cvae_sweeps\sweep_summary.json --out .\reports\summary.md
```

## One-command runner (Windows PowerShell)

- Full pipeline (Elastic Net, CVAE sweep, calibration, UMAP, and summary):

```powershell
.\run_all.ps1
```

- Summary-only (skip retraining, just regenerate `reports/summary.md`):

```powershell
.\run_all.ps1 -SummaryOnly
```

## External validation (evaluate a trained model)

Evaluate the trained Elastic Net model on an external expression matrix. The script will compute Hallmark pathway scores (ssGSEA by default), align features to the training model, and output predictions/probabilities. Labels are optional.

Data expectations:
- Expression file: samples x genes (preferred). If your file is genes x samples, add `--transpose`.
- Gene names: HGNC symbols; case-insensitive (we uppercase internally). Duplicates are averaged.
- Optional labels CSV with columns: `sample_id` and your label column (default `pam50_subtype`).

Example (CSV input):

```powershell
# Files assumed:
#  - data\external\GSE96058\expr.csv          # samples x genes
#  - data\external\GSE96058\labels.csv        # columns: sample_id,pam50_subtype (optional)

python .\scripts\evaluate_external.py \
  --expr .\data\external\GSE96058\expr.csv \
  --expr-format csv \
  --model-dir .\outputs\elastic_net_pathways_ssgsea_en_broad \
  --out-dir .\outputs\external_eval\GSE96058 \
  --method ssgsea \
  --labels-csv .\data\external\GSE96058\labels.csv \
  --label-column pam50_subtype
```

If your expression file has genes in rows, add `--transpose`.

Offline/limited-network environments:
- ssGSEA requires fetching Hallmark gene sets via `gseapy`. If network is blocked, use `--method meanz` or supply a local Hallmark `.gmt` to the pathway scorer: `scripts/compute_pathway_scores.py --library path\to\hallmark.gmt` and then run your training/evaluation using the produced pathway features.

## Troubleshooting on Windows

- Parquet I/O: Install `pyarrow` (included in `requirements.txt`). If you see an error like "Unable to find a usable engine; tried 'pyarrow', 'fastparquet'", run `pip install pyarrow` and retry.
- Unicode in summary: We write `reports/summary.md` using UTF-8; ensure your editor is set to UTF-8 if special characters don’t render correctly.
- gseapy/ssGSEA: If `gseapy` errors due to duplicate gene indices, ensure gene symbols are unique; our scripts auto-aggregate duplicates by mean.

### External cohorts quickstart (GSE96058, METABRIC)

- Place expression at `data/external/<COHORT>/expr.csv` (samples × genes). If your source is genes × samples, either add `--transpose` or pre-convert.
- Hallmark library: we use a local GMT at `data/external/MSigDB/h.all.v2025.1.Hs.symbols.gmt`.

Helpers:
- Convert cBioPortal METABRIC bundle to samples × genes:
  ```powershell
  python .\scripts\convert_cbio_to_expr.py --input "data\external\METABRIC\brca_metabric\data_mrna_illumina_microarray.txt" --output "data\external\METABRIC\expr.csv"
  ```
- Export side-by-side distributions for multiple runs:
  ```powershell
  python .\scripts\export_external_distributions.py --outputs "data\external\METABRIC\en_ssgsea" "data\external\METABRIC\en_meanz" "data\external\METABRIC\cvae_ssgsea" "data\external\METABRIC\cvae_meanz" --out-csv "outputs\external_eval\METABRIC_distributions.csv"
  ```

Recommended external modes:
- Elastic Net: ssGSEA
- CVAE: mean‑z (more stable across cohorts in our tests)

Outputs for METABRIC (examples):
- EN ssGSEA: `data/external/METABRIC/en_ssgsea`
- EN mean‑z: `data/external/METABRIC/en_meanz`
- CVAE ssGSEA: `data/external/METABRIC/cvae_ssgsea`
- CVAE mean‑z: `data/external/METABRIC/cvae_meanz`

Distributions CSVs:
- METABRIC: `outputs/external_eval/METABRIC_distributions.csv`
- GSE96058: `outputs/external_eval/GSE96058_distributions.csv`

