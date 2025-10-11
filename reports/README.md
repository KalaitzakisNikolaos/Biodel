# BRCA PAM50 Project Website

This directory contains the complete project showcase website with interactive reports and visualizations.

## 🌐 Navigation

**Main Pages:**
- `index.html` - Project homepage with overview and quick links
- `overview.html` - Detailed project description, approach, and workflow
- `models.html` - Model architectures, hyperparameters, and test metrics
- `external_validation.html` - GSE96058 and METABRIC results with distribution tables
- `figures.html` - Figures gallery with all visualizations

**Interactive Reports:**
- `external/METABRIC/index.html` - Full METABRIC cohort report
- `external/GSE96058/index.html` - Full GSE96058 cohort report

## 📊 What's Included

### Main Website
- Clean, professional styling (`style.css`)
- Responsive grid layouts for metrics and links
- Embedded tables with predicted subtype distributions
- Direct links to all artifacts (models, predictions, figures, CSVs)

### Per-Cohort Reports
Each external cohort (METABRIC, GSE96058) has a dedicated report with:
- Distribution panel across all runs (EN ssGSEA, EN mean-z, CVAE ssGSEA, CVAE mean-z)
- Confidence KDE plots per run
- Predictive entropy histograms per run
- Top-5 most confident samples per predicted subtype (CSV downloads)
- Note: UMAP entropy plots would appear here if embeddings were saved during external inference

### Distribution CSVs
Side-by-side subtype count tables:
- `../outputs/external_eval/METABRIC_distributions.csv`
- `../outputs/external_eval/GSE96058_distributions.csv`

## 🚀 How to View

### Option 1: Open Directly
1. Navigate to this directory in File Explorer
2. Double-click `index.html` to open in your default browser
3. Use the navigation menu to explore all pages

### Option 2: Local Server (recommended for best experience)
```powershell
# Python 3
cd reports
python -m http.server 8000

# Then open http://localhost:8000 in your browser
```

### Option 3: VS Code Live Server
1. Install the "Live Server" extension in VS Code
2. Right-click `index.html` → "Open with Live Server"

## 📁 Directory Structure

```
reports/
├── index.html                  # Homepage
├── overview.html               # Project overview
├── models.html                 # Models & metrics
├── external_validation.html    # External validation results
├── figures.html                # Figures gallery
├── style.css                   # Stylesheet
├── summary.md                  # Original markdown summary
├── external/
│   ├── METABRIC/
│   │   ├── index.html
│   │   ├── METABRIC_distributions_panel.png
│   │   ├── METABRIC_{run}_confidence_kde.png (×4)
│   │   ├── METABRIC_{run}_entropy_hist.png (×4)
│   │   └── METABRIC_{run}_top5.csv (×4)
│   └── GSE96058/
│       ├── index.html
│       ├── GSE96058_distributions_panel.png
│       ├── GSE96058_{run}_confidence_kde.png (×3)
│       ├── GSE96058_{run}_entropy_hist.png (×3)
│       └── GSE96058_{run}_top5.csv (×3)
└── figures/                    # Additional standalone figures (if any)
```

## 🔗 Key Links from Website

**Models & Artifacts:**
- Elastic Net: `outputs/elastic_net_pathways_ssgsea_en_broad/`
- Best CVAE: `outputs/cvae_sweeps/b0.2_cw1.0/`

**External Predictions:**
- METABRIC: `data/external/METABRIC/{run_name}/predictions.csv`
- GSE96058: `data/external/GSE96058/{run_name}/predictions.csv`

**Scripts:**
- `scripts/evaluate_external.py` - Elastic Net external evaluator
- `scripts/evaluate_external_cvae.py` - CVAE external evaluator
- `scripts/build_external_report.py` - HTML report generator
- `scripts/export_external_distributions.py` - Distribution CSV exporter

## 🎨 Styling

The website uses a clean, modern design with:
- Blue color scheme (#2563eb primary)
- Card-based layouts for metrics and links
- Responsive grids for multi-column content
- Hover effects on navigation and cards
- Embedded tables with alternating row colors
- Figure captions for all visualizations

## 📝 Notes

- All figures are linked relatively, so the entire `reports/` folder is portable
- External links point to parent directories (`../outputs`, `../scripts`, etc.)
- Distribution tables are embedded directly in the validation page for quick reference
- Interactive reports include downloadable CSVs for top-5 samples per subtype

## 🔄 Regenerating Reports

To regenerate external cohort reports after new runs:

```powershell
# Build METABRIC report
python scripts/build_external_report.py --cohort METABRIC `
  --runs "data\external\METABRIC\en_ssgsea" "data\external\METABRIC\en_meanz" `
         "data\external\METABRIC\cvae_ssgsea" "data\external\METABRIC\cvae_meanz" `
  --outdir "reports\external\METABRIC"

# Build GSE96058 report
python scripts/build_external_report.py --cohort GSE96058 `
  --runs "data\external\GSE96058\results_ssgsea_fixed3_debug" `
         "data\external\GSE96058\cvae_ssgsea" "data\external\GSE96058\cvae_meanz" `
  --outdir "reports\external\GSE96058"
```

---

**Last updated:** October 11, 2025  
**Project:** BRCA PAM50 Classification - Elastic Net vs CVAE
