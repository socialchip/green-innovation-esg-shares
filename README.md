# CAES — Composite AI-ESG Scoring Framework for Cross-Border FinTech

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0009--9896--8506-brightgreen)](https://orcid.org/0009-0009-9896-8506)
[![SSRN](https://img.shields.io/badge/SSRN-Working%20Paper-orange.svg)](https://ssrn.com)
[![Scopus Q1 Target](https://img.shields.io/badge/Target-Scopus%20Q1-blue.svg)]()

> **Official code repository for the SSRN Working Paper:**  
> *"AI-Powered ESG Risk Assessment & Sustainable Finance Scoring for Cross-Border FinTech:  
> A Systematic Review, Comparative Analysis & Proposed Composite Framework"*
>
> **Author:** Sazib Kumar Saha, FCA  
> **ORCID:** [0009-0009-9896-8506](https://orcid.org/0009-0009-9896-8506)  
> **Email:** sazibsaha@gmail.com  
> **Affiliation:** Independent Researcher in FinTech & Sustainable Finance | FCA (ICAB) | Former Senior Professional, KPMG Bangladesh  
> **Education:** BBA & MBA in Accounting & Information Systems, University of Dhaka  
> **SSRN:** https://ssrn.com/abstract=[assigned upon submission]

---

## Overview

The **Composite AI-ESG Scoring (CAES)** framework is a six-layer, multi-modal,
jurisdiction-aware ESG risk assessment system for cross-border FinTech operators.
It integrates four complementary AI/ML methodologies:

| Layer | Technology | Purpose |
|-------|-----------|---------|
| 1 — Data Ingestion | KNN Imputation + Quality Scoring | Multi-source data harmonisation |
| 2 — Feature Engineering | Structured + NLP proxy + Network | ESG feature construction |
| 3 — Model Ensemble | XGBoost + Ridge meta-learner | ESG Score regression & Risk classification |
| 4 — Explainability | SHAP (TreeExplainer) | EU AI Act Article 13 compliance |
| 5 — Jurisdiction Calibration | Regulatory weight profiles | EU/UK/US/APAC/MENA/LatAm adaptive scoring |
| 6 — Benchmark Comparison | MSCI/Refinitiv/Bloomberg/Sustainalytics/S&P | Cross-agency variance analysis |

---

## Repository Structure

```
caes-esg-fintech/
├── src/
│   ├── caes_framework.py        # Core CAES 6-layer engine
│   ├── model_comparison.py      # ML benchmarking → Table 1 replication
│   ├── regulatory_map.py        # Regulatory analysis → Tables 2–3 + Figures 1–3
│   ├── generate_dataset.py      # Synthetic ESG dataset (N=500, 6 regions, 38 features)
│   └── demo_caes_pipeline.py    # End-to-end demo → all paper figures
├── data/                        # Generated datasets and comparison tables
├── outputs/                     # Generated figures and CAES score outputs
├── notebooks/
│   └── caes_full_analysis.ipynb # Jupyter notebook (all tables + figures)
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Quick Start

```bash
git clone https://github.com/SazibKumarSaha/caes-esg-fintech.git
cd caes-esg-fintech
pip install -r requirements.txt

# Step 1: Generate synthetic dataset
python src/generate_dataset.py

# Step 2: Reproduce Table 1 (Model Comparison)
python src/model_comparison.py

# Step 3: Reproduce Tables 2–3 and Figures 1–3 (Regulatory Map)
python src/regulatory_map.py

# Step 4: Full CAES end-to-end demo (all figures)
python src/demo_caes_pipeline.py
```

---

## Using CAES in Your Project

```python
from src.caes_framework import CAESPipeline

# Initialise for your jurisdiction
pipeline = CAESPipeline(jurisdiction="EU")  # EU / UK / US / APAC / MENA / LATAM

# Fit on training data
pipeline.fit(df_train[feature_cols], y_esg_scores, y_risk_flags)

# Score new cross-border FinTech firms
results = pipeline.score(df_test[feature_cols])
# Returns: CAES_ESG_Score (0–100), Risk_Probability, High_ESG_Risk, Jurisdiction

# SHAP explainability (EU AI Act Article 13 compliant)
shap_values = pipeline.explain(df_test[feature_cols])

# Performance evaluation
metrics = pipeline.evaluate(df_test[feature_cols], y_risk_test)
print(f"AUC: {metrics['auc_roc']} | F1: {metrics['f1_score']}%")
```

---

## Key Results (from Paper — Saha 2025)

### Table 1: AI/ML Model Performance on ESG Scoring Tasks

| Model | Accuracy | Precision | F1-Score | AUC/R² | Source |
|-------|----------|-----------|----------|--------|--------|
| XGBoost-SHAP (Hybrid) | **91.0%** | **90.7%** | **90.1%** | **0.977** | Wang et al. (2025) |
| Voting Ensemble (RF+LGB+XGB) | 92.4%* | 91.8% | 91.2% | 0.922† | Preprints.org (2025) |
| CatBoost | 88.7% | 87.9% | 88.1% | 0.955 | Gamlath et al. (2024) |
| Random Forest | 85.3% | 84.9% | 84.6% | 0.941 | D'Amato et al. (2022) |
| BERT+ALBERT (NLP) | 80.8% | 79.6% | 80.1% | 0.912 | Park et al. (2024) |
| LSTM | 77.3% | 76.5% | 77.0% | 0.899 | Sokolov et al. (2021) |
| Logistic Regression | 72.4% | 71.8% | 72.0% | 0.867 | Compiled baseline |

\* Risk identification sub-task accuracy | † R² for regression formulation

### Market Context (Table 4)

| Metric | 2024 | 2030E | CAGR |
|--------|------|-------|------|
| Global AI in Finance (USD bn) | $38.36 | $190.33 | **30.6%** |
| ESG AUM (USD tn) | $35.3 | $53.0 | 11.7% |
| AI-ESG Software Market (USD bn) | $1.2 | $8.1 | **62.5%** |
| Non-Compliance Fines (USD bn, H1 2025) | 1.23 | — | +417% YoY |

---

## Jurisdiction Support

| Region | Key Frameworks | ESG Maturity | FinTech CAGR |
|--------|---------------|-------------|-------------|
| 🇪🇺 EU | Taxonomy, SFDR, CSRD, DORA, AI Act | Leading | 18.5% |
| 🇬🇧 UK | SDR, TCFD, Consumer Duty | Leading | 15.2% |
| 🇺🇸 US | SEC Climate Rule, EO on AI 2025 | Medium | 22.1% |
| 🌏 APAC | MAS Green Taxonomy, HKMA, SGX | Medium | 28.7% |
| 🌍 MENA | SAMA/CMA Sandbox, UAE SCA ESG | Medium | 31.4% |
| 🌎 LatAm | BCB Open Finance, CNBV ESG | Low–Med | 25.3% |

---

## Citation

```bibtex
@misc{saha2025caes,
  author    = {Saha, Sazib Kumar},
  title     = {{AI-Powered ESG Risk Assessment \& Sustainable Finance
                Scoring for Cross-Border FinTech: A Systematic Review,
                Comparative Analysis \& Proposed Composite Framework}},
  year      = {2025},
  publisher = {SSRN},
  note      = {SSRN Working Paper. ORCID: 0009-0009-9896-8506.
               Affiliation: Independent Researcher, Former KPMG Bangladesh.
               Education: University of Dhaka (BBA \& MBA, AIS).},
  url       = {https://ssrn.com/abstract=[ID]}
}
```

---

## About the Author

**Sazib Kumar Saha, FCA**  
Fellow of the Institute of Chartered Accountants of Bangladesh (ICAB)  
Independent Researcher in FinTech & Sustainable Finance  
Former Senior Professional, **KPMG Bangladesh** (6+ years)  
BBA & MBA in Accounting & Information Systems, **University of Dhaka**  
13+ years of experience in Audit, Tax & High-End Business Advisory  

📧 sazibsaha@gmail.com | 🔗 [ORCID: 0009-0009-9896-8506](https://orcid.org/0009-0009-9896-8506)

*This paper represents the author's inaugural academic research publication, marking his strategic pivot from professional practice to practitioner-scholarship, with a research focus on AI, FinTech, and sustainable finance in the US, Australian, and European academic markets.*

---

## License

MIT License — see `LICENSE` for details.  
© 2025 Sazib Kumar Saha. All rights reserved.
