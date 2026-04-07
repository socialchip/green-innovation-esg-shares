"""
demo_caes_pipeline.py
======================
End-to-end demonstration of the CAES framework applied to the synthetic
ESG dataset. This script reproduces the key numerical results from the paper:

    "AI-Powered ESG Risk Assessment & Sustainable Finance Scoring
     for Cross-Border FinTech"

Outputs:
    - CAES ESG scores and risk flags for all firms
    - Model evaluation metrics (Table 1 replication)
    - Benchmark gap analysis vs MSCI / Refinitiv / Bloomberg / etc.
    - SHAP feature importance summary
    - Jurisdiction calibration example (EU vs MENA)

Run:
    python src/demo_caes_pipeline.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
import warnings
warnings.filterwarnings("ignore")

from generate_dataset import generate
from caes_framework import (
    CAESPipeline,
    CAESJurisdictionCalibrator,
    JURISDICTION_WEIGHTS,
    BENCHMARK_WEIGHTS,
)

os.makedirs("data", exist_ok=True)
os.makedirs("outputs", exist_ok=True)


def main():
    print("\n" + "="*75)
    print("  CAES — Composite AI-ESG Scoring Framework Demo")
    print("  Paper: AI-Powered ESG Risk Assessment for Cross-Border FinTech")
    print("="*75)

    # ── 1. Generate or load synthetic dataset ──────────────────────────────
    print("\n[1/6] Generating synthetic ESG dataset...")
    df = generate()
    print(f"      Dataset: {df.shape[0]} firms × {df.shape[1]} features")

    # ── 2. Prepare train/test split ────────────────────────────────────────
    print("\n[2/6] Preparing train/test split (80/20)...")
    from sklearn.model_selection import train_test_split

    feature_cols = [
        "scope1_emissions","scope2_emissions","scope3_emissions",
        "renewable_energy_pct","carbon_intensity","green_revenue_pct",
        "climate_var_revenue","gender_pay_gap","employee_turnover",
        "injury_rate","supply_chain_audit_score","financial_inclusion_index",
        "board_independence","board_diversity","esg_disclosure_score",
        "exec_esg_link","regulatory_violations_count","aml_compliance_score",
        "crossborder_correspondent_risk","roa","roe","debt_equity","tobin_q",
        "z_score","news_sentiment","disclosure_clarity","controversy_score",
        "esg_media_tone","greenwash_risk",
    ]
    y_reg = df["esg_composite_gt"].values
    y_clf = df["esg_high_risk"].values

    df_train, df_test, y_reg_train, y_reg_test, y_clf_train, y_clf_test = \
        train_test_split(df, y_reg, y_clf, test_size=0.20, random_state=42, stratify=y_clf)

    # ── 3. Fit CAES pipeline (EU jurisdiction) ────────────────────────────
    print("\n[3/6] Fitting CAES pipeline (jurisdiction: EU)...")
    pipeline_eu = CAESPipeline(jurisdiction="EU", random_state=42)
    pipeline_eu.fit(df_train[feature_cols], y_reg_train, y_clf_train)
    print("      Pipeline fitted successfully.")

    # ── 4. Score test set ────────────────────────────────────────────────
    print("\n[4/6] Generating CAES scores for test set...")
    results = pipeline_eu.score(df_test[feature_cols])
    results["true_esg_score"] = y_reg_test
    results["true_risk_flag"] = y_clf_test
    results["region"] = df_test["region"].values
    results["sector"] = df_test["sector"].values

    from sklearn.metrics import r2_score, mean_squared_error
    r2  = r2_score(y_reg_test, results["CAES_ESG_Score"])
    rmse = np.sqrt(mean_squared_error(y_reg_test, results["CAES_ESG_Score"]))
    print(f"      ESG Score Regression — R²: {r2:.4f}, RMSE: {rmse:.2f}")

    # ── 5. Evaluate classifier ───────────────────────────────────────────
    print("\n[5/6] Evaluating ESG risk classifier...")
    metrics = pipeline_eu.evaluate(df_test[feature_cols], y_clf_test)
    print(f"      Accuracy:  {metrics['accuracy']}%")
    print(f"      Precision: {metrics['precision']}%")
    print(f"      F1-Score:  {metrics['f1_score']}%")
    print(f"      AUC-ROC:   {metrics['auc_roc']}")
    print(f"\n{metrics['report']}")

    # ── 6. Benchmark gap analysis ─────────────────────────────────────────
    print("\n[6/6] Benchmark gap analysis vs established ESG rating frameworks...")
    calibrator = CAESJurisdictionCalibrator("EU")
    avg_e = results["CAES_ESG_Score"].mean() * 0.32
    avg_s = results["CAES_ESG_Score"].mean() * 0.33
    avg_g = results["CAES_ESG_Score"].mean() * 0.35
    gap_df = calibrator.benchmark_gap(avg_e, avg_s, avg_g)
    print(gap_df.to_string(index=False))

    # ── Save outputs ─────────────────────────────────────────────────────
    results.to_csv("outputs/caes_scores_test_set.csv")
    gap_df.to_csv("outputs/benchmark_gap_analysis.csv", index=False)

    # ── SHAP summary plot ─────────────────────────────────────────────────
    print("\nGenerating SHAP feature importance plot...")
    X_explain, _ = pipeline_eu.preprocess(df_test[feature_cols].head(100))
    shap_vals = pipeline_eu.explain(df_test[feature_cols].head(100))
    feature_names = df_test[feature_cols].select_dtypes(include=np.number).columns.tolist()

    # Trim to matching length
    n_feat = min(len(feature_names), shap_vals.shape[1])
    shap_mean = np.abs(shap_vals[:, :n_feat]).mean(axis=0)
    top_idx   = np.argsort(shap_mean)[-15:]
    top_feats = [feature_names[i] for i in top_idx]
    top_vals  = shap_mean[top_idx]

    fig, ax = plt.subplots(figsize=(9, 7))
    colors = ["#1b3a6b" if "emission" in f or "carbon" in f or "controversy" in f or "greenwash" in f
              else "#2e75b6" if "board" in f or "disclosure" in f or "aml" in f or "compliance" in f
              else "#1f6b75"
              for f in top_feats]
    bars = ax.barh(top_feats, top_vals, color=colors)
    ax.set_xlabel("Mean |SHAP Value| (ESG Risk Model)", fontsize=11)
    ax.set_title("Figure 4: Top 15 SHAP Feature Importances\n"
                 "CAES ESG Risk Classifier — EU Jurisdiction", fontsize=12, fontweight="bold")
    patches = [
        mpatches.Patch(color="#1b3a6b", label="Environmental"),
        mpatches.Patch(color="#2e75b6", label="Governance"),
        mpatches.Patch(color="#1f6b75", label="Social / Financial"),
    ]
    ax.legend(handles=patches, fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig("outputs/figure4_shap_importance.png", dpi=150, bbox_inches="tight")
    print("Figure 4 saved → outputs/figure4_shap_importance.png")
    plt.close()

    # ── Regional CAES score distribution ─────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 5))
    region_scores = results.groupby("region")["CAES_ESG_Score"].agg(["mean","std"]).reset_index()
    x = np.arange(len(region_scores))
    bars2 = ax.bar(x, region_scores["mean"], yerr=region_scores["std"],
                   capsize=5, color=["#1b3a6b","#2e75b6","#1f6b75","#c45b1a","#6b3a1b","#4b6b1b"],
                   alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels(region_scores["region"], fontsize=11)
    ax.set_ylabel("CAES Composite ESG Score (0–100)", fontsize=11)
    ax.set_title("Figure 5: Mean CAES ESG Score by Region (Test Set)\n"
                 "Error bars = ±1 SD", fontsize=12, fontweight="bold")
    ax.set_ylim(0, 100)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for bar, val in zip(bars2, region_scores["mean"]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                f"{val:.1f}", ha="center", fontsize=10, fontweight="bold")
    plt.tight_layout()
    plt.savefig("outputs/figure5_regional_scores.png", dpi=150, bbox_inches="tight")
    print("Figure 5 saved → outputs/figure5_regional_scores.png")
    plt.close()

    print("\n" + "="*75)
    print("  CAES Demo Complete.")
    print(f"  Test R²: {r2:.4f} | AUC: {metrics['auc_roc']} | F1: {metrics['f1_score']}%")
    print("  All outputs saved to outputs/ directory.")
    print("="*75 + "\n")

    import mpatches
    return results


try:
    import matplotlib.patches as mpatches
except ImportError:
    import matplotlib.patches as mpatches

if __name__ == "__main__":
    import matplotlib.patches as mpatches
    main()
