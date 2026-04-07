"""
regulatory_map.py
==================
Cross-jurisdictional regulatory weight calibration and ESG maturity analysis.
Reproduces Tables 2 and 3 from the CAES paper.

Run:
    python src/regulatory_map.py
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

os.makedirs("outputs", exist_ok=True)

# ─── Data from Table 2 of the paper ──────────────────────────────────────────
FRAMEWORK_DATA = {
    "Framework":  ["MSCI ESG", "Refinitiv", "Bloomberg", "Sustainalytics", "S&P Global", "CAES (Proposed)"],
    "E_Weight":   [0.33, 0.34, 0.30, 0.38, 0.36, 0.32],
    "S_Weight":   [0.33, 0.35, 0.37, 0.31, 0.29, 0.33],
    "G_Weight":   [0.34, 0.31, 0.33, 0.31, 0.35, 0.35],
    "Coverage":   [8500, 15000, 12000, 14000, 7500, "Dynamic"],
    "Methodology":["Industry-adj.", "Sector-weighted", "Disclosure-based",
                   "Risk-oriented", "Double materiality", "ML-driven"],
}

# ─── Data from Table 3 of the paper ──────────────────────────────────────────
REGULATORY_DATA = {
    "Region":       ["EU", "UK", "US", "APAC (SG/HK/AU)", "MENA (SA/UAE)", "LatAm (BR/MX)"],
    "ESG_Maturity": [5, 5, 3, 3, 3, 2],   # 1=Low … 5=Leading
    "Maturity_Label":["Leading","Leading","Medium","Medium","Medium","Low–Med"],
    "AI_Act_Coverage": [True, False, False, False, False, False],
    "Mandatory_ESG":   [True,  True,  True,  False, False, False],
    "RegTech_Sandbox": [True,  True,  True,  True,  True,  True],
    "Non_Compliance_Multiplier": [2.5, 2.0, 1.5, 1.2, 1.1, 0.8],  # relative to global avg
    "Digital_Payments_Pct": [72, 68, 55, 65, 79, 52],
    "FinTech_CAGR_2024_2028": [18.5, 15.2, 22.1, 28.7, 31.4, 25.3],
}


def print_framework_comparison():
    """Print Table 2: ESG pillar weighting comparison."""
    df = pd.DataFrame(FRAMEWORK_DATA)
    print("\n" + "="*80)
    print("Table 2 — ESG Pillar Weighting Across Major Rating Frameworks")
    print("="*80)
    print(df[["Framework", "E_Weight", "S_Weight", "G_Weight", "Methodology"]].to_string(index=False))

    # Inter-rater divergence statistics
    e_weights = df["E_Weight"].tolist()[:5]  # exclude proposed CAES
    s_weights = df["S_Weight"].tolist()[:5]
    g_weights = df["G_Weight"].tolist()[:5]
    print(f"\nInter-framework pillar weight statistics (n=5 established agencies):")
    print(f"  Environmental  — Mean: {np.mean(e_weights):.3f}, Std: {np.std(e_weights):.3f}, "
          f"Range: {min(e_weights):.2f}–{max(e_weights):.2f}")
    print(f"  Social         — Mean: {np.mean(s_weights):.3f}, Std: {np.std(s_weights):.3f}, "
          f"Range: {min(s_weights):.2f}–{max(s_weights):.2f}")
    print(f"  Governance     — Mean: {np.mean(g_weights):.3f}, Std: {np.std(g_weights):.3f}, "
          f"Range: {min(g_weights):.2f}–{max(g_weights):.2f}")
    print("="*80)
    return df


def print_regulatory_map():
    """Print Table 3: Regulatory landscape."""
    df = pd.DataFrame(REGULATORY_DATA)
    print("\n" + "="*80)
    print("Table 3 — Cross-Border FinTech ESG Regulatory Landscape by Region")
    print("="*80)
    display_cols = ["Region", "ESG_Maturity", "Maturity_Label",
                    "Mandatory_ESG", "AI_Act_Coverage",
                    "FinTech_CAGR_2024_2028", "Digital_Payments_Pct"]
    print(df[display_cols].to_string(index=False))
    print("="*80)
    return df


def plot_pillar_comparison(df_framework: pd.DataFrame, save_path: str = "outputs/figure1_pillar_weights.png"):
    """Figure 1: Stacked bar chart — ESG pillar weights by framework."""
    fig, ax = plt.subplots(figsize=(11, 6))
    frameworks = df_framework["Framework"].tolist()
    e = df_framework["E_Weight"].values
    s = df_framework["S_Weight"].values
    g = df_framework["G_Weight"].values

    x = np.arange(len(frameworks))
    width = 0.55
    COLORS = {"E": "#2a7d4f", "S": "#2e75b6", "G": "#c45b1a"}

    bars_e = ax.bar(x, e, width, label="Environmental (E)", color=COLORS["E"])
    bars_s = ax.bar(x, s, width, bottom=e, label="Social (S)", color=COLORS["S"])
    bars_g = ax.bar(x, g, width, bottom=e+s, label="Governance (G)", color=COLORS["G"])

    # Annotate
    for i, (ei, si, gi) in enumerate(zip(e, s, g)):
        ax.text(i, ei/2, f"{ei:.0%}", ha="center", va="center", color="white",
                fontsize=9, fontweight="bold")
        ax.text(i, ei + si/2, f"{si:.0%}", ha="center", va="center", color="white",
                fontsize=9, fontweight="bold")
        ax.text(i, ei + si + gi/2, f"{gi:.0%}", ha="center", va="center", color="white",
                fontsize=9, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(frameworks, rotation=15, ha="right", fontsize=10)
    ax.set_ylabel("Pillar Weight (proportion)", fontsize=11)
    ax.set_title(
        "Figure 1: ESG Pillar Weighting Comparison Across Rating Frameworks\n"
        "(CAES Paper — Table 2 Visualisation)",
        fontsize=12, fontweight="bold"
    )
    ax.set_ylim(0, 1.08)
    ax.legend(loc="upper right", fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Figure 1 saved → {save_path}")
    plt.close()


def plot_regulatory_heatmap(df_reg: pd.DataFrame, save_path: str = "outputs/figure2_regulatory_heatmap.png"):
    """Figure 2: Regulatory heatmap across regions."""
    metrics = ["ESG_Maturity", "Digital_Payments_Pct", "FinTech_CAGR_2024_2028",
               "Non_Compliance_Multiplier"]
    labels  = ["ESG Maturity\n(1–5 scale)", "Digital Payments\n(%)", "FinTech CAGR\n(2024–2028, %)",
               "Non-Compliance\nCost Multiplier"]
    regions = df_reg["Region"].tolist()
    data = df_reg[metrics].values.astype(float)
    # Normalise each column to 0–1 for colour mapping
    data_norm = (data - data.min(axis=0)) / (data.max(axis=0) - data.min(axis=0) + 1e-9)

    fig, ax = plt.subplots(figsize=(10, 5))
    im = ax.imshow(data_norm.T, cmap="Blues", aspect="auto", vmin=0, vmax=1)

    ax.set_xticks(np.arange(len(regions)))
    ax.set_xticklabels(regions, rotation=20, ha="right", fontsize=10)
    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels, fontsize=10)

    # Annotate with actual values
    for i, row in enumerate(data.T):
        for j, val in enumerate(row):
            ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=9,
                    color="white" if data_norm.T[i, j] > 0.55 else "black")

    ax.set_title(
        "Figure 2: Cross-Border FinTech ESG Regulatory Landscape Heatmap\n"
        "(CAES Paper — Table 3 Visualisation)",
        fontsize=12, fontweight="bold"
    )
    plt.colorbar(im, ax=ax, label="Normalised Score", shrink=0.7)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Figure 2 saved → {save_path}")
    plt.close()


def plot_market_growth(save_path: str = "outputs/figure3_market_growth.png"):
    """Figure 3: Market growth projections (Table 4 of the paper)."""
    years = [2024, 2025, 2027, 2030]
    metrics = {
        "AI in Finance (USD bn)": [38.36, 52.1, 98.7, 190.33],
        "ESG AUM (USD tn ÷ 4)": [35.3/4, 38.1/4, 44.0/4, 53.0/4],
        "RegTech Spend (USD bn)": [10.8, 14.2, 21.3, 34.6],
        "AI-ESG Software × 10 (USD bn)": [12.0, 19.0, 38.0, 81.0],
    }
    COLORS = ["#1b3a6b", "#2e75b6", "#1f6b75", "#c45b1a"]
    fig, ax = plt.subplots(figsize=(10, 6))
    for (label, values), color in zip(metrics.items(), COLORS):
        ax.plot(years, values, marker="o", linewidth=2.5, markersize=7,
                label=label, color=color)
        for x, y in zip(years, values):
            ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points",
                        xytext=(4, 6), fontsize=8.5)

    ax.set_xticks(years)
    ax.set_xlabel("Year", fontsize=11)
    ax.set_ylabel("Value (see legend for units)", fontsize=11)
    ax.set_title(
        "Figure 3: AI-ESG Market Growth Projections 2024–2030\n(CAES Paper — Table 4)",
        fontsize=12, fontweight="bold"
    )
    ax.legend(fontsize=9, loc="upper left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Figure 3 saved → {save_path}")
    plt.close()


if __name__ == "__main__":
    df_fw = print_framework_comparison()
    df_rg = print_regulatory_map()
    plot_pillar_comparison(df_fw)
    plot_regulatory_heatmap(df_rg)
    plot_market_growth()
    df_fw.to_csv("data/framework_comparison.csv", index=False)
    df_rg.to_csv("data/regulatory_landscape.csv", index=False)
    print("\nAll outputs saved to outputs/ and data/ directories.")
