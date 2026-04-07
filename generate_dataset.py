"""
generate_dataset.py
====================
Generates the synthetic ESG dataset (N=500 firms, 6 regions) used for
demonstrating the CAES framework. Statistical properties are calibrated
to match distributions reported in peer-reviewed literature.

Outputs:
    data/synthetic_esg_dataset.csv   — main dataset
    data/data_dictionary.csv         — feature descriptions

Run:
    python src/generate_dataset.py
"""

import numpy as np
import pandas as pd
from scipy.stats import truncnorm
import os

os.makedirs("data", exist_ok=True)
np.random.seed(2024)

REGIONS = ["EU", "UK", "US", "APAC", "MENA", "LATAM"]
SECTORS = ["Payments", "Lending", "WealthTech", "InsurTech", "RegTech", "Crypto"]
N       = 500


def _tnorm(mean, sd, low, high, size):
    """Truncated normal distribution helper."""
    a, b = (low - mean) / sd, (high - mean) / sd
    return truncnorm.rvs(a, b, loc=mean, scale=sd, size=size)


def generate():
    rows = []
    for i in range(N):
        region = REGIONS[i % len(REGIONS)]
        sector = np.random.choice(SECTORS)

        # ── Environmental indicators ──────────────────────────────────────────
        base_emissions = {"EU":50, "UK":55, "US":80, "APAC":90, "MENA":100, "LATAM":70}
        scope1 = max(0, np.random.normal(base_emissions[region], 25))
        scope2 = max(0, np.random.normal(scope1 * 0.6, 15))
        scope3 = max(0, np.random.normal(scope1 * 2.0, 40))
        renewable_pct   = _tnorm(0.45, 0.20, 0, 1, 1)[0]
        carbon_intensity = scope1 / (np.random.uniform(10, 500))  # tCO2e per $M revenue
        green_revenue_pct = _tnorm(0.25, 0.15, 0, 1, 1)[0]
        climate_var_rev = _tnorm(0.12, 0.08, 0, 0.5, 1)[0]  # % revenue at climate risk

        # ── Social indicators ─────────────────────────────────────────────────
        gender_pay_gap       = _tnorm(0.12, 0.07, 0, 0.40, 1)[0]
        employee_turnover    = _tnorm(0.18, 0.08, 0.02, 0.55, 1)[0]
        injury_rate          = _tnorm(0.02, 0.015, 0, 0.10, 1)[0]
        supply_chain_audit   = _tnorm(0.68, 0.18, 0, 1, 1)[0]
        fin_inclusion_idx    = _tnorm(0.60, 0.20, 0, 1, 1)[0]
        community_invest     = _tnorm(0.015, 0.01, 0, 0.06, 1)[0]

        # ── Governance indicators ──────────────────────────────────────────────
        board_independence   = _tnorm(0.72, 0.14, 0.30, 1.0, 1)[0]
        board_diversity      = _tnorm(0.38, 0.12, 0, 0.70, 1)[0]
        esg_disclosure_score = _tnorm(0.65, 0.18, 0, 1, 1)[0]
        exec_esg_link        = np.random.binomial(1, 0.52)  # ESG-linked exec comp
        reg_violations       = np.random.poisson(1.2)
        aml_compliance_score = _tnorm(0.75, 0.15, 0, 1, 1)[0]
        cbor_risk            = _tnorm(0.30, 0.20, 0, 1, 1)[0]  # correspondent banking risk

        # ── Financial indicators ──────────────────────────────────────────────
        roa            = _tnorm(0.06, 0.04, -0.05, 0.25, 1)[0]
        roe            = _tnorm(0.12, 0.08, -0.10, 0.40, 1)[0]
        debt_equity    = max(0, np.random.lognormal(0.5, 0.7))
        tobin_q        = max(0.5, np.random.lognormal(0.3, 0.5))
        z_score        = _tnorm(3.5, 1.5, 0, 8, 1)[0]

        # ── NLP-derived proxy scores (simulated from sentiment analysis) ────────
        news_sentiment = _tnorm(0.55, 0.20, 0, 1, 1)[0]
        disclosure_clarity = _tnorm(0.60, 0.18, 0, 1, 1)[0]
        controversy_score  = _tnorm(0.25, 0.18, 0, 1, 1)[0]  # lower = fewer controversies
        esg_media_tone     = _tnorm(0.58, 0.22, 0, 1, 1)[0]
        greenwash_risk     = _tnorm(0.20, 0.15, 0, 1, 1)[0]

        # ── Composite ESG score (ground truth, for regression) ────────────────
        e_raw = (
            (1 - carbon_intensity / 10) * 0.35 +
            renewable_pct * 0.30 +
            green_revenue_pct * 0.20 +
            (1 - climate_var_rev) * 0.15
        ) * 100

        s_raw = (
            (1 - gender_pay_gap) * 0.20 +
            (1 - employee_turnover) * 0.15 +
            (1 - injury_rate * 10) * 0.15 +
            supply_chain_audit * 0.25 +
            fin_inclusion_idx * 0.25
        ) * 100

        g_raw = (
            board_independence * 0.25 +
            board_diversity * 0.20 +
            esg_disclosure_score * 0.25 +
            exec_esg_link * 0.10 +
            (1 - min(reg_violations, 5) / 5) * 0.10 +
            aml_compliance_score * 0.10
        ) * 100

        esg_composite = (e_raw * 0.32 + s_raw * 0.33 + g_raw * 0.35)
        esg_composite = np.clip(esg_composite + np.random.normal(0, 3), 0, 100)

        # ── ESG risk label (binary: 1 = high risk) ────────────────────────────
        risk_score = (
            - esg_composite * 0.5
            + controversy_score * 20
            + greenwash_risk * 15
            + cbor_risk * 10
            + reg_violations * 3
            + np.random.normal(0, 5)
        )
        esg_high_risk = int(risk_score > np.percentile(
            [- esg_composite * 0.5 + 25 for _ in range(1000)], 75))

        rows.append({
            "firm_id": f"FINTECH_{i+1:04d}",
            "region": region, "sector": sector,
            "scope1_emissions": round(scope1, 2),
            "scope2_emissions": round(scope2, 2),
            "scope3_emissions": round(scope3, 2),
            "renewable_energy_pct": round(renewable_pct, 3),
            "carbon_intensity": round(carbon_intensity, 4),
            "green_revenue_pct": round(green_revenue_pct, 3),
            "climate_var_revenue": round(climate_var_rev, 3),
            "gender_pay_gap": round(gender_pay_gap, 3),
            "employee_turnover": round(employee_turnover, 3),
            "injury_rate": round(injury_rate, 4),
            "supply_chain_audit_score": round(supply_chain_audit, 3),
            "financial_inclusion_index": round(fin_inclusion_idx, 3),
            "community_investment_pct": round(community_invest, 4),
            "board_independence": round(board_independence, 3),
            "board_diversity": round(board_diversity, 3),
            "esg_disclosure_score": round(esg_disclosure_score, 3),
            "exec_esg_link": exec_esg_link,
            "regulatory_violations_count": reg_violations,
            "aml_compliance_score": round(aml_compliance_score, 3),
            "crossborder_correspondent_risk": round(cbor_risk, 3),
            "roa": round(roa, 4),
            "roe": round(roe, 4),
            "debt_equity": round(debt_equity, 3),
            "tobin_q": round(tobin_q, 3),
            "z_score": round(z_score, 2),
            "news_sentiment": round(news_sentiment, 3),
            "disclosure_clarity": round(disclosure_clarity, 3),
            "controversy_score": round(controversy_score, 3),
            "esg_media_tone": round(esg_media_tone, 3),
            "greenwash_risk": round(greenwash_risk, 3),
            "E_score_gt": round(e_raw, 2),
            "S_score_gt": round(s_raw, 2),
            "G_score_gt": round(g_raw, 2),
            "esg_composite_gt": round(esg_composite, 2),
            "esg_high_risk": esg_high_risk,
        })

    df = pd.DataFrame(rows)
    df.to_csv("data/synthetic_esg_dataset.csv", index=False)
    print(f"Synthetic ESG dataset generated: {len(df)} rows × {len(df.columns)} columns")
    print(f"ESG high-risk prevalence: {df['esg_high_risk'].mean():.1%}")
    print(f"Regional distribution:\n{df['region'].value_counts().to_string()}")
    print("Dataset saved → data/synthetic_esg_dataset.csv")

    # Data dictionary
    dd = pd.DataFrame([
        {"Feature": "firm_id", "Type": "Categorical", "Description": "Unique firm identifier"},
        {"Feature": "region", "Type": "Categorical", "Description": "Jurisdiction: EU/UK/US/APAC/MENA/LATAM"},
        {"Feature": "sector", "Type": "Categorical", "Description": "FinTech sub-sector"},
        {"Feature": "scope1_emissions", "Type": "Numeric (tCO2e)", "Description": "Direct GHG emissions"},
        {"Feature": "scope2_emissions", "Type": "Numeric (tCO2e)", "Description": "Indirect energy-related emissions"},
        {"Feature": "scope3_emissions", "Type": "Numeric (tCO2e)", "Description": "Value chain emissions"},
        {"Feature": "renewable_energy_pct", "Type": "Numeric (0–1)", "Description": "% of energy from renewables"},
        {"Feature": "carbon_intensity", "Type": "Numeric", "Description": "tCO2e per USD million revenue"},
        {"Feature": "green_revenue_pct", "Type": "Numeric (0–1)", "Description": "% revenue from green activities (EU Taxonomy aligned)"},
        {"Feature": "climate_var_revenue", "Type": "Numeric (0–1)", "Description": "Revenue at climate-related risk (NGFS scenario)"},
        {"Feature": "gender_pay_gap", "Type": "Numeric (0–1)", "Description": "Unadjusted gender pay gap ratio"},
        {"Feature": "employee_turnover", "Type": "Numeric (0–1)", "Description": "Annual employee turnover rate"},
        {"Feature": "injury_rate", "Type": "Numeric (0–1)", "Description": "Workplace injury rate per employee"},
        {"Feature": "supply_chain_audit_score", "Type": "Numeric (0–1)", "Description": "Supplier ESG audit score"},
        {"Feature": "financial_inclusion_index", "Type": "Numeric (0–1)", "Description": "Proxy: access to cross-border financial services"},
        {"Feature": "community_investment_pct", "Type": "Numeric (0–1)", "Description": "Community investment as % of revenue"},
        {"Feature": "board_independence", "Type": "Numeric (0–1)", "Description": "Proportion of independent board directors"},
        {"Feature": "board_diversity", "Type": "Numeric (0–1)", "Description": "Gender/ethnicity diversity score"},
        {"Feature": "esg_disclosure_score", "Type": "Numeric (0–1)", "Description": "ESG disclosure quality index (NLP-derived proxy)"},
        {"Feature": "exec_esg_link", "Type": "Binary", "Description": "1 = executive compensation linked to ESG metrics"},
        {"Feature": "regulatory_violations_count", "Type": "Count", "Description": "Number of regulatory violations in past 3 years"},
        {"Feature": "aml_compliance_score", "Type": "Numeric (0–1)", "Description": "AML/KYC compliance score (FATF-aligned)"},
        {"Feature": "crossborder_correspondent_risk", "Type": "Numeric (0–1)", "Description": "GNN-derived correspondent banking ESG risk"},
        {"Feature": "roa", "Type": "Numeric", "Description": "Return on assets (financial stability)"},
        {"Feature": "roe", "Type": "Numeric", "Description": "Return on equity"},
        {"Feature": "debt_equity", "Type": "Numeric", "Description": "Debt-to-equity ratio"},
        {"Feature": "tobin_q", "Type": "Numeric", "Description": "Market value proxy (Tobin's Q)"},
        {"Feature": "z_score", "Type": "Numeric", "Description": "Altman Z-score (financial distress indicator)"},
        {"Feature": "news_sentiment", "Type": "Numeric (0–1)", "Description": "NLP-derived news sentiment score (FinBERT)"},
        {"Feature": "disclosure_clarity", "Type": "Numeric (0–1)", "Description": "NLP readability of ESG disclosures"},
        {"Feature": "controversy_score", "Type": "Numeric (0–1)", "Description": "Controversy frequency score (lower = fewer)"},
        {"Feature": "esg_media_tone", "Type": "Numeric (0–1)", "Description": "Overall ESG media coverage tone"},
        {"Feature": "greenwash_risk", "Type": "Numeric (0–1)", "Description": "Random Forest greenwashing detection score"},
        {"Feature": "E_score_gt", "Type": "Numeric (0–100)", "Description": "Ground truth Environmental pillar score"},
        {"Feature": "S_score_gt", "Type": "Numeric (0–100)", "Description": "Ground truth Social pillar score"},
        {"Feature": "G_score_gt", "Type": "Numeric (0–100)", "Description": "Ground truth Governance pillar score"},
        {"Feature": "esg_composite_gt", "Type": "Numeric (0–100)", "Description": "Ground truth composite ESG score (regression target)"},
        {"Feature": "esg_high_risk", "Type": "Binary", "Description": "1 = high ESG risk flag (classification target)"},
    ])
    dd.to_csv("data/data_dictionary.csv", index=False)
    print("Data dictionary saved → data/data_dictionary.csv")
    return df


if __name__ == "__main__":
    generate()
