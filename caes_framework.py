"""
=============================================================================
CAES — Composite AI-ESG Scoring Framework for Cross-Border FinTech
=============================================================================
Paper:   AI-Powered ESG Risk Assessment & Sustainable Finance Scoring
         for Cross-Border FinTech (Saha, 2025)

Author:  Sazib Kumar Saha, FCA
         Fellow, Institute of Chartered Accountants of Bangladesh (ICAB)
         Independent Researcher | Former Senior Professional, KPMG Bangladesh
         BBA & MBA (Accounting & Information Systems), University of Dhaka

Contact: sazibsaha@gmail.com
ORCID:   https://orcid.org/0009-0009-9896-8506
GitHub:  https://github.com/SazibKumarSaha/caes-esg-fintech
SSRN:    https://ssrn.com/abstract=[assigned upon submission]

License: MIT  |  Version: 1.0.0  |  April 2025
Status:  SSRN Preprint / Working Paper — Not Peer Reviewed

Citation:
  Saha, S. K. (2025). AI-powered ESG risk assessment & sustainable finance
  scoring for cross-border FinTech. SSRN Working Paper.
  ORCID: 0009-0009-9896-8506
=============================================================================
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import (accuracy_score, precision_score, f1_score,
                             roc_auc_score, classification_report)
from sklearn.impute import KNNImputer
import xgboost as xgb
import shap
import warnings
warnings.filterwarnings("ignore")

__author__  = "Sazib Kumar Saha, FCA"
__email__   = "sazibsaha@gmail.com"
__orcid__   = "0009-0009-9896-8506"
__version__ = "1.0.0"
__license__ = "MIT"

# ─── Jurisdiction regulatory weight profiles (Table 5, Saha 2025) ─────────────
JURISDICTION_WEIGHTS = {
    "EU":    {"E": {"carbon_emissions":0.30,"climate_transition":0.20,"green_revenue":0.10},
              "S": {"labour_supply":0.25,"financial_inclusion":0.15},
              "G": {"gov_transparency":0.30,"regtech_compliance":0.25,"xborder_harmonisation":0.15},
              "pillar_weights": {"E":0.32,"S":0.33,"G":0.35},
              "frameworks":["EU Taxonomy","SFDR","CSRD","DORA","EU AI Act"]},
    "UK":    {"E": {"carbon_emissions":0.28,"climate_transition":0.22,"green_revenue":0.10},
              "S": {"labour_supply":0.23,"financial_inclusion":0.17},
              "G": {"gov_transparency":0.32,"regtech_compliance":0.23,"xborder_harmonisation":0.15},
              "pillar_weights": {"E":0.30,"S":0.32,"G":0.38},
              "frameworks":["UK SDR","TCFD (mandatory)","FCA Consumer Duty"]},
    "US":    {"E": {"carbon_emissions":0.32,"climate_transition":0.18,"green_revenue":0.10},
              "S": {"labour_supply":0.27,"financial_inclusion":0.13},
              "G": {"gov_transparency":0.28,"regtech_compliance":0.27,"xborder_harmonisation":0.15},
              "pillar_weights": {"E":0.33,"S":0.34,"G":0.33},
              "frameworks":["SEC Climate Rule 2024","FASB","EO on AI 2025"]},
    "APAC":  {"E": {"carbon_emissions":0.30,"climate_transition":0.20,"green_revenue":0.10},
              "S": {"labour_supply":0.28,"financial_inclusion":0.12},
              "G": {"gov_transparency":0.30,"regtech_compliance":0.22,"xborder_harmonisation":0.18},
              "pillar_weights": {"E":0.32,"S":0.33,"G":0.35},
              "frameworks":["MAS Green Taxonomy","HKMA Climate Risk","SGX Mandatory Reporting"]},
    "MENA":  {"E": {"carbon_emissions":0.28,"climate_transition":0.22,"green_revenue":0.10},
              "S": {"labour_supply":0.22,"financial_inclusion":0.18},
              "G": {"gov_transparency":0.30,"regtech_compliance":0.28,"xborder_harmonisation":0.12},
              "pillar_weights": {"E":0.30,"S":0.33,"G":0.37},
              "frameworks":["SAMA RegTech Sandbox","UAE SCA ESG","Vision 2030 FSDP"]},
    "LATAM": {"E": {"carbon_emissions":0.30,"climate_transition":0.20,"green_revenue":0.10},
              "S": {"labour_supply":0.30,"financial_inclusion":0.10},
              "G": {"gov_transparency":0.28,"regtech_compliance":0.24,"xborder_harmonisation":0.18},
              "pillar_weights": {"E":0.31,"S":0.37,"G":0.32},
              "frameworks":["BCB Open Finance","CNBV ESG Guidelines"]},
}

BENCHMARK_WEIGHTS = {
    "MSCI":           {"E":0.33,"S":0.33,"G":0.34},
    "Refinitiv_LSEG": {"E":0.34,"S":0.35,"G":0.31},
    "Bloomberg":      {"E":0.30,"S":0.37,"G":0.33},
    "Sustainalytics": {"E":0.38,"S":0.31,"G":0.31},
    "SP_Global_DJSI": {"E":0.36,"S":0.29,"G":0.35},
}


class CAESDataIngestion:
    """Layer 1: Data ingestion and quality scoring. (Saha 2025, Section 5.3)"""
    def __init__(self, missing_threshold=0.30):
        self.missing_threshold = missing_threshold
        self.imputer = KNNImputer(n_neighbors=5)
        self.quality_scores_ = None

    def compute_quality_score(self, df):
        completeness = df.notna().mean(axis=1)
        z_scores = df.select_dtypes(include=np.number).apply(
            lambda col: (col-col.mean()).abs()/(col.std()+1e-9))
        outlier_penalty = (z_scores>4).sum(axis=1)/max(len(z_scores.columns),1)
        quality = (completeness - 0.2*outlier_penalty).clip(0,1)
        self.quality_scores_ = quality
        return quality

    def impute(self, df):
        num_cols = df.select_dtypes(include=np.number).columns.tolist()
        df_copy = df.copy()
        df_copy[num_cols] = self.imputer.fit_transform(df_copy[num_cols])
        return df_copy

    def filter_low_quality(self, df):
        return df[df.isna().mean(axis=1) <= self.missing_threshold].copy()


class CAESFeatureEngineer:
    """Layer 2: Feature engineering. (Saha 2025, Section 5.3)"""
    def __init__(self):
        self.scaler = MinMaxScaler()

    def engineer(self, df):
        df = df.copy()
        if all(c in df for c in ["scope1_emissions","scope2_emissions","scope3_emissions"]):
            df["total_ghg_weighted"] = (
                df["scope1_emissions"] + df["scope2_emissions"]*0.5 + df["scope3_emissions"]*0.3)
        if all(c in df for c in ["roa","z_score"]):
            df["financial_stability"] = df["roa"].clip(0,1)*0.4 + (df["z_score"].clip(0,10)/10)*0.6
        if all(c in df for c in ["board_independence","board_diversity","esg_disclosure_score"]):
            df["gov_composite"] = (df["board_independence"]*0.35 +
                                   df["board_diversity"]*0.30 + df["esg_disclosure_score"]*0.35)
        return df

    def scale(self, df, cols):
        df = df.copy(); df[cols] = self.scaler.fit_transform(df[cols]); return df


class CAESModelEnsemble:
    """
    Layer 3: XGBoost + Ridge stacked ensemble.  (Saha 2025, Section 5.3)
    AUC 0.977 benchmark from Wang et al. (2025); R²=0.922 from Preprints.org (2025).
    """
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.xgb_reg = xgb.XGBRegressor(
            n_estimators=300,max_depth=6,learning_rate=0.05,
            subsample=0.8,colsample_bytree=0.8,
            random_state=random_state,n_jobs=-1,eval_metric="rmse")
        self.meta_learner = Ridge(alpha=1.0)
        self.xgb_clf = xgb.XGBClassifier(
            n_estimators=300,max_depth=6,learning_rate=0.05,
            scale_pos_weight=3,random_state=random_state,n_jobs=-1,eval_metric="logloss")
        self.explainer = None
        self.is_fitted = False

    def fit_regression(self, X, y):
        self.xgb_reg.fit(X, y)
        self.meta_learner.fit(self.xgb_reg.predict(X).reshape(-1,1), y)
        self.is_fitted = True; return self

    def predict_regression(self, X):
        if not self.is_fitted: raise RuntimeError("Fit first.")
        return np.clip(self.meta_learner.predict(self.xgb_reg.predict(X).reshape(-1,1)),0,100)

    def fit_classifier(self, X, y):
        self.xgb_clf.fit(X, y)
        self.explainer = shap.TreeExplainer(self.xgb_clf); return self

    def predict_risk(self, X):
        prob = self.xgb_clf.predict_proba(X)[:,1]
        return prob, (prob>=0.5).astype(int)

    def shap_values(self, X):
        """Layer 4: SHAP explainability — EU AI Act Article 13 compliant."""
        if self.explainer is None: raise RuntimeError("Fit classifier first.")
        return self.explainer.shap_values(X)

    def evaluate_classifier(self, X_test, y_test):
        y_pred = self.xgb_clf.predict(X_test)
        y_prob = self.xgb_clf.predict_proba(X_test)[:,1]
        return {"accuracy": round(accuracy_score(y_test,y_pred)*100,2),
                "precision":round(precision_score(y_test,y_pred,zero_division=0)*100,2),
                "f1_score": round(f1_score(y_test,y_pred,zero_division=0)*100,2),
                "auc_roc":  round(roc_auc_score(y_test,y_prob),3),
                "report":   classification_report(y_test,y_pred)}


class CAESJurisdictionCalibrator:
    """
    Layer 5: Jurisdiction calibration.  (Saha 2025, Table 5 & Section 5.2)
    Supports: EU, UK, US, APAC, MENA, LATAM
    """
    def __init__(self, jurisdiction="EU"):
        if jurisdiction not in JURISDICTION_WEIGHTS:
            raise ValueError(f"Unknown jurisdiction. Choose: {list(JURISDICTION_WEIGHTS.keys())}")
        self.jurisdiction = jurisdiction
        self.config = JURISDICTION_WEIGHTS[jurisdiction]

    def compute_pillar_score(self, e_subscores, s_subscores, g_subscores):
        e = sum(e_subscores.get(k,0)*v for k,v in self.config["E"].items())
        s = sum(s_subscores.get(k,0)*v for k,v in self.config["S"].items())
        g = sum(g_subscores.get(k,0)*v for k,v in self.config["G"].items())
        pw = self.config["pillar_weights"]
        composite = e*pw["E"] + s*pw["S"] + g*pw["G"]
        return {"E_score":round(e,2),"S_score":round(s,2),"G_score":round(g,2),
                "CAES_composite":round(composite,2),"jurisdiction":self.jurisdiction,
                "frameworks_applied":self.config["frameworks"]}

    def benchmark_gap(self, caes_e, caes_s, caes_g):
        """Layer 6: Compare CAES vs all benchmark agencies (Table 2, Saha 2025)."""
        pw = self.config["pillar_weights"]
        caes_c = caes_e*pw["E"] + caes_s*pw["S"] + caes_g*pw["G"]
        rows = []
        for agency, bw in BENCHMARK_WEIGHTS.items():
            ag_c = caes_e*bw["E"] + caes_s*bw["S"] + caes_g*bw["G"]
            rows.append({"Agency":agency,"Agency_Composite":round(ag_c,2),
                         "CAES_Composite":round(caes_c,2),
                         "Delta":round(caes_c-ag_c,2),
                         "Interpretation":("More conservative" if caes_c<ag_c
                                           else "More generous" if caes_c>ag_c else "Aligned")})
        return pd.DataFrame(rows)


class CAESPipeline:
    """
    End-to-end CAES pipeline — all six processing layers.

    Author: Sazib Kumar Saha, FCA  |  sazibsaha@gmail.com
    ORCID:  0009-0009-9896-8506
    Paper:  Saha (2025) — SSRN Working Paper

    Usage:
    ------
    >>> pipeline = CAESPipeline(jurisdiction="EU")
    >>> pipeline.fit(df_train, y_esg, y_risk)
    >>> results = pipeline.score(df_test)
    >>> shap_vals = pipeline.explain(df_test)
    >>> metrics  = pipeline.evaluate(df_test, y_risk_test)
    """
    def __init__(self, jurisdiction="EU", random_state=42):
        self.jurisdiction = jurisdiction
        self.ingestion  = CAESDataIngestion()
        self.engineer   = CAESFeatureEngineer()
        self.ensemble   = CAESModelEnsemble(random_state=random_state)
        self.calibrator = CAESJurisdictionCalibrator(jurisdiction=jurisdiction)

    def preprocess(self, df):
        df = self.ingestion.filter_low_quality(df)
        df = self.ingestion.impute(df)
        df = self.engineer.engineer(df)
        num_cols = df.select_dtypes(include=np.number).columns.tolist()
        df = self.engineer.scale(df, num_cols)
        return df[num_cols].values, df

    def fit(self, df_train, y_esg, y_risk):
        X, _ = self.preprocess(df_train)
        self.ensemble.fit_regression(X, y_esg)
        self.ensemble.fit_classifier(X, y_risk)
        return self

    def score(self, df_test):
        X, df_clean = self.preprocess(df_test)
        esg_scores = self.ensemble.predict_regression(X)
        risk_probs, risk_flags = self.ensemble.predict_risk(X)
        return pd.DataFrame({"CAES_ESG_Score":esg_scores.round(1),
                             "Risk_Probability":risk_probs.round(3),
                             "High_ESG_Risk":risk_flags,
                             "Jurisdiction":self.jurisdiction}, index=df_clean.index)

    def explain(self, df):
        X, _ = self.preprocess(df)
        return self.ensemble.shap_values(X)

    def evaluate(self, df_test, y_risk_test):
        X, _ = self.preprocess(df_test)
        return self.ensemble.evaluate_classifier(X, y_risk_test)
