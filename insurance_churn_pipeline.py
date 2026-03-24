"""
╔══════════════════════════════════════════════════════════════════════════════════╗
║        INSURANCE CHURN PREDICTION — PIPELINE MULTI-AGENTS COMPLET             ║
║        Marché Marocain | Classification Binaire | Prêt à Exécuter              ║
╠══════════════════════════════════════════════════════════════════════════════════╣
║  Basé sur : rapport_churn_assurance.md                                         ║
║  Architecture : 7 Sous-Agents Spécialisés + Orchestrateur Central              ║
║                                                                                  ║
║  Agent 1 — DataGeneratorAgent    : Dataset simulé (marché marocain)            ║
║  Agent 2 — EDAAgent              : Exploration & audit qualité                  ║
║  Agent 3 — PreprocessingAgent    : Encodage, SMOTE, Feature Engineering         ║
║  Agent 4 — ModelingAgent         : Entraînement 4 modèles comparés              ║
║  Agent 5 — EvaluationAgent       : Métriques métier, courbes ROC/PR             ║
║  Agent 6 — InterpretabilityAgent : SHAP values, feature importance              ║
║  Agent 7 — BusinessAgent         : Segmentation LTV × Churn, recommandations   ║
║                                                                                  ║
║  Installation : pip install pandas numpy matplotlib seaborn scikit-learn        ║
║                 xgboost lightgbm imbalanced-learn shap                          ║
╚══════════════════════════════════════════════════════════════════════════════════╝
"""

# ═══════════════════════════════════════════════════════════════════════════════
#  SECTION 0 — IMPORTS & CONFIGURATION GLOBALE
# ═══════════════════════════════════════════════════════════════════════════════

import warnings
warnings.filterwarnings("ignore")

import os
import sys
import json
import time
import traceback
from pathlib import Path
from datetime import datetime

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import seaborn as sns

# Scikit-learn — prétraitement
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler, RobustScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Scikit-learn — modèles
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

# Scikit-learn — métriques
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, auc,
    confusion_matrix, classification_report,
    precision_recall_curve, average_precision_score,
    ConfusionMatrixDisplay
)

# Imbalanced-learn (SMOTE)
try:
    from imblearn.over_sampling import SMOTE
    from imblearn.under_sampling import RandomUnderSampler
    from imblearn.pipeline import Pipeline as ImbPipeline
    IMBLEARN_OK = True
except ImportError:
    IMBLEARN_OK = False
    print("⚠  imbalanced-learn manquant — SMOTE sera simulé par class_weight='balanced'")

# XGBoost
try:
    import xgboost as xgb
    XGB_OK = True
except ImportError:
    XGB_OK = False
    print("⚠  XGBoost manquant — remplacement par GradientBoostingClassifier sklearn")

# LightGBM
try:
    import lightgbm as lgb
    LGB_OK = True
except ImportError:
    LGB_OK = False

# SHAP
try:
    import shap
    SHAP_OK = True
except ImportError:
    SHAP_OK = False
    print("⚠  SHAP manquant — interprétabilité via feature_importances_ uniquement")

# ── Configuration ────────────────────────────────────────────────────────────
RANDOM_STATE   = 42
N_SAMPLES      = 5_000      # taille du dataset simulé
TEST_SIZE      = 0.20       # 80/20 split
CV_FOLDS       = 5          # cross-validation
CHURN_RATE     = 0.22       # ~22% churn (réaliste marché marocain)

OUTPUT_DIR = Path("churn_outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

np.random.seed(RANDOM_STATE)

# Palette couleurs
C = {
    "navy":    "#1A3C5E",
    "red":     "#E8543A",
    "green":   "#2ECC71",
    "orange":  "#F39C12",
    "purple":  "#8E44AD",
    "teal":    "#16A085",
    "grey":    "#95A5A6",
    "bg":      "#F8F9FA",
}

plt.rcParams.update({
    "figure.facecolor":  "white",
    "axes.facecolor":    C["bg"],
    "axes.grid":         True,
    "grid.alpha":        0.35,
    "grid.linestyle":    "--",
    "font.size":         10,
    "axes.titlesize":    12,
    "axes.labelsize":    10,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "legend.framealpha": 0.85,
})

DIVIDER = "─" * 70


# ═══════════════════════════════════════════════════════════════════════════════
#  AGENT 1 — DataGeneratorAgent
#  Génère un dataset synthétique réaliste simulant le marché assurance marocain
#  (RMA Watanya, Wafa Assurance, Saham, AXA Maroc, Atlanta)
# ═══════════════════════════════════════════════════════════════════════════════

class DataGeneratorAgent:
    """
    Simule 5 000 contrats d'assurance avec des caractéristiques typiques
    du marché marocain : assurance auto, habitation, vie et santé.

    Variables générées :
      Démographie    : age, ville, situation_familiale
      Contrat        : type_contrat, anciennete_annees, freq_paiement
      Financier      : prime_annuelle, prime_precedente, montant_sinistres
      Comportement   : nb_sinistres, nb_reclamations, nb_contacts_service
      Satisfaction   : score_satisfaction (1-10), hausse_prime_pct
      Cible          : churn (0/1)
    """

    def __init__(self, n: int = N_SAMPLES):
        self.n = n
        self.name = "DataGeneratorAgent"

    def _banner(self):
        print(f"\n{'═'*70}")
        print(f"  🤖  {self.name}  |  Génération du dataset simulé")
        print(f"{'═'*70}")

    def generate(self) -> pd.DataFrame:
        self._banner()
        n = self.n
        rng = np.random.default_rng(RANDOM_STATE)

        # ── Démographie ──────────────────────────────────────────────────────
        ages = rng.integers(20, 72, n)

        villes = rng.choice(
            ["Casablanca", "Rabat", "Marrakech", "Fès", "Tanger",
             "Agadir", "Meknès", "Oujda", "El Jadida", "Kenitra"],
            n, p=[0.28, 0.17, 0.12, 0.09, 0.08,
                  0.07, 0.07, 0.05, 0.04, 0.03]
        )

        situation_familiale = rng.choice(
            ["Célibataire", "Marié(e)", "Divorcé(e)", "Veuf/Veuve"],
            n, p=[0.35, 0.50, 0.10, 0.05]
        )

        # ── Type de contrat ──────────────────────────────────────────────────
        type_contrat = rng.choice(
            ["Auto", "Habitation", "Vie", "Santé", "Multi-risque"],
            n, p=[0.40, 0.25, 0.15, 0.12, 0.08]
        )

        # ── Ancienneté (clients récents = plus susceptibles de churn) ────────
        anciennete = rng.exponential(scale=4.5, size=n).clip(0.5, 25).round(1)

        # ── Fréquence de paiement ────────────────────────────────────────────
        freq_paiement = rng.choice(
            ["Mensuel", "Trimestriel", "Semestriel", "Annuel"],
            n, p=[0.45, 0.20, 0.15, 0.20]
        )

        # ── Prime annuelle (en MAD) ──────────────────────────────────────────
        base_prime = {
            "Auto":         rng.normal(4200, 900, n),
            "Habitation":   rng.normal(2800, 600, n),
            "Vie":          rng.normal(6500, 1500, n),
            "Santé":        rng.normal(5200, 1200, n),
            "Multi-risque": rng.normal(7000, 1800, n),
        }
        prime_annuelle = np.array([
            max(800, base_prime[t][i]) for i, t in enumerate(type_contrat)
        ])

        # ── Hausse prime N vs N-1 (déclencheur majeur de churn) ─────────────
        hausse_prime_pct = rng.normal(4.5, 8.0, n)          # moyenne +4.5%
        hausse_prime_pct = np.clip(hausse_prime_pct, -15, 35)
        prime_precedente = prime_annuelle / (1 + hausse_prime_pct / 100)

        # ── Sinistres ────────────────────────────────────────────────────────
        nb_sinistres = rng.poisson(lam=0.8, size=n)
        montant_sinistres = (
            nb_sinistres * rng.exponential(scale=3500, size=n)
        ).round(0)

        # ── Interactions service client ──────────────────────────────────────
        nb_reclamations  = rng.poisson(lam=0.5, size=n)
        nb_contacts_serv = rng.poisson(lam=1.8, size=n)

        # ── Satisfaction ──────────────────────────────────────────────────────
        # Liée négativement à la hausse de prime et aux réclamations non résolues
        score_raw = (
            8.0
            - 0.12 * hausse_prime_pct
            - 0.40 * nb_reclamations
            + 0.05 * anciennete
            + rng.normal(0, 0.8, n)
        )
        score_satisfaction = np.clip(score_raw, 1, 10).round(1)

        # ── Données manquantes simulées (~5%) ─────────────────────────────────
        # Convertir en float avant d'assigner NaN
        score_satisfaction  = score_satisfaction.astype(float)
        hausse_prime_pct    = hausse_prime_pct.astype(float)
        nb_reclamations_f   = nb_reclamations.astype(float)

        for arr in [score_satisfaction, nb_reclamations_f, hausse_prime_pct]:
            idx_nan = rng.choice(n, size=int(n * 0.05), replace=False)
            arr[idx_nan] = np.nan
        nb_reclamations = nb_reclamations_f

        # ── Variable cible : CHURN ───────────────────────────────────────────
        # Logit basé sur les facteurs métier identifiés dans le rapport
        score_satisfaction_filled = np.where(
            np.isnan(score_satisfaction), 6.0, score_satisfaction
        )
        hausse_filled = np.where(
            np.isnan(hausse_prime_pct), 4.5, hausse_prime_pct
        )
        recl_filled = np.where(
            np.isnan(nb_reclamations.astype(float)), 0.5, nb_reclamations
        )

        logit = (
            -3.2
            + 0.025 * hausse_filled          # hausse prime → churn ↑
            - 0.15  * anciennete             # ancienneté → churn ↓
            - 0.28  * score_satisfaction_filled  # satisfaction → churn ↓
            + 0.35  * recl_filled            # réclamations → churn ↑
            - 0.008 * (ages - 45)            # âge relatif
            + 0.18  * (freq_paiement == "Mensuel")  # mensuel = friction ↑
        )
        prob_churn = 1 / (1 + np.exp(-logit))
        churn = (rng.random(n) < prob_churn).astype(int)

        # ── Assemblage DataFrame ─────────────────────────────────────────────
        df = pd.DataFrame({
            "age":                ages,
            "ville":              villes,
            "situation_familiale": situation_familiale,
            "type_contrat":       type_contrat,
            "anciennete_annees":  anciennete,
            "freq_paiement":      freq_paiement,
            "prime_annuelle":     prime_annuelle.round(0),
            "prime_precedente":   prime_precedente.round(0),
            "hausse_prime_pct":   hausse_prime_pct.round(2),
            "nb_sinistres":       nb_sinistres,
            "montant_sinistres":  montant_sinistres,
            "nb_reclamations":    nb_reclamations.astype(float),
            "nb_contacts_service": nb_contacts_serv,
            "score_satisfaction": score_satisfaction,
            "churn":              churn,
        })

        taux = churn.mean() * 100
        print(f"  ✅  Dataset généré : {n:,} lignes × {df.shape[1]} colonnes")
        print(f"  📊  Taux de churn  : {taux:.1f}%  "
              f"({churn.sum():,} résiliations / {(1-churn).sum():,} fidèles)")
        print(f"  💾  Valeurs manquantes : {df.isnull().sum().sum()} cellules")

        return df


# ═══════════════════════════════════════════════════════════════════════════════
#  AGENT 2 — EDAAgent
#  Exploration & audit qualité — rapport section 2
# ═══════════════════════════════════════════════════════════════════════════════

class EDAAgent:
    """
    Effectue l'analyse exploratoire complète :
      - Audit qualité (types, NaN, outliers)
      - Distributions des variables numériques et catégorielles
      - Analyse bivariée vs churn
      - Matrice de corrélation
      - Distribution cible (déséquilibre des classes)
    """

    def __init__(self):
        self.name = "EDAAgent"

    def _banner(self):
        print(f"\n{'═'*70}")
        print(f"  🔍  {self.name}  |  Exploration & Analyse des Données")
        print(f"{'═'*70}")

    def run(self, df: pd.DataFrame) -> dict:
        self._banner()
        report = {}

        # ── 1. Audit qualité ─────────────────────────────────────────────────
        print("\n  [EDA 2.1] Audit qualité")
        print(f"  {DIVIDER}")
        print(f"  Dimensions      : {df.shape[0]:,} lignes × {df.shape[1]} colonnes")
        print(f"  Doublons        : {df.duplicated().sum()}")

        missing = df.isnull().sum()
        missing_pct = (missing / len(df) * 100).round(2)
        miss_df = pd.DataFrame({"manquants": missing, "pct_%": missing_pct})
        miss_df = miss_df[miss_df["manquants"] > 0]
        if not miss_df.empty:
            print(f"\n  Valeurs manquantes :")
            print(miss_df.to_string(index=True))
            print(f"\n  ➤ Stratégie : imputation par médiane (numériques), mode (catégorielles)")
        else:
            print("  ✅ Aucune valeur manquante")

        report["missing"] = miss_df
        report["shape"]   = df.shape

        # Types de variables
        num_cols = df.select_dtypes(include=["number"]).columns.tolist()
        cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
        num_cols = [c for c in num_cols if c != "churn"]
        report["num_cols"] = num_cols
        report["cat_cols"] = cat_cols

        print(f"\n  Variables numériques ({len(num_cols)}) : {num_cols}")
        print(f"  Variables catégorielles ({len(cat_cols)}) : {cat_cols}")

        # ── 2. Distribution cible ─────────────────────────────────────────────
        print("\n  [EDA 2.2] Distribution de la variable cible")
        vc = df["churn"].value_counts()
        vc_pct = df["churn"].value_counts(normalize=True) * 100
        print(f"  Classe 0 (Fidèle)  : {vc[0]:,}  ({vc_pct[0]:.1f}%)")
        print(f"  Classe 1 (Churner) : {vc[1]:,}  ({vc_pct[1]:.1f}%)")
        print(f"  ➤ Déséquilibre détecté → SMOTE sera appliqué sur le train set")
        report["churn_rate"] = vc_pct[1]

        # ── 3. Statistiques descriptives ──────────────────────────────────────
        print("\n  [EDA 2.3] Statistiques descriptives (numériques)")
        desc = df[num_cols].describe().round(2)
        print(desc.to_string())
        report["describe"] = desc

        # ── 4. Outliers (IQR) ─────────────────────────────────────────────────
        print("\n  [EDA 2.4] Détection d'outliers (méthode IQR)")
        for col in ["prime_annuelle", "montant_sinistres", "hausse_prime_pct"]:
            if col not in df.columns: continue
            q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
            iqr = q3 - q1
            n_out = ((df[col] < q1 - 1.5*iqr) | (df[col] > q3 + 1.5*iqr)).sum()
            print(f"  {col:<28} : {n_out:>5} outliers ({n_out/len(df)*100:.1f}%)")

        print("  ➤ Stratégie : RobustScaler (insensible aux outliers) pour modèles linéaires")

        # ── 5. Visualisations ─────────────────────────────────────────────────
        self._plot_eda(df, num_cols, cat_cols)

        print("\n  ✅  EDA terminé. Figures sauvegardées dans churn_outputs/")
        return report

    def _plot_eda(self, df, num_cols, cat_cols):
        """Génère 4 figures d'analyse EDA."""

        # Figure 1 : Distribution cible + distributions numériques clés
        fig, axes = plt.subplots(2, 4, figsize=(18, 9))
        fig.suptitle("EDA — Distributions des Variables", fontsize=14,
                     fontweight="bold", color=C["navy"], y=1.01)

        # Distribution cible
        ax = axes[0, 0]
        counts = df["churn"].value_counts()
        bars = ax.bar(["Fidèle (0)", "Churner (1)"], counts.values,
                      color=[C["teal"], C["red"]], edgecolor="white", linewidth=1.5)
        for bar, val in zip(bars, counts.values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20,
                    f"{val:,}\n({val/len(df)*100:.1f}%)",
                    ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.set_title("Distribution Cible (Churn)", fontweight="bold")
        ax.set_ylabel("Nombre de clients")

        # Distributions numériques
        key_num = ["age", "anciennete_annees", "prime_annuelle",
                   "hausse_prime_pct", "score_satisfaction",
                   "montant_sinistres", "nb_sinistres"]
        for i, col in enumerate(key_num[:7]):
            r, c = divmod(i + 1, 4)
            if r >= 2: break
            ax = axes[r, c]
            data0 = df[df["churn"] == 0][col].dropna()
            data1 = df[df["churn"] == 1][col].dropna()
            ax.hist(data0, bins=30, alpha=0.6, color=C["teal"],
                    label="Fidèle", density=True)
            ax.hist(data1, bins=30, alpha=0.6, color=C["red"],
                    label="Churner", density=True)
            ax.set_title(col.replace("_", " ").title(), fontweight="bold")
            ax.legend(fontsize=8)

        # Row 2
        for i, col in enumerate(key_num[3:7]):
            ax = axes[1, i]
            data0 = df[df["churn"] == 0][col].dropna()
            data1 = df[df["churn"] == 1][col].dropna()
            ax.hist(data0, bins=30, alpha=0.6, color=C["teal"],
                    label="Fidèle", density=True)
            ax.hist(data1, bins=30, alpha=0.6, color=C["red"],
                    label="Churner", density=True)
            ax.set_title(col.replace("_", " ").title(), fontweight="bold")
            ax.legend(fontsize=8)

        plt.tight_layout()
        fig.savefig(OUTPUT_DIR / "01_eda_distributions.png",
                    dpi=140, bbox_inches="tight")
        plt.close()

        # Figure 2 : Corrélation avec churn + heatmap
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        fig.suptitle("EDA — Corrélations", fontsize=13, fontweight="bold",
                     color=C["navy"])

        # Corrélations avec la cible
        ax = axes[0]
        corr_target = df[num_cols + ["churn"]].corr()["churn"].drop("churn").sort_values()
        colors_bar = [C["red"] if x > 0 else C["teal"] for x in corr_target]
        bars = ax.barh(corr_target.index, corr_target.values,
                       color=colors_bar, edgecolor="white")
        ax.axvline(0, color=C["dark"] if "dark" in C else "black",
                   linewidth=1, linestyle="--")
        ax.set_title("Corrélation des variables avec CHURN", fontweight="bold")
        ax.set_xlabel("Coefficient de corrélation (Pearson)")
        for bar, val in zip(bars, corr_target.values):
            ax.text(val + (0.003 if val > 0 else -0.003), bar.get_y() + bar.get_height()/2,
                    f"{val:.3f}", va="center",
                    ha="left" if val > 0 else "right", fontsize=8)

        # Heatmap
        ax = axes[1]
        corr_mat = df[num_cols + ["churn"]].corr().round(2)
        mask = np.triu(np.ones_like(corr_mat, dtype=bool))
        sns.heatmap(corr_mat, mask=mask, ax=ax,
                    cmap="RdYlBu_r", center=0, vmin=-1, vmax=1,
                    annot=True, fmt=".2f", annot_kws={"size": 7},
                    linewidths=0.5, cbar_kws={"shrink": 0.8})
        ax.set_title("Matrice de Corrélation", fontweight="bold")

        plt.tight_layout()
        fig.savefig(OUTPUT_DIR / "02_eda_correlations.png",
                    dpi=140, bbox_inches="tight")
        plt.close()

        # Figure 3 : Analyse bivariée catégorielles vs churn
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        fig.suptitle("EDA — Taux de Churn par Variable Catégorielle",
                     fontsize=13, fontweight="bold", color=C["navy"])

        for ax, col in zip(axes, ["type_contrat", "ville", "freq_paiement"]):
            churn_rate = df.groupby(col)["churn"].mean().sort_values(ascending=False)
            colors_cat = [C["red"] if v > df["churn"].mean() else C["teal"]
                          for v in churn_rate.values]
            bars = ax.bar(churn_rate.index, churn_rate.values * 100,
                          color=colors_cat, edgecolor="white", linewidth=1.2)
            ax.axhline(df["churn"].mean() * 100, color=C["orange"],
                       linewidth=2, linestyle="--", label=f"Moy. {df['churn'].mean()*100:.1f}%")
            for bar, val in zip(bars, churn_rate.values):
                ax.text(bar.get_x() + bar.get_width()/2,
                        bar.get_height() + 0.3,
                        f"{val*100:.1f}%",
                        ha="center", va="bottom", fontsize=8, fontweight="bold")
            ax.set_title(f"Churn par {col.replace('_', ' ').title()}", fontweight="bold")
            ax.set_ylabel("Taux de churn (%)")
            ax.legend(fontsize=9)
            plt.setp(ax.get_xticklabels(), rotation=35, ha="right", fontsize=8)

        plt.tight_layout()
        fig.savefig(OUTPUT_DIR / "03_eda_bivariate.png",
                    dpi=140, bbox_inches="tight")
        plt.close()

        # Figure 4 : Boxplots hausse prime & satisfaction vs churn
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        fig.suptitle("EDA — Boxplots Déclencheurs de Churn",
                     fontsize=13, fontweight="bold", color=C["navy"])

        for ax, col, label in zip(
            axes,
            ["hausse_prime_pct", "score_satisfaction", "anciennete_annees"],
            ["Hausse Prime (%)", "Score Satisfaction (1-10)", "Ancienneté (années)"]
        ):
            data_plot = [
                df[df["churn"] == 0][col].dropna(),
                df[df["churn"] == 1][col].dropna()
            ]
            bp = ax.boxplot(data_plot, patch_artist=True,
                            labels=["Fidèle", "Churner"],
                            medianprops=dict(color="white", linewidth=2))
            bp["boxes"][0].set_facecolor(C["teal"])
            bp["boxes"][1].set_facecolor(C["red"])
            ax.set_title(label, fontweight="bold")
            ax.set_ylabel(label)

        plt.tight_layout()
        fig.savefig(OUTPUT_DIR / "04_eda_boxplots.png",
                    dpi=140, bbox_inches="tight")
        plt.close()

        print("  📊  4 figures EDA générées :")
        print("       01_eda_distributions.png")
        print("       02_eda_correlations.png")
        print("       03_eda_bivariate.png")
        print("       04_eda_boxplots.png")


# ═══════════════════════════════════════════════════════════════════════════════
#  AGENT 3 — PreprocessingAgent
#  Encodage, imputation, Feature Engineering, SMOTE — rapport sections 3 & 4.1
# ═══════════════════════════════════════════════════════════════════════════════

class PreprocessingAgent:
    """
    Pipeline complet de prétraitement :
      1. Imputation médiane / mode
      2. Feature Engineering (rapport §3.2) :
         - ratio_sinistralite  = montant_sinistres / prime_annuelle
         - ltv_proxy           = anciennete * prime_annuelle
         - hausse_prime_pct    (déjà présent, renforcé par ingénierie)
         - flag_reclamation    = 1 si nb_reclamations > 0
         - prime_par_annee     = prime_annuelle / max(anciennete, 1)
      3. Encodage One-Hot des catégorielles
      4. Scaling RobustScaler (résistant aux outliers)
      5. SMOTE sur le jeu d'entraînement uniquement (anti data-leakage)
    """

    def __init__(self):
        self.name    = "PreprocessingAgent"
        self.le_dict = {}
        self.scaler  = None
        self.feature_names_out = None

    def _banner(self):
        print(f"\n{'═'*70}")
        print(f"  ⚙️   {self.name}  |  Prétraitement & Feature Engineering")
        print(f"{'═'*70}")

    def feature_engineering(self, df: pd.DataFrame) -> pd.DataFrame:
        """Crée les variables métier expertes (rapport §3.2)."""
        df = df.copy()

        # Ratio sinistralité (déclencheur de tarification)
        df["ratio_sinistralite"] = (
            df["montant_sinistres"] / df["prime_annuelle"].clip(lower=1)
        ).round(4)

        # Proxy LTV = ancienneté × prime annuelle
        df["ltv_proxy"] = (df["anciennete_annees"] * df["prime_annuelle"]).round(0)

        # Prime par année d'ancienneté
        df["prime_par_annee"] = (
            df["prime_annuelle"] / df["anciennete_annees"].clip(lower=0.5)
        ).round(0)

        # Flag réclamation(s) non résolue(s)
        df["flag_reclamation"] = (
            df["nb_reclamations"].fillna(0) > 0
        ).astype(int)

        # Catégorie d'âge
        df["cat_age"] = pd.cut(
            df["age"],
            bins=[17, 30, 45, 60, 100],
            labels=["Jeune", "Adulte", "Senior", "Aîné"]
        ).astype(str)

        # Ancienneté catégorisée
        df["cat_anciennete"] = pd.cut(
            df["anciennete_annees"],
            bins=[0, 1, 3, 7, 100],
            labels=["Nouveau(<1an)", "Court(1-3ans)",
                    "Moyen(3-7ans)", "Long(>7ans)"]
        ).astype(str)

        print(f"  ✅  Feature Engineering : +6 variables créées")
        print(f"       ratio_sinistralite | ltv_proxy | prime_par_annee")
        print(f"       flag_reclamation   | cat_age   | cat_anciennete")
        return df

    def run(self, df: pd.DataFrame, eda_report: dict):
        self._banner()

        # ── Feature Engineering ───────────────────────────────────────────────
        df_eng = self.feature_engineering(df)

        # ── Séparation X / y ──────────────────────────────────────────────────
        X = df_eng.drop(columns=["churn"])
        y = df_eng["churn"]

        # ── Train / Test split ────────────────────────────────────────────────
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE,
            random_state=RANDOM_STATE, stratify=y
        )
        print(f"\n  [Preprocessing 3.1] Split train/test stratifié")
        print(f"  Train : {X_train.shape[0]:,} échantillons  "
              f"| Churn train : {y_train.mean()*100:.1f}%")
        print(f"  Test  : {X_test.shape[0]:,} échantillons   "
              f"| Churn test  : {y_test.mean()*100:.1f}%")

        # ── Colonnes numériques & catégorielles (après FE) ───────────────────
        cat_cols_fe = X_train.select_dtypes(include=["object"]).columns.tolist()
        num_cols_fe = X_train.select_dtypes(include=["number"]).columns.tolist()

        print(f"\n  [Preprocessing 3.2] Colonnes après Feature Engineering")
        print(f"  Numériques ({len(num_cols_fe)}) : {num_cols_fe}")
        print(f"  Catégorielles ({len(cat_cols_fe)}) : {cat_cols_fe}")

        # ── Imputation ────────────────────────────────────────────────────────
        # (sur train, appliqué sur test)
        num_imputer = SimpleImputer(strategy="median")
        cat_imputer = SimpleImputer(strategy="most_frequent")

        X_train_num = num_imputer.fit_transform(X_train[num_cols_fe])
        X_test_num  = num_imputer.transform(X_test[num_cols_fe])

        X_train_cat_raw = cat_imputer.fit_transform(X_train[cat_cols_fe])
        X_test_cat_raw  = cat_imputer.transform(X_test[cat_cols_fe])

        # ── One-Hot Encoding ──────────────────────────────────────────────────
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        X_train_cat = ohe.fit_transform(X_train_cat_raw)
        X_test_cat  = ohe.transform(X_test_cat_raw)
        ohe_feature_names = ohe.get_feature_names_out(cat_cols_fe)

        # ── Scaling RobustScaler (résistant aux outliers) ──────────────────
        scaler = RobustScaler()
        X_train_num_sc = scaler.fit_transform(X_train_num)
        X_test_num_sc  = scaler.transform(X_test_num)
        self.scaler    = scaler

        # ── Assemblage final ──────────────────────────────────────────────────
        X_train_proc = np.hstack([X_train_num_sc, X_train_cat])
        X_test_proc  = np.hstack([X_test_num_sc,  X_test_cat])

        feature_names = list(num_cols_fe) + list(ohe_feature_names)
        self.feature_names_out = feature_names

        print(f"\n  [Preprocessing 3.3] Matrice finale")
        print(f"  Dimensions train : {X_train_proc.shape}")
        print(f"  Dimensions test  : {X_test_proc.shape}")
        print(f"  Features totales : {len(feature_names)}")

        # ── SMOTE (uniquement sur train) ─────────────────────────────────────
        print(f"\n  [Preprocessing 3.4] SMOTE — sur train uniquement (anti data-leakage)")
        if IMBLEARN_OK:
            smote = SMOTE(random_state=RANDOM_STATE, k_neighbors=5)
            X_train_res, y_train_res = smote.fit_resample(X_train_proc, y_train)
            print(f"  Avant SMOTE : {X_train_proc.shape[0]:,} échantillons "
                  f"| Churn : {y_train.mean()*100:.1f}%")
            print(f"  Après SMOTE : {X_train_res.shape[0]:,} échantillons "
                  f"| Churn : {y_train_res.mean()*100:.1f}%")
        else:
            X_train_res, y_train_res = X_train_proc, y_train
            print("  ⚠  SMOTE non disponible — class_weight='balanced' utilisé dans les modèles")

        # Visualisation SMOTE
        self._plot_smote(y_train, y_train_res if IMBLEARN_OK else y_train)

        print("\n  ✅  Prétraitement terminé")
        return {
            "X_train": X_train_res,
            "X_test":  X_test_proc,
            "y_train": y_train_res,
            "y_test":  y_test,
            "feature_names": feature_names,
            "X_train_orig":  X_train_proc,
            "y_train_orig":  y_train,
        }

    def _plot_smote(self, y_before, y_after):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        fig.suptitle("Rééchantillonnage SMOTE — Équilibrage des Classes",
                     fontsize=12, fontweight="bold", color=C["navy"])

        for ax, y, title in zip(
            axes, [y_before, y_after],
            ["Avant SMOTE (train)", "Après SMOTE (train)"]
        ):
            counts = pd.Series(y).value_counts().sort_index()
            labels = ["Fidèle (0)", "Churner (1)"]
            wedges, texts, autotexts = ax.pie(
                counts.values,
                labels=labels,
                autopct="%1.1f%%",
                colors=[C["teal"], C["red"]],
                startangle=90,
                wedgeprops=dict(edgecolor="white", linewidth=2)
            )
            for at in autotexts:
                at.set_fontsize(11)
                at.set_fontweight("bold")
            ax.set_title(title, fontweight="bold")

        plt.tight_layout()
        fig.savefig(OUTPUT_DIR / "05_smote_balance.png",
                    dpi=140, bbox_inches="tight")
        plt.close()
        print("  📊  05_smote_balance.png généré")


# ═══════════════════════════════════════════════════════════════════════════════
#  AGENT 4 — ModelingAgent
#  Entraînement et comparaison des 4 modèles — rapport section 4.2
# ═══════════════════════════════════════════════════════════════════════════════

class ModelingAgent:
    """
    Construit et compare 4 algorithmes (rapport §4.2) :
      1. Régression Logistique  — baseline linéaire interprétable
      2. Arbre de Décision      — règles explicites, visualisable
      3. Random Forest          — bagging, robuste aux outliers
      4. XGBoost / GradBoost    — état de l'art données tabulaires

    Justification théorique incluse pour chaque modèle.
    Cross-validation 5-fold sur le train set.
    """

    def __init__(self):
        self.name   = "ModelingAgent"
        self.models = {}
        self.cv_results = {}

    def _banner(self):
        print(f"\n{'═'*70}")
        print(f"  🏗️   {self.name}  |  Entraînement & Comparaison des Modèles")
        print(f"{'═'*70}")

    def _get_models(self):
        """Définit les 4 modèles avec hyperparamètres ajustés."""
        cw = "balanced" if not IMBLEARN_OK else None

        # Modèle 4 : XGBoost ou GradientBoosting
        if XGB_OK:
            model4 = xgb.XGBClassifier(
                n_estimators=300,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=4 if not IMBLEARN_OK else 1,
                use_label_encoder=False,
                eval_metric="logloss",
                random_state=RANDOM_STATE,
                verbosity=0
            )
            name4 = "XGBoost"
        else:
            model4 = GradientBoostingClassifier(
                n_estimators=200,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                random_state=RANDOM_STATE
            )
            name4 = "GradientBoosting"

        models = {
            "Régression Logistique": {
                "model": LogisticRegression(
                    C=0.5,
                    max_iter=1000,
                    class_weight=cw,
                    random_state=RANDOM_STATE,
                    solver="lbfgs"
                ),
                "theory": (
                    "Modèle linéaire estimant P(churn|X) via la fonction sigmoïde. "
                    "Baseline interprétable : les coefficients expriment directement "
                    "l'impact log-odds de chaque variable. Sensible à la mise à l'échelle "
                    "(RobustScaler appliqué). Régularisation L2 (C=0.5) pour éviter l'overfitting."
                )
            },
            "Arbre de Décision": {
                "model": DecisionTreeClassifier(
                    max_depth=8,
                    min_samples_split=30,
                    min_samples_leaf=15,
                    class_weight=cw,
                    random_state=RANDOM_STATE
                ),
                "theory": (
                    "Partitionnement récursif de l'espace des features par seuils (Gini). "
                    "Chaque nœud sélectionne la variable et le seuil minimisant l'impureté. "
                    "Très interprétable (règles lisibles), mais instable : un arbre seul "
                    "overfite facilement — d'où l'intérêt du Random Forest (agrégation)."
                )
            },
            "Random Forest": {
                "model": RandomForestClassifier(
                    n_estimators=300,
                    max_depth=12,
                    min_samples_leaf=10,
                    max_features="sqrt",
                    class_weight=cw,
                    n_jobs=-1,
                    random_state=RANDOM_STATE
                ),
                "theory": (
                    "Ensemble de B arbres (bagging) entraînés sur des sous-échantillons "
                    "bootstrap avec sous-sélection aléatoire de features à chaque nœud (√p). "
                    "La diversité des arbres réduit la variance (overfitting) tout en maintenant "
                    "le biais bas. Robuste aux outliers et aux features non-linéaires. "
                    "Prédiction finale = vote majoritaire des B arbres."
                )
            },
            name4: {
                "model": model4,
                "theory": (
                    "Boosting séquentiel : chaque arbre est construit pour corriger "
                    "les résidus (erreurs) du modèle précédent. Gradient Descent dans "
                    "l'espace des fonctions. Convergence vers un prédicteur très précis "
                    "sur données tabulaires. XGBoost ajoute régularisation L1/L2 et "
                    "optimisation en cache — état de l'art Kaggle tabular."
                )
            },
        }
        return models

    def run(self, data: dict) -> dict:
        self._banner()

        X_train = data["X_train"]
        y_train = data["y_train"]
        feature_names = data["feature_names"]

        models_def = self._get_models()
        results    = {}
        cv         = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True,
                                     random_state=RANDOM_STATE)

        for name, cfg in models_def.items():
            print(f"\n  {'─'*60}")
            print(f"  📌  Modèle : {name}")
            print(f"  {'─'*60}")
            print(f"  Théorie   : {cfg['theory'][:120]}...")

            t0    = time.time()
            model = cfg["model"]

            # Cross-Validation AUC (sur train SMOTE)
            cv_auc = cross_val_score(
                model, X_train, y_train,
                cv=cv, scoring="roc_auc", n_jobs=-1
            )
            cv_f1 = cross_val_score(
                model, X_train, y_train,
                cv=cv, scoring="f1", n_jobs=-1
            )

            # Entraînement final sur tout le train
            model.fit(X_train, y_train)
            elapsed = time.time() - t0

            print(f"  CV AUC    : {cv_auc.mean():.4f} ± {cv_auc.std():.4f}")
            print(f"  CV F1     : {cv_f1.mean():.4f} ± {cv_f1.std():.4f}")
            print(f"  Temps     : {elapsed:.1f}s")

            results[name] = {
                "model":     model,
                "cv_auc":    cv_auc,
                "cv_f1":     cv_f1,
                "elapsed":   elapsed,
            }
            self.models[name] = model

        # Visualisation comparaison CV
        self._plot_cv_comparison(results)

        print(f"\n  ✅  {len(results)} modèles entraînés avec succès")
        self.cv_results = results
        return results

    def _plot_cv_comparison(self, results):
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle("Cross-Validation 5-Fold — Comparaison des Modèles",
                     fontsize=13, fontweight="bold", color=C["navy"])

        model_names = list(results.keys())
        auc_means  = [results[n]["cv_auc"].mean() for n in model_names]
        auc_stds   = [results[n]["cv_auc"].std()  for n in model_names]
        f1_means   = [results[n]["cv_f1"].mean()  for n in model_names]
        f1_stds    = [results[n]["cv_f1"].std()   for n in model_names]

        colors_m = [C["navy"], C["orange"], C["teal"], C["red"]]

        for ax, means, stds, metric in zip(
            axes, [auc_means, f1_means], [auc_stds, f1_stds], ["AUC-ROC", "F1-Score"]
        ):
            bars = ax.barh(model_names, means, xerr=stds,
                           color=colors_m, edgecolor="white",
                           linewidth=1.5, capsize=5)
            for bar, val, std in zip(bars, means, stds):
                ax.text(val + std + 0.003,
                        bar.get_y() + bar.get_height()/2,
                        f"{val:.4f}", va="center", fontsize=9, fontweight="bold")
            ax.set_title(f"CV {metric} (mean ± std)", fontweight="bold")
            ax.set_xlabel(metric)
            ax.set_xlim(0, 1.05)

        plt.tight_layout()
        fig.savefig(OUTPUT_DIR / "06_cv_comparison.png",
                    dpi=140, bbox_inches="tight")
        plt.close()
        print("  📊  06_cv_comparison.png généré")


# ═══════════════════════════════════════════════════════════════════════════════
#  AGENT 5 — EvaluationAgent
#  Métriques métier, courbes ROC/PR, coût faux négatifs — rapport section 5
# ═══════════════════════════════════════════════════════════════════════════════

class EvaluationAgent:
    """
    Évalue les modèles sur le jeu de test avec les métriques adaptées
    au churn (rapport §5) :
      - Accuracy, Precision, Recall, F1
      - AUC-ROC  (discrimination globale)
      - AUC-PR   (pertinent sur classes déséquilibrées)
      - Matrice de confusion + analyse coût métier des FN
      - Courbes ROC et Precision-Recall superposées
      - Sélection du meilleur modèle
    """

    def __init__(self):
        self.name         = "EvaluationAgent"
        self.best_model   = None
        self.best_name    = None
        self.eval_results = {}

    def _banner(self):
        print(f"\n{'═'*70}")
        print(f"  📊  {self.name}  |  Évaluation & Analyse Métier")
        print(f"{'═'*70}")

    def run(self, modeling_results: dict, data: dict) -> dict:
        self._banner()

        X_test = data["X_test"]
        y_test = data["y_test"]

        # Coût métier (rapport §5 — faux négatif)
        PRIME_MOY   = 4500   # MAD
        COUT_RETENT = 800    # MAD — action de rétention
        # FN = client qui churn sans être détecté → perte = prime_moy
        # FP = client détecté comme churner mais fidèle → coût rétention inutile

        print(f"\n  [Evaluation 5.0] Hypothèses coût métier")
        print(f"  Prime annuelle moyenne   : {PRIME_MOY:,} MAD")
        print(f"  Coût action rétention    : {COUT_RETENT:,} MAD")
        print(f"  Coût Faux Négatif (FN)   : {PRIME_MOY:,} MAD (perte de prime)")
        print(f"  Coût Faux Positif (FP)   : {COUT_RETENT:,} MAD (budget gaspillé)")

        results = {}
        for name, cfg in modeling_results.items():
            model = cfg["model"]

            y_pred      = model.predict(X_test)
            y_proba     = model.predict_proba(X_test)[:, 1]

            acc   = accuracy_score(y_test, y_pred)
            prec  = precision_score(y_test, y_pred, zero_division=0)
            rec   = recall_score(y_test, y_pred, zero_division=0)
            f1    = f1_score(y_test, y_pred, zero_division=0)
            auc_r = roc_auc_score(y_test, y_proba)
            auc_p = average_precision_score(y_test, y_proba)

            cm      = confusion_matrix(y_test, y_pred)
            tn, fp, fn, tp = cm.ravel()

            # Coût métier
            cout_fn  = fn * PRIME_MOY
            cout_fp  = fp * COUT_RETENT
            cout_tot = cout_fn + cout_fp

            results[name] = {
                "model":    model,
                "y_pred":   y_pred,
                "y_proba":  y_proba,
                "accuracy": acc,
                "precision": prec,
                "recall":    rec,
                "f1":        f1,
                "auc_roc":  auc_r,
                "auc_pr":   auc_p,
                "cm":       cm,
                "tp": tp, "tn": tn, "fp": fp, "fn": fn,
                "cout_fn":  cout_fn,
                "cout_fp":  cout_fp,
                "cout_total": cout_tot,
            }

        # Tableau récapitulatif
        print(f"\n  [Evaluation 5.1] Tableau récapitulatif — jeu de TEST")
        print(f"  {'─'*80}")
        header = f"  {'Modèle':<26} {'Accuracy':>8} {'Precision':>9} {'Recall':>8} "
        header += f"{'F1':>8} {'AUC-ROC':>9} {'Coût(MAD)':>11}"
        print(header)
        print(f"  {'─'*80}")

        best_f1   = -1
        best_name = None
        for name, r in results.items():
            line  = f"  {name:<26} {r['accuracy']:>8.4f} {r['precision']:>9.4f} "
            line += f"{r['recall']:>8.4f} {r['f1']:>8.4f} {r['auc_roc']:>9.4f} "
            line += f"{r['cout_total']:>11,.0f}"
            if r["f1"] > best_f1:
                best_f1   = r["f1"]
                best_name = name
            print(line)

        print(f"  {'─'*80}")
        print(f"\n  🏆  Meilleur modèle (F1-Score) : {best_name}  (F1={best_f1:.4f})")

        # Analyse coût FN
        print(f"\n  [Evaluation 5.2] Analyse coût métier des Faux Négatifs")
        for name, r in results.items():
            print(f"  {name:<26} → FN={r['fn']:>4} | Coût FN={r['cout_fn']:>10,.0f} MAD "
                  f"| Coût FP={r['cout_fp']:>8,.0f} MAD "
                  f"| Total={r['cout_total']:>10,.0f} MAD")

        # Rapport classification du meilleur modèle
        print(f"\n  [Evaluation 5.3] Rapport de classification — {best_name}")
        print(classification_report(
            y_test,
            results[best_name]["y_pred"],
            target_names=["Fidèle (0)", "Churner (1)"]
        ))

        # Sauvegarder
        self.best_name  = best_name
        self.best_model = results[best_name]["model"]
        self.eval_results = results

        # Visualisations
        self._plot_roc_curves(results, y_test)
        self._plot_pr_curves(results, y_test)
        self._plot_confusion_matrices(results, y_test)
        self._plot_cost_analysis(results)

        return results

    def _plot_roc_curves(self, results, y_test):
        fig, ax = plt.subplots(figsize=(8, 6))
        colors_roc = [C["navy"], C["orange"], C["teal"], C["red"], C["purple"]]

        for (name, r), color in zip(results.items(), colors_roc):
            fpr, tpr, _ = roc_curve(y_test, r["y_proba"])
            ax.plot(fpr, tpr, color=color, linewidth=2,
                    label=f"{name} (AUC={r['auc_roc']:.4f})")

        ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5, label="Aléatoire")
        ax.fill_between([0, 1], [0, 1], alpha=0.05, color="grey")
        ax.set_title("Courbes ROC — Comparaison des Modèles",
                     fontsize=13, fontweight="bold", color=C["navy"])
        ax.set_xlabel("Taux de Faux Positifs (FPR)")
        ax.set_ylabel("Taux de Vrais Positifs (TPR = Recall)")
        ax.legend(loc="lower right", fontsize=9)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1.02])

        plt.tight_layout()
        fig.savefig(OUTPUT_DIR / "07_roc_curves.png", dpi=140, bbox_inches="tight")
        plt.close()
        print("  📊  07_roc_curves.png")

    def _plot_pr_curves(self, results, y_test):
        fig, ax = plt.subplots(figsize=(8, 6))
        colors_pr = [C["navy"], C["orange"], C["teal"], C["red"], C["purple"]]
        baseline  = y_test.mean()

        for (name, r), color in zip(results.items(), colors_pr):
            prec_c, rec_c, _ = precision_recall_curve(y_test, r["y_proba"])
            ax.plot(rec_c, prec_c, color=color, linewidth=2,
                    label=f"{name} (AP={r['auc_pr']:.4f})")

        ax.axhline(baseline, color="grey", linestyle="--", linewidth=1,
                   label=f"Baseline ({baseline:.3f})")
        ax.set_title("Courbes Precision-Recall — Comparaison",
                     fontsize=13, fontweight="bold", color=C["navy"])
        ax.set_xlabel("Recall (Sensibilité)")
        ax.set_ylabel("Precision")
        ax.legend(loc="upper right", fontsize=9)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1.02])

        plt.tight_layout()
        fig.savefig(OUTPUT_DIR / "08_pr_curves.png", dpi=140, bbox_inches="tight")
        plt.close()
        print("  📊  08_pr_curves.png")

    def _plot_confusion_matrices(self, results, y_test):
        n_models = len(results)
        fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 4))
        if n_models == 1:
            axes = [axes]
        fig.suptitle("Matrices de Confusion — Jeu de Test",
                     fontsize=13, fontweight="bold", color=C["navy"])

        for ax, (name, r) in zip(axes, results.items()):
            disp = ConfusionMatrixDisplay(
                confusion_matrix=r["cm"],
                display_labels=["Fidèle", "Churner"]
            )
            disp.plot(ax=ax, colorbar=False, cmap="Blues")
            ax.set_title(f"{name}\nF1={r['f1']:.3f} | AUC={r['auc_roc']:.3f}",
                         fontweight="bold", fontsize=10)
            # Annoter FN en rouge
            ax.texts[2].set_color(C["red"])  # FN = position [0,1]
            ax.texts[2].set_fontweight("bold")

        plt.tight_layout()
        fig.savefig(OUTPUT_DIR / "09_confusion_matrices.png",
                    dpi=140, bbox_inches="tight")
        plt.close()
        print("  📊  09_confusion_matrices.png")

    def _plot_cost_analysis(self, results):
        fig, ax = plt.subplots(figsize=(10, 5))
        fig.suptitle("Analyse Coût Métier — Impact des Faux Négatifs et Faux Positifs",
                     fontsize=12, fontweight="bold", color=C["navy"])

        names    = list(results.keys())
        cout_fn  = [r["cout_fn"]  for r in results.values()]
        cout_fp  = [r["cout_fp"]  for r in results.values()]
        x        = np.arange(len(names))
        w        = 0.35

        ax.bar(x - w/2, cout_fn, w, color=C["red"],    label="Coût FN (churn manqué)",
               edgecolor="white")
        ax.bar(x + w/2, cout_fp, w, color=C["orange"], label="Coût FP (rétention inutile)",
               edgecolor="white")

        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=15, ha="right")
        ax.set_ylabel("Coût total (MAD)")
        ax.set_title("Coût métier par modèle", fontweight="bold")
        ax.legend()
        ax.yaxis.set_major_formatter(
            plt.FuncFormatter(lambda x, _: f"{x:,.0f} MAD")
        )

        plt.tight_layout()
        fig.savefig(OUTPUT_DIR / "10_cost_analysis.png",
                    dpi=140, bbox_inches="tight")
        plt.close()
        print("  📊  10_cost_analysis.png")


# ═══════════════════════════════════════════════════════════════════════════════
#  AGENT 6 — InterpretabilityAgent
#  SHAP values, feature importance — rapport section 6
# ═══════════════════════════════════════════════════════════════════════════════

class InterpretabilityAgent:
    """
    Interprétabilité globale et locale du meilleur modèle (rapport §6) :
      - Feature Importance (Gini / permutation)
      - SHAP Summary Plot (beeswarm) — explicabilité globale
      - SHAP Waterfall Plot — explicabilité locale (client à risque)
      - SHAP Dependence Plot — relation variable → churn
    """

    def __init__(self):
        self.name = "InterpretabilityAgent"

    def _banner(self):
        print(f"\n{'═'*70}")
        print(f"  🔬  {self.name}  |  Interprétabilité & SHAP Values")
        print(f"{'═'*70}")

    def run(self, best_model, best_name: str, data: dict,
            eval_results: dict) -> None:
        self._banner()

        X_test        = data["X_test"]
        y_test        = data["y_test"]
        feature_names = data["feature_names"]

        # ── 1. Feature Importance (Gini pour tree-based) ──────────────────────
        print("\n  [Interpretability 6.1] Feature Importance")
        if hasattr(best_model, "feature_importances_"):
            importances = best_model.feature_importances_
            fi_df = pd.DataFrame({
                "feature":    feature_names,
                "importance": importances
            }).sort_values("importance", ascending=False)

            print(f"\n  Top 15 features ({best_name}) :")
            print(fi_df.head(15).to_string(index=False))
            self._plot_feature_importance(fi_df, best_name)
        else:
            # Régression logistique → coefficients
            coef = np.abs(best_model.coef_[0])
            fi_df = pd.DataFrame({
                "feature":    feature_names,
                "importance": coef
            }).sort_values("importance", ascending=False)
            print("  Coefficients |coef| Régression Logistique :")
            print(fi_df.head(15).to_string(index=False))
            self._plot_feature_importance(fi_df, best_name)

        # ── 2. SHAP Values ────────────────────────────────────────────────────
        if SHAP_OK:
            print("\n  [Interpretability 6.2] SHAP Values (explicabilité globale & locale)")
            X_sample = X_test[:500]  # sous-échantillon pour rapidité

            try:
                if hasattr(best_model, "feature_importances_"):
                    explainer  = shap.TreeExplainer(best_model)
                    shap_vals  = explainer.shap_values(X_sample)
                    # Pour classif binaire : shap_values peut être [class0, class1]
                    if isinstance(shap_vals, list):
                        shap_vals = shap_vals[1]
                else:
                    explainer = shap.LinearExplainer(
                        best_model, X_sample,
                        feature_names=feature_names
                    )
                    shap_vals = explainer.shap_values(X_sample)

                # SHAP Summary Plot (beeswarm)
                fig, ax = plt.subplots(figsize=(10, 7))
                shap.summary_plot(
                    shap_vals, X_sample,
                    feature_names=feature_names,
                    show=False, max_display=15,
                    plot_type="dot"
                )
                plt.title(f"SHAP Summary Plot — {best_name}\n"
                          "(Rouge = pousse vers churn, Bleu = protège du churn)",
                          fontsize=11, fontweight="bold", color=C["navy"])
                plt.tight_layout()
                plt.savefig(OUTPUT_DIR / "11_shap_summary.png",
                            dpi=140, bbox_inches="tight")
                plt.close()
                print("  📊  11_shap_summary.png")

                # SHAP Bar Plot (importance globale agrégée)
                fig, ax = plt.subplots(figsize=(10, 6))
                shap.summary_plot(
                    shap_vals, X_sample,
                    feature_names=feature_names,
                    show=False, max_display=15,
                    plot_type="bar"
                )
                plt.title(f"SHAP — Importance Globale des Features ({best_name})",
                          fontsize=11, fontweight="bold", color=C["navy"])
                plt.tight_layout()
                plt.savefig(OUTPUT_DIR / "12_shap_bar.png",
                            dpi=140, bbox_inches="tight")
                plt.close()
                print("  📊  12_shap_bar.png")

                # SHAP Waterfall — explication locale du client le plus à risque
                y_test_arr = np.array(y_test)
                y_proba    = eval_results[best_name]["y_proba"][:500]
                idx_risque = int(np.argmax(y_proba))

                print(f"\n  [Interpretability 6.3] Explicabilité locale")
                print(f"  Client à plus haut risque (index {idx_risque}) :")
                print(f"  Probabilité de churn : {y_proba[idx_risque]*100:.1f}%")
                print(f"  Valeur réelle        : {'Churner' if y_test_arr[idx_risque] == 1 else 'Fidèle'}")

                shap_exp = shap.Explanation(
                    values=shap_vals[idx_risque],
                    base_values=explainer.expected_value if not isinstance(
                        explainer.expected_value, list
                    ) else explainer.expected_value[1],
                    data=X_sample[idx_risque],
                    feature_names=feature_names
                )
                fig, ax = plt.subplots(figsize=(10, 6))
                shap.plots.waterfall(shap_exp, show=False, max_display=12)
                plt.title(f"SHAP Waterfall — Explication Locale (Client #{idx_risque})\n"
                          f"Proba churn = {y_proba[idx_risque]*100:.1f}%",
                          fontsize=11, fontweight="bold", color=C["navy"])
                plt.tight_layout()
                plt.savefig(OUTPUT_DIR / "13_shap_waterfall.png",
                            dpi=140, bbox_inches="tight")
                plt.close()
                print("  📊  13_shap_waterfall.png")

            except Exception as e:
                print(f"  ⚠  SHAP error : {e}")
                print("  ➤  Interprétabilité basique (feature_importances_) utilisée")
        else:
            print("  ⚠  SHAP non disponible — seule la feature importance est affichée")

        print("\n  ✅  Interprétabilité terminée")

    def _plot_feature_importance(self, fi_df: pd.DataFrame, model_name: str):
        top15 = fi_df.head(15)
        fig, ax = plt.subplots(figsize=(10, 6))

        colors_fi = [C["red"] if i < 5 else C["teal"] if i < 10 else C["grey"]
                     for i in range(len(top15))]
        bars = ax.barh(
            top15["feature"][::-1],
            top15["importance"][::-1],
            color=colors_fi[::-1], edgecolor="white", linewidth=1.2
        )
        ax.set_title(f"Top 15 Features — {model_name}",
                     fontsize=13, fontweight="bold", color=C["navy"])
        ax.set_xlabel("Importance (Gini / |coef|)")

        plt.tight_layout()
        fig.savefig(OUTPUT_DIR / "14_feature_importance.png",
                    dpi=140, bbox_inches="tight")
        plt.close()
        print("  📊  14_feature_importance.png")


# ═══════════════════════════════════════════════════════════════════════════════
#  AGENT 7 — BusinessAgent
#  Segmentation LTV × Churn, recommandations — rapport section 7
# ═══════════════════════════════════════════════════════════════════════════════

class BusinessAgent:
    """
    Traduit les probabilités de churn en actions concrètes (rapport §7) :
      - Segmentation 3 niveaux : Urgence / Risque modéré / Fidèles
      - Matrice 2D : Probabilité churn × LTV
      - Tableau de bord des KPIs de rétention
      - Export du fichier de ciblage clients (CSV)
      - Boucle d'amélioration via SHAP
    """

    def __init__(self):
        self.name = "BusinessAgent"

    def _banner(self):
        print(f"\n{'═'*70}")
        print(f"  💼  {self.name}  |  Recommandations & Plan d'Action")
        print(f"{'═'*70}")

    def run(self, df_original: pd.DataFrame, best_model,
            best_name: str, data: dict, eval_results: dict) -> None:
        self._banner()

        X_test        = data["X_test"]
        y_test        = data["y_test"]
        feature_names = data["feature_names"]

        # Probabilités de churn sur le test set
        y_proba_all = eval_results[best_name]["y_proba"]

        # Reconstruction du dataframe test (approx)
        # (on utilise les lignes du df_original correspondant)
        n_test = len(y_proba_all)
        df_test = df_original.tail(n_test).copy().reset_index(drop=True)
        df_test["proba_churn"]   = y_proba_all
        df_test["churn_reel"]    = np.array(y_test)
        df_test["ltv_proxy"]     = (
            df_test["anciennete_annees"] * df_test["prime_annuelle"]
        )

        # ── Segmentation 3 niveaux (rapport §7.1) ────────────────────────────
        def segment(proba, ltv):
            if proba >= 0.75:
                return "🔴 Urgence & Haute Valeur" if ltv > 15000 else "🟠 Urgence Standard"
            elif proba >= 0.55:
                return "🟡 Risque Modéré"
            else:
                return "🟢 Fidèle / No-Touch"

        df_test["segment"] = df_test.apply(
            lambda r: segment(r["proba_churn"], r["ltv_proxy"]), axis=1
        )

        print("\n  [Business 7.1] Segmentation des clients à risque")
        seg_stats = df_test.groupby("segment").agg(
            n_clients=("proba_churn", "count"),
            proba_moy=("proba_churn", "mean"),
            ltv_moy=("ltv_proxy", "mean"),
            prime_moy=("prime_annuelle", "mean")
        ).round(2)
        print(seg_stats.to_string())

        # Recommandations par segment
        print("\n  [Business 7.2] Plan d'action par segment")
        print(f"""
  🔴 Urgence & Haute Valeur (Proba > 75%, LTV élevée)
     ➤  Appel VIP par téléconseiller sénior dans les 48h
     ➤  Proposition : baisse temporaire prime -5% ou garantie offerte 1 an
     ➤  Budget rétention : MAXIMUM (valeur client >> coût action)

  🟠 Urgence Standard (Proba > 75%, LTV standard)
     ➤  Contact digital prioritaire (e-mail + SMS personnalisés)
     ➤  Offre de fidélisation (franchise réduite, assistance renforcée)

  🟡 Risque Modéré (Proba 55-75%)
     ➤  Campagne automatisée : emailing + SMS relationnel
     ➤  Rappel des avantages + enquête satisfaction proactive
     ➤  Pas de discount immédiat — maintien de la relation d'abord

  🟢 Fidèle / No-Touch (Proba < 55%)
     ➤  Interaction standard, pas de budget rétention spécifique
     ➤  Suivi CSAT annuel — réallocation budget vers segments supérieurs
        """)

        # KPIs de rétention
        n_urgence    = (df_test["proba_churn"] >= 0.75).sum()
        n_modere     = ((df_test["proba_churn"] >= 0.55) &
                        (df_test["proba_churn"] < 0.75)).sum()
        rev_risque   = df_test[df_test["proba_churn"] >= 0.55]["prime_annuelle"].sum()
        budget_ret   = n_urgence * 800 + n_modere * 200
        rev_sauvable = rev_risque * 0.35  # hypothèse : 35% de conversion

        print(f"\n  [Business 7.3] KPIs de rétention")
        print(f"  Clients à risque urgent   : {n_urgence:>6,}")
        print(f"  Clients à risque modéré   : {n_modere:>6,}")
        print(f"  Revenus primes à risque   : {rev_risque:>10,.0f} MAD")
        print(f"  Budget rétention estimé   : {budget_ret:>10,.0f} MAD")
        print(f"  Revenus potentiels sauvés : {rev_sauvable:>10,.0f} MAD")
        print(f"  ROI action rétention      : {rev_sauvable/max(budget_ret,1):>9.1f}x")

        # ── Visualisations ────────────────────────────────────────────────────
        self._plot_segmentation_matrix(df_test)
        self._plot_retention_dashboard(df_test, seg_stats)

        # Export CSV de ciblage
        export_cols = ["age", "ville", "type_contrat", "anciennete_annees",
                       "prime_annuelle", "score_satisfaction",
                       "proba_churn", "ltv_proxy", "segment"]
        df_export = df_test[export_cols].sort_values("proba_churn", ascending=False)
        df_export.to_csv(OUTPUT_DIR / "clients_ciblage_retention.csv", index=False)
        print(f"\n  💾  Export : clients_ciblage_retention.csv "
              f"({len(df_export):,} lignes)")

        # Boucle d'amélioration (rapport §7.2)
        print(f"""
  [Business 7.4] Boucle d'Amélioration Continue (Feedback Loop)
  {'─'*60}
  Les features SHAP à fort impact négatif (ex: hausse_prime_pct,
  nb_reclamations) remontent directement aux équipes :
    → Actuariat / Tarification : revoir les critères de majoration
    → Souscription : adapter les franchises sur segments sensibles
    → Service Client : former sur résolution rapide des réclamations
  Toute action de rétention doit être loggée pour ré-entraîner
  le modèle avec un label d'outcome réel (A/B test de rétention).
        """)

        print("  ✅  Plan d'action business terminé")

    def _plot_segmentation_matrix(self, df_test: pd.DataFrame):
        fig, ax = plt.subplots(figsize=(10, 7))
        fig.suptitle("Matrice de Segmentation : Probabilité Churn × LTV Client",
                     fontsize=13, fontweight="bold", color=C["navy"])

        seg_colors = {
            "🔴 Urgence & Haute Valeur": C["red"],
            "🟠 Urgence Standard":       C["orange"],
            "🟡 Risque Modéré":          C["warning"] if "warning" in C else "#F1C40F",
            "🟢 Fidèle / No-Touch":      C["teal"],
        }

        for seg, color in seg_colors.items():
            mask = df_test["segment"] == seg
            if mask.sum() == 0: continue
            ax.scatter(
                df_test.loc[mask, "proba_churn"] * 100,
                df_test.loc[mask, "ltv_proxy"] / 1000,
                c=color, alpha=0.45, s=20, label=f"{seg} (n={mask.sum()})"
            )

        ax.axvline(75, color=C["red"],    linewidth=2, linestyle="--", alpha=0.7,
                   label="Seuil urgent (75%)")
        ax.axvline(55, color=C["orange"], linewidth=2, linestyle="--", alpha=0.7,
                   label="Seuil modéré (55%)")
        ax.axhline(15, color=C["navy"],   linewidth=1.5, linestyle="-.", alpha=0.6,
                   label="LTV 15k MAD")

        ax.set_xlabel("Probabilité de Churn (%)", fontsize=11)
        ax.set_ylabel("LTV Proxy (k MAD)", fontsize=11)
        ax.legend(loc="upper left", fontsize=8, framealpha=0.9)

        plt.tight_layout()
        fig.savefig(OUTPUT_DIR / "15_segmentation_matrix.png",
                    dpi=140, bbox_inches="tight")
        plt.close()
        print("  📊  15_segmentation_matrix.png")

    def _plot_retention_dashboard(self, df_test: pd.DataFrame, seg_stats):
        fig = plt.figure(figsize=(16, 8))
        fig.suptitle("Dashboard Rétention — Synthèse Business",
                     fontsize=14, fontweight="bold", color=C["navy"])
        gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

        # 1. Répartition des segments (donut)
        ax1 = fig.add_subplot(gs[0, 0])
        seg_counts = df_test["segment"].value_counts()
        wedge_colors = [C["red"], C["orange"], "#F1C40F", C["teal"]]
        patches, texts, autotexts = ax1.pie(
            seg_counts.values,
            labels=[s.split(" ", 1)[1][:15] + "..." if len(s) > 20
                    else s for s in seg_counts.index],
            autopct="%1.1f%%",
            colors=wedge_colors[:len(seg_counts)],
            startangle=90,
            wedgeprops=dict(edgecolor="white", linewidth=2, width=0.7)
        )
        for at in autotexts: at.set_fontsize(9)
        ax1.set_title("Répartition Segments", fontweight="bold")

        # 2. LTV par segment (barplot)
        ax2 = fig.add_subplot(gs[0, 1])
        ltv_seg = df_test.groupby("segment")["ltv_proxy"].mean().sort_values()
        colors_seg = [seg_colors.get(s, C["grey"])
                      for s in ltv_seg.index
                      for seg_colors in [{"🔴 Urgence & Haute Valeur": C["red"],
                                          "🟠 Urgence Standard":       C["orange"],
                                          "🟡 Risque Modéré":          "#F1C40F",
                                          "🟢 Fidèle / No-Touch":      C["teal"]}]]
        ax2.barh([s.split(" ", 1)[-1][:20] for s in ltv_seg.index],
                 ltv_seg.values / 1000,
                 color=colors_seg, edgecolor="white")
        ax2.set_xlabel("LTV Proxy moyen (k MAD)")
        ax2.set_title("LTV par Segment", fontweight="bold")

        # 3. Distribution proba churn
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.hist(df_test["proba_churn"] * 100, bins=40,
                 color=C["navy"], edgecolor="white", alpha=0.8)
        ax3.axvline(55, color=C["orange"], linewidth=2, linestyle="--",
                    label="55%")
        ax3.axvline(75, color=C["red"],    linewidth=2, linestyle="--",
                    label="75%")
        ax3.set_xlabel("Probabilité de churn (%)")
        ax3.set_ylabel("Nombre de clients")
        ax3.set_title("Distribution des Probabilités", fontweight="bold")
        ax3.legend(fontsize=9)

        # 4. Primes à risque par ville (top 7)
        ax4 = fig.add_subplot(gs[1, :2])
        risk_mask  = df_test["proba_churn"] >= 0.55
        prime_ville = (
            df_test[risk_mask]
            .groupby("ville")["prime_annuelle"]
            .sum()
            .sort_values(ascending=False)
            .head(7)
        )
        bars = ax4.bar(prime_ville.index, prime_ville.values / 1000,
                       color=C["red"], edgecolor="white", alpha=0.85)
        for bar, val in zip(bars, prime_ville.values):
            ax4.text(bar.get_x() + bar.get_width()/2,
                     bar.get_height() + 0.3,
                     f"{val/1000:.0f}k",
                     ha="center", va="bottom", fontsize=8)
        ax4.set_ylabel("Primes à risque (k MAD)")
        ax4.set_title("Revenus à Risque par Ville (Top 7)", fontweight="bold")
        plt.setp(ax4.get_xticklabels(), rotation=20, ha="right")

        # 5. Recall vs Precision par seuil (courbe)
        ax5 = fig.add_subplot(gs[1, 2])
        thresholds = np.linspace(0.3, 0.9, 50)
        recalls    = [recall_score(df_test["churn_reel"],
                                   (df_test["proba_churn"] >= t).astype(int),
                                   zero_division=0) for t in thresholds]
        precisions = [precision_score(df_test["churn_reel"],
                                      (df_test["proba_churn"] >= t).astype(int),
                                      zero_division=0) for t in thresholds]
        ax5.plot(thresholds * 100, recalls,    color=C["teal"],   linewidth=2,
                 label="Recall")
        ax5.plot(thresholds * 100, precisions, color=C["orange"], linewidth=2,
                 label="Precision")
        ax5.axvline(55, color="grey", linestyle="--", linewidth=1)
        ax5.axvline(75, color="grey", linestyle="--", linewidth=1)
        ax5.set_xlabel("Seuil de décision (%)")
        ax5.set_ylabel("Score")
        ax5.set_title("Recall / Precision vs Seuil", fontweight="bold")
        ax5.legend(fontsize=9)

        plt.savefig(OUTPUT_DIR / "16_retention_dashboard.png",
                    dpi=140, bbox_inches="tight")
        plt.close()
        print("  📊  16_retention_dashboard.png")


# ═══════════════════════════════════════════════════════════════════════════════
#  ORCHESTRATEUR PRINCIPAL
#  Lance les 7 agents dans l'ordre et produit le rapport final
# ═══════════════════════════════════════════════════════════════════════════════

class AgentOrchestrator:
    """
    Orchestre l'exécution séquentielle des 7 agents et produit
    un rapport JSON de synthèse.
    """

    def __init__(self):
        self.name      = "AgentOrchestrator"
        self.start_ts  = datetime.now()
        self.log       = []

    def _header(self):
        print(f"""
╔══════════════════════════════════════════════════════════════════════════════╗
║        INSURANCE CHURN PREDICTION — PIPELINE MULTI-AGENTS                  ║
║        Marché Marocain | Classification Binaire                              ║
║        Démarrage : {self.start_ts.strftime('%Y-%m-%d %H:%M:%S')}            ║
╚══════════════════════════════════════════════════════════════════════════════╝
  Output directory : {OUTPUT_DIR.resolve()}
""")

    def _footer(self, summary: dict):
        elapsed = (datetime.now() - self.start_ts).total_seconds()
        print(f"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  ✅  PIPELINE TERMINÉ AVEC SUCCÈS                                           ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Durée totale     : {elapsed:.1f}s                                          
║  Meilleur modèle  : {summary.get('best_model', 'N/A'):<30}                  
║  AUC-ROC (test)   : {summary.get('best_auc', 0):.4f}                        
║  F1-Score (test)  : {summary.get('best_f1', 0):.4f}                         
║  Recall (test)    : {summary.get('best_recall', 0):.4f}                     
║  Figures générées : {summary.get('n_figures', 0)} PNG dans churn_outputs/   
╠══════════════════════════════════════════════════════════════════════════════╣
║  FICHIERS DE SORTIE                                                          ║
║  ─────────────────────────────────────────────────────────────────────────  ║
║  01_eda_distributions.png      07_roc_curves.png                            ║
║  02_eda_correlations.png       08_pr_curves.png                             ║
║  03_eda_bivariate.png          09_confusion_matrices.png                    ║
║  04_eda_boxplots.png           10_cost_analysis.png                         ║
║  05_smote_balance.png          11_shap_summary.png  (si SHAP dispo)         ║
║  06_cv_comparison.png          14_feature_importance.png                    ║
║                                15_segmentation_matrix.png                   ║
║                                16_retention_dashboard.png                   ║
║  clients_ciblage_retention.csv (export clients à risque)                    ║
║  pipeline_summary.json         (rapport JSON)                               ║
╚══════════════════════════════════════════════════════════════════════════════╝
""")

    def run(self):
        self._header()
        summary = {}

        # ── Agent 1 : Génération des données ────────────────────────────────
        agent1 = DataGeneratorAgent(n=N_SAMPLES)
        df = agent1.generate()

        # ── Agent 2 : EDA ─────────────────────────────────────────────────
        agent2    = EDAAgent()
        eda_rep   = agent2.run(df)

        # ── Agent 3 : Prétraitement & Feature Engineering ────────────────
        agent3    = PreprocessingAgent()
        data_dict = agent3.run(df, eda_rep)

        # ── Agent 4 : Modélisation ─────────────────────────────────────────
        agent4      = ModelingAgent()
        model_res   = agent4.run(data_dict)

        # ── Agent 5 : Évaluation ──────────────────────────────────────────
        agent5    = EvaluationAgent()
        eval_res  = agent5.run(model_res, data_dict)
        best_name = agent5.best_name
        best_model = agent5.best_model

        summary["best_model"]  = best_name
        summary["best_auc"]    = eval_res[best_name]["auc_roc"]
        summary["best_f1"]     = eval_res[best_name]["f1"]
        summary["best_recall"] = eval_res[best_name]["recall"]
        summary["n_figures"]   = 16

        # ── Agent 6 : Interprétabilité ────────────────────────────────────
        agent6 = InterpretabilityAgent()
        agent6.run(best_model, best_name, data_dict, eval_res)

        # ── Agent 7 : Business ────────────────────────────────────────────
        agent7 = BusinessAgent()
        agent7.run(df, best_model, best_name, data_dict, eval_res)

        # ── Rapport JSON ──────────────────────────────────────────────────
        report = {
            "timestamp":     self.start_ts.isoformat(),
            "best_model":    best_name,
            "metrics_test": {
                name: {
                    "accuracy":  round(r["accuracy"],  4),
                    "precision": round(r["precision"], 4),
                    "recall":    round(r["recall"],    4),
                    "f1":        round(r["f1"],        4),
                    "auc_roc":   round(r["auc_roc"],   4),
                    "auc_pr":    round(r["auc_pr"],    4),
                    "cout_total_MAD": int(r["cout_total"]),
                }
                for name, r in eval_res.items()
            },
            "churn_rate_pct":   round(eda_rep["churn_rate"], 2),
            "dataset_shape":    list(eda_rep["shape"]),
            "features_count":   len(data_dict["feature_names"]),
            "smote_applied":    IMBLEARN_OK,
            "shap_applied":     SHAP_OK,
            "xgboost_used":     XGB_OK,
        }

        report_path = OUTPUT_DIR / "pipeline_summary.json"
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"\n  💾  pipeline_summary.json sauvegardé")

        self._footer(summary)
        return report


# ═══════════════════════════════════════════════════════════════════════════════
#  POINT D'ENTRÉE
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    orchestrator = AgentOrchestrator()
    result = orchestrator.run()
