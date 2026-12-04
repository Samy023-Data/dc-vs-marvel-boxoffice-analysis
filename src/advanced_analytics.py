"""Analyses statistiques avancées & modélisation prédictive de rentabilité (DC vs Marvel).

Répond à 4 questions métier / studio à partir des 113 films (1978–2024) :
  1. L'avantage de Marvel est-il statistiquement significatif — et vient-il de la marque
     ou spécifiquement de l'effet "univers partagé" (MCU vs Marvel hors-MCU vs DC) ?
  2. La "Superhero Fatigue" post-2019 (Phases 4–5 MCU & ère 2020–2024) est-elle mesurable ?
  3. Quels facteurs expliquent vraiment le succès (budget, note critique RT, international, durée) ?
  4. Peut-on prédire la rentabilité (Break-Even >= 2,5x budget) en validation croisée 5-fold ?
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DEFAULT_CSV = Path(__file__).resolve().parent.parent / "Base" / "dc_marvel_movie_performance-1.csv"


def _to_num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.astype(str).str.replace(r"[^0-9.\-]", "", regex=True), errors="coerce")


def load_clean_dataframe(csv_path: Path = DEFAULT_CSV) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = df[df["Film"].notna()].copy()

    for col in [
        "Box office gross Domestic (U.S. and Canada )",
        "Box office gross Other territories",
        "Box office gross Worldwide",
        "Budget",
        "Inflation Adjusted Worldwide Gross",
        "Inflation Adjusted Budget",
        "Gross to Budget",
        "Rotten Tomatoes Critic Score",
        "Domestic %",
        "Minutes",
        "Year",
        "Phase",
    ]:
        if col in df.columns:
            df[col] = _to_num(df[col])

    df["World_M"] = df["Box office gross Worldwide"] / 1e6
    df["Budget_M"] = df["Budget"] / 1e6
    df["Infl_World_M"] = df["Inflation Adjusted Worldwide Gross"] / 1e6
    df["Infl_Budget_M"] = df["Inflation Adjusted Budget"] / 1e6
    df["ROI_Infl"] = df["Infl_World_M"] / df["Infl_Budget_M"]
    df["Intl_Pct"] = 100.0 - df["Domestic %"]
    df["MCU_bool"] = df["MCU"].astype(str).str.strip().str.lower().isin(["true", "1", "yes"])
    df["Profitable"] = (df["Break Even"].astype(str).str.strip().str.lower() == "success").astype(int)

    def _segment(row):
        if row["Franchise"] == "DC":
            return "DC"
        return "MCU (Marvel Studios)" if row["MCU_bool"] else "Marvel (hors-MCU)"

    def _era(year):
        if pd.isna(year):
            return "Inconnu"
        y = int(year)
        if y < 2008:
            return "Pré-MCU (1978–2007)"
        if y <= 2019:
            return "Âge d'or (2008–2019)"
        return "Post-COVID (2020–2024)"

    df["Segment"] = df.apply(_segment, axis=1)
    df["Era"] = df["Year"].apply(_era)
    return df


def run_statistical_tests(df: pd.DataFrame) -> dict:
    """Tests d'hypothèses non paramétriques (Mann-Whitney U, Fisher exact, Spearman)."""
    marvel = df[df["Franchise"] == "Marvel"]
    dc = df[df["Franchise"] == "DC"]
    mcu = df[df["Segment"] == "MCU (Marvel Studios)"]
    non_mcu_marvel = df[df["Segment"] == "Marvel (hors-MCU)"]
    golden = df[df["Era"] == "Âge d'or (2008–2019)"]
    post = df[df["Era"] == "Post-COVID (2020–2024)"]

    def mw_test(s1: pd.Series, s2: pd.Series) -> dict:
        a, b = s1.dropna(), s2.dropna()
        u_stat, p_val = stats.mannwhitneyu(a, b, alternative="two-sided")
        # Rank-biserial correlation as effect size
        r_rb = 1.0 - (2.0 * u_stat) / (len(a) * len(b))
        return {
            "n1": int(len(a)),
            "n2": int(len(b)),
            "median1": round(float(a.median()), 1),
            "median2": round(float(b.median()), 1),
            "u_stat": round(float(u_stat), 1),
            "p_value": round(float(p_val), 5),
            "significant_5pct": bool(p_val < 0.05),
            "effect_size_rb": round(float(abs(r_rb)), 3),
        }

    # Fisher exact test on profitability (Marvel vs DC)
    ct_md = [
        [int(marvel["Profitable"].sum()), int((1 - marvel["Profitable"]).sum())],
        [int(dc["Profitable"].sum()), int((1 - dc["Profitable"]).sum())],
    ]
    or_md, p_fisher_md = stats.fisher_exact(ct_md)

    # Fisher exact test on profitability (MCU vs Marvel hors-MCU)
    ct_mcu = [
        [int(mcu["Profitable"].sum()), int((1 - mcu["Profitable"]).sum())],
        [int(non_mcu_marvel["Profitable"].sum()), int((1 - non_mcu_marvel["Profitable"]).sum())],
    ]
    or_mcu, p_fisher_mcu = stats.fisher_exact(ct_mcu)

    # Spearman correlations with Inflation-Adjusted Worldwide Gross & ROI
    corr_rows = {}
    for col in ["Infl_Budget_M", "Rotten Tomatoes Critic Score", "Minutes", "Intl_Pct"]:
        sub = df[[col, "Infl_World_M", "ROI_Infl"]].dropna()
        r_w, p_w = stats.spearmanr(sub[col], sub["Infl_World_M"])
        r_roi, p_roi = stats.spearmanr(sub[col], sub["ROI_Infl"])
        corr_rows[col] = {
            "spearman_world_gross": round(float(r_w), 3),
            "p_world": round(float(p_w), 5),
            "spearman_roi": round(float(r_roi), 3),
            "p_roi": round(float(p_roi), 5),
        }

    return {
        "mann_whitney_infl_gross_marvel_vs_dc": mw_test(marvel["Infl_World_M"], dc["Infl_World_M"]),
        "mann_whitney_infl_gross_mcu_vs_non_mcu_marvel": mw_test(mcu["Infl_World_M"], non_mcu_marvel["Infl_World_M"]),
        "mann_whitney_superhero_fatigue_golden_vs_post2020": mw_test(golden["Infl_World_M"], post["Infl_World_M"]),
        "mann_whitney_rt_golden_vs_post2020": mw_test(golden["Rotten Tomatoes Critic Score"], post["Rotten Tomatoes Critic Score"]),
        "fisher_profitability_marvel_vs_dc": {
            "odds_ratio": round(float(or_md), 2),
            "p_value": round(float(p_fisher_md), 5),
            "significant_5pct": bool(p_fisher_md < 0.05),
        },
        "fisher_profitability_mcu_vs_non_mcu_marvel": {
            "odds_ratio": round(float(or_mcu), 2),
            "p_value": round(float(p_fisher_mcu), 5),
            "significant_5pct": bool(p_fisher_mcu < 0.05),
        },
        "spearman_correlations": corr_rows,
    }


def compute_breakdowns(df: pd.DataFrame) -> dict:
    """Agrégations par Segment (MCU / Marvel hors-MCU / DC), Phase MCU, Ère et tranche RT."""
    segments = []
    for seg in ["MCU (Marvel Studios)", "Marvel (hors-MCU)", "DC"]:
        s = df[df["Segment"] == seg]
        segments.append({
            "segment": seg,
            "n_films": int(len(s)),
            "profitable_pct": round(float(s["Profitable"].mean() * 100), 1),
            "median_infl_world_M": round(float(s["Infl_World_M"].median()), 1),
            "median_roi": round(float(s["ROI_Infl"].median()), 2),
            "mean_rt": round(float(s["Rotten Tomatoes Critic Score"].mean()), 1),
        })

    mcu_phases = []
    for ph in sorted(df["Phase"].dropna().unique()):
        s = df[df["Phase"] == ph]
        mcu_phases.append({
            "phase": f"Phase {int(ph)}",
            "n_films": int(len(s)),
            "median_infl_world_M": round(float(s["Infl_World_M"].median()), 1),
            "mean_infl_world_M": round(float(s["Infl_World_M"].mean()), 1),
            "profitable_pct": round(float(s["Profitable"].mean() * 100), 1),
            "mean_rt": round(float(s["Rotten Tomatoes Critic Score"].mean()), 1),
            "median_roi": round(float(s["ROI_Infl"].median()), 2),
        })

    eras = []
    for era in ["Pré-MCU (1978–2007)", "Âge d'or (2008–2019)", "Post-COVID (2020–2024)"]:
        s = df[df["Era"] == era]
        eras.append({
            "era": era,
            "n_films": int(len(s)),
            "median_infl_world_M": round(float(s["Infl_World_M"].median()), 1),
            "profitable_pct": round(float(s["Profitable"].mean() * 100), 1),
            "mean_rt": round(float(s["Rotten Tomatoes Critic Score"].mean()), 1),
            "median_intl_pct": round(float(s["Intl_Pct"].median()), 1),
        })

    rt_bins = pd.cut(
        df["Rotten Tomatoes Critic Score"],
        bins=[-1, 49.9, 74.9, 101],
        labels=["Faible (<50 %)", "Moyenne (50–74 %)", "Élevée (≥75 %)"],
    )
    rt_summary = []
    for lbl in ["Faible (<50 %)", "Moyenne (50–74 %)", "Élevée (≥75 %)"]:
        s = df[rt_bins == lbl]
        rt_summary.append({
            "rt_bucket": lbl,
            "n_films": int(len(s)),
            "profitable_pct": round(float(s["Profitable"].mean() * 100), 1),
            "median_infl_world_M": round(float(s["Infl_World_M"].median()), 1),
            "median_roi": round(float(s["ROI_Infl"].median()), 2),
        })

    return {
        "segments": segments,
        "mcu_phases": mcu_phases,
        "eras": eras,
        "rt_buckets": rt_summary,
    }


MODEL_NUM_FEATURES = ["Infl_Budget_M", "Rotten Tomatoes Critic Score", "Minutes", "Year"]
MODEL_CAT_FEATURES = ["Segment", "MPAA Rating"]


def train_profitability_model(df: pd.DataFrame, seed: int = 42) -> dict:
    """Entraîne un benchmark ML (CV stratifiée 5-fold) prédisant Break-Even = Success."""
    work = df.dropna(subset=["Profitable"]).copy()
    X = work[MODEL_NUM_FEATURES + MODEL_CAT_FEATURES]
    y = work["Profitable"].values

    def make_pre(scale: bool) -> ColumnTransformer:
        num_steps = [("imp", SimpleImputer(strategy="median"))]
        if scale:
            num_steps.append(("sc", StandardScaler()))
        return ColumnTransformer(
            transformers=[
                ("num", Pipeline(num_steps), MODEL_NUM_FEATURES),
                (
                    "cat",
                    Pipeline([
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]),
                    MODEL_CAT_FEATURES,
                ),
            ]
        )

    candidates = {
        "Logistic Regression": Pipeline([("pre", make_pre(True)), ("clf", LogisticRegression(max_iter=1000, random_state=seed))]),
        "Random Forest": Pipeline([("pre", make_pre(False)), ("clf", RandomForestClassifier(n_estimators=200, max_depth=5, random_state=seed))]),
        "HistGradientBoosting": Pipeline([("pre", make_pre(False)), ("clf", HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=120, random_state=seed))]),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    cv_summary = {}
    best_name, best_auc, best_pipe = "", -1.0, None
    for name, pipe in candidates.items():
        scores = cross_validate(pipe, X, y, cv=cv, scoring=["roc_auc", "f1", "accuracy"])
        auc_m = float(scores["test_roc_auc"].mean())
        cv_summary[name] = {
            "cv_roc_auc": round(auc_m, 4),
            "cv_f1": round(float(scores["test_f1"].mean()), 4),
            "cv_accuracy": round(float(scores["test_accuracy"].mean()), 4),
        }
        if auc_m > best_auc:
            best_auc, best_name, best_pipe = auc_m, name, pipe

    # Permutation importance sur un split 80/20 propre
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=seed)
    best_pipe.fit(X_tr, y_tr)
    perm = permutation_importance(best_pipe, X_te, y_te, n_repeats=25, scoring="roc_auc", random_state=seed)
    feat_imp = sorted(
        [
            {"feature": col, "auc_drop_mean": round(float(m), 4)}
            for col, m in zip(X.columns, perm.importances_mean)
        ],
        key=lambda d: d["auc_drop_mean"],
        reverse=True,
    )

    # Fit final sur tout le jeu pour la prédiction interactive
    best_pipe.fit(X, y)
    return {
        "best_model": best_name,
        "cv_models": cv_summary,
        "feature_importance": feat_imp,
        "fitted_pipeline": best_pipe,
    }


def run_full_analysis(csv_path: Path = DEFAULT_CSV) -> dict:
    df = load_clean_dataframe(csv_path)
    stats_res = run_statistical_tests(df)
    breakdowns = compute_breakdowns(df)
    ml_res = train_profitability_model(df)
    return {
        "n_films": int(len(df)),
        "statistical_tests": stats_res,
        "breakdowns": breakdowns,
        "ml_profitability": {k: v for k, v in ml_res.items() if k != "fitted_pipeline"},
        "fitted_pipeline": ml_res["fitted_pipeline"],
        "dataframe": df,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyses statistiques avancées et modèle de rentabilité DC vs Marvel.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    args = parser.parse_args()
    res = run_full_analysis(args.csv)
    printable = {k: v for k, v in res.items() if k not in ("fitted_pipeline", "dataframe")}
    print(json.dumps(printable, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
