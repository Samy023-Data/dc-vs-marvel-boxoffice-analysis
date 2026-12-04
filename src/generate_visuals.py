"""Génère les visuels avancés pour dc-vs-marvel-boxoffice-analysis."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.advanced_analytics import run_full_analysis

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IMG_DIR = PROJECT_ROOT / "images"

PAL = {
    "navy": "#0F172A", "slate": "#475569", "blue": "#2563EB",
    "teal": "#0D9488", "amber": "#F59E0B", "red": "#DC2626",
    "purple": "#7C3AED", "green": "#10B981", "grid": "#E2E8F0",
}
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": "#CBD5E1", "axes.titleweight": "bold",
    "axes.titlecolor": PAL["navy"], "font.family": "DejaVu Sans",
})


def generate_all() -> dict:
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    res = run_full_analysis()
    df = res["dataframe"]
    st = res["statistical_tests"]
    bd = res["breakdowns"]
    ml = res["ml_profitability"]

    # Figure 2: Effet Univers Partagé (MCU vs Marvel hors-MCU vs DC) + Phases MCU & Fatigue
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.3))
    fig.suptitle("Effet Univers Partagé (MCU) & Dynamique par Phase / Ère (recettes ajustées de l'inflation)", fontsize=13.5, fontweight="bold", color=PAL["navy"], y=1.02)

    segs = bd["segments"]
    s_names = [f"{s['segment']}\n(n={s['n_films']} · {s['profitable_pct']}% rentables)" for s in segs]
    s_vals = [s["median_infl_world_M"] for s in segs]
    s_cols = [PAL["red"], PAL["amber"], PAL["blue"]]
    bars = ax1.bar(s_names, s_vals, color=s_cols, width=0.55)
    ax1.set_ylabel("Box-office mondial médian ajusté inflation (M$)")
    p_mcu = st["mann_whitney_infl_gross_mcu_vs_non_mcu_marvel"]["p_value"]
    ax1.set_title(f"MCU vs Marvel hors-MCU vs DC (Mann-Whitney p = {p_mcu:.4f})")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", linestyle="--", color=PAL["grid"])
    ax1.set_axisbelow(True)
    for b, s in zip(bars, segs):
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 25, f"{h:.0f} M$\n(ROI {s['median_roi']:.1f}×)", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=PAL["navy"])
    ax1.set_ylim(0, max(s_vals) * 1.28)

    # Right: MCU Phase 1 -> 5 trajectory (Median Inflated Gross + Mean RT)
    phases = bd["mcu_phases"]
    ph_x = np.arange(len(phases))
    ph_lbls = [f"{p['phase']}\n(n={p['n_films']})" for p in phases]
    ph_gross = [p["median_infl_world_M"] for p in phases]
    ph_rt = [p["mean_rt"] for p in phases]

    bars2 = ax2.bar(ph_x, ph_gross, color=[PAL["blue"], PAL["blue"], PAL["green"], PAL["amber"], PAL["red"]][:len(phases)], width=0.52, alpha=0.85, label="Box-office médian ajusté (M$)")
    ax2.set_xticks(ph_x)
    ax2.set_xticklabels(ph_lbls, fontsize=9.5)
    ax2.set_ylabel("Box-office mondial médian ajusté (M$)", color=PAL["navy"])
    ax2.set_ylim(0, max(ph_gross) * 1.38)
    ax2.spines["top"].set_visible(False)
    ax2.grid(axis="y", linestyle="--", color=PAL["grid"])
    ax2.set_axisbelow(True)
    for b in bars2:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h - 55, f"{h:.0f} M$", ha="center", va="top", fontsize=8.6, fontweight="bold", color="white")

    ax2_r = ax2.twinx()
    ax2_r.plot(ph_x, ph_rt, color=PAL["navy"], marker="o", linewidth=2.3, linestyle="--", label="Note Rotten Tomatoes moy. (%)")
    ax2_r.set_ylabel("Score Rotten Tomatoes moyen (%)", color=PAL["navy"])
    ax2_r.set_ylim(40, 105)
    ax2_r.spines["top"].set_visible(False)
    for xi, rt in zip(ph_x, ph_rt):
        ax2_r.text(xi, rt + 2.8, f"{rt:.0f}%", ha="center", fontsize=8.8, fontweight="bold", color=PAL["navy"])
    ax2.set_title("Trajectoire MCU (Phases 1 → 5) : apogée Phase 3 & essoufflement post-2019")

    fig.tight_layout()
    fig.savefig(IMG_DIR / "mcu_phases_and_fatigue.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Figure 3: Critique Rotten Tomatoes -> Rentabilité + Modèle ML Break-Even
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.2))
    fig.suptitle("Facteurs de Rentabilité (Break-Even ≥ 2,5×) & Modèle Prédictif ML (CV 5-Fold)", fontsize=13.5, fontweight="bold", color=PAL["navy"], y=1.02)

    rts = bd["rt_buckets"]
    rt_lbls = [f"{r['rt_bucket']}\n(n={r['n_films']})" for r in rts]
    rt_pcts = [r["profitable_pct"] for r in rts]
    bars_rt = ax1.bar(rt_lbls, rt_pcts, color=[PAL["red"], PAL["amber"], PAL["green"]], width=0.52)
    ax1.set_ylabel("Taux de films rentables (%)")
    ax1.set_ylim(0, 105)
    ax1.set_title("Impact de l'accueil critique (Rotten Tomatoes) sur la rentabilité")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", linestyle="--", color=PAL["grid"])
    ax1.set_axisbelow(True)
    for b, r in zip(bars_rt, rts):
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 2.2, f"{h:.1f}%\n(méd. {r['median_infl_world_M']:.0f} M$)", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=PAL["navy"])

    # Right: Permutation importance of Break-Even ML classifier
    fi = ml["feature_importance"][::-1]
    best_m = ml["best_model"]
    best_auc = ml["cv_models"][best_m]["cv_roc_auc"]
    best_f1 = ml["cv_models"][best_m]["cv_f1"]
    f_names = [x["feature"] for x in fi]
    f_vals = [max(0.0, x["auc_drop_mean"]) for x in fi]
    bars_fi = ax2.barh(f_names, f_vals, color=PAL["purple"], height=0.58)
    ax2.set_xlabel("Baisse de ROC-AUC par permutation (+Δ AUC)")
    ax2.set_title(f"Facteurs prédictifs du Break-Even ({best_m} · ROC-AUC={best_auc:.3f} · F1={best_f1:.3f})")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="x", linestyle="--", color=PAL["grid"])
    ax2.set_axisbelow(True)
    for b in bars_fi:
        w = b.get_width()
        ax2.text(w + max(f_vals) * 0.025, b.get_y() + b.get_height() / 2, f"+{w:.3f}", va="center", fontsize=9, fontweight="bold", color=PAL["navy"])
    ax2.set_xlim(0, max(f_vals) * 1.25 if max(f_vals) > 0 else 0.1)

    fig.tight_layout()
    fig.savefig(IMG_DIR / "drivers_and_ml_profitability.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    summary = {k: v for k, v in res.items() if k not in ("fitted_pipeline", "dataframe")}
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    generate_all()
