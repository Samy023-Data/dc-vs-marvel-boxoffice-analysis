"""Application interactive Streamlit — Analyse Box-Office DC vs Marvel & Simulateur Break-Even."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.advanced_analytics import run_full_analysis

st.set_page_config(page_title="DC vs Marvel — Box-Office & Rentabilité ML", page_icon="🎬", layout="wide")


@st.cache_resource
def load_analysis():
    return run_full_analysis()


res = load_analysis()
df = res["dataframe"]
bd = res["breakdowns"]
st_tests = res["statistical_tests"]
ml = res["ml_profitability"]
pipe = res["fitted_pipeline"]

st.title("🎬 DC vs Marvel (1978–2024) — Analyse Statistique & Prédiction de Rentabilité")
st.markdown(
    "Étude stratégique de **113 films** ajustés de l'inflation : effet univers partagé (**MCU**), "
    "tests d'hypothèses (**Mann-Whitney U**, **Fisher**), *Superhero Fatigue* post-2019 et "
    "simulateur ML de probabilité de *Break-Even* (≥ 2,5× le budget)."
)

tab1, tab2, tab3 = st.tabs([
    "📊 Univers & Phases MCU",
    "🧪 Tests Statistiques & Explorer",
    "🤖 Simulateur de Rentabilité (ML)",
])

with tab1:
    seg_df = pd.DataFrame(bd["segments"])
    st.subheader("MCU vs Marvel hors-MCU vs DC")
    st.dataframe(seg_df, use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Trajectoire par Phase MCU (Phases 1 → 5)")
        ph_df = pd.DataFrame(bd["mcu_phases"])
        st.dataframe(ph_df, use_container_width=True, hide_index=True)
        st.bar_chart(ph_df.set_index("phase")[["median_infl_world_M"]])
    with c2:
        st.subheader("Comparaison par Ère (Pré-MCU · Âge d'or · Post-COVID)")
        era_df = pd.DataFrame(bd["eras"])
        st.dataframe(era_df, use_container_width=True, hide_index=True)
        st.bar_chart(era_df.set_index("era")[["median_infl_world_M"]])

with tab2:
    st.subheader("Résultats des tests d'hypothèses")
    st.json(st_tests)
    st.subheader("Catalogue interactif des 113 films")
    seg_filter = st.multiselect("Filtrer par segment", options=sorted(df["Segment"].unique().tolist()), default=sorted(df["Segment"].unique().tolist()))
    sub = df[df["Segment"].isin(seg_filter)][["Film", "Year", "Segment", "Phase", "Infl_Budget_M", "Infl_World_M", "ROI_Infl", "Rotten Tomatoes Critic Score", "Break Even"]]
    st.dataframe(sub.sort_values("Infl_World_M", ascending=False), use_container_width=True, hide_index=True)

with tab3:
    st.subheader(f"Simulateur ML de rentabilité (Break-Even ≥ 2,5× budget) — Modèle : {ml['best_model']}")
    c1, c2, c3 = st.columns(3)
    segment = c1.selectbox("Segment / Studio", ["MCU (Marvel Studios)", "Marvel (hors-MCU)", "DC"])
    mpaa = c2.selectbox("Classification MPAA", ["PG-13", "R", "PG"])
    year = c3.slider("Année de sortie", 2000, 2026, 2025)

    c4, c5, c6 = st.columns(3)
    budget = c4.slider("Budget ajusté (M$)", 30, 400, 180, step=10)
    rt = c5.slider("Note Rotten Tomatoes attendue (%)", 10, 100, 78)
    minutes = c6.slider("Durée du film (minutes)", 85, 190, 130)

    X_new = pd.DataFrame([{
        "Infl_Budget_M": float(budget),
        "Rotten Tomatoes Critic Score": float(rt),
        "Minutes": float(minutes),
        "Year": float(year),
        "Segment": segment,
        "MPAA Rating": mpaa,
    }])
    proba = float(pipe.predict_proba(X_new)[0, 1])
    k1, k2 = st.columns(2)
    k1.metric("Probabilité estimée de rentabilité (Break-Even)", f"{proba*100:.1f} %")
    k2.metric("Verdict estimé", "Succès probable" if proba >= 0.5 else "Risque de flop élevé")
