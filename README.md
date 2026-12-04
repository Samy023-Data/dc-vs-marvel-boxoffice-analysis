# Analyse Box-Office DC vs Marvel (1978–2024) — Inférence Statistique, Effet MCU, *Superhero Fatigue* & Prédiction ML de Rentabilité

[![CI](https://github.com/Samy023-Data/dc-vs-marvel-boxoffice-analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/Samy023-Data/dc-vs-marvel-boxoffice-analysis/actions/workflows/ci.yml) ![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white) ![SciPy](https://img.shields.io/badge/SciPy-Mann--Whitney%20%7C%20Fisher-8CAAE6) ![scikit-learn](https://img.shields.io/badge/scikit--learn-Break--Even%20ML-F7931E?logo=scikitlearn&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-Simulateur-FF4B4B?logo=streamlit&logoColor=white) ![Wolfram](https://img.shields.io/badge/Wolfram-Mathematica-DD1100?logo=wolframmathematica&logoColor=white)

---

## 1. Problématique métier & Objectif du projet

### La question stratégique (cinéma & économie des franchises)
> **La domination commerciale de Marvel sur DC tient-elle à la marque en elle-même ou spécifiquement à l'effet « univers partagé » (MCU), la *Superhero Fatigue* post-2019 est-elle statistiquement réelle, et quels leviers prédisent vraiment la rentabilité (*Break-Even ≥ 2,5× budget*) d'un blockbuster ?**

### Objectif du projet
Aller au-delà d'un simple classement de box-office brut sur **113 films DC & Marvel (1978–2024)** en combinant :
1. **Inférence statistique rigoureuse** (*Mann-Whitney U*, *test exact de Fisher*, *corrélations de Spearman* sur recettes **ajustées de l'inflation**).
2. **Segmentation stratégique** : isoler le **MCU (Marvel Studios)** face à **Marvel hors-MCU** et **DC**, et suivre la trajectoire **Phases 1 → 5** ainsi que la rupture **2008–2019 vs 2020–2024**.
3. **Modélisation prédictive (ML)** : prédire la probabilité de rentabilité (*Break-Even*) en validation croisée stratifiée 5-fold et exposer un **simulateur interactif Streamlit**.

---

## 2. Chiffres clés & Tests d'hypothèses vérifiés

### A. Décomposition de l'effet « Univers partagé » (recettes ajustées de l'inflation)

| Segment | Films | Box-office médian ajusté | ROI médian | Taux de rentabilité (≥ 2,5×) | Note Rotten Tomatoes moy. |
|---|---:|---:|---:|---:|---:|
| **MCU (Marvel Studios)** | **33** | **773,4 M\$** | **4,11×** | **81,8 %** | **80,9 %** |
| **Marvel (hors-MCU)** | 39 | 333,5 M\$ | 2,92× | 53,8 % | 51,9 % |
| **DC** | 41 | 409,4 M\$ | 2,31× | 43,9 % | 57,6 % |

### B. Résultats des tests statistiques & du modèle ML

| Hypothèse testée | Test / Modèle | Résultat mesuré | Verdict statistique |
|---|---|---|---|
| **Marvel vs DC** *(recettes ajustées inflation)* | Mann-Whitney U | Méd. 531,6 M\$ vs 409,4 M\$ · `p = 0,292` | **Non significatif globalement** *(effet masqué par les anciens films DC & Marvel hors-MCU)* |
| **MCU vs Marvel hors-MCU** *(recettes ajustées)* | Mann-Whitney U | Méd. **773,4 M\$** vs 333,5 M\$ · **`p < 0,0001`** (`r = 0,647`) | **Hautement significatif** *(tout l'avantage vient du modèle MCU)* |
| **Rentabilité Break-Even** *(Marvel vs DC / MCU vs hors-MCU)* | Test exact de Fisher | OR = **2,56** (`p = 0,028`) · OR MCU = **3,86** (`p = 0,014`) | **Significatif** |
| ***Superhero Fatigue*** *(Âge d'or 2008–2019 vs 2020–2024)* | Mann-Whitney U | Méd. **724,5 M\$ → 402,1 M\$ (−44,5 %)** · Rentabilité **79,6 % → 32,0 %** · **`p = 0,0037`** | **Statistiquement confirmée** |
| **Budget vs Critique sur le ROI** | Corrélation de Spearman | Budget vs ROI : `ρ = 0,168` (`p = 0,075`, NS) · **RT vs ROI : `ρ = 0,661` (`p < 0,0001`)** | **Un gros budget ne garantit pas la rentabilité ; la qualité critique oui** |
| **Prédiction ML du Break-Even** *(5-fold CV)* | **Random Forest** *(devant LogReg & HGB)* | **ROC-AUC = 0,865** · **F1 = 0,837** · **Accuracy = 80,5 %** | **Variable n°1 : Rotten Tomatoes (`+0,235` ΔAUC)** |

---

## 3. Aperçus visuels

![Effet univers partagé MCU et trajectoire Phases 1 à 5](images/mcu_phases_and_fatigue.png)

> Une fois les recettes ajustées de l'inflation, **Marvel hors-MCU** (`334 M$`) fait même moins que **DC** (`409 M$`), tandis que le **MCU** surclasse les deux (`773 M$`, `p < 0,0001`, 81,8 % rentables) ; la courbe par phase révèle une montée continue jusqu'à l'apogée de la **Phase 3** (`1 131 M$`, 100 % rentables, 89 % RT) suivie d'un net décrochage en **Phases 4 et 5** (`761 M$` puis `476 M$`). **Conclusion :** Le succès historique est avant tout celui de la cohérence éditoriale du MCU — et son essoufflement post-2019 est statistiquement avéré (`p = 0,0037`).

<br/>

![Impact de Rotten Tomatoes et modèle ML prédictif du Break-Even](images/drivers_and_ml_profitability.png)

> Le taux de rentabilité passe de **18,4 %** sous 50 % sur Rotten Tomatoes à **86,5 %** au-dessus de 75 %, et la *Permutation Importance* du **Random Forest** (`ROC-AUC = 0,865`, `F1 = 0,837`) confirme que l'accueil critique (`+0,235` ΔAUC) domine largement l'année et le studio, alors que le budget ajusté seul n'a aucun pouvoir prédictif sur le *Break-Even*. **Conclusion :** Pour un studio, investir dans la qualité du scénario et du bouche-à-oreille protège bien mieux le ROI que d'augmenter le budget de production.

<br/>

![Comparaison Box-Office et rentabilité DC vs Marvel](images/dc_vs_marvel_overview.png)

> Positionnement de chaque film par rapport au seuil de rentabilité *Break-Even* (`2,5×` le budget de production) et comparaison médiane vs moyenne (qui corrige l'effet des blockbusters extrêmes). **Conclusion :** En cumulé brut, **Marvel** domine **DC** sur la régularité (**66,7 %** vs **43,9 %** de films rentables) et la recette médiane (**531,6 M\$** vs **266,9 M\$**).

---

## 4. Structure du dépôt

```text
dc-vs-marvel-boxoffice-analysis/
├── Base/
│   └── dc_marvel_movie_performance-1.csv # Jeu de données nettoyé (113 films, 23 variables, 1978–2024)
├── src/
│   ├── __init__.py
│   ├── analyse_box_office.py             # Script CLI autonome (Python 3 stdlib, 0 dépendance)
│   ├── advanced_analytics.py             # Tests statistiques (Mann-Whitney, Fisher, Spearman) & ML Break-Even
│   └── generate_visuals.py               # Régénération reproductible des figures avancées
├── app/
│   └── streamlit_app.py                  # Explorateur interactif & simulateur ML de rentabilité
├── tests/
│   └── test_box_office.py                # Tests unitaires, statistiques & ML
├── images/                               # 3 figures haute définition
├── analyse_dc_marvel.ipynb               # Notebook Python (Colab-ready)
├── analyse_dc_marvel.nb                  # Notebook Wolfram Mathematica original
├── .github/workflows/ci.yml              # CI GitHub Actions (Python 3.11 / 3.12)
├── Makefile
├── requirements.txt
└── README.md
```

---

## 5. Exécution rapide

```bash
# 1. Script CLI rapide (Python 3 pur, sans dépendance)
python3 src/analyse_box_office.py --top 10

# 2. Analyses statistiques (Mann-Whitney / Fisher / Spearman) + Modèle ML Break-Even
pip install -r requirements.txt scipy scikit-learn streamlit
python3 -m src.advanced_analytics

# 3. Simulateur interactif Streamlit (explorer les phases & prédire la rentabilité d'un film)
streamlit run app/streamlit_app.py

# 4. Tests unitaires
python3 -m unittest discover -s tests -v
```
