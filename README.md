# Analyse Box-Office : DC vs Marvel (1978–2024)

<!-- PORTFOLIO-HIGHLIGHTS:START -->
![Python](https://img.shields.io/badge/Python-Pandas%20%2B%20Matplotlib-3776AB?logo=python&logoColor=white) ![Wolfram](https://img.shields.io/badge/Wolfram-Mathematica-DD1100?logo=wolframmathematica&logoColor=white)

## Chiffres clés (113 films DC & Marvel, 1978–2024)

| Franchise | Films | Box-office cumulé | Recette médiane | Recette moyenne | Taux de rentabilité (≥ 2,5× budget) | Note Rotten Tomatoes moy. |
|---|---|---|---|---|---|---|
| **Marvel** | **72** | **44,75 Md$** | **531,6 M$** | **621,6 M$** | **66,7 %** | **65,2 / 100** |
| **DC** | **41** | **15,14 Md$** | **266,9 M$** | **369,2 M$** | **43,9 %** | **57,6 / 100** |

## Aperçu visuel (Rentabilité & Performance Box-Office)

![Comparaison Box-Office et rentabilité DC vs Marvel](images/dc_vs_marvel_overview.png)

> **Ce que ce graphique prouve :** Positionnement de chaque film par rapport au seuil de rentabilité *Break-Even* (`2,5×` le budget de production) et comparaison médiane vs moyenne (qui corrige l'effet des blockbusters extrêmes). **Conclusion :** **Marvel** surpasse **DC** à la fois en régularité (**66,7 %** de films rentables contre **43,9 %**) et en recette médiane (**531,6 M\$** vs **266,9 M\$**, soit le double), démontrant la valeur d'un univers cinématographique structuré (MCU).
<!-- PORTFOLIO-HIGHLIGHTS:END -->


Étude comparative des performances commerciales et critiques de **113 films DC et Marvel** sortis entre 1978 et 2024, initialement réalisée sous **Wolfram Mathematica** (`analyse_dc_marvel.nb`) et complétée par une implémentation **Python** (`analyse_dc_marvel.ipynb` + script CLI autonome) pour une exécution et une lecture immédiates sur GitHub ou Google Colab.

## Axes d'analyse

- **Franchises & distributeurs :** volumes de sorties, parts de marché et recettes mondiales moyennes/médianes.
- **Succès vs Échec (*Break Even*) :** taux de rentabilité (seuil 2,5× le budget de production).
- **Profit & ROI :** comparaison des recettes brutes et ajustées de l'inflation.
- **Corrélations :** relation entre budget, note critique (*Rotten Tomatoes*) et recettes mondiales.
- **Films sans suite :** recensement des familles de personnages limitées à un unique long-métrage.

## Principaux résultats chiffrés

| Franchise | Films | Taux de succès (*Break Even*) | Recettes mondiales moyennes | Recettes médianes | Score Rotten Tomatoes moyen |
| :--- | :-: | :-: | :-: | :-: | :-: |
| **Marvel** | 72 | **66,7 %** (48/72) | **621,6 M USD** | 531,6 M USD | **65,2 %** |
| **DC** | 41 | **43,9 %** (18/41) | **369,2 M USD** | 266,9 M USD | **57,6 %** |

*Top 3 mondial du jeu de données : Avengers: Endgame (2,80 Md USD), Avengers: Infinity War (2,05 Md USD) et Spider-Man: No Way Home (1,92 Md USD).*

## Structure du dépôt

```text
dc-vs-marvel-boxoffice-analysis/
├── analyse_dc_marvel.nb                # Notebook Wolfram Mathematica original (nettoyé)
├── analyse_dc_marvel.ipynb             # Notebook Python/Pandas/Matplotlib (Colab-ready)
├── src/
│   └── analyse_box_office.py           # Script CLI autonome (Python 3 stdlib, 0 dépendance)
├── Base/
│   └── dc_marvel_movie_performance-1.csv # Jeu de données nettoyé (113 films, UTF-8)
├── requirements.txt
├── .gitignore
└── README.md
```

## Exécution rapide

### 1. Script CLI Python (sans aucune installation de librairie)
```bash
python3 src/analyse_box_office.py --top 10
```

### 2. Notebook Jupyter / Google Colab
```bash
pip install -r requirements.txt
jupyter notebook analyse_dc_marvel.ipynb
```

### 3. Notebook Wolfram Mathematica
Ouvrir `analyse_dc_marvel.nb` depuis la racine du projet : le chemin relatif `Base/dc_marvel_movie_performance-1.csv` fonctionne directement sans modification.
