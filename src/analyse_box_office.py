#!/usr/bin/env python3
"""Analyse des performances au box-office des films DC et Marvel (1978-2024).

Script autonome sans dépendance externe reproduisant les indicateurs clés
du projet (franchises, taux de rentabilité, ROI ajusté de l'inflation,
corrélation budget / critique / recettes et top films).
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

DEFAULT_CSV = Path(__file__).resolve().parent.parent / "Base" / "dc_marvel_movie_performance-1.csv"


def parse_currency(value: str) -> float | None:
    cleaned = (value or "").replace("$", "").replace(",", "").strip()
    if not cleaned or cleaned.upper() == "NA":
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def parse_float(value: str) -> float | None:
    cleaned = (value or "").replace("%", "").replace(",", ".").strip()
    if not cleaned or cleaned.upper() == "NA":
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def pearson_corr(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return float("nan")
    mx, my = statistics.mean(xs), statistics.mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
    return num / den if den else float("nan")


def load_movies(csv_path: Path) -> list[dict]:
    movies = []
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if not (row.get("Film") or "").strip():
                continue
            movies.append({
                "film": row["Film"].strip(),
                "year": int(row["Year"]) if row.get("Year", "").strip().isdigit() else None,
                "franchise": row.get("Franchise", "").strip(),
                "distributor": row.get("Distributor", "").strip(),
                "character_family": row.get("Character Family", "").strip(),
                "worldwide": parse_currency(row.get("Box office gross Worldwide", "")),
                "budget": parse_currency(row.get("Budget", "")),
                "infl_worldwide": parse_currency(row.get("Inflation Adjusted Worldwide Gross", "")),
                "infl_budget": parse_currency(row.get("Inflation Adjusted Budget", "")),
                "rt_score": parse_float(row.get("Rotten Tomatoes Critic Score", "")),
                "gross_to_budget": parse_float(row.get("Gross to Budget", "")),
                "break_even": row.get("Break Even", "").strip(),
            })
    return movies


def print_report(movies: list[dict], top_n: int = 10) -> None:
    print(f"=== ANALYSE BOX-OFFICE DC vs MARVEL ({len(movies)} films) ===\n")

    print("1. Comparaison par franchise")
    print("-" * 78)
    print(f"{'Franchise':<10} {'Films':>5} {'Succès':>12} {'Moy. WW':>11} {'Méd. WW':>11} {'Moy. Bud':>10} {'Moy. RT':>8}")
    print("-" * 78)
    for fran in ("Marvel", "DC"):
        sub = [m for m in movies if m["franchise"] == fran]
        ww = [m["worldwide"] for m in sub if m["worldwide"] is not None]
        bud = [m["budget"] for m in sub if m["budget"] is not None]
        rt = [m["rt_score"] for m in sub if m["rt_score"] is not None]
        ok = sum(1 for m in sub if m["break_even"].lower() == "success")
        pct = (ok / len(sub) * 100) if sub else 0.0
        print(
            f"{fran:<10} {len(sub):>5d} {f'{ok}/{len(sub)} ({pct:.1f}%)':>12} "
            f"{f'${statistics.mean(ww)/1e6:.1f}M':>11} {f'${statistics.median(ww)/1e6:.1f}M':>11} "
            f"{f'${statistics.mean(bud)/1e6:.1f}M':>10} {f'{statistics.mean(rt):.1f}%':>8}"
        )

    print(f"\n2. Top {top_n} des recettes mondiales (box-office brut)")
    print("-" * 78)
    ranked = sorted([m for m in movies if m["worldwide"] is not None], key=lambda m: m["worldwide"], reverse=True)
    for idx, m in enumerate(ranked[:top_n], start=1):
        rt_str = f"{m['rt_score']:.0f}%" if m["rt_score"] is not None else "N/A"
        print(f"  {idx:2d}. {m['film']:<38} ({m['year']}, {m['franchise']:<6})  ${m['worldwide']/1e6:7.1f}M  | RT: {rt_str}")

    print("\n3. Top 5 des distributeurs (nombre de films & taux de succès)")
    print("-" * 78)
    by_dist: dict[str, list[dict]] = defaultdict(list)
    for m in movies:
        if m["distributor"]:
            by_dist[m["distributor"]].append(m)
    for dist, sub in sorted(by_dist.items(), key=lambda kv: len(kv[1]), reverse=True)[:5]:
        ok = sum(1 for m in sub if m["break_even"].lower() == "success")
        ww_avg = statistics.mean(m["worldwide"] for m in sub if m["worldwide"] is not None)
        print(f"  - {dist:<32} : {len(sub):2d} films | succès {ok:2d}/{len(sub):2d} ({ok/len(sub)*100:5.1f}%) | moy. ${ww_avg/1e6:.1f}M")

    print("\n4. Corrélations de Pearson")
    print("-" * 78)
    pairs_bw = [(m["budget"], m["worldwide"]) for m in movies if m["budget"] and m["worldwide"]]
    pairs_rw = [(m["rt_score"], m["worldwide"]) for m in movies if m["rt_score"] is not None and m["worldwide"]]
    pairs_ibw = [(m["infl_budget"], m["infl_worldwide"]) for m in movies if m["infl_budget"] and m["infl_worldwide"]]
    print(f"  - Budget vs Box-Office mondial             : r = {pearson_corr([a for a, _ in pairs_bw], [b for _, b in pairs_bw]):.3f}")
    print(f"  - Budget vs Box-Office (ajustés inflation) : r = {pearson_corr([a for a, _ in pairs_ibw], [b for _, b in pairs_ibw]):.3f}")
    print(f"  - Score Rotten Tomatoes vs Box-Office      : r = {pearson_corr([a for a, _ in pairs_rw], [b for _, b in pairs_rw]):.3f}")

    print("\n5. Familles de personnages sans suite (1 seul film recensé)")
    print("-" * 78)
    fam_counts = Counter(m["character_family"] for m in movies if m["character_family"])
    singles = sorted(fam for fam, cnt in fam_counts.items() if cnt == 1)
    print(f"  {len(singles)} familles avec un unique film : {', '.join(singles[:12])}" + ("..." if len(singles) > 12 else ""))


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyse box-office DC vs Marvel (1978-2024).")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="Chemin vers le fichier CSV.")
    parser.add_argument("--top", type=int, default=10, help="Nombre de films dans le classement (défaut : 10).")
    args = parser.parse_args()
    movies = load_movies(args.csv)
    print_report(movies, top_n=args.top)


if __name__ == "__main__":
    main()
