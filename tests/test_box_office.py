import unittest
from pathlib import Path

from src.analyse_box_office import DEFAULT_CSV, load_movies, parse_currency, pearson_corr


class TestBoxOfficeAnalysis(unittest.TestCase):
    def test_stdlib_cli_loader_and_helpers(self) -> None:
        self.assertEqual(parse_currency("$1,250,000"), 1250000.0)
        self.assertIsNone(parse_currency("NA"))
        self.assertAlmostEqual(pearson_corr([1, 2, 3], [2, 4, 6]), 1.0, places=5)

        movies = load_movies(DEFAULT_CSV)
        self.assertEqual(len(movies), 113)
        self.assertEqual(sum(1 for m in movies if m["franchise"] == "Marvel"), 72)
        self.assertEqual(sum(1 for m in movies if m["franchise"] == "DC"), 41)

    def test_advanced_stats_and_ml_profitability(self) -> None:
        try:
            from src.advanced_analytics import run_full_analysis
        except ImportError:
            self.skipTest("scipy/sklearn non installés")

        res = run_full_analysis(DEFAULT_CSV)
        self.assertEqual(res["n_films"], 113)
        st = res["statistical_tests"]
        # Résultats statistiques vérifiés : l'effet MCU et la Superhero Fatigue post-2019 sont significatifs
        self.assertLess(st["mann_whitney_infl_gross_mcu_vs_non_mcu_marvel"]["p_value"], 0.001)
        self.assertLess(st["mann_whitney_superhero_fatigue_golden_vs_post2020"]["p_value"], 0.01)
        self.assertLess(st["fisher_profitability_marvel_vs_dc"]["p_value"], 0.05)

        ml = res["ml_profitability"]
        best = ml["best_model"]
        self.assertGreater(ml["cv_models"][best]["cv_roc_auc"], 0.80)


if __name__ == "__main__":
    unittest.main()
