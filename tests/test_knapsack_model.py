import unittest
from pathlib import Path

from controllers.main_controller import MainController
from models.knapsack_model import KnapsackModel
from views.main_window import MainWindow


DATASETS = Path(__file__).resolve().parents[1] / "data" / "datasets"


class TestWOAExperimentModel(unittest.TestCase):
    def setUp(self):
        self.model = KnapsackModel()
        self.dataset = DATASETS / "small_n10_uncorrelated.json"

    def test_runs_selected_woa_variants_and_summarizes_results(self):
        result = self.model.run_woa_experiment(
            self.dataset,
            ["Original Binary WOA", "IBWOA-4 Combined", "IBWOA-10 Best Elitism"],
            run_count=2,
            seed=17,
            population_size=4,
            max_iterations=3,
        )

        self.assertEqual(len(result["runs"]), 6)
        self.assertEqual(
            [run["algorithm"] for run in result["runs"]],
            ["Binary WOA"] * 2
            + ["IBWOA-4 Combined"] * 2
            + ["IBWOA-10 Best Elitism"] * 2,
        )
        self.assertEqual(
            [run["seed"] for run in result["runs"]],
            [17, 18, 17, 18, 17, 18],
        )
        self.assertTrue(all(run["population_size"] == 4 for run in result["runs"]))
        self.assertTrue(all(run["max_iterations"] == 3 for run in result["runs"]))
        self.assertTrue(all(run["feasible"] for run in result["runs"]))
        self.assertEqual(
            result["experiment"]["population_size"],
            4,
        )
        self.assertEqual(result["experiment"]["max_iterations"], 3)
        self.assertEqual(result["summary"]["best_value"], max(
            run["best_value"] for run in result["runs"]
        ))
        self.assertTrue(result["summary"]["feasibility_rate"].endswith("%"))
        self.assertIn("solution", result["best_run"])
        self.assertEqual(
            set(result["summary_by_algorithm"]),
            {"Original Binary WOA", "IBWOA-4 Combined", "IBWOA-10 Best Elitism"},
        )
        self.assertEqual(
            result["summary_by_algorithm"]["IBWOA-4 Combined"]["runs"], 2
        )

    def test_rejects_unknown_variant_before_running(self):
        with self.assertRaisesRegex(ValueError, "Unsupported WOA variant"):
            self.model.run_woa_experiment(self.dataset, ["Not a solver"])

    def test_runs_every_variant_exposed_by_the_model(self):
        result = self.model.run_woa_experiment(
            self.dataset,
            self.model.WOA_VARIANTS,
            run_count=1,
            seed=23,
            population_size=3,
            max_iterations=1,
        )

        self.assertEqual(len(result["runs"]), len(self.model.WOA_VARIANTS))
        self.assertTrue(all(run["feasible"] for run in result["runs"]))
        by_variant = {run["variant"]: run["metadata"] for run in result["runs"]}
        self.assertTrue(by_variant["IBWOA-3A Nonlinear Convergence"]["nonlinear_convergence"])
        self.assertFalse(by_variant["IBWOA-3A Nonlinear Convergence"]["bit_mutation"])
        self.assertFalse(by_variant["IBWOA-3B Bit Mutation"]["nonlinear_convergence"])
        self.assertTrue(by_variant["IBWOA-3B Bit Mutation"]["bit_mutation"])
        self.assertTrue(by_variant["IBWOA-3C Nonlinear + Mutation"]["nonlinear_convergence"])
        self.assertTrue(by_variant["IBWOA-3C Nonlinear + Mutation"]["bit_mutation"])

    def test_controller_variant_names_match_model_validation(self):
        self.assertEqual(
            set(MainWindow.WOA_VARIANTS),
            set(MainController.WOA_VARIANT_NAMES),
        )
        self.assertEqual(
            set(MainController.WOA_VARIANT_NAMES.values()),
            set(self.model.WOA_VARIANTS),
        )

    def test_rejects_empty_or_zero_run_experiments(self):
        with self.assertRaisesRegex(ValueError, "at least one"):
            self.model.run_woa_experiment(self.dataset, [])
        with self.assertRaisesRegex(ValueError, "run_count"):
            self.model.run_woa_experiment(
                self.dataset, ["IBWOA-1 V-shaped"], run_count=0
            )

    def test_standard_benchmark_returns_per_algorithm_rows(self):
        result = self.model.run_standard_benchmark(
            [self.dataset],
            runs=1,
            seed=9,
            population_size=3,
            max_iterations=2,
            timeout=2.0,
        )

        self.assertEqual(result["dataset_count"], 1)
        self.assertEqual(
            {row["algorithm"] for row in result["runs"]},
            {"Original Backtracking", "Binary WOA"},
        )
        self.assertEqual(len(result["summary"]), 2)
        self.assertTrue(all(row["feasible"] for row in result["runs"]))

    def test_standard_benchmark_dataset_list_excludes_n500(self):
        datasets = self.model.list_standard_benchmark_datasets()

        self.assertTrue(datasets)
        self.assertTrue(all("_n500_" not in path.name for path in datasets))


class TestHybridExperimentModel(unittest.TestCase):
    def setUp(self):
        self.model = KnapsackModel()
        self.dataset = DATASETS / "small_n10_uncorrelated.json"

    def test_runs_selected_hybrid_variants_and_summarizes_results(self):
        from algorithms.ibwoa_btrack__combined import build_all_hybrid_variants

        variants = list(build_all_hybrid_variants(
            population_size=4,
            max_iterations=2,
            seed=17,
        ))
        result = self.model.run_hybrid_experiment(
            self.dataset,
            variants,
            run_count=2,
            seed=17,
            population_size=4,
            max_iterations=2,
            timeout=5.0,
        )

        self.assertEqual(len(result["runs"]), len(variants) * 2)
        self.assertEqual(
            [run["variant"] for run in result["runs"]],
            [variant for variant in variants for _ in range(2)],
        )
        self.assertEqual(
            [run["seed"] for run in result["runs"][:2]],
            [17, 18],
        )
        self.assertTrue(all(run["feasible"] for run in result["runs"]))
        self.assertTrue(all(
            run["family"] == "Hybrid Backtracking + WOA"
            for run in result["runs"]
        ))
        self.assertEqual(
            result["experiment"]["family"],
            "Hybrid Backtracking + WOA",
        )
        self.assertEqual(set(result["summary_by_algorithm"]), set(variants))

    def test_rejects_unknown_or_empty_hybrid_variant_selection(self):
        with self.assertRaisesRegex(ValueError, "Unsupported Hybrid variant"):
            self.model.run_hybrid_experiment(self.dataset, ["Not a hybrid"])
        with self.assertRaisesRegex(ValueError, "at least one"):
            self.model.run_hybrid_experiment(self.dataset, [])


if __name__ == "__main__":
    unittest.main()
