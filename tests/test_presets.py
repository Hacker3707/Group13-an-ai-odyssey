import json
import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from algorithms.ibwoa import ImprovedBinaryWOASolver
from models.knapsack_model import KnapsackModel
from models.preset_manager import (
    BUILTIN_PRESETS,
    MECHANISM_KEYS,
    PresetError,
    PresetStore,
    build_builtin_solver,
    profile_from_solver,
)
from knapsack.problem__0_1 import KnapsackInstance

DATASETS = Path(__file__).resolve().parents[1] / "data" / "datasets"
SMALL = DATASETS / "small_n10_uncorrelated.json"
MEDIUM = DATASETS / "knapsack_n50_uncorrelated.json"

ALL_OFF = {key: False for key in MECHANISM_KEYS}
LS_STEPS_ON = {"local_search_fill": True, "local_search_align": True}


def builtin(code):
    return next(p for p in BUILTIN_PRESETS if p.code == code)


class TempStoreMixin:
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "custom_presets.json"
        self.store = PresetStore(self.path)

    def tearDown(self):
        self.tmp.cleanup()


class TestBuiltinProfiles(unittest.TestCase):
    def test_ibwoa5_profile_matches_proposal_table(self):
        self.assertEqual(builtin("IBWOA-5").mechanisms, {
            **ALL_OFF,
            "two_stage_repair": True,
            "nonlinear_convergence": True,
            "bit_mutation": True,
        })

    def test_profiles_are_read_from_the_real_solver(self):
        for preset in BUILTIN_PRESETS:
            solver = build_builtin_solver(preset.solver_key)
            self.assertEqual(preset.mechanisms, profile_from_solver(solver), preset.code)

    def test_extra_variants_show_inherited_mechanisms(self):
        ibwoa6 = builtin("IBWOA-6").mechanisms
        self.assertTrue(ibwoa6["restart"])
        for key in ("two_stage_repair", "nonlinear_convergence", "bit_mutation"):
            self.assertTrue(ibwoa6[key])
        self.assertEqual(builtin("IBWOA-9").mechanisms, {
            **ibwoa6, "local_search": True, **LS_STEPS_ON,
        })

    def test_global_best_archive_is_not_best_elitism(self):
        self.assertEqual(builtin("BWOA").mechanisms, ALL_OFF)
        self.assertEqual(
            builtin("IBWOA-8").mechanisms,
            {**builtin("IBWOA-5").mechanisms, "vector_coefficients": True},
        )
        self.assertNotIn("Binary Vector WOA", {preset.name for preset in BUILTIN_PRESETS})
        users = [p.code for p in BUILTIN_PRESETS if p.mechanisms["best_elitism"]]
        self.assertEqual(users, ["IBWOA-10"])

    def test_usage_map(self):
        usage = PresetStore(Path(tempfile.gettempdir()) / "missing_presets.json").usage_map()
        self.assertEqual(usage["v_shaped"], ["IBWOA-1", "IBWOA-4"])
        self.assertEqual(usage["restart"], ["IBWOA-6", "IBWOA-9"])
        self.assertEqual(usage["local_search"], ["IBWOA-7", "IBWOA-9"])
        self.assertIn("IBWOA-10", usage["two_stage_repair"])
        self.assertNotIn("IBWOA-3A", usage["bit_mutation"])


class TestPresetStore(TempStoreMixin, unittest.TestCase):
    MECHS = {
        "two_stage_repair": True, "nonlinear_convergence": True, "bit_mutation": True,
        "local_search": True, "best_elitism": True,
    }

    def test_create_persists_and_reloads(self):
        preset = self.store.create(
            "My IBWOA-11",
            self.MECHS,
            {"population_size": 80, "max_iterations": 9, "b": 1.4},
            base_preset="IBWOA-5 Repair + Nonlinear + Mutation",
        )
        reloaded = PresetStore(self.path)
        self.assertEqual([p.name for p in reloaded.custom_presets()], ["My IBWOA-11"])
        again = reloaded.get(preset.id)
        self.assertEqual(again.mechanisms, {**ALL_OFF, **self.MECHS, **LS_STEPS_ON})
        self.assertEqual(again.parameters["b"], 1.4)
        self.assertNotIn("population_size", again.parameters)
        self.assertNotIn("max_iterations", again.parameters)
        self.assertEqual(again.base_preset, "IBWOA-5 Repair + Nonlinear + Mutation")
        data = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(data["schema_version"], 1)
        self.assertNotIn("population_size", data["presets"][0]["parameters"])
        self.assertNotIn("max_iterations", data["presets"][0]["parameters"])

    def test_legacy_run_settings_are_ignored_and_removed_on_save(self):
        preset = self.store.create("Legacy", {}, {"b": 1.2})
        data = json.loads(self.path.read_text(encoding="utf-8"))
        data["presets"][0]["parameters"].update({
            "population_size": 11,
            "max_iterations": 17,
        })
        self.path.write_text(json.dumps(data), encoding="utf-8")

        reloaded = PresetStore(self.path)
        legacy = reloaded.get(preset.id)
        self.assertEqual(legacy.parameters["b"], 1.2)
        self.assertNotIn("population_size", legacy.parameters)
        self.assertNotIn("max_iterations", legacy.parameters)

        reloaded.update(preset.id, "Legacy", {}, {"b": 1.3})
        saved = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertNotIn("population_size", saved["presets"][0]["parameters"])
        self.assertNotIn("max_iterations", saved["presets"][0]["parameters"])

    def test_solver_kwargs_map_every_mechanism(self):
        preset = self.store.create(
            "Mapped",
            {
                **self.MECHS,
                "restart": True,
                "cosine_convergence": True,
                "chaotic_initialization": True,
                "opposition_initialization": True,
            },
            {
                "mutation_rate": 0.05,
                "restart_after": 7,
                "restart_fraction": 0.3,
                "local_search_passes": 4,
                "b": 1.5,
            },
        )
        solver = preset.build_solver(seed=3, population_size=12, max_iterations=23)
        self.assertIsInstance(solver, ImprovedBinaryWOASolver)
        result = solver.solve(KnapsackInstance([1, 2, 3], [3, 5, 6], 3))
        self.assertEqual(profile_from_solver(solver), {
            **ALL_OFF, **self.MECHS, **LS_STEPS_ON, "restart": True,
            "cosine_convergence": True,
            "chaotic_initialization": True,
            "opposition_initialization": True,
        })
        self.assertTrue(result.metadata["cosine_convergence"])
        self.assertGreater(result.best_value, 0)
        self.assertEqual((solver.mutation_rate, solver.restart_after, solver.restart_fraction,
                          solver.local_search_passes, solver.population_size,
                          solver.max_iterations, solver.b, solver.seed),
                         (0.05, 7, 0.3, 4, 12, 23, 1.5, 3))

    def test_disabled_mechanisms_do_not_leak_parameters(self):
        preset = self.store.create("Lean", {"two_stage_repair": True}, {"mutation_rate": 0.2})
        kwargs = preset.solver_kwargs()
        self.assertIsNone(kwargs["restart_after"])
        self.assertIsNone(kwargs["mutation_rate"])

    def test_names_must_be_unique_and_builtins_are_read_only(self):
        self.store.create("A", {}, {})
        for name in ("a", "IBWOA-5", "Original Binary WOA", "IBWOA-9 · Restart + Local Search", " "):
            with self.assertRaises(PresetError):
                self.store.create(name, {}, {})
        with self.assertRaises(PresetError):
            self.store.update("IBWOA-5 Repair + Nonlinear + Mutation", "X", {}, {})
        with self.assertRaises(PresetError):
            self.store.delete("Original Binary WOA")

    def test_invalid_parameters_are_rejected(self):
        with self.assertRaises(PresetError):
            self.store.create("Bad b", {}, {"b": 0})
        with self.assertRaises(PresetError):
            self.store.create("Bad fraction", {"restart": True}, {"restart_fraction": 0})
        self.assertEqual(self.store.custom_presets(), [])

    def test_update_and_delete_custom(self):
        preset = self.store.create("Editable", {"bit_mutation": True}, {})
        updated = self.store.update(preset.id, "Edited", {"local_search": True}, {})
        self.assertEqual(updated.id, preset.id)
        self.assertEqual(PresetStore(self.path).get(preset.id).mechanisms,
                         {**ALL_OFF, "local_search": True, **LS_STEPS_ON})
        self.store.delete(preset.id)
        self.assertEqual(PresetStore(self.path).custom_presets(), [])

    def test_corrupt_file_is_backed_up(self):
        self.path.write_text("{ not json", encoding="utf-8")
        store = PresetStore(self.path)
        self.assertEqual(store.custom_presets(), [])
        self.assertIsNotNone(store.load_warning)
        self.assertTrue(list(self.path.parent.glob("custom_presets.corrupt-*.json")))

    def test_invalid_entry_is_skipped_but_kept_in_file(self):
        good = self.store.create("Good", {}, {})
        data = json.loads(self.path.read_text(encoding="utf-8"))
        data["presets"].append({"id": "custom:bad", "name": "Bad", "parameters": {"b": 0}})
        self.path.write_text(json.dumps(data), encoding="utf-8")
        store = PresetStore(self.path)
        self.assertEqual([p.id for p in store.custom_presets()], [good.id])
        store.create("Another", {}, {})
        names = [item["name"] for item in json.loads(self.path.read_text(encoding="utf-8"))["presets"]]
        self.assertIn("Bad", names)


class TestCustomPresetExecution(TempStoreMixin, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.model = KnapsackModel()

    def test_custom_preset_runs_the_real_solver(self):
        same_as_9 = self.store.create("Copy of IBWOA-9", builtin("IBWOA-9").mechanisms, {})
        result = self.model.run_woa_experiment(
            MEDIUM, presets=[builtin("IBWOA-9"), same_as_9], run_count=3, seed=11,
        )
        by_variant = {}
        for run in result["runs"]:
            by_variant.setdefault(run["variant"], []).append(run)
        ours, reference = by_variant["Copy of IBWOA-9"], by_variant["IBWOA-9 Restart + Local Search"]
        self.assertEqual([r["seed"] for r in ours], [11, 12, 13])
        self.assertEqual([r["convergence_history"] for r in ours],
                         [r["convergence_history"] for r in reference])
        self.assertTrue(all(r["metadata"]["local_search"] for r in ours))
        self.assertEqual(ours[0]["preset_kind"], "custom")

    def test_all_off_custom_reproduces_original_bwoa(self):
        all_off = self.store.create("All off", {}, {})
        result = self.model.run_woa_experiment(
            MEDIUM, ["Original Binary WOA"], presets=[all_off], run_count=2, seed=5,
        )
        histories = {}
        for run in result["runs"]:
            histories.setdefault(run["variant"], []).append(run["convergence_history"])
        self.assertEqual(histories["All off"], histories["Original Binary WOA"])

    def test_mechanisms_change_behaviour(self):
        plain = self.store.create("Plain", {})
        repaired = self.store.create("Repaired", {"two_stage_repair": True})
        result = self.model.run_woa_experiment(
            MEDIUM,
            presets=[plain, repaired],
            run_count=3,
            seed=0,
            max_iterations=30,
        )
        summary = result["summary_by_algorithm"]
        self.assertNotEqual(summary["Plain"]["mean_value"], summary["Repaired"]["mean_value"])
        self.assertEqual(result["runs"][0]["max_iterations"], 30)

    def test_results_keep_the_configuration_used_at_run_time(self):
        preset = self.store.create("Snapshot me", {"bit_mutation": True},
                                   {"b": 1.2})
        result = self.model.run_woa_experiment(
            SMALL,
            presets=[preset],
            run_count=2,
            seed=40,
            population_size=6,
            max_iterations=4,
        )
        self.store.update(preset.id, "Snapshot me", {"local_search": True}, {})
        self.store.delete(preset.id)

        snapshot = result["runs"][0]["preset"]
        self.assertEqual(snapshot["preset_name"], "Snapshot me")
        self.assertEqual(snapshot["preset_kind"], "custom")
        self.assertEqual(snapshot["mechanism_profile"], {**ALL_OFF, "bit_mutation": True})
        self.assertEqual(snapshot["parameters"]["b"], 1.2)
        self.assertNotIn("population_size", snapshot["parameters"])
        self.assertNotIn("max_iterations", snapshot["parameters"])
        experiment = result["experiment"]
        self.assertEqual((experiment["base_seed"], experiment["run_count"]), (40, 2))
        self.assertEqual(
            (experiment["population_size"], experiment["max_iterations"]),
            (6, 4),
        )
        self.assertEqual(
            (result["runs"][0]["population_size"], result["runs"][0]["max_iterations"]),
            (6, 4),
        )
        self.assertEqual(experiment["presets"][0]["preset_id"], preset.id)

        path = self.model.save_experiment_record(result, Path(self.tmp.name) / "logs")
        saved = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(saved["runs"][1]["seed"], 41)
        self.assertEqual(saved["runs"][1]["preset"]["mechanism_profile"]["bit_mutation"], True)

    def test_builtin_snapshot_reflects_run_parameters(self):
        result = self.model.run_woa_experiment(
            SMALL, ["IBWOA-6 Restart"], run_count=1, seed=1, population_size=5, max_iterations=3,
        )
        snapshot = result["runs"][0]["preset"]
        self.assertEqual(snapshot["preset_kind"], "builtin")
        self.assertTrue(snapshot["mechanism_profile"]["restart"])
        self.assertEqual(result["experiment"]["population_size"], 5)
        self.assertEqual(result["experiment"]["max_iterations"], 3)
        self.assertNotIn("population_size", snapshot["parameters"])
        self.assertNotIn("max_iterations", snapshot["parameters"])


class TestPresetPanelAndController(TempStoreMixin, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        super().setUp()
        from controllers.main_controller import MainController
        from views.main_window import MainWindow
        self.window = MainWindow()
        from models.experiment_store import ExperimentStore
        self.controller = MainController(self.window, self.store, ExperimentStore(Path(self.tmp.name) / "logs"))
        self.window.algorithm_family_combo.setCurrentText("WOA")
        self.panel = self.window.preset_panel

    def test_focus_change_keeps_checked_presets(self):
        ids = ["IBWOA-3A Nonlinear Convergence", "IBWOA-5 Repair + Nonlinear + Mutation",
               "IBWOA-10 Best Elitism"]
        self.panel.set_checked(ids)
        self.panel.focus_preset(ids[1])
        self.panel.focus_preset("IBWOA-1 V-shaped")
        self.panel.focus_preset(ids[1])
        self.assertEqual(self.window.selected_preset_ids(), ids)
        self.assertEqual(self.panel.focused_preset_id(), ids[1])
        shown = {key: label.text() for key, label in self.panel._status_labels.items()}
        self.assertEqual(shown["two_stage_repair"], "ON")
        self.assertEqual(shown["v_shaped"], "OFF")
        self.assertEqual(shown["best_elitism"], "OFF")
        self.assertIn("cosine_convergence", self.panel._status_labels)
        table = self.panel.mechanism_table
        rows = {
            table.item(row, 0).text(): row
            for row in range(table.rowCount())
            if table.item(row, 0) is not None
        }
        self.assertLess(rows["CONVERGENCE CONTROL"], rows["Cosine convergence"])
        self.assertLess(rows["Cosine convergence"], rows["POPULATION & SOLUTION MANAGEMENT"])

    def test_builtin_cannot_be_edited_from_the_panel(self):
        self.panel.focus_preset("IBWOA-5 Repair + Nonlinear + Mutation")
        self.assertFalse(self.panel.edit_button.isEnabled())
        self.assertFalse(self.panel.delete_button.isEnabled())

    def test_create_preset_from_panel_and_run_it(self):
        self.panel.focus_preset("IBWOA-5 Repair + Nonlinear + Mutation")
        self.panel._start_create()
        self.panel._editor_checks["local_search"].setChecked(True)
        self.panel._editor_checks["best_elitism"].setChecked(True)
        self.panel._editor_checks["cosine_convergence"].setChecked(True)
        self.window.population_size_spin.setValue(6)
        self.window.max_iterations_spin.setValue(5)
        self.assertNotIn("population_size", self.panel.editor_values()[1])
        self.assertNotIn("max_iterations", self.panel.editor_values()[1])
        self.panel.name_edit.setText("My IBWOA-11")
        self.panel._request_save()

        created = PresetStore(self.path).custom_presets()
        self.assertEqual([p.name for p in created], ["My IBWOA-11"])
        self.assertEqual(created[0].mechanisms, {
            **ALL_OFF, "two_stage_repair": True, "nonlinear_convergence": True,
            "bit_mutation": True, "local_search": True, "best_elitism": True,
            "cosine_convergence": True, **LS_STEPS_ON,
        })
        self.assertTrue(created[0].build_solver(seed=7).cosine_convergence)
        self.assertFalse(self.panel.is_editing())
        self.assertEqual(self.panel.focused_preset_id(), created[0].id)

        from models.woa_experiment_worker import WOAExperimentWorker
        results = []
        worker = WOAExperimentWorker(
            self.controller.model,
            SMALL,
            [created[0]],
            2,
            7,
            save_record=False,
            population_size=self.window.selected_population_size(),
            max_iterations=self.window.selected_max_iterations(),
        )
        worker.finished_signal.connect(results.append)
        worker.run()
        self.window.show_experiment_results(results[0])
        self.assertEqual(self.window.algorithm_comparison_table.item(0, 1).text(), "My IBWOA-11")
        self.assertEqual(self.window.algorithm_history_table.rowCount(), 1)
        self.assertEqual(results[0]["experiment"]["population_size"], 6)
        self.assertEqual(results[0]["experiment"]["max_iterations"], 5)


if __name__ == "__main__":
    unittest.main()
