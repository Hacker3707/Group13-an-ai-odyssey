"""Giải mã random-key: vị trí thực là thứ tự ưu tiên, cho vật vào túi theo kiểu tham lam."""
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from algorithms.ibwoa import ImprovedBinaryWOASolver
from knapsack.problem__0_1 import KnapsackInstance
from models.preset_manager import PresetError, PresetStore, normalize_mechanisms, profile_from_solver

DATASETS = Path(__file__).resolve().parents[1] / "data" / "datasets"


def load(name):
    return KnapsackInstance.from_dict(json.loads((DATASETS / name).read_text(encoding="utf-8")))


class TestDecode(unittest.TestCase):
    def setUp(self):
        self.inst = KnapsackInstance([4, 3, 5, 2, 6], [8, 3, 9, 1, 6], 10)

    def test_items_are_taken_in_position_order(self):
        solver = ImprovedBinaryWOASolver(random_key=True)
        # Thứ tự xét: vật 3, 0, 2, 4, 1 -> lấy 3 (w=2), 0 (w=4), bỏ 2 (w=5 > 4 còn lại), bỏ 4, lấy 1 (w=3).
        position = np.array([0.82, 0.15, 0.67, 0.93, 0.31])
        self.assertEqual(solver._random_key_decode(position, self.inst).tolist(), [1, 1, 0, 1, 0])

    def test_decoded_solution_is_feasible_and_full(self):
        solver = ImprovedBinaryWOASolver(random_key=True)
        rng = np.random.default_rng(0)
        for _ in range(200):
            sol = solver._random_key_decode(rng.uniform(-6, 6, 5), self.inst)
            load = int(np.dot(self.inst.w, sol))
            self.assertLessEqual(load, self.inst.C)
            spare = self.inst.C - load
            self.assertFalse(any(not sol[i] and self.inst.w[i] <= spare for i in range(5)))

    def test_ratio_bias_breaks_ties_by_value_per_weight(self):
        solver = ImprovedBinaryWOASolver(random_key=True, random_key_ratio=True)
        # Vị trí bằng nhau thì ưu tiên v/w cao: vật 0 (2,0) và vật 2 (1,8) trước.
        sol = solver._random_key_decode(np.zeros(5), self.inst)
        self.assertEqual(sol.tolist(), [1, 0, 1, 0, 0])

    def test_solver_returns_valid_solutions(self):
        inst = load("knapsack_n50_uncorrelated.json")
        for ratio in (False, True):
            for seed in range(3):
                r = ImprovedBinaryWOASolver(seed=seed, random_key=True, random_key_ratio=ratio,
                                            bit_mutation=True, restart_after=10).solve(inst)
                x = np.array([int(i in set(r.selected_items)) for i in inst.ids], dtype=np.int8)
                self.assertTrue(inst.is_feasible(x))
                self.assertEqual(inst.value(x), r.best_value)
                self.assertTrue(r.metadata["random_key"])

    def test_v_shaped_and_random_key_are_exclusive(self):
        with self.assertRaises(ValueError):
            ImprovedBinaryWOASolver(v_shaped=True, random_key=True)

    def test_default_decoding_is_unchanged(self):
        inst = load("knapsack_n50_uncorrelated.json")
        a = ImprovedBinaryWOASolver(seed=4).solve(inst)
        b = ImprovedBinaryWOASolver(seed=4, random_key=False, random_key_ratio=True).solve(inst)
        self.assertEqual(a.convergence_history, b.convergence_history)


class TestPresets(unittest.TestCase):
    def test_profile_and_kwargs(self):
        solver = ImprovedBinaryWOASolver(random_key=True, random_key_ratio=True)
        profile = profile_from_solver(solver)
        self.assertTrue(profile["random_key"] and profile["random_key_ratio"])
        self.assertFalse(normalize_mechanisms({"random_key_ratio": True})["random_key_ratio"])
        with tempfile.TemporaryDirectory() as tmp:
            store = PresetStore(Path(tmp) / "custom_presets.json")
            preset = store.create("RK", {"random_key": True, "random_key_ratio": True}, {})
            built = preset.build_solver(seed=0)
            self.assertTrue(built.random_key and built.random_key_ratio)
            with self.assertRaises(PresetError):
                store.create("Bad", {"random_key": True, "v_shaped": True}, {})


class TestPanel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def test_toggles_follow_each_other(self):
        from controllers.main_controller import MainController
        from models.experiment_store import ExperimentStore
        from views.main_window import MainWindow
        with tempfile.TemporaryDirectory() as tmp:
            window = MainWindow()
            MainController(window, PresetStore(Path(tmp) / "p.json"), ExperimentStore(Path(tmp) / "logs"))
            window.algorithm_family_combo.setCurrentText("WOA")
            panel = window.preset_panel
            panel.focus_preset("Original Binary WOA")
            panel._start_create()
            checks = panel._editor_checks
            self.assertFalse(checks["random_key_ratio"].isEnabled())
            checks["random_key"].setChecked(True)
            self.assertTrue(checks["random_key_ratio"].isEnabled())
            self.assertFalse(checks["v_shaped"].isEnabled())
            checks["random_key"].setChecked(False)
            checks["v_shaped"].setChecked(True)
            self.assertFalse(checks["random_key"].isEnabled())


if __name__ == "__main__":
    unittest.main()
