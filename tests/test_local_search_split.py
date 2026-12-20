"""Local Search tách thành swap 1-1, lấp đầy tham lam và chỉnh vị trí con đầu đàn."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from algorithms.ibwoa import ImprovedBinaryWOASolver, build_extra_variants
from knapsack.problem__0_1 import KnapsackInstance
from models.preset_manager import (
    MECHANISM_KEYS,
    PresetStore,
    build_builtin_solver,
    normalize_mechanisms,
    profile_from_solver,
)

DATASETS = Path(__file__).resolve().parents[1] / "data" / "datasets"
MEDIUM = DATASETS / "knapsack_n50_uncorrelated.json"
IBWOA5 = dict(two_stage_repair=True, nonlinear_convergence=True, bit_mutation=True)


def load(path):
    return KnapsackInstance.from_dict(json.loads(path.read_text(encoding="utf-8")))


class TestSolverSteps(unittest.TestCase):
    def test_both_steps_are_on_by_default(self):
        solver = ImprovedBinaryWOASolver(local_search=True)
        self.assertTrue(solver.local_search_fill)
        self.assertTrue(solver.local_search_align)

    def test_default_equals_all_three_steps_on(self):
        inst = load(MEDIUM)
        for seed in range(3):
            a = ImprovedBinaryWOASolver(seed=seed, local_search=True, restart_after=15, **IBWOA5).solve(inst)
            b = ImprovedBinaryWOASolver(seed=seed, local_search=True, restart_after=15,
                                        local_search_fill=True, local_search_align=True, **IBWOA5).solve(inst)
            self.assertEqual(a.convergence_history, b.convergence_history)
            self.assertEqual(a.selected_items, b.selected_items)

    def test_fill_off_leaves_spare_capacity_after_swap(self):
        # Chọn vật 0 (w=5, v=5). Swap tốt nhất: bỏ vật 0, lấy vật 1 (w=4, v=7).
        # Sau swap túi còn trống 6, vừa lại vật 0: chỉ bước lấp đầy mới thêm vào.
        inst = KnapsackInstance([5, 4, 6], [5, 7, 3], 10)
        order_desc = np.argsort(-(inst.v / inst.w), kind="stable")
        start = np.array([1, 0, 0], dtype=np.int8)
        with_fill = ImprovedBinaryWOASolver(local_search=True, local_search_passes=1)
        without = ImprovedBinaryWOASolver(local_search=True, local_search_passes=1, local_search_fill=False)
        self.assertEqual(with_fill._hill_climb(start, inst, order_desc)[0].tolist(), [1, 1, 0])
        self.assertEqual(without._hill_climb(start, inst, order_desc)[0].tolist(), [0, 1, 0])

    def test_align_off_never_moves_the_leader(self):
        inst = load(MEDIUM)
        solver = ImprovedBinaryWOASolver(seed=0, local_search=True, local_search_align=False, **IBWOA5)
        with mock.patch.object(ImprovedBinaryWOASolver, "_align_position",
                               side_effect=AssertionError("align should be off")):
            result = solver.solve(inst)
        self.assertGreater(result.metadata["local_search_moves"], 0)
        self.assertFalse(result.metadata["local_search_align"])

    def test_steps_change_the_search(self):
        inst = load(MEDIUM)
        histories = set()
        for fill, align in ((True, True), (False, True), (True, False), (False, False)):
            runs = [tuple(ImprovedBinaryWOASolver(seed=s, local_search=True, restart_after=15,
                                                  local_search_fill=fill, local_search_align=align,
                                                  **IBWOA5).solve(inst).convergence_history)
                    for s in range(5)]
            histories.add(tuple(runs))
        self.assertGreater(len(histories), 1)


class TestPresetProfiles(unittest.TestCase):
    def test_builtins_keep_the_combined_local_search(self):
        for key in ("IBWOA-7 Local Search", "IBWOA-9 Restart + Local Search"):
            profile = profile_from_solver(build_builtin_solver(key, 30, 100, 0))
            self.assertTrue(profile["local_search_fill"])
            self.assertTrue(profile["local_search_align"])
        profile = profile_from_solver(build_builtin_solver("IBWOA-5 Repair + Nonlinear + Mutation", 30, 100, 0))
        self.assertFalse(profile["local_search_fill"])
        self.assertFalse(profile["local_search_align"])

    def test_missing_steps_follow_local_search(self):
        self.assertTrue(normalize_mechanisms({"local_search": True})["local_search_fill"])
        self.assertFalse(normalize_mechanisms({"local_search": False})["local_search_align"])
        off = normalize_mechanisms({"local_search": False, "local_search_fill": True})
        self.assertFalse(off["local_search_fill"])
        explicit = normalize_mechanisms({"local_search": True, "local_search_fill": False})
        self.assertFalse(explicit["local_search_fill"])
        self.assertTrue(explicit["local_search_align"])

    def test_legacy_preset_file_keeps_old_behaviour(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "custom_presets.json"
            store = PresetStore(path)
            preset = store.create("Old LS", {**IBWOA5, "local_search": True}, {})
            data = json.loads(path.read_text(encoding="utf-8"))
            for key in ("local_search_fill", "local_search_align"):
                del data["presets"][0]["mechanisms"][key]
            path.write_text(json.dumps(data), encoding="utf-8")
            solver = PresetStore(path).get(preset.id).build_solver(seed=1)
            self.assertTrue(solver.local_search_fill and solver.local_search_align)

    def test_custom_preset_can_turn_one_step_off(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = PresetStore(Path(tmp) / "custom_presets.json")
            preset = store.create("Swap only", {**IBWOA5, "local_search": True,
                                                "local_search_fill": False, "local_search_align": False}, {})
            solver = preset.build_solver(seed=1)
            self.assertTrue(solver.local_search)
            self.assertFalse(solver.local_search_fill)
            self.assertFalse(solver.local_search_align)
            self.assertIn("without Fill & Align", ImprovedBinaryWOASolver(
                local_search=True, local_search_fill=False, local_search_align=False).name)

    def test_every_mechanism_key_is_known(self):
        self.assertIn("local_search_fill", MECHANISM_KEYS)
        self.assertIn("local_search_align", MECHANISM_KEYS)


class TestPanel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        from controllers.main_controller import MainController
        from models.experiment_store import ExperimentStore
        from views.main_window import MainWindow
        self.tmp = tempfile.TemporaryDirectory()
        self.store = PresetStore(Path(self.tmp.name) / "custom_presets.json")
        self.window = MainWindow()
        self.controller = MainController(self.window, self.store, ExperimentStore(Path(self.tmp.name) / "logs"))
        self.window.algorithm_family_combo.setCurrentText("WOA")
        self.panel = self.window.preset_panel

    def tearDown(self):
        self.tmp.cleanup()

    def test_steps_follow_the_swap_toggle(self):
        self.panel.focus_preset("IBWOA-5 Repair + Nonlinear + Mutation")
        self.panel._start_create()
        checks = self.panel._editor_checks
        self.assertFalse(checks["local_search_fill"].isEnabled())
        checks["local_search"].setChecked(True)
        self.assertTrue(checks["local_search_fill"].isEnabled())
        self.assertTrue(checks["local_search_fill"].isChecked())
        self.assertTrue(checks["local_search_align"].isChecked())
        checks["local_search_align"].setChecked(False)
        values = self.panel.editor_values()[0]
        self.assertTrue(values["local_search_fill"])
        self.assertFalse(values["local_search_align"])
        checks["local_search"].setChecked(False)
        values = self.panel.editor_values()[0]
        self.assertFalse(values["local_search_fill"])
        self.assertFalse(values["local_search_align"])

    def test_template_from_ibwoa9_shows_all_three_steps_on(self):
        self.panel.focus_preset("IBWOA-9 Restart + Local Search")
        shown = {key: label.text() for key, label in self.panel._status_labels.items()}
        self.assertEqual((shown["local_search"], shown["local_search_fill"], shown["local_search_align"]),
                         ("ON", "ON", "ON"))


if __name__ == "__main__":
    unittest.main()
