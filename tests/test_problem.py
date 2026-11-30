import json
import unittest
from pathlib import Path

import numpy as np

from data.generator import generate_knapsack_dataset
from knapsack.problem__0_1 import KnapsackInstance


DATASETS = Path(__file__).resolve().parents[1] / "data" / "datasets"


class TestKnapsackInstance(unittest.TestCase):
    def setUp(self):
        self.instance = KnapsackInstance([2, 3, 4], [3, 4, 8], 4)

    def test_feasible_solution(self):
        x = np.array([0, 0, 1], dtype=np.int8)
        self.assertEqual(self.instance.value(x), 8)
        self.assertEqual(self.instance.weight(x), 4)
        self.assertTrue(self.instance.is_feasible(x))

    def test_overweight_solution(self):
        x = [1, 0, 1]
        self.assertEqual(self.instance.value(x), 11)
        self.assertEqual(self.instance.weight(x), 6)
        self.assertFalse(self.instance.is_feasible(x))

    def test_invalid_binary(self):
        for x in ([0, 2, 1], [0, 0.5, 1], [0, 1], [[0, 0, 1]], ["0", "0", "1"]):
            with self.subTest(x=x):
                self.assertFalse(self.instance.is_feasible(x))
                with self.assertRaises(ValueError):
                    self.instance.value(x)

    def test_zero_solution(self):
        x = [0, 0, 0]
        self.assertEqual(self.instance.value(x), 0)
        self.assertEqual(self.instance.weight(x), 0)
        self.assertTrue(self.instance.is_feasible(x))

    def test_zero_capacity(self):
        instance = KnapsackInstance([2], [3], 0)
        self.assertTrue(instance.is_feasible([0]))
        self.assertFalse(instance.is_feasible([1]))

    def test_invalid_instance(self):
        for args in (([2, 3], [4], 4), ([0], [3], 4), ([2], [-1], 4),
                     ([2], [3], -1), ([2.5], [3], 4), ([], [], 4)):
            with self.subTest(args=args):
                with self.assertRaises(ValueError):
                    KnapsackInstance(*args)


class TestDatasetCompatibility(unittest.TestCase):
    def test_all_datasets(self):
        paths = sorted(DATASETS.glob("*.json"))
        self.assertTrue(paths)
        for path in paths:
            with self.subTest(dataset=path.name):
                data = json.loads(path.read_text(encoding="utf-8"))
                instance = KnapsackInstance.from_dict(data)
                self.assertEqual(instance.n, data["n_items"])
                self.assertEqual(instance.C, data["capacity"])
                self.assertEqual(instance.w.tolist(), [i["weight"] for i in data["items"]])
                self.assertEqual(instance.v.tolist(), [i["value"] for i in data["items"]])
                self.assertTrue(instance.is_feasible(np.zeros(instance.n, dtype=np.int8)))

    def test_reference_solutions(self):
        for filename in (
            "small_n10_uncorrelated.json",
            "medium_n20_strongly_correlated.json",
        ):
            with self.subTest(dataset=filename):
                data = json.loads((DATASETS / filename).read_text(encoding="utf-8"))
                instance = KnapsackInstance.from_dict(data)
                ids = set(data["optimal_items"])
                x = np.array([int(i["id"] in ids) for i in data["items"]], dtype=np.int8)
                self.assertTrue(instance.is_feasible(x))
                self.assertEqual(instance.weight(x), data["capacity"])
                self.assertEqual(instance.value(x), data["optimal_value"])

    def test_generator_output(self):
        for kind in ("uncorrelated", "weakly_correlated", "strongly_correlated"):
            with self.subTest(kind=kind):
                data = generate_knapsack_dataset(15, correlation=kind)
                instance = KnapsackInstance.from_dict(data)
                self.assertEqual(instance.n, 15)
                self.assertEqual(instance.C, sum(instance.w) // 2)

    def test_item_count_mismatch(self):
        data = {"n_items": 2, "capacity": 4, "items": [{"weight": 2, "value": 3}]}
        with self.assertRaises(ValueError):
            KnapsackInstance.from_dict(data)


if __name__ == "__main__":
    unittest.main()
