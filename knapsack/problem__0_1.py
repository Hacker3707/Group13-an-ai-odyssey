
import numpy as np


class KnapsackInstance:
    """0-1 Knapsack instance with item IDs, weights, values and capacity."""

    def __init__(self, w, v, C, ids=None):
        w = np.asarray(w)
        v = np.asarray(v)

        if w.ndim != 1 or v.ndim != 1 or w.size == 0 or w.shape != v.shape:
            raise ValueError("w and v must be non-empty vectors of equal length.")

        if w.dtype.kind not in "iu" or v.dtype.kind not in "iu":
            raise ValueError("Weights and values must be integers.")

        if np.any(w <= 0) or np.any(v < 0):
            raise ValueError("Weights must be positive and values non-negative.")

        if isinstance(C, (bool, np.bool_)) or not isinstance(C, (int, np.integer)) or C < 0:
            raise ValueError("Capacity must be a non-negative integer.")

        self.w = w.astype(np.int64)
        self.v = v.astype(np.int64)
        self.C = int(C)
        self.n = len(self.w)

        # Store original item IDs
        if ids is None:
            ids = list(range(self.n))

        if len(ids) != self.n:
            raise ValueError("Number of IDs must match the number of items.")

        if any(
            isinstance(item_id, (bool, np.bool_))
            or not isinstance(item_id, (int, np.integer))
            for item_id in ids
        ):
            raise ValueError("Item IDs must be integers.")

        self.ids = [int(item_id) for item_id in ids]

        if len(set(self.ids)) != self.n:
            raise ValueError("Item IDs must be unique.")

    @classmethod
    def from_dict(cls, data):
        items = data["items"]
        n = data["n_items"]

        if type(n) is not int or not isinstance(items, list) or n != len(items):
            raise ValueError("n_items must match the number of items.")

        return cls(
            w=[item["weight"] for item in items],
            v=[item["value"] for item in items],
            C=data["capacity"],
            ids=[item.get("id", i) for i, item in enumerate(items)],
        )

    def is_binary(self, x) -> bool:
        """Return whether x is a binary vector of length n."""
        try:
            x = np.asarray(x)
        except (TypeError, ValueError):
            return False

        return bool(
            x.shape == (self.n,)
            and x.dtype.kind in "biuf"
            and np.all((x == 0) | (x == 1))
        )

    def _validate_solution(self, x) -> np.ndarray:
        if not self.is_binary(x):
            raise ValueError("x must be a binary vector of length n.")

        return np.asarray(x, dtype=np.int8)

    def value(self, x) -> int:
        """Return total value of binary vector x."""
        x = self._validate_solution(x)
        return int(np.dot(self.v, x))

    def weight(self, x) -> int:
        """Return total weight of binary vector x."""
        x = self._validate_solution(x)
        return int(np.dot(self.w, x))

    def is_feasible(self, x) -> bool:
        """Return whether x is binary and total weight <= capacity."""
        return self.is_binary(x) and self.weight(x) <= self.C

    def selected_ids(self, x) -> list:
        """Return original IDs of selected items."""
        x = self._validate_solution(x)
        return [self.ids[i] for i in range(self.n) if x[i] == 1]
