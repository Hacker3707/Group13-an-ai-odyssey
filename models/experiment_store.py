"""Lưu trữ và đọc lại các experiment đã chạy (data/experiment_logs/*.json).

Mỗi experiment là một file JSON do ``KnapsackModel.save_experiment_record``
ghi ra, chứa cấu hình lúc chạy và kết quả từng lần chạy. Trang Experiments,
History và Reports đều đọc từ đây.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from models.knapsack_model import EXPERIMENT_LOG_DIR, KnapsackModel

FAMILY_SHORT = {
    "WOA": "WOA",
    "Backtracking": "Backtracking",
    "Hybrid Backtracking + WOA": "Hybrid",
    "Combined": "Combined",
    "Benchmark": "Benchmark",
}


_SHORT_NAMES = {
    "Original Binary WOA": "BWOA",
    "Binary Vector WOA": "Vector WOA",
    "Original Backtracking": "Original BT",
    "Backtracking + Branch Ordering": "BT + Ordering",
    "Backtracking + Bound-based Pruning": "BT + Bound",
    "Branch and Bound": "Branch & Bound",
}


def short_variant(name):
    """Tên ngắn cho bảng và biểu đồ: IBWOA-9, BWOA, Branch & Bound, Hybrid-1..."""
    if name in _SHORT_NAMES:
        return _SHORT_NAMES[name]
    match = re.match(r"((?:IBWOA|Hybrid)-\d+[A-Z]?)\b", str(name))
    return match.group(1) if match else str(name)


def record_family(record):
    experiment = record.get("experiment", {})
    family = experiment.get("family")
    if family:
        return family
    families = {run.get("family") for run in record.get("runs", []) if run.get("family")}
    if len(families) > 1:
        return "Combined"
    return families.pop() if families else "WOA"


def run_family(run, record):
    return run.get("family") or record_family(record)


def gap_percent(value, reference):
    if reference in (None, 0) or value is None:
        return None
    return 100.0 * (reference - value) / reference


def record_reference(record):
    """Giá trị tối ưu tham chiếu: có sẵn trong dataset hoặc từ Backtracking chạy hết cây."""
    runs = record.get("runs", [])
    for run in runs:
        if run.get("expected") not in (None, 0):
            return run["expected"]
    exact = [run["best_value"] for run in runs if run.get("family") == "Backtracking" and run.get("exact")]
    return max(exact) if exact else None


class ExperimentStore:
    """Bộ nhớ đệm các experiment đã lưu, sắp xếp mới nhất trước."""

    def __init__(self, directory=EXPERIMENT_LOG_DIR):
        self.directory = Path(directory)
        self.load_errors = []
        self._records = {}
        self.reload()

    def reload(self):
        self._records = {}
        self.load_errors = []
        if not self.directory.exists():
            return
        for path in sorted(self.directory.glob("*.json")):
            try:
                with open(path, encoding="utf-8") as file:
                    record = json.load(file)
                if not isinstance(record, dict) or "runs" not in record:
                    raise ValueError("not an experiment record")
                self._records[str(path)] = record
            except (OSError, ValueError) as exc:
                self.load_errors.append(f"{path.name}: {exc}")

    # ----- ghi / xóa -----
    def save(self, result):
        path = KnapsackModel.save_experiment_record(result, self.directory)
        result["record_path"] = str(path)
        self._records[str(path)] = result
        return path

    def add_existing(self, result):
        """Đăng ký một kết quả mà worker đã tự lưu (có record_path)."""
        path = result.get("record_path")
        if path:
            self._records[str(path)] = result

    def delete(self, paths):
        removed = 0
        for path in paths:
            try:
                Path(path).unlink(missing_ok=True)
            except OSError:
                continue
            if self._records.pop(str(path), None) is not None:
                removed += 1
        return removed

    # ----- truy vấn -----
    def load(self, path):
        return self._records[str(path)]

    def records(self):
        """[(path, record)] mới nhất trước."""
        return sorted(
            self._records.items(),
            key=lambda item: str(item[1].get("experiment", {}).get("created_at", "")),
            reverse=True,
        )

    def summaries(self):
        return [self.summarize(record, path) for path, record in self.records()]

    def datasets(self):
        return sorted({summary["dataset"] for summary in self.summaries() if summary["dataset"]})

    @staticmethod
    def summarize(record, path=None):
        experiment = record.get("experiment", {})
        runs = record.get("runs", [])
        variants = list(record.get("summary_by_algorithm", {})) or list(
            dict.fromkeys(run.get("variant", "--") for run in runs)
        )
        values = [run["best_value"] for run in runs if run.get("best_value") is not None]
        family = record_family(record)
        return {
            "path": str(path) if path else record.get("record_path"),
            "experiment_id": experiment.get("experiment_id", Path(str(path or "")).stem or "--"),
            "created_at": str(experiment.get("created_at", "--")).replace("T", " "),
            "family": family,
            "family_short": FAMILY_SHORT.get(family, family),
            "families": experiment.get("families", [family]),
            "variants": variants,
            "variants_short": [short_variant(v) for v in variants],
            "dataset": experiment.get("dataset") or record.get("dataset") or "--",
            "dataset_path": experiment.get("dataset_path"),
            "run_count": experiment.get("run_count", "--"),
            "total_runs": len(runs),
            "seed": experiment.get("base_seed", "--"),
            "population_size": experiment.get("population_size") or experiment.get("builtin_population_size"),
            "max_iterations": experiment.get("max_iterations") or experiment.get("builtin_max_iterations"),
            "best_value": max(values) if values else "--",
            "reference": record_reference(record),
        }

    @staticmethod
    def run_rows(record, path=None):
        """Một dòng cho mỗi lần chạy, dùng cho trang History và báo cáo."""
        summary = ExperimentStore.summarize(record, path)
        reference = summary["reference"]
        rows = []
        for run in record.get("runs", []):
            gap = gap_percent(run.get("best_value"), reference)
            rows.append({
                "path": summary["path"],
                "experiment_id": summary["experiment_id"],
                "date": summary["created_at"],
                "family": FAMILY_SHORT.get(run_family(run, record), run_family(run, record)),
                "algorithm": run.get("variant", run.get("algorithm", "--")),
                "dataset": run.get("name") or summary["dataset"],
                "run": run.get("run", "--"),
                "seed": run.get("seed", "--"),
                "best_value": run.get("best_value", "--"),
                "gap": "--" if gap is None else f"{gap:.4f}",
                "time": f'{float(run.get("time", 0.0)):.6f}',
                "status": run.get("status", "COMPLETED"),
            })
        return rows

    def all_run_rows(self):
        rows = []
        for path, record in self.records():
            rows += self.run_rows(record, path)
        return rows
