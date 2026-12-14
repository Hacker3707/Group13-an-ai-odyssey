import json
import uuid
from datetime import datetime
from statistics import mean, pstdev
from pathlib import Path

from algorithms.backtracking import OriginalBacktrackingSolver
from knapsack.problem__0_1 import KnapsackInstance
from models.preset_manager import (
    BUILTIN_PRESETS,
    BUILTIN_SOLVER_KEYS,
    parameters_from_solver,
    profile_from_solver,
)

EXPERIMENT_LOG_DIR = Path(__file__).resolve().parents[1] / "data" / "experiment_logs"


class KnapsackModel:
    """Đọc dataset và thực thi các thuật toán Knapsack."""

    WOA_VARIANTS = BUILTIN_SOLVER_KEYS

    def list_datasets(self, dataset_dir="data/datasets"):
        directory = Path(dataset_dir)
        if not directory.exists():
            return []
        return sorted(directory.glob("*.json"))

    def list_standard_benchmark_datasets(self):
        from evaluation.benchmark import list_datasets

        return list_datasets(sizes=[10, 15, 20, 25, 35, 50, 100, 200])

    def load_instance(self, file_path):
        with open(file_path, "r", encoding="utf-8") as file:
            data = json.load(file)

        instance = KnapsackInstance.from_dict(data)
        return data.get("name", Path(file_path).name), instance, data.get("optimal_value")

    def run_backtracking(self, file_path, timeout=30.0):
        name, instance, expected = self.load_instance(file_path)

        solver = OriginalBacktrackingSolver()
        result = solver.solve(instance, timeout=timeout)

        feasible = instance.is_feasible(result.solution)
        passed = feasible and (
            expected is None or result.best_value == expected
        )

        return {
            "name": name,
            "n": instance.n,
            "capacity": instance.C,
            "expected": expected,
            "best_value": result.best_value,
            "total_weight": result.total_weight,
            "feasible": feasible,
            "passed": passed,
            "selected_items": result.selected_items,
            "solution": result.solution,
            "exec_time": result.exec_time,
            "nodes_visited": result.metadata.get("nodes_visited", 0),
        }

    def run_woa_experiment(
        self,
        file_path,
        variants=None,
        run_count=1,
        seed=42,
        population_size=30,
        max_iterations=100,
        presets=None,
    ):
        """Run selected WOA presets and return UI-ready statistics and records.

        ``variants`` keeps the old API (names of built-in variants). ``presets``
        accepts Preset objects, built-in or custom. All selected presets share
        the experiment's population size, iteration limit, run count and seed.
        Run ``k`` always uses ``seed + k``.
        """
        selected = list(presets or [])
        names = list(variants or [])
        unsupported = sorted(set(names) - set(self.WOA_VARIANTS))
        if unsupported:
            raise ValueError(f"Unsupported WOA variant(s): {', '.join(unsupported)}")
        by_key = {preset.solver_key: preset for preset in BUILTIN_PRESETS}
        selected += [by_key[name] for name in names]
        # Bỏ trùng nhưng giữ thứ tự chọn.
        unique, seen = [], set()
        for preset in selected:
            if preset.run_key not in seen:
                unique.append(preset)
                seen.add(preset.run_key)
        selected = unique
        if not selected:
            raise ValueError("Select at least one WOA variant.")
        if run_count < 1:
            raise ValueError("run_count must be at least 1.")
        if not 2 <= int(population_size) <= 1000:
            raise ValueError("population_size must be in [2, 1000].")
        if not 1 <= int(max_iterations) <= 10000:
            raise ValueError("max_iterations must be in [1, 10000].")

        # Chụp cấu hình ngay khi bắt đầu: sửa/xóa preset sau này không ảnh hưởng.
        snapshots = {preset.run_key: preset.snapshot() for preset in selected}
        variants = [preset.run_key for preset in selected]

        name, instance, expected = self.load_instance(file_path)
        runs = []
        for preset in selected:
            variant = preset.run_key
            snapshot = snapshots[variant]
            for run_index in range(run_count):
                run_seed = seed + run_index
                solver = preset.build_solver(
                    seed=run_seed,
                    population_size=population_size,
                    max_iterations=max_iterations,
                )
                if run_index == 0:
                    # Profile và tham số đọc từ solver thật đã chạy.
                    snapshot["mechanism_profile"] = profile_from_solver(solver)
                    snapshot["parameters"] = parameters_from_solver(solver)

                result = solver.solve(instance)
                solution = result.solution or result.metadata.get("best_solution", [])
                feasible = instance.is_feasible(solution)
                passed = (
                    feasible and result.best_value == expected
                    if expected is not None
                    else None
                )
                runs.append({
                    "run": run_index + 1,
                    "variant": variant,
                    "algorithm": result.algorithm_name,
                    "preset_name": preset.name,
                    "preset_kind": preset.kind,
                    "preset": snapshot,
                    "population_size": solver.population_size,
                    "max_iterations": solver.max_iterations,
                    "b": solver.b,
                    "best_value": result.best_value,
                    "weight": result.total_weight,
                    "capacity": instance.C,
                    "time": result.exec_time,
                    "seed": run_seed,
                    "status": (
                        "PASS" if passed is True
                        else "FAIL" if passed is False
                        else "COMPLETED"
                    ),
                    "name": name,
                    "n": instance.n,
                    "expected": expected,
                    "feasible": feasible,
                    "passed": passed,
                    "selected_items": result.selected_items,
                    "solution": solution,
                    "best_position": result.metadata.get("best_position", []),
                    "convergence_history": result.convergence_history,
                    "metadata": result.metadata,
                })

        values = [run["best_value"] for run in runs]
        times = [run["time"] for run in runs]
        feasible_count = sum(run["feasible"] for run in runs)
        passed_runs = [run for run in runs if run["passed"] is not None]
        summary = {
            "best_value": max(values),
            "mean_value": f"{mean(values):.2f}",
            "worst_value": min(values),
            "std_value": f"{pstdev(values):.2f}",
            "mean_time": f"{mean(times):.6f}s",
            "optimal_rate": (
                f"{100 * sum(run['passed'] for run in passed_runs) / len(passed_runs):.1f}%"
                if passed_runs else "--"
            ),
            "feasibility_rate": f"{100 * feasible_count / len(runs):.1f}%",
        }
        best_run = max(runs, key=lambda run: run["best_value"])
        summary_by_algorithm = {}
        for variant in variants:
            algorithm_runs = [
                run for run in runs if run["variant"] == variant
            ]
            if not algorithm_runs:
                continue
            variant_values = [run["best_value"] for run in algorithm_runs]
            variant_times = [run["time"] for run in algorithm_runs]
            gaps = [
                100 * (expected - run["best_value"]) / expected
                for run in algorithm_runs
                if expected not in (None, 0)
            ]
            variant_passed = [
                run["passed"] for run in algorithm_runs
                if run["passed"] is not None
            ]
            summary_by_algorithm[variant] = {
                "best_value": max(variant_values),
                "mean_value": f"{mean(variant_values):.2f}",
                "worst_value": min(variant_values),
                "std_value": f"{pstdev(variant_values):.2f}",
                "mean_time": f"{mean(variant_times):.6f}s",
                "mean_time_seconds": mean(variant_times),
                "optimal_rate": (
                    f"{100 * sum(variant_passed) / len(variant_passed):.1f}%"
                    if variant_passed else "--"
                ),
                "mean_gap": f"{mean(gaps):.2f}%" if gaps else "--",
                "feasibility_rate": (
                    f"{100 * sum(run['feasible'] for run in algorithm_runs) / len(algorithm_runs):.1f}%"
                ),
                "runs": len(algorithm_runs),
                "preset_kind": algorithm_runs[0]["preset_kind"],
                "preset": snapshots[variant],
            }
        experiment = {
            "experiment_id": f"EXP-{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:4]}",
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "dataset": name,
            "dataset_path": str(file_path),
            "n": instance.n,
            "capacity": instance.C,
            "reference_optimum": expected,
            "run_count": run_count,
            "base_seed": seed,
            "seed_rule": "run k (1-based) uses base_seed + k - 1",
            "population_size": population_size,
            "max_iterations": max_iterations,
            "presets": [snapshots[variant] for variant in variants],
        }
        return {
            "summary": summary,
            "summary_by_algorithm": summary_by_algorithm,
            "runs": runs,
            "best_run": best_run,
            "dataset": name,
            "experiment": experiment,
        }

    @staticmethod
    def save_experiment_record(result, directory=EXPERIMENT_LOG_DIR):
        """Ghi toàn bộ kết quả kèm cấu hình preset ra JSON để tái lập thực nghiệm."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        experiment_id = result.get("experiment", {}).get("experiment_id", "experiment")
        path = directory / f"{experiment_id}.json"
        with open(path, "w", encoding="utf-8") as file:
            json.dump(result, file, ensure_ascii=False, indent=1, default=_json_default)
        return path

    def run_standard_benchmark(
        self,
        dataset_paths,
        runs=10,
        seed=42,
        population_size=30,
        max_iterations=100,
        timeout=30.0,
    ):
        """Run the repository's standard Backtracking + Binary WOA benchmark."""
        from evaluation.benchmark import (
            default_algorithms,
            run_benchmark,
            summarize,
        )

        dataset_paths = list(dataset_paths)
        if not dataset_paths:
            raise ValueError("No datasets were selected for the benchmark.")
        if runs < 1:
            raise ValueError("runs must be at least 1.")

        results = run_benchmark(
            dataset_paths,
            algorithms=default_algorithms(population_size, max_iterations),
            runs=runs,
            timeout=timeout,
            base_seed=seed,
            keep_histories=False,
            verbose=False,
        )
        return {
            "runs": results.to_dict(orient="records"),
            "summary": summarize(results).to_dict(orient="records"),
            "dataset_count": len(dataset_paths),
            "run_count": runs,
            "base_seed": seed,
            "population_size": population_size,
            "max_iterations": max_iterations,
        }


def _json_default(value):
    """Chuyển kiểu NumPy và Path sang kiểu JSON."""
    if hasattr(value, "tolist"):
        return value.tolist()
    return str(value)
