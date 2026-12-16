import json
import uuid
from datetime import datetime
from statistics import mean, pstdev
from pathlib import Path

from algorithms.backtracking import OriginalBacktrackingSolver
from algorithms.backtracking_branch_and_bound import build_backtracking_variants
from algorithms.ibwoa_btrack__combined import build_all_hybrid_variants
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
                    "family": "WOA",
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

        summary, summary_by_algorithm, best_run = self._summarize_runs(runs, variants, expected)
        for variant, variant_summary in summary_by_algorithm.items():
            variant_summary["preset_kind"] = next(
                run["preset_kind"] for run in runs if run["variant"] == variant
            )
            variant_summary["preset"] = snapshots[variant]
        experiment = {
            "experiment_id": f"EXP-{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:4]}",
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "family": "WOA",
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
    def _summarize_runs(runs, variants, expected):
        """Thống kê chung cho mọi họ thuật toán: tổng hợp và theo từng biến thể."""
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
            algorithm_runs = [run for run in runs if run["variant"] == variant]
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
                run["passed"] for run in algorithm_runs if run["passed"] is not None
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
            }
        return summary, summary_by_algorithm, best_run

    def run_backtracking_experiment(self, file_path, variants, timeout=30.0):
        """Chạy các biến thể Backtracking đã chọn, trả cùng cấu trúc với WOA.

        Backtracking là thuật toán tất định nên mỗi biến thể chạy một lần.
        Một lần chạy bị dừng do timeout vẫn trả nghiệm tốt nhất tìm được,
        nhưng không được coi là đã chứng minh tối ưu.
        """
        names = list(dict.fromkeys(variants or []))
        available = build_backtracking_variants()
        unsupported = sorted(set(names) - set(available))
        if unsupported:
            raise ValueError(f"Unsupported Backtracking variant(s): {', '.join(unsupported)}")
        if not names:
            raise ValueError("Select at least one Backtracking variant.")

        name, instance, expected = self.load_instance(file_path)
        runs = []
        for variant in names:
            result = available[variant].solve(instance, timeout=timeout)
            metadata = dict(result.metadata)
            solution = result.solution
            feasible = instance.is_feasible(solution)
            timed_out = bool(metadata.get("timed_out", False))
            if expected is not None:
                passed = feasible and result.best_value == expected
            else:
                # Chạy hết cây tìm kiếm nghĩa là đã chứng minh tối ưu.
                passed = None if timed_out else feasible
            runs.append({
                "run": 1,
                "variant": variant,
                "family": "Backtracking",
                "algorithm": result.algorithm_name,
                "best_value": result.best_value,
                "weight": result.total_weight,
                "capacity": instance.C,
                "time": result.exec_time,
                "seed": "--",
                "timed_out": timed_out,
                "exact": not timed_out,
                "status": (
                    "TIMEOUT" if timed_out
                    else "PASS" if passed is True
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
                "convergence_history": result.convergence_history,
                "nodes_visited": metadata.get("nodes_visited"),
                "nodes_to_best": metadata.get("nodes_to_best"),
                "time_to_best": metadata.get("time_to_best"),
                "metadata": metadata,
            })

        summary, summary_by_algorithm, best_run = self._summarize_runs(runs, names, expected)
        for variant, variant_summary in summary_by_algorithm.items():
            run = next(r for r in runs if r["variant"] == variant)
            variant_summary["preset_kind"] = "backtracking"
            variant_summary["timed_out"] = run["timed_out"]
        experiment = {
            "experiment_id": f"EXP-{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:4]}",
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "family": "Backtracking",
            "dataset": name,
            "dataset_path": str(file_path),
            "n": instance.n,
            "capacity": instance.C,
            "reference_optimum": expected,
            "run_count": 1,
            "timeout": timeout,
            "presets": [{"preset_name": variant, "preset_kind": "backtracking"} for variant in names],
        }
        return {
            "summary": summary,
            "summary_by_algorithm": summary_by_algorithm,
            "runs": runs,
            "best_run": best_run,
            "dataset": name,
            "experiment": experiment,
        }

    def run_hybrid_experiment(
        self,
        file_path,
        variants,
        run_count=1,
        seed=42,
        population_size=30,
        max_iterations=100,
        timeout=30.0,
    ):
        """Run selected hybrid variants and return UI-ready statistics and records."""
        selected = list(dict.fromkeys(variants or []))
        available = build_all_hybrid_variants(
            population_size=population_size,
            max_iterations=max_iterations,
            seed=seed,
        )
        unsupported = sorted(set(selected) - set(available))
        if unsupported:
            raise ValueError(f"Unsupported Hybrid variant(s): {', '.join(unsupported)}")
        if not selected:
            raise ValueError("Select at least one Hybrid variant.")
        if run_count < 1:
            raise ValueError("run_count must be at least 1.")
        if not 2 <= int(population_size) <= 1000:
            raise ValueError("population_size must be in [2, 1000].")
        if not 1 <= int(max_iterations) <= 10000:
            raise ValueError("max_iterations must be in [1, 10000].")
        if timeout is not None and timeout < 0:
            raise ValueError("timeout must be non-negative or None.")

        name, instance, expected = self.load_instance(file_path)
        runs = []
        for variant in selected:
            for run_index in range(run_count):
                run_seed = seed + run_index
                solver = build_all_hybrid_variants(
                    population_size=population_size,
                    max_iterations=max_iterations,
                    seed=run_seed,
                )[variant]
                result = solver.solve(instance, timeout=timeout)
                metadata = dict(result.metadata or {})
                feasible = instance.is_feasible(result.solution)
                timed_out = bool(metadata.get("timed_out", False))
                optimality_proven = bool(metadata.get("optimality_proven", False))
                passed = (
                    feasible and result.best_value == expected
                    if expected is not None
                    else True if optimality_proven and feasible else None
                )
                runs.append({
                    "run": run_index + 1,
                    "variant": variant,
                    "family": "Hybrid Backtracking + WOA",
                    "algorithm": result.algorithm_name,
                    "best_value": result.best_value,
                    "weight": result.total_weight,
                    "capacity": instance.C,
                    "time": result.exec_time,
                    "seed": run_seed,
                    "status": (
                        "TIMEOUT" if timed_out
                        else "PASS" if passed is True
                        else "FAIL" if passed is False
                        else "COMPLETED"
                    ),
                    "name": name,
                    "n": instance.n,
                    "expected": expected,
                    "feasible": feasible,
                    "passed": passed,
                    "exact": optimality_proven,
                    "timed_out": timed_out,
                    "selected_items": result.selected_items,
                    "solution": result.solution,
                    "convergence_history": result.convergence_history,
                    "population_size": population_size,
                    "max_iterations": max_iterations,
                    "metadata": metadata,
                })

        summary, summary_by_algorithm, best_run = self._summarize_runs(
            runs, selected, expected
        )
        experiment = {
            "experiment_id": f"EXP-{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:4]}",
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "family": "Hybrid Backtracking + WOA",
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
            "timeout": timeout,
            "presets": [
                {"preset_name": variant, "preset_kind": "hybrid"}
                for variant in selected
            ],
        }
        return {
            "summary": summary,
            "summary_by_algorithm": summary_by_algorithm,
            "runs": runs,
            "best_run": best_run,
            "dataset": name,
            "experiment": experiment,
        }

    def run_combined_experiment(
        self,
        file_path,
        presets=None,
        backtracking_variants=None,
        hybrid_variants=None,
        run_count=1,
        seed=42,
        population_size=30,
        max_iterations=100,
        backtracking_timeout=30.0,
        hybrid_timeout=30.0,
    ):
        """Chạy chung các họ thuật toán đã chọn trên cùng một dataset.

        Mỗi họ chạy bằng đúng hàm riêng của nó (cùng seed, cùng số lần chạy),
        rồi gộp thành một kết quả duy nhất để so sánh trong một bảng và một
        bộ biểu đồ.
        """
        parts = []
        if presets:
            parts.append(self.run_woa_experiment(
                file_path, presets=presets, run_count=run_count, seed=seed,
                population_size=population_size, max_iterations=max_iterations,
            ))
        if backtracking_variants:
            parts.append(self.run_backtracking_experiment(
                file_path, backtracking_variants, timeout=backtracking_timeout,
            ))
        if hybrid_variants:
            parts.append(self.run_hybrid_experiment(
                file_path, hybrid_variants, run_count=run_count, seed=seed,
                population_size=population_size, max_iterations=max_iterations,
                timeout=hybrid_timeout,
            ))
        if not parts:
            raise ValueError("Select at least one algorithm variant.")
        if len(parts) == 1:
            return parts[0]

        runs, variants, extras, families, preset_entries = [], [], {}, [], []
        for part in parts:
            runs += part["runs"]
            for variant, variant_summary in part["summary_by_algorithm"].items():
                if variant in extras:
                    raise ValueError(f"Variant name used by two families: {variant}")
                variants.append(variant)
                extras[variant] = {
                    key: value for key, value in variant_summary.items()
                    if key in ("preset_kind", "preset", "timed_out")
                }
            experiment = part.get("experiment", {})
            families.append(experiment.get("family", "WOA"))
            preset_entries += experiment.get("presets", [])
        expected = runs[0].get("expected")
        summary, summary_by_algorithm, best_run = self._summarize_runs(runs, variants, expected)
        for variant, extra in extras.items():
            summary_by_algorithm[variant].update(extra)
        first = parts[0]["experiment"]
        experiment = {
            "experiment_id": f"EXP-{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:4]}",
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "family": "Combined",
            "families": families,
            "dataset": first.get("dataset"),
            "dataset_path": str(file_path),
            "n": first.get("n"),
            "capacity": first.get("capacity"),
            "reference_optimum": expected,
            "run_count": run_count,
            "base_seed": seed,
            "seed_rule": "run k (1-based) uses base_seed + k - 1; Backtracking runs once",
            "population_size": population_size,
            "max_iterations": max_iterations,
            "backtracking_timeout": backtracking_timeout,
            "hybrid_timeout": hybrid_timeout,
            "presets": preset_entries,
            "selection": {
                "woa_presets": [p.id for p in (presets or [])],
                "backtracking": list(backtracking_variants or []),
                "hybrid": list(hybrid_variants or []),
            },
        }
        return {
            "summary": summary,
            "summary_by_algorithm": summary_by_algorithm,
            "runs": runs,
            "best_run": best_run,
            "dataset": first.get("dataset"),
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
