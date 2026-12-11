import json
from statistics import mean, pstdev
from pathlib import Path

from algorithms.backtracking import OriginalBacktrackingSolver
from algorithms.bwoa import BinaryWOASolver
from algorithms.ibwoa import build_extra_variants, build_ibwoa_variants
from algorithms.ibwoa_vectorAC import BinaryCoeffVectorWOASolver
from knapsack.problem__0_1 import KnapsackInstance


class KnapsackModel:
    """Đọc dataset và thực thi các thuật toán Knapsack."""

    WOA_VARIANTS = (
        "Original Binary WOA",
        "Binary Vector WOA",
        "IBWOA-1 V-shaped",
        "IBWOA-2 Two-stage Repair",
        "IBWOA-3A Nonlinear Convergence",
        "IBWOA-3B Bit Mutation",
        "IBWOA-3C Nonlinear + Mutation",
        "IBWOA-4 Combined",
        "IBWOA-5 Repair + Nonlinear + Mutation",
        "IBWOA-6 Restart",
        "IBWOA-7 Local Search",
        "IBWOA-8 Vector Coefficients",
        "IBWOA-9 Restart + Local Search",
        "IBWOA-10 Best Elitism",
    )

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
        variants,
        run_count=1,
        seed=42,
        population_size=30,
        max_iterations=100,
    ):
        """Run selected WOA variants and return UI-ready statistics and records."""
        variants = list(variants)
        if not variants:
            raise ValueError("Select at least one WOA variant.")
        if run_count < 1:
            raise ValueError("run_count must be at least 1.")

        unsupported = sorted(set(variants) - set(self.WOA_VARIANTS))
        if unsupported:
            raise ValueError(f"Unsupported WOA variant(s): {', '.join(unsupported)}")

        name, instance, expected = self.load_instance(file_path)
        runs = []
        for variant in variants:
            for run_index in range(run_count):
                run_seed = seed + run_index
                if variant == "Original Binary WOA":
                    solver = BinaryWOASolver(
                        population_size, max_iterations, seed=run_seed
                    )
                elif variant == "Binary Vector WOA":
                    solver = BinaryCoeffVectorWOASolver(
                        population_size, max_iterations, seed=run_seed
                    )
                else:
                    ibwoa_variants = build_ibwoa_variants(
                        population_size, max_iterations, seed=run_seed
                    )
                    ibwoa_variants.update(
                        build_extra_variants(
                            population_size, max_iterations, seed=run_seed
                        )
                    )

                    if variant not in ibwoa_variants:
                        raise ValueError(
                            f"Variant '{variant}' is not available in IBWOA builders."
                        )

                    solver = ibwoa_variants[variant]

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
            }
        return {
            "summary": summary,
            "summary_by_algorithm": summary_by_algorithm,
            "runs": runs,
            "best_run": best_run,
            "dataset": name,
        }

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
        }
