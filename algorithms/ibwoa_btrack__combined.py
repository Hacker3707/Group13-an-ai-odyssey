"""Hybrid IBWOA + Backtracking for the 0-1 Knapsack problem.

IBWOA first constructs a feasible incumbent. Branch and Bound uses its
value as the initial lower bound, while retaining the complete search space.
The two phases share one soft time budget. Neither existing solver is copied.
"""

import math
import time
from typing import Optional

from algorithms.base_solver import BaseSolver, SolverResult
from algorithms.backtracking_branch_and_bound import BranchAndBoundBacktrackingSolver
from algorithms.ibwoa import build_extra_variants, build_ibwoa_variants
from knapsack.problem__0_1 import KnapsackInstance


class IBWOACombinedSolver(BaseSolver):
    """Sequential hybrid: IBWOA warm start followed by exact Branch and Bound.

    Default WOA is IBWOA-9, recommended in evaluation/IBWOA_README.md.
    Disable either phase for standalone comparison. A completed B&B search
    proves global optimality; a WOA result alone does not.
    """

    def __init__(
        self,
        population_size: int = 30,
        max_iterations: int = 100,
        b: float = 1.0,
        seed: Optional[int] = None,
        *,
        use_woa: bool = True,
        use_backtracking: bool = True,
        woa_time_fraction: float = 0.25,
        woa_variant: str = "IBWOA-9",
    ):
        if population_size < 2:
            raise ValueError("population_size must be at least 2.")
        if max_iterations < 1:
            raise ValueError("max_iterations must be at least 1.")
        if not math.isfinite(b) or b <= 0:
            raise ValueError("b must be positive and finite.")
        if not use_woa and not use_backtracking:
            raise ValueError("At least one phase must be enabled.")
        if not 0.0 < woa_time_fraction < 1.0:
            raise ValueError("woa_time_fraction must be in (0, 1).")
        if woa_variant not in ("IBWOA-5", "IBWOA-9"):
            raise ValueError("woa_variant must be IBWOA-5 or IBWOA-9.")

        self.population_size = population_size
        self.max_iterations = max_iterations
        self.b = b
        self.seed = seed
        self.use_woa = use_woa
        self.use_backtracking = use_backtracking
        self.woa_time_fraction = woa_time_fraction
        self.woa_variant = woa_variant

    @property
    def algorithm_name(self) -> str:
        if not self.use_woa:
            return "Branch and Bound"
        if not self.use_backtracking:
            return self.woa_variant
        return f"Hybrid {self.woa_variant} + Branch and Bound"

    def _build_woa(self):
        # Reuse the group's actual presets rather than duplicating their flags.
        args = (self.population_size, self.max_iterations, self.seed)
        if self.woa_variant == "IBWOA-5":
            solver = build_ibwoa_variants(*args)["IBWOA-5 Repair + Nonlinear + Mutation"]
        else:
            solver = build_extra_variants(*args)["IBWOA-9 Restart + Local Search"]
        solver.b = self.b
        return solver

    def solve(self, instance: KnapsackInstance, timeout: Optional[float] = 60.0) -> SolverResult:
        if not isinstance(instance, KnapsackInstance):
            raise TypeError("instance must be an instance of KnapsackInstance.")
        if timeout is not None and (not math.isfinite(timeout) or timeout < 0):
            raise ValueError("timeout must be non-negative and finite, or None.")

        start = time.perf_counter()
        deadline = None if timeout is None else start + timeout

        def remaining_time():
            return None if deadline is None else max(0.0, deadline - time.perf_counter())

        def has_time():
            remaining = remaining_time()
            return remaining is None or remaining > 0.0

        best_selection = [0] * instance.n
        history = [0]
        woa_result = None
        backtracking_result = None
        woa_budget = None
        backtracking_budget = None

        def record_history(result):
            # WOA may end mid-iteration; append its returned best explicitly.
            # Hybrid history records strictly improving incumbent values, not
            # WOA iteration numbers or DFS node numbers.
            for value in [*result.convergence_history, result.best_value]:
                if value > history[-1]:
                    history.append(int(value))

        # Phase 1: find a feasible lower bound using the group's IBWOA.
        if self.use_woa and has_time():
            solver = self._build_woa()
            woa_budget = remaining_time()
            if woa_budget is not None and self.use_backtracking:
                woa_budget = min(woa_budget, timeout * self.woa_time_fraction)
            if woa_budget is None or woa_budget > 0.0:
                woa_result = solver.solve(instance, timeout=woa_budget)
                if not instance.is_feasible(woa_result.solution):
                    raise RuntimeError("IBWOA returned an infeasible initial solution.")
                best_selection = list(woa_result.solution)
                record_history(woa_result)

        woa_best_value = instance.value(best_selection) if woa_result is not None else None

        # Phase 2: retain the incumbent and search all branches that can improve it.
        # Never restart from the empty solution when IBWOA has found a feasible one.
        if self.use_backtracking and has_time():
            solver = BranchAndBoundBacktrackingSolver()
            backtracking_budget = remaining_time()
            if backtracking_budget is None or backtracking_budget > 0.0:
                backtracking_result = solver.solve(
                    instance,
                    timeout=backtracking_budget,
                    initial_solution=best_selection if woa_result is not None else None,
                )
                best_selection = list(backtracking_result.solution)
                record_history(backtracking_result)

        woa_meta = woa_result.metadata if woa_result is not None else {}
        bt_meta = backtracking_result.metadata if backtracking_result is not None else {}
        # WOA hitting its reserved quota does not mean the entire hybrid timed out.
        # B&B can still complete and certify optimality with the remaining time.
        woa_timed_out = self.use_woa and (woa_result is None or bool(woa_meta.get("timed_out")))
        bt_timed_out = self.use_backtracking and (
            backtracking_result is None or bool(bt_meta.get("timed_out"))
        )
        timed_out = bt_timed_out if self.use_backtracking else woa_timed_out
        optimality_proven = self.use_backtracking and not bt_timed_out
        best_value = instance.value(best_selection)

        return SolverResult(
            algorithm_name=self.algorithm_name,
            best_value=best_value,
            total_weight=instance.weight(best_selection),
            selected_items=instance.selected_ids(best_selection),
            exec_time=time.perf_counter() - start,
            convergence_history=history,
            solution=best_selection,
            metadata={
                "use_woa": self.use_woa,
                "use_backtracking": self.use_backtracking,
                "woa_variant": self.woa_variant,
                "population_size": self.population_size,
                "max_iterations": self.max_iterations,
                "b": self.b,
                "seed": self.seed,
                "woa_time_fraction": self.woa_time_fraction,
                "timeout_limit": timeout,
                "timed_out": timed_out,
                "optimality_proven": optimality_proven,
                "woa_started": woa_result is not None,
                "backtracking_started": backtracking_result is not None,
                "woa_timed_out": woa_timed_out,
                "backtracking_timed_out": bt_timed_out,
                "woa_time_budget": woa_budget,
                "backtracking_time_budget": backtracking_budget,
                "woa_exec_time": woa_result.exec_time if woa_result is not None else 0.0,
                "backtracking_exec_time": backtracking_result.exec_time if backtracking_result is not None else 0.0,
                "woa_best_value": woa_best_value,
                "backtracking_initial_value": bt_meta.get("initial_value"),
                "backtracking_improvement": (best_value - woa_best_value
                    if woa_best_value is not None and backtracking_result is not None else None),
                "evaluations": woa_meta.get("evaluations", 0),
                "iterations_completed": woa_meta.get("iterations_completed", 0),
                "nodes_visited": bt_meta.get("nodes_visited", 0),
                "nodes_pruned_bound": bt_meta.get("nodes_pruned_bound", 0),
                "backtracking_nodes_to_best": bt_meta.get("nodes_to_best"),
                "backtracking_time_to_best": bt_meta.get("time_to_best"),
            },
        )
