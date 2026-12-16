
"""
Hybrid IBWOA + Backtracking for the 0-1 Knapsack problem.

Supported modes:
    1. Sequential:
       IBWOA -> Branch and Bound.

    2. Adaptive:
       IBWOA -> stagnation check -> Branch and Bound if needed.

The IBWOA phase provides a feasible incumbent.
Branch and Bound uses that incumbent as its initial solution
while retaining the complete search space.

The two phases share one overall timeout.

Existing solvers are reused, not copied.
"""

import math
import time
from typing import Optional

from algorithms.base_solver import BaseSolver, SolverResult
from algorithms.backtracking_branch_and_bound import (
    BranchAndBoundBacktrackingSolver,
)
from algorithms.ibwoa import (
    build_extra_variants,
    build_ibwoa_variants,
)
from knapsack.problem__0_1 import KnapsackInstance


class IBWOACombinedSolver(BaseSolver):
    """
    Hybrid IBWOA + Branch and Bound solver.

    Parameters
    ----------
    population_size:
        IBWOA population size.

    max_iterations:
        Maximum IBWOA iterations.

    b:
        WOA spiral parameter.

    seed:
        Random seed.

    use_woa:
        Enable or disable IBWOA.

    use_backtracking:
        Enable or disable Branch and Bound.

    woa_time_fraction:
        Maximum fraction of total timeout reserved for IBWOA.

    woa_variant:
        IBWOA-5 or IBWOA-9.

    backtracking_mode:
        sequential or adaptive.

    adaptive_stagnation:
        Number of iterations without improvement required
        before Adaptive mode activates Branch and Bound.
    """

    VALID_WOA_VARIANTS = (
        "IBWOA-5",
        "IBWOA-9",
    )

    VALID_BACKTRACKING_MODES = (
        "sequential",
        "adaptive",
    )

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
        backtracking_mode: str = "sequential",
        adaptive_stagnation: int = 15,
    ):

        # ------------------------------------------
        # Parameter validation
        # ------------------------------------------

        if population_size < 2:
            raise ValueError(
                "population_size must be at least 2."
            )

        if max_iterations < 1:
            raise ValueError(
                "max_iterations must be at least 1."
            )

        if not math.isfinite(b) or b <= 0:
            raise ValueError(
                "b must be positive and finite."
            )

        if not use_woa and not use_backtracking:
            raise ValueError(
                "At least one phase must be enabled."
            )

        if not 0.0 < woa_time_fraction < 1.0:
            raise ValueError(
                "woa_time_fraction must be in (0, 1)."
            )

        if woa_variant not in self.VALID_WOA_VARIANTS:
            raise ValueError(
                f"woa_variant must be one of "
                f"{self.VALID_WOA_VARIANTS}."
            )

        if backtracking_mode not in self.VALID_BACKTRACKING_MODES:
            raise ValueError(
                f"backtracking_mode must be one of "
                f"{self.VALID_BACKTRACKING_MODES}."
            )

        if adaptive_stagnation < 1:
            raise ValueError(
                "adaptive_stagnation must be at least 1."
            )

        # ------------------------------------------
        # Store parameters
        # ------------------------------------------

        self.population_size = population_size
        self.max_iterations = max_iterations
        self.b = b
        self.seed = seed

        self.use_woa = use_woa
        self.use_backtracking = use_backtracking

        self.woa_time_fraction = woa_time_fraction
        self.woa_variant = woa_variant

        self.backtracking_mode = backtracking_mode
        self.adaptive_stagnation = adaptive_stagnation

    # ==================================================
    # Algorithm information
    # ==================================================

    @property
    def algorithm_name(self) -> str:

        if not self.use_woa:
            return "Branch and Bound"

        if not self.use_backtracking:
            return self.woa_variant

        mode_name = self.backtracking_mode.capitalize()

        return (
            f"Hybrid {self.woa_variant} + "
            f"Branch and Bound ({mode_name})"
        )

    # ==================================================
    # Build WOA solver
    # ==================================================

    def _build_woa(self):

        args = (
            self.population_size,
            self.max_iterations,
            self.seed,
        )

        if self.woa_variant == "IBWOA-5":

            variants = build_ibwoa_variants(*args)

            solver = variants[
                "IBWOA-5 Repair + Nonlinear + Mutation"
            ]

        elif self.woa_variant == "IBWOA-9":

            variants = build_extra_variants(*args)

            solver = variants[
                "IBWOA-9 Restart + Local Search"
            ]

        else:
            raise ValueError(
                f"Unsupported WOA variant: {self.woa_variant}"
            )

        solver.b = self.b

        return solver

    # ==================================================
    # Build Backtracking solver
    # ==================================================

    def _build_backtracking(self):

        return BranchAndBoundBacktrackingSolver()

    # ==================================================
    # Adaptive stagnation detection
    # ==================================================

    def _check_stagnation(self, woa_result):
        """
        Determine whether IBWOA has stagnated.

        Preferred metadata:
            stagnation
            last_improvement_iteration

        If these fields are unavailable, return None.
        In that case, Adaptive mode conservatively runs
        Branch and Bound instead of incorrectly skipping it.
        """

        metadata = woa_result.metadata or {}

        if "stagnation" in metadata:

            return int(metadata["stagnation"])

        if "last_improvement_iteration" in metadata:

            completed = int(
                metadata.get("iterations_completed", 0)
            )

            last_improvement = int(
                metadata["last_improvement_iteration"]
            )

            return max(
                0,
                completed - last_improvement,
            )

        return None

    # ==================================================
    # Main solve method
    # ==================================================

    def solve(
        self,
        instance: KnapsackInstance,
        timeout: Optional[float] = 60.0,
    ) -> SolverResult:

        if not isinstance(instance, KnapsackInstance):
            raise TypeError(
                "instance must be an instance of KnapsackInstance."
            )

        if timeout is not None:

            if not math.isfinite(timeout) or timeout < 0:
                raise ValueError(
                    "timeout must be non-negative and finite, "
                    "or None."
                )

        # ------------------------------------------
        # Global time management
        # ------------------------------------------

        start = time.perf_counter()

        deadline = (
            None
            if timeout is None
            else start + timeout
        )

        def remaining_time():

            if deadline is None:
                return None

            return max(
                0.0,
                deadline - time.perf_counter(),
            )

        def has_time():

            remaining = remaining_time()

            return (
                remaining is None
                or remaining > 0.0
            )

        # ------------------------------------------
        # Initial states
        # ------------------------------------------

        best_selection = [0] * instance.n

        history = [0]

        woa_result = None
        backtracking_result = None

        woa_budget = None
        backtracking_budget = None

        backtracking_requested = False

        stagnation = None

        # ------------------------------------------
        # Record improving solutions
        # ------------------------------------------

        def record_history(result):

            for value in (
                *result.convergence_history,
                result.best_value,
            ):

                value = int(value)

                if value > history[-1]:

                    history.append(value)

        # ==================================================
        # PHASE 1: IBWOA
        # ==================================================

        if self.use_woa and has_time():

            woa_solver = self._build_woa()

            woa_budget = remaining_time()

            # Reserve a portion of the total time for WOA.
            if (
                woa_budget is not None
                and self.use_backtracking
            ):

                woa_budget = min(
                    woa_budget,
                    timeout * self.woa_time_fraction,
                )

            if (
                woa_budget is None
                or woa_budget > 0
            ):

                woa_result = woa_solver.solve(
                    instance,
                    timeout=woa_budget,
                )

                if not instance.is_feasible(
                    woa_result.solution
                ):

                    raise RuntimeError(
                        "IBWOA returned an infeasible solution."
                    )

                best_selection = list(
                    woa_result.solution
                )

                record_history(woa_result)

        # ------------------------------------------
        # IBWOA result
        # ------------------------------------------

        woa_best_value = (
            instance.value(best_selection)
            if woa_result is not None
            else None
        )

        woa_meta = (
            woa_result.metadata or {}
            if woa_result is not None
            else {}
        )

        # ==================================================
        # PHASE 2: Decide whether to run Backtracking
        # ==================================================

        backtracking_requested = self.use_backtracking

        if (
            self.use_backtracking
            and self.backtracking_mode == "adaptive"
        ):

            if woa_result is not None:

                stagnation = self._check_stagnation(
                    woa_result
                )

                # If stagnation information is unavailable,
                # run B&B conservatively.
                if stagnation is None:

                    backtracking_requested = True

                else:

                    backtracking_requested = (
                        stagnation
                        >= self.adaptive_stagnation
                    )

            else:

                # No WOA incumbent was produced.
                backtracking_requested = True

        # ==================================================
        # PHASE 3: Branch and Bound
        # ==================================================

        if (
            backtracking_requested
            and has_time()
        ):

            bt_solver = self._build_backtracking()

            backtracking_budget = remaining_time()

            if (
                backtracking_budget is None
                or backtracking_budget > 0
            ):

                backtracking_result = bt_solver.solve(
                    instance,
                    timeout=backtracking_budget,
                    initial_solution=(
                        best_selection
                        if woa_result is not None
                        else None
                    ),
                )

                best_selection = list(
                    backtracking_result.solution
                )

                record_history(backtracking_result)

        # ==================================================
        # PHASE 4: Collect results
        # ==================================================

        bt_meta = (
            backtracking_result.metadata or {}
            if backtracking_result is not None
            else {}
        )

        # ------------------------------------------
        # Timeout status
        # ------------------------------------------

        woa_timed_out = (
            woa_result is not None
            and bool(woa_meta.get("timed_out", False))
        )

        bt_timed_out = (
            backtracking_result is not None
            and bool(bt_meta.get("timed_out", False))
        )

        # Distinguish a phase intentionally skipped
        # from a phase that failed to start due to timeout.

        woa_not_started_due_to_timeout = (
            self.use_woa
            and woa_result is None
            and not has_time()
        )

        bt_not_started_due_to_timeout = (
            backtracking_requested
            and backtracking_result is None
            and not has_time()
        )

        timed_out = (
            bt_timed_out
            or woa_not_started_due_to_timeout
            or bt_not_started_due_to_timeout
            or (woa_timed_out and backtracking_result is None)
        )

        # ------------------------------------------
        # Optimality certification
        # ------------------------------------------

        optimality_proven = (
            backtracking_result is not None
            and not bt_timed_out
        )

        # ------------------------------------------
        # Final solution
        # ------------------------------------------

        best_value = instance.value(
            best_selection
        )

        total_weight = instance.weight(
            best_selection
        )

        selected_items = instance.selected_ids(
            best_selection
        )

        # ------------------------------------------
        # Execution time
        # ------------------------------------------

        total_exec_time = (
            time.perf_counter() - start
        )

        # ==================================================
        # PHASE 5: Return SolverResult
        # ==================================================

        return SolverResult(

            algorithm_name=self.algorithm_name,

            best_value=best_value,

            total_weight=total_weight,

            selected_items=selected_items,

            exec_time=total_exec_time,

            convergence_history=history,

            solution=best_selection,

            metadata={

                # ----------------------------------
                # Configuration
                # ----------------------------------

                "use_woa": self.use_woa,

                "use_backtracking": self.use_backtracking,

                "woa_variant": self.woa_variant,

                "backtracking_mode": self.backtracking_mode,

                "adaptive_stagnation": (
                    self.adaptive_stagnation
                ),

                "detected_stagnation": stagnation,

                "population_size": self.population_size,

                "max_iterations": self.max_iterations,

                "b": self.b,

                "seed": self.seed,

                "woa_time_fraction": (
                    self.woa_time_fraction
                ),

                "timeout_limit": timeout,

                # ----------------------------------
                # Execution status
                # ----------------------------------

                "timed_out": timed_out,

                "optimality_proven": optimality_proven,

                "woa_started": (
                    woa_result is not None
                ),

                "backtracking_started": (
                    backtracking_result is not None
                ),

                "backtracking_requested": (
                    backtracking_requested
                ),

                "woa_timed_out": woa_timed_out,

                "backtracking_timed_out": (
                    bt_timed_out
                ),

                # ----------------------------------
                # Time statistics
                # ----------------------------------

                "woa_time_budget": woa_budget,

                "backtracking_time_budget": (
                    backtracking_budget
                ),

                "woa_exec_time": (
                    woa_result.exec_time
                    if woa_result is not None
                    else 0.0
                ),

                "backtracking_exec_time": (
                    backtracking_result.exec_time
                    if backtracking_result is not None
                    else 0.0
                ),

                "total_exec_time": total_exec_time,

                # ----------------------------------
                # Solution statistics
                # ----------------------------------

                "woa_best_value": woa_best_value,

                "backtracking_initial_value": (
                    bt_meta.get("initial_value")
                ),

                "backtracking_improvement": (
                    best_value - woa_best_value
                    if (
                        woa_best_value is not None
                        and backtracking_result is not None
                    )
                    else None
                ),

                "final_best_value": best_value,

                "final_total_weight": total_weight,

                # ----------------------------------
                # WOA statistics
                # ----------------------------------

                "evaluations": (
                    woa_meta.get("evaluations", 0)
                ),

                "iterations_completed": (
                    woa_meta.get(
                        "iterations_completed", 0
                    )
                ),

                # ----------------------------------
                # Backtracking statistics
                # ----------------------------------

                "nodes_visited": (
                    bt_meta.get("nodes_visited", 0)
                ),

                "nodes_pruned_bound": (
                    bt_meta.get(
                        "nodes_pruned_bound", 0
                    )
                ),

                "backtracking_nodes_to_best": (
                    bt_meta.get("nodes_to_best")
                ),

                "backtracking_time_to_best": (
                    bt_meta.get("time_to_best")
                ),

            },
        )


# ==========================================================
# BUILDER 1: Standard Hybrid Variants
# ==========================================================

def build_hybrid_variants(
    population_size: int = 30,
    max_iterations: int = 100,
    seed: Optional[int] = None,
) -> dict:

    common = {

        "population_size": population_size,

        "max_iterations": max_iterations,

        "seed": seed,

        "use_woa": True,

        "use_backtracking": True,

    }

    return {

        "Hybrid-1 Sequential": IBWOACombinedSolver(

            backtracking_mode="sequential",

            woa_variant="IBWOA-9",

            **common,

        ),

        "Hybrid-2 Adaptive": IBWOACombinedSolver(

            backtracking_mode="adaptive",

            adaptive_stagnation=15,

            woa_variant="IBWOA-9",

            **common,

        ),

    }


# ==========================================================
# BUILDER 2: Extra Hybrid Variants
# ==========================================================

def build_extra_hybrid_variants(
    population_size: int = 30,
    max_iterations: int = 100,
    seed: Optional[int] = None,
) -> dict:

    common = {

        "population_size": population_size,

        "max_iterations": max_iterations,

        "seed": seed,

        "use_woa": True,

        "use_backtracking": True,

    }

    return {

        "Hybrid-3 Sequential IBWOA-5": IBWOACombinedSolver(

            backtracking_mode="sequential",

            woa_variant="IBWOA-5",

            **common,

        ),

        "Hybrid-4 Adaptive IBWOA-5": IBWOACombinedSolver(

            backtracking_mode="adaptive",

            adaptive_stagnation=15,

            woa_variant="IBWOA-5",

            **common,

        ),

    }


# ==========================================================
# BUILDER 3: All Hybrid Variants
# ==========================================================

def build_all_hybrid_variants(
    population_size: int = 30,
    max_iterations: int = 100,
    seed: Optional[int] = None,
) -> dict:

    variants = {}

    variants.update(
        build_hybrid_variants(
            population_size,
            max_iterations,
            seed,
        )
    )

    variants.update(
        build_extra_hybrid_variants(
            population_size,
            max_iterations,
            seed,
        )
    )

    return variants
