"""
Chương trình chạy thực nghiệm (benchmark) cho bài toán 0/1 Knapsack (issue #16).

Mục tiêu: chạy thử các thuật toán hiện có (Backtracking, Binary WOA) trên bộ dữ liệu
trong data/datasets, thu thập Execution Time, Best Value, Optimality Gap và so sánh
để tìm điểm yếu cần cải tiến.

Tiêu chí đánh giá (xem thêm evaluation/README.md):
    - best_value      : giá trị tốt nhất thuật toán tìm được.
    - exec_time       : thời gian chạy (giây).
    - gap_percent     : (ref_value - best_value) / ref_value * 100, càng nhỏ càng tốt.
    - is_optimal      : best_value == ref_value (chỉ có ý nghĩa khi ref là tối ưu chính xác).
    - feasible        : nghiệm trả về có hợp lệ (không vượt sức chứa, giá trị khớp) hay không.
    - timed_out       : thuật toán có bị dừng vì hết thời gian hay không.
    - work            : khối lượng tính toán (số nút duyệt với Backtracking,
                        số lần đánh giá nghiệm với WOA).

Giá trị tham chiếu (ref_value) để tính gap được chọn theo thứ tự ưu tiên:
    1. "dataset"      : optimal_value có sẵn trong file JSON.
    2. "backtracking" : kết quả của Backtracking khi chạy xong không bị timeout (chính xác).
    3. "dp_reference" : quy hoạch động, CHỈ dùng để lấy đáp án tham chiếu cho bộ lớn,
                        không đưa vào bảng so sánh thuật toán.
    4. "best_known"   : giá trị tốt nhất mà các thuật toán tìm được (khi tắt dp_reference).

Cách chạy:
    python -m evaluation.benchmark                    # mặc định: n <= 200, 10 lần chạy WOA
    python -m evaluation.benchmark --quick            # chạy nhanh để kiểm tra
    python -m evaluation.benchmark --sizes 15 25 35 --runs 30 --timeout 60
"""

from __future__ import annotations

import argparse
import inspect
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from algorithms.backtracking import OriginalBacktrackingSolver
from algorithms.base_solver import BaseSolver, SolverResult
from algorithms.bwoa import BinaryWOASolver
from knapsack.problem__0_1 import KnapsackInstance

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "data" / "datasets"
RESULT_DIR = ROOT / "evaluation" / "results"

RECORD_COLUMNS = [
    "dataset", "type", "n_items", "capacity", "algorithm", "run", "seed",
    "best_value", "total_weight", "exec_time", "work", "timed_out", "feasible",
    "ref_value", "ref_source", "gap_percent", "is_optimal",
]


# ----------------------------------------------------------------------
# Đọc dữ liệu
# ----------------------------------------------------------------------

def load_dataset(path: str | Path) -> Dict[str, Any]:
    """Đọc một file JSON dữ liệu Knapsack."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def list_datasets(
    dataset_dir: str | Path = DATASET_DIR,
    sizes: Optional[Iterable[int]] = None,
    types: Optional[Iterable[str]] = None,
) -> List[Path]:
    """
    Liệt kê các file dữ liệu, có thể lọc theo số vật (n) và loại tương quan.
    Kết quả được sắp theo n rồi theo tên file để bảng kết quả dễ đọc.
    """
    paths = []
    sizes = set(sizes) if sizes is not None else None
    types = set(types) if types is not None else None

    for path in Path(dataset_dir).glob("*.json"):
        data = load_dataset(path)
        if sizes is not None and data["n_items"] not in sizes:
            continue
        if types is not None and data.get("type") not in types:
            continue
        paths.append(path)

    def sort_key(p: Path):
        match = re.search(r"_n(\d+)_", p.name)
        return (int(match.group(1)) if match else 0, p.name)

    return sorted(paths, key=sort_key)


# ----------------------------------------------------------------------
# Chạy một thuật toán (bộ chuyển đổi giao diện)
# ----------------------------------------------------------------------

def run_solver(
    solver: BaseSolver,
    data: Dict[str, Any],
    instance: KnapsackInstance,
    timeout: Optional[float],
) -> SolverResult:
    """
    Gọi solver.solve() với đúng kiểu đầu vào mà solver đang dùng.

    Hiện tại Backtracking nhận (items, capacity) còn Binary WOA nhận KnapsackInstance.
    Hàm này đọc chữ ký của solve() nên vẫn chạy đúng khi Backtracking được đổi sang
    nhận KnapsackInstance.
    """
    params = list(inspect.signature(solver.solve).parameters)
    first = params[0] if params else ""

    if first == "items":
        return solver.solve(data["items"], data["capacity"], timeout=timeout)
    return solver.solve(instance, timeout=timeout)


def selection_vector(instance: KnapsackInstance, selected_ids: Sequence[int]) -> np.ndarray:
    """Đổi danh sách ID vật được chọn thành vector nhị phân theo thứ tự của instance."""
    chosen = set(selected_ids)
    return np.array([int(i in chosen) for i in instance.ids], dtype=np.int8)


def verify_result(result: SolverResult, instance: KnapsackInstance) -> bool:
    """
    Kiểm tra nghiệm trả về có hợp lệ không:
    ID đều thuộc bài toán, không trùng, không vượt sức chứa,
    best_value và total_weight khớp với các vật được chọn.
    """
    ids = list(result.selected_items)
    if len(ids) != len(set(ids)) or not set(ids).issubset(instance.ids):
        return False

    x = selection_vector(instance, ids)
    return (
        instance.is_feasible(x)
        and instance.value(x) == result.best_value
        and instance.weight(x) == result.total_weight
    )


def work_done(result: SolverResult) -> Optional[int]:
    """Khối lượng tính toán: số nút (Backtracking) hoặc số lần đánh giá (WOA)."""
    meta = result.metadata or {}
    for key in ("nodes_visited", "evaluations"):
        if key in meta:
            return int(meta[key])
    return None


# ----------------------------------------------------------------------
# Giá trị tham chiếu và gap
# ----------------------------------------------------------------------

def dp_reference(instance: KnapsackInstance) -> int:
    """
    Giá trị tối ưu bằng quy hoạch động O(n*C).
    Chỉ dùng làm đáp án tham chiếu để tính gap cho bộ dữ liệu lớn
    mà Backtracking không chạy xong, không phải thuật toán được so sánh.
    """
    best = np.zeros(instance.C + 1, dtype=np.int64)
    for w, v in zip(instance.w.tolist(), instance.v.tolist()):
        if w <= instance.C:
            best[w:] = np.maximum(best[w:], best[:-w] + v)
    return int(best[instance.C])


def compute_gap(value: float, reference: Optional[float]) -> Optional[float]:
    """Optimality gap (%) = (reference - value) / reference * 100."""
    if reference is None or pd.isna(reference):
        return None
    if reference == 0:
        return 0.0
    return (reference - value) / reference * 100.0


# ----------------------------------------------------------------------
# Cấu hình thuật toán
# ----------------------------------------------------------------------

@dataclass
class AlgorithmSpec:
    """
    Mô tả một thuật toán tham gia thực nghiệm.

    factory      : hàm nhận seed (hoặc None) và trả về một solver mới.
    deterministic: True nếu kết quả không phụ thuộc seed (chỉ cần chạy 1 lần).
    exact        : True nếu thuật toán cho lời giải tối ưu khi chạy xong.
    """
    name: str
    factory: Callable[[Optional[int]], BaseSolver]
    deterministic: bool = False
    exact: bool = False


def default_algorithms(
    population_size: int = 30,
    max_iterations: int = 100,
) -> List[AlgorithmSpec]:
    """Hai thuật toán hiện có trong repo."""
    return [
        AlgorithmSpec(
            name="Original Backtracking",
            factory=lambda seed: OriginalBacktrackingSolver(),
            deterministic=True,
            exact=True,
        ),
        AlgorithmSpec(
            name="Binary WOA",
            factory=lambda seed: BinaryWOASolver(
                population_size=population_size,
                max_iterations=max_iterations,
                seed=seed,
            ),
        ),
    ]


# ----------------------------------------------------------------------
# Chạy thực nghiệm
# ----------------------------------------------------------------------

def run_benchmark(
    dataset_paths: Iterable[str | Path],
    algorithms: Optional[List[AlgorithmSpec]] = None,
    runs: int = 10,
    timeout: Optional[float] = 30.0,
    base_seed: int = 0,
    use_dp_reference: bool = True,
    keep_histories: bool = False,
    verbose: bool = True,
) -> pd.DataFrame | tuple[pd.DataFrame, Dict]:
    """
    Chạy mọi thuật toán trên mọi bộ dữ liệu.

    Thuật toán ngẫu nhiên chạy `runs` lần với seed = base_seed + run.
    Thuật toán tất định (Backtracking) chỉ chạy 1 lần.

    Trả về DataFrame, mỗi dòng là một lần chạy (cột theo RECORD_COLUMNS).
    Nếu keep_histories=True, trả thêm dict {(dataset, algorithm, run): convergence_history}.
    """
    algorithms = algorithms or default_algorithms()
    records: List[Dict[str, Any]] = []
    histories: Dict[tuple, List[int]] = {}

    for path in dataset_paths:
        data = load_dataset(path)
        instance = KnapsackInstance.from_dict(data)
        name = data.get("name", Path(path).stem)
        dataset_records: List[Dict[str, Any]] = []

        for spec in algorithms:
            n_runs = 1 if spec.deterministic else runs
            for run in range(n_runs):
                seed = None if spec.deterministic else base_seed + run
                solver = spec.factory(seed)
                result = run_solver(solver, data, instance, timeout)

                record = {
                    "dataset": name,
                    "type": data.get("type"),
                    "n_items": instance.n,
                    "capacity": instance.C,
                    "algorithm": spec.name,
                    "run": run,
                    "seed": seed,
                    "best_value": int(result.best_value),
                    "total_weight": int(result.total_weight),
                    "exec_time": float(result.exec_time),
                    "work": work_done(result),
                    "timed_out": bool(result.metadata.get("timed_out", False)),
                    "feasible": verify_result(result, instance),
                    "_exact": spec.exact,
                }
                dataset_records.append(record)

                if keep_histories:
                    histories[(name, spec.name, run)] = list(result.convergence_history)

                if verbose:
                    flag = " (timeout)" if record["timed_out"] else ""
                    print(
                        f"{name:<40} {spec.name:<22} run {run:>2}: "
                        f"value={record['best_value']:<8} time={record['exec_time']:.3f}s{flag}",
                        flush=True,
                    )

        ref_value, ref_source = _reference_value(data, instance, dataset_records, use_dp_reference)
        for record in dataset_records:
            record["ref_value"] = ref_value
            record["ref_source"] = ref_source
            record["gap_percent"] = compute_gap(record["best_value"], ref_value)
            record["is_optimal"] = (
                ref_source != "best_known" and record["best_value"] == ref_value
            )
            record.pop("_exact")
        records.extend(dataset_records)

    df = pd.DataFrame(records, columns=RECORD_COLUMNS)
    return (df, histories) if keep_histories else df


def _reference_value(
    data: Dict[str, Any],
    instance: KnapsackInstance,
    records: List[Dict[str, Any]],
    use_dp_reference: bool,
) -> tuple[int, str]:
    """Chọn giá trị tham chiếu theo thứ tự ưu tiên ghi ở đầu file."""
    if data.get("optimal_value") is not None:
        return int(data["optimal_value"]), "dataset"

    exact = [r for r in records if r["_exact"] and not r["timed_out"] and r["feasible"]]
    if exact:
        return max(r["best_value"] for r in exact), "backtracking"

    if use_dp_reference:
        return dp_reference(instance), "dp_reference"

    feasible = [r["best_value"] for r in records if r["feasible"]]
    return (max(feasible) if feasible else 0), "best_known"


# ----------------------------------------------------------------------
# Tổng hợp
# ----------------------------------------------------------------------

def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """
    Gộp các lần chạy theo (bộ dữ liệu, thuật toán):
    best / mean / std / worst value, mean time, mean gap, tỉ lệ đạt tối ưu, số lần timeout.
    """
    if df.empty:
        return pd.DataFrame()

    grouped = df.groupby(
        ["dataset", "type", "n_items", "algorithm"], sort=False, as_index=False
    )
    summary = grouped.agg(
        runs=("run", "count"),
        ref_value=("ref_value", "first"),
        ref_source=("ref_source", "first"),
        best_value=("best_value", "max"),
        mean_value=("best_value", "mean"),
        std_value=("best_value", "std"),
        worst_value=("best_value", "min"),
        mean_time=("exec_time", "mean"),
        mean_work=("work", "mean"),
        mean_gap=("gap_percent", "mean"),
        best_gap=("gap_percent", "min"),
        optimal_rate=("is_optimal", "mean"),
        timeouts=("timed_out", "sum"),
        all_feasible=("feasible", "all"),
    )
    summary["std_value"] = summary["std_value"].fillna(0.0)
    return summary


def save_results(
    df: pd.DataFrame,
    summary: pd.DataFrame,
    out_dir: str | Path = RESULT_DIR,
    tag: Optional[str] = None,
) -> Dict[str, Path]:
    """Lưu kết quả từng lần chạy và bảng tổng hợp ra CSV (UTF-8, mở được bằng Excel)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = tag or time.strftime("%Y%m%d_%H%M%S")

    runs_path = out_dir / f"runs_{tag}.csv"
    summary_path = out_dir / f"summary_{tag}.csv"
    df.to_csv(runs_path, index=False, encoding="utf-8-sig")
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    return {"runs": runs_path, "summary": summary_path}


def print_summary(summary: pd.DataFrame) -> None:
    """In bảng tổng hợp gọn ra màn hình."""
    cols = [
        "dataset", "algorithm", "runs", "ref_value", "ref_source", "best_value",
        "mean_value", "mean_gap", "optimal_rate", "mean_time", "timeouts",
    ]
    with pd.option_context(
        "display.max_rows", None, "display.width", 200, "display.float_format", "{:.3f}".format
    ):
        print(summary[cols].to_string(index=False))


# ----------------------------------------------------------------------
# Dòng lệnh
# ----------------------------------------------------------------------

def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark Backtracking và Binary WOA cho 0/1 Knapsack")
    parser.add_argument("--sizes", type=int, nargs="*", default=[10, 15, 20, 25, 35, 50, 100, 200],
                        help="Các giá trị n cần chạy (mặc định bỏ n=500 cho nhanh).")
    parser.add_argument("--types", nargs="*", default=None,
                        help="uncorrelated weakly_correlated strongly_correlated")
    parser.add_argument("--runs", type=int, default=10, help="Số lần chạy cho thuật toán ngẫu nhiên.")
    parser.add_argument("--timeout", type=float, default=30.0, help="Giới hạn thời gian mỗi lần chạy (giây).")
    parser.add_argument("--pop", type=int, default=30, help="Số cá voi của Binary WOA.")
    parser.add_argument("--iters", type=int, default=100, help="Số vòng lặp của Binary WOA.")
    parser.add_argument("--seed", type=int, default=0, help="Seed đầu tiên.")
    parser.add_argument("--no-dp-reference", action="store_true",
                        help="Không dùng quy hoạch động làm tham chiếu, dùng best_known.")
    parser.add_argument("--no-plots", action="store_true", help="Không vẽ biểu đồ.")
    parser.add_argument("--quick", action="store_true",
                        help="Chạy nhanh: n <= 25, 3 lần chạy, timeout 10 giây.")
    parser.add_argument("--out", default=str(RESULT_DIR), help="Thư mục lưu kết quả.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = _parse_args(argv)
    if args.quick:
        args.sizes = [10, 15, 20, 25]
        args.runs = 3
        args.timeout = 10.0

    paths = list_datasets(sizes=args.sizes, types=args.types)
    if not paths:
        raise SystemExit("Không tìm thấy bộ dữ liệu phù hợp.")

    df, histories = run_benchmark(
        paths,
        algorithms=default_algorithms(args.pop, args.iters),
        runs=args.runs,
        timeout=args.timeout,
        base_seed=args.seed,
        use_dp_reference=not args.no_dp_reference,
        keep_histories=True,
    )
    summary = summarize(df)
    files = save_results(df, summary, args.out)

    print("\n=== BẢNG TỔNG HỢP ===")
    print_summary(summary)
    print(f"\nĐã lưu: {files['runs']}\n        {files['summary']}")

    if not args.no_plots:
        from evaluation.visualizer import save_all_figures

        figure_paths = save_all_figures(
            summary, histories, Path(args.out) / "figures", timeout=args.timeout
        )
        for p in figure_paths:
            print(f"        {p}")


if __name__ == "__main__":
    main()
