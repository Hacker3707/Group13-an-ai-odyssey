import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Hỗ trợ chạy cả `python -m evaluation.benchmark_backtracking_variants`
# lẫn chạy trực tiếp bằng nút Run trên VS Code
_THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = _THIS_DIR.parent if _THIS_DIR.name == "evaluation" else _THIS_DIR
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from algorithms.backtracking_branch_and_bound import BranchAndBoundBacktrackingSolver, build_backtracking_variants
from knapsack.problem__0_1 import KnapsackInstance


def load_instances(data_dir: Path) -> List[Tuple[Path, dict, KnapsackInstance]]:
    """Đọc toàn bộ file JSON hợp lệ trong thư mục data/ và sắp xếp tăng dần theo n."""
    loaded: List[Tuple[Path, dict, KnapsackInstance]] = []
    for path in sorted(data_dir.rglob("*.json")):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            instance = KnapsackInstance.from_dict(data)
            loaded.append((path, data, instance))
        except Exception as exc:
            print(f"[Bỏ qua] Không đọc được {path.name}: {exc}")

    loaded.sort(key=lambda item: (item[2].n, item[0].name))
    return loaded


def run_benchmark(
    data_dir: Path,
    output_dir: Path,
    timeout_seconds: float,
    max_n: Optional[int] = None,
) -> None:
    if not data_dir.exists():
        print(f"Không tìm thấy thư mục dữ liệu: {data_dir}")
        return

    instances = load_instances(data_dir)
    if max_n is not None:
        instances = [item for item in instances if item[2].n <= max_n]

    if not instances:
        print(f"Không tìm thấy bộ dữ liệu JSON phù hợp trong {data_dir}")
        return

    variants = build_backtracking_variants()
    variant_names = list(variants.keys())
    summary: Dict[str, List[dict]] = {name: [] for name in variant_names}
    run_rows: List[dict] = []

    header = (
        f"{'Dataset':<36} | {'n':>3} | {'Variant':<34} | {'Time(s)':>8} | "
        f"{'Nodes':>10} | {'ToBest':>9} | {'T_Best(s)':>9} | "
        f"{'Pruned':>9} | {'Best':>8} | {'Gap(%)':>7} | {'TO':>3}"
    )
    print(f"Chạy benchmark 4 phiên bản Backtracking | timeout={timeout_seconds}s | datasets={len(instances)}")
    print(header)
    print("-" * len(header))

    for path, data, instance in instances:
        known_opt = data.get("optimal_value")

        run_results = {
            name: solver.solve(instance, timeout=timeout_seconds)
            for name, solver in variants.items()
        }

        # Xác định giá trị tối ưu chuẩn Z* (chỉ coi là exact khi có optimal_value hoặc có bản không timeout)
        ref_opt: Optional[int] = known_opt
        if ref_opt is None:
            exact_vals = [
                r.best_value
                for r in run_results.values()
                if not r.metadata["timed_out"]
            ]
            if exact_vals:
                ref_opt = max(exact_vals)

        ori_nodes = run_results["Original Backtracking"].metadata["nodes_visited"]

        for name in variant_names:
            res = run_results[name]
            nodes = res.metadata["nodes_visited"]
            nodes_to_best = res.metadata["nodes_to_best"]
            time_to_best = res.metadata["time_to_best"]
            pruned = res.metadata["nodes_pruned_bound"]
            timed_out = res.metadata["timed_out"]

            if ref_opt is None:
                gap: Optional[float] = None
            elif ref_opt == 0:
                gap = 0.0
            else:
                gap = (ref_opt - res.best_value) / ref_opt * 100.0

            node_reduction_pct = (
                (ori_nodes - nodes) / ori_nodes * 100.0 if ori_nodes > 0 else 0.0
            )

            row = {
                "dataset": path.name,
                "n": instance.n,
                "capacity": instance.C,
                "variant": name,
                "exec_time": round(res.exec_time, 6),
                "nodes_visited": nodes,
                "nodes_to_best": nodes_to_best,
                "time_to_best": round(time_to_best, 6),
                "nodes_pruned_bound": pruned,
                "node_reduction_vs_ori_pct": round(node_reduction_pct, 2),
                "best_value": res.best_value,
                "total_weight": res.total_weight,
                "ref_optimal_value": "" if ref_opt is None else ref_opt,
                "optimality_gap_pct": "" if gap is None else round(gap, 4),
                "timed_out": timed_out,
                "timeout_limit": timeout_seconds,
            }
            run_rows.append(row)

            summary[name].append(
                {
                    "time": res.exec_time,
                    "nodes": nodes,
                    "nodes_to_best": nodes_to_best,
                    "time_to_best": time_to_best,
                    "pruned": pruned,
                    "node_reduction_pct": node_reduction_pct,
                    "best": res.best_value,
                    "gap": gap,
                    "timed_out": timed_out,
                }
            )

            gap_str = f"{gap:>6.2f}%" if gap is not None else f"{'N/A':>7}"
            print(
                f"{path.name:<36} | {instance.n:>3} | {name:<34} | {res.exec_time:>8.4f} | "
                f"{nodes:>10,} | {nodes_to_best:>9,} | {time_to_best:>9.4f} | "
                f"{pruned:>9,} | {res.best_value:>8,} | {gap_str} | {'YES' if timed_out else 'NO':>3}"
            )
        print("-" * len(header))

    # Bảng tổng hợp trung bình theo từng phiên bản
    summary_rows: List[dict] = []
    print("\n=== TỔNG HỢP TRUNG BÌNH TRÊN TẤT CẢ BỘ DỮ LIỆU ===")
    sum_header = (
        f"{'Variant':<34} | {'Avg Time(s)':>11} | {'Avg Nodes':>12} | "
        f"{'Avg ToBest':>11} | {'Avg T_Best':>10} | {'NodeRed(%)':>10} | "
        f"{'Avg Gap(%)':>10} | {'Timeout Rate':>12}"
    )
    print(sum_header)
    print("-" * len(sum_header))

    for name in variant_names:
        rows = summary[name]
        count = len(rows)
        avg_t = sum(r["time"] for r in rows) / count
        avg_n = sum(r["nodes"] for r in rows) / count
        avg_ntb = sum(r["nodes_to_best"] for r in rows) / count
        avg_ttb = sum(r["time_to_best"] for r in rows) / count
        avg_pruned = sum(r["pruned"] for r in rows) / count
        avg_red = sum(r["node_reduction_pct"] for r in rows) / count
        to_rate = sum(1 for r in rows if r["timed_out"]) / count * 100.0

        valid_gaps = [r["gap"] for r in rows if r["gap"] is not None]
        avg_g: Optional[float] = (
            sum(valid_gaps) / len(valid_gaps) if valid_gaps else None
        )

        summary_rows.append(
            {
                "variant": name,
                "datasets_count": count,
                "avg_exec_time": round(avg_t, 6),
                "avg_nodes_visited": round(avg_n, 2),
                "avg_nodes_to_best": round(avg_ntb, 2),
                "avg_time_to_best": round(avg_ttb, 6),
                "avg_nodes_pruned_bound": round(avg_pruned, 2),
                "avg_node_reduction_vs_ori_pct": round(avg_red, 2),
                "avg_optimality_gap_pct": "" if avg_g is None else round(avg_g, 4),
                "timeout_rate_pct": round(to_rate, 2),
                "timeout_limit": timeout_seconds,
            }
        )

        avg_g_str = f"{avg_g:>9.2f}%" if avg_g is not None else f"{'N/A':>10}"
        print(
            f"{name:<34} | {avg_t:>11.4f} | {avg_n:>12,.1f} | "
            f"{avg_ntb:>11,.1f} | {avg_ttb:>10.4f} | {avg_red:>9.2f}% | "
            f"{avg_g_str} | {to_rate:>11.1f}%"
        )

    # Lưu kết quả ra CSV trong evaluation/results/
    output_dir.mkdir(parents=True, exist_ok=True)
    runs_csv = output_dir / "backtracking_variants_runs.csv"
    summary_csv = output_dir / "backtracking_variants_summary.csv"

    with open(runs_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(run_rows[0].keys()))
        writer.writeheader()
        writer.writerows(run_rows)

    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"\nĐã lưu kết quả chi tiết tại : {runs_csv}")
    print(f"Đã lưu bảng tổng hợp tại    : {summary_csv}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark 4 phiên bản Backtracking (từ Original đến Branch and Bound)."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data",
        help="Thư mục chứa các file dữ liệu JSON (mặc định: data/).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "evaluation" / "results",
        help="Thư mục lưu file CSV kết quả (mặc định: evaluation/results/).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=5.0,
        help="Giới hạn thời gian (giây) cho mỗi lần chạy (mặc định: 5.0).",
    )
    parser.add_argument(
        "--max-n",
        type=int,
        default=None,
        help="Chỉ chạy các bộ dữ liệu có số đồ vật <= max-n (tùy chọn).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_benchmark(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        timeout_seconds=args.timeout,
        max_n=args.max_n,
    )
def build_backtracking_variants() -> dict[str, BranchAndBoundBacktrackingSolver]:
    """Tạo trọn bộ 4 phiên bản thực nghiệm từ Original đến Branch and Bound."""
    return {
        "Original Backtracking": BranchAndBoundBacktrackingSolver(
            branch_ordering=False, bound_pruning=False
        ),
        "Backtracking + Branch Ordering": BranchAndBoundBacktrackingSolver(
            branch_ordering=True, bound_pruning=False
        ),
        "Backtracking + Bound-based Pruning": BranchAndBoundBacktrackingSolver(
            branch_ordering=False, bound_pruning=True
        ),
        "Branch and Bound": BranchAndBoundBacktrackingSolver(
            branch_ordering=True, bound_pruning=True
        ),
    }