"""
Thực nghiệm 4 biến thể Improved Binary WOA (issue #26).

So sánh Binary WOA gốc với IBWOA-1 (V-shaped), IBWOA-2 (Two-stage Repair),
IBWOA-3 (Nonlinear + Mutation), IBWOA-4 (kết hợp cả ba) và IBWOA-5 (Two-stage Repair
+ Nonlinear + Mutation, bỏ V-shaped) để xác định cơ chế nào
thật sự hiệu quả. Branch and Bound chỉ chạy để lấy giá trị tối ưu tham chiếu.

Các chỉ số ghi lại cho từng biến thể:
    - mean_gap, optimal_rate, std_value, mean_time (như issue #16)
    - last_improve   : vòng cải thiện cuối cùng (đo hiện tượng hội tụ sớm)
    - win/tie/loss   : so với Binary WOA gốc trên CÙNG bộ dữ liệu và CÙNG seed

Cách chạy:
    python -m evaluation.benchmark_ibwoa_variants                 # mặc định 20 lần chạy
    python -m evaluation.benchmark_ibwoa_variants --quick         # chạy nhanh để kiểm tra
    python -m evaluation.benchmark_ibwoa_variants --runs 30 --sizes 50 100 200 500
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

# Hỗ trợ cả `python -m evaluation.benchmark_ibwoa_variants` lẫn nút Run trên VS Code.
_THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = _THIS_DIR.parent if _THIS_DIR.name == "evaluation" else _THIS_DIR
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from algorithms.backtracking_branch_and_bound import BranchAndBoundBacktrackingSolver
from algorithms.bwoa import BinaryWOASolver
from algorithms.ibwoa import ImprovedBinaryWOASolver
from evaluation.benchmark import AlgorithmSpec, list_datasets, run_benchmark, summarize

RESULT_DIR = PROJECT_ROOT / "evaluation" / "results" / "ibwoa"
REFERENCE_NAME = "Branch and Bound (tham chiếu)"
BASELINE = "Binary WOA"
VARIANT_ORDER = [
    BASELINE,
    "IBWOA-1 V-shaped",
    "IBWOA-2 Two-stage Repair",
    "IBWOA-3 Nonlinear + Mutation",
    "IBWOA-4 Combined",
    "IBWOA-5 Repair + Nonlinear",
]
TYPE_LABELS = {
    "uncorrelated": "Không tương quan",
    "weakly_correlated": "Tương quan yếu",
    "strongly_correlated": "Tương quan mạnh",
}


def build_specs(pop: int, iters: int) -> List[AlgorithmSpec]:
    """Thuật toán tham gia: Branch and Bound (tham chiếu), BWOA gốc và 4 biến thể IBWOA."""
    flags = {
        "IBWOA-1 V-shaped": dict(v_shaped=True),
        "IBWOA-2 Two-stage Repair": dict(two_stage_repair=True),
        "IBWOA-3 Nonlinear + Mutation": dict(nonlinear_mutation=True),
        "IBWOA-4 Combined": dict(v_shaped=True, two_stage_repair=True, nonlinear_mutation=True),
        "IBWOA-5 Repair + Nonlinear": dict(two_stage_repair=True, nonlinear_mutation=True),
    }
    specs = [
        AlgorithmSpec(REFERENCE_NAME, lambda s: BranchAndBoundBacktrackingSolver(),
                      deterministic=True, exact=True),
        AlgorithmSpec(BASELINE, lambda s: BinaryWOASolver(pop, iters, seed=s)),
    ]
    for name, kw in flags.items():
        specs.append(AlgorithmSpec(
            name, lambda s, kw=kw, name=name: ImprovedBinaryWOASolver(pop, iters, seed=s, name=name, **kw)))
    return specs


def last_improvement(history: Sequence[int]) -> int:
    """Vòng cuối cùng giá trị tốt nhất còn tăng (vòng 0 là khởi tạo)."""
    final = history[-1]
    return next(i for i, v in enumerate(history) if v == final)


def add_last_improvement(df: pd.DataFrame, histories: Dict[tuple, List[int]]) -> pd.DataFrame:
    df = df.copy()
    df["last_improve"] = [
        last_improvement(histories[(d, a, r)]) if a != REFERENCE_NAME else np.nan
        for d, a, r in zip(df["dataset"], df["algorithm"], df["run"])
    ]
    return df


def paired_vs_baseline(df: pd.DataFrame) -> pd.DataFrame:
    """Thắng/hòa/thua của từng biến thể so với BWOA gốc, ghép theo bộ dữ liệu và seed."""
    woa = df[df["algorithm"].isin(VARIANT_ORDER)]
    pivot = woa.pivot_table(index=["dataset", "type", "n_items", "seed"],
                            columns="algorithm", values="best_value")
    rows = []
    for name in VARIANT_ORDER[1:]:
        diff = pivot[name] - pivot[BASELINE]
        rows.append({
            "algorithm": name,
            "pairs": int(diff.notna().sum()),
            "win": int((diff > 0).sum()),
            "tie": int((diff == 0).sum()),
            "loss": int((diff < 0).sum()),
            "mean_value_gain": float(diff.mean()),
        })
    return pd.DataFrame(rows)


def overall_table(df: pd.DataFrame) -> pd.DataFrame:
    """Bảng tổng hợp toàn bộ bộ dữ liệu theo từng biến thể."""
    woa = df[df["algorithm"].isin(VARIANT_ORDER)]
    table = woa.groupby("algorithm").agg(
        mean_gap=("gap_percent", "mean"),
        max_gap=("gap_percent", "max"),
        optimal_rate=("is_optimal", "mean"),
        mean_last_improve=("last_improve", "mean"),
        mean_time=("exec_time", "mean"),
    ).reindex(VARIANT_ORDER)
    table["optimal_rate"] *= 100
    return table.reset_index()


def gap_by_type_and_size(df: pd.DataFrame) -> pd.DataFrame:
    woa = df[df["algorithm"].isin(VARIANT_ORDER)]
    table = woa.pivot_table(index=["type", "n_items"], columns="algorithm",
                            values="gap_percent", aggfunc="mean")
    return table[VARIANT_ORDER].reset_index()


# ----------------------------------------------------------------------
# Biểu đồ
# ----------------------------------------------------------------------

def plot_gap_by_type(df: pd.DataFrame, out: Path) -> Path:
    woa = df[df["algorithm"].isin(VARIANT_ORDER)]
    table = woa.pivot_table(index="type", columns="algorithm", values="gap_percent", aggfunc="mean")
    table = table.reindex([t for t in TYPE_LABELS if t in table.index])[VARIANT_ORDER]

    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(len(table.index))
    width = 0.8 / len(VARIANT_ORDER)
    for k, name in enumerate(VARIANT_ORDER):
        ax.bar(x + (k - (len(VARIANT_ORDER) - 1) / 2) * width, table[name], width, label=name)
    ax.set_xticks(x, [TYPE_LABELS[t] for t in table.index])
    ax.set_ylabel("Gap trung bình (%)")
    ax.set_title("Gap trung bình của từng biến thể theo loại dữ liệu (càng thấp càng tốt)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = out / "ibwoa_gap_by_type.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_convergence(histories: Dict[tuple, List[int]], dataset: str, ref: float, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name in VARIANT_ORDER:
        curves = [np.asarray(h, float) for (d, a, _), h in histories.items() if d == dataset and a == name]
        if not curves:
            continue
        length = min(len(c) for c in curves)
        gap = (ref - np.vstack([c[:length] for c in curves]).mean(axis=0)) / ref * 100
        ax.plot(np.arange(length), gap, label=name)
    ax.set_yscale("symlog", linthresh=0.01)
    ax.set_xlabel("Vòng lặp")
    ax.set_ylabel("Gap trung bình (%)")
    ax.set_title(f"Đường hội tụ: {dataset}")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = out / f"ibwoa_convergence_{dataset}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ----------------------------------------------------------------------
# Chạy
# ----------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Thực nghiệm 4 biến thể Improved Binary WOA (#26)")
    parser.add_argument("--sizes", type=int, nargs="*", default=[15, 25, 35, 50, 100, 200, 500])
    parser.add_argument("--types", nargs="*", default=None)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--pop", type=int, default=30)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--quick", action="store_true", help="n <= 35, 3 lần chạy, 30 vòng")
    parser.add_argument("--out", default=str(RESULT_DIR))
    args = parser.parse_args(argv)

    if args.quick:
        args.sizes, args.runs, args.iters = [15, 25, 35], 3, 30

    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    paths = list_datasets(sizes=args.sizes, types=args.types)
    df, histories = run_benchmark(paths, algorithms=build_specs(args.pop, args.iters),
                                  runs=args.runs, timeout=args.timeout, keep_histories=True)
    df = add_last_improvement(df, histories)

    summary = summarize(df)
    summary["mean_last_improve"] = summary.apply(
        lambda r: df[(df.dataset == r.dataset) & (df.algorithm == r.algorithm)]["last_improve"].mean(), axis=1)
    overall = overall_table(df)
    paired = paired_vs_baseline(df)
    by_size = gap_by_type_and_size(df)

    df.to_csv(out / "ibwoa_runs.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(out / "ibwoa_summary.csv", index=False, encoding="utf-8-sig")
    overall.to_csv(out / "ibwoa_overall.csv", index=False, encoding="utf-8-sig")
    paired.to_csv(out / "ibwoa_vs_bwoa.csv", index=False, encoding="utf-8-sig")
    by_size.to_csv(out / "ibwoa_gap_by_size.csv", index=False, encoding="utf-8-sig")

    figures = [plot_gap_by_type(df, out / "figures")]
    for kind in TYPE_LABELS:
        part = summary[(summary["type"] == kind) & (summary["algorithm"] == BASELINE)]
        if not part.empty:
            row = part.sort_values("n_items").iloc[-1]
            figures.append(plot_convergence(histories, row["dataset"], row["ref_value"], out / "figures"))

    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print("\n=== TỔNG HỢP TOÀN BỘ BỘ DỮ LIỆU ===")
        print(overall.to_string(index=False))
        print("\n=== SO VỚI BINARY WOA GỐC (cùng bộ dữ liệu, cùng seed) ===")
        print(paired.to_string(index=False))
        print("\n=== GAP TRUNG BÌNH (%) THEO LOẠI VÀ KÍCH THƯỚC ===")
        print(by_size.to_string(index=False))
    print(f"\nĐã lưu kết quả vào {out}")
    for f in figures:
        print(f"        {f}")


if __name__ == "__main__":
    main()
