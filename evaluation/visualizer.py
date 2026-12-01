"""
Vẽ biểu đồ cho phần thực nghiệm (issue #16).

    - plot_time_vs_n      : thời gian chạy theo số vật n (trục y dạng log).
    - plot_gap_vs_n       : optimality gap trung bình theo số vật n.
    - plot_convergence    : đường hội tụ trung bình của thuật toán ngẫu nhiên trên một bộ dữ liệu.
    - save_all_figures    : vẽ và lưu toàn bộ biểu đồ ra file PNG.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional

import matplotlib

matplotlib.use("Agg")  # vẽ ra file, không cần màn hình
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TYPE_LABELS = {
    "uncorrelated": "Không tương quan",
    "weakly_correlated": "Tương quan yếu",
    "strongly_correlated": "Tương quan mạnh",
}
TYPE_ORDER = ["uncorrelated", "weakly_correlated", "strongly_correlated"]


def _types_in(summary: pd.DataFrame) -> List[str]:
    present = list(summary["type"].dropna().unique())
    return [t for t in TYPE_ORDER if t in present] + [t for t in present if t not in TYPE_ORDER]


def _panel_grid(n_panels: int, title: str):
    fig, axes = plt.subplots(1, n_panels, figsize=(5 * n_panels, 4), squeeze=False, sharey=True)
    fig.suptitle(title, fontsize=13)
    return fig, axes[0]


def plot_time_vs_n(summary: pd.DataFrame, timeout: Optional[float] = None):
    """Thời gian chạy trung bình theo n, mỗi loại dữ liệu một ô, mỗi thuật toán một đường."""
    types = _types_in(summary)
    fig, axes = _panel_grid(len(types), "Thời gian chạy theo số vật n")

    for ax, kind in zip(axes, types):
        part = summary[summary["type"] == kind]
        for algo, rows in part.groupby("algorithm", sort=False):
            rows = rows.sort_values("n_items")
            ax.plot(rows["n_items"], rows["mean_time"], marker="o", label=algo)
            hit = rows[rows["timeouts"] > 0]
            if not hit.empty:
                ax.scatter(hit["n_items"], hit["mean_time"], marker="x", s=80, color="red",
                           zorder=5, label=f"{algo} (timeout)")
        if timeout:
            ax.axhline(timeout, color="grey", linestyle="--", linewidth=1)
        ax.set_yscale("log")
        ax.set_title(TYPE_LABELS.get(kind, kind))
        ax.set_xlabel("Số vật n")
        ax.grid(True, which="both", alpha=0.3)
    axes[0].set_ylabel("Thời gian (giây, thang log)")
    axes[-1].legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_gap_vs_n(summary: pd.DataFrame):
    """Gap trung bình (%) theo n, mỗi loại dữ liệu một ô."""
    types = _types_in(summary)
    fig, axes = _panel_grid(len(types), "Optimality gap trung bình theo số vật n")

    for ax, kind in zip(axes, types):
        part = summary[summary["type"] == kind]
        for algo, rows in part.groupby("algorithm", sort=False):
            rows = rows.sort_values("n_items")
            ax.plot(rows["n_items"], rows["mean_gap"], marker="o", label=algo)
        ax.set_title(TYPE_LABELS.get(kind, kind))
        ax.set_xlabel("Số vật n")
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("Gap (%)")
    axes[-1].legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_convergence(
    histories: Dict[tuple, List[int]],
    dataset: str,
    algorithm: str,
    ref_value: Optional[float] = None,
):
    """
    Đường hội tụ của một thuật toán ngẫu nhiên trên một bộ dữ liệu:
    đường đậm là trung bình các lần chạy, vùng mờ là khoảng min đến max.
    """
    curves = [np.asarray(h, dtype=float) for (d, a, _), h in histories.items()
              if d == dataset and a == algorithm and len(h) > 0]
    if not curves:
        raise ValueError(f"Không có lịch sử hội tụ cho {algorithm} trên {dataset}.")

    length = min(len(c) for c in curves)
    stack = np.vstack([c[:length] for c in curves])
    x = np.arange(length)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(x, stack.mean(axis=0), label=f"{algorithm} (trung bình {len(curves)} lần chạy)")
    ax.fill_between(x, stack.min(axis=0), stack.max(axis=0), alpha=0.2)
    if ref_value is not None:
        ax.axhline(ref_value, color="black", linestyle="--", linewidth=1, label="Giá trị tham chiếu")
    ax.set_title(f"Đường hội tụ: {dataset}")
    ax.set_xlabel("Vòng lặp")
    ax.set_ylabel("Giá trị tốt nhất")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def save_all_figures(
    summary: pd.DataFrame,
    histories: Dict[tuple, List[int]],
    out_dir: str | Path,
    convergence_algorithms: Iterable[str] = ("Binary WOA",),
    timeout: Optional[float] = None,
) -> List[Path]:
    """Vẽ và lưu toàn bộ biểu đồ, trả về danh sách đường dẫn file PNG."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []

    for name, builder in (("time_vs_n.png", lambda: plot_time_vs_n(summary, timeout)),
                          ("gap_vs_n.png", lambda: plot_gap_vs_n(summary))):
        fig = builder()
        path = out_dir / name
        fig.savefig(path, dpi=150)
        plt.close(fig)
        saved.append(path)

    # Đường hội tụ: bộ dữ liệu lớn nhất của mỗi loại.
    for kind in _types_in(summary):
        part = summary[summary["type"] == kind]
        if part.empty:
            continue
        largest = part.sort_values("n_items").iloc[-1]
        for algo in convergence_algorithms:
            try:
                fig = plot_convergence(histories, largest["dataset"], algo, largest["ref_value"])
            except ValueError:
                continue
            safe_algo = algo.lower().replace(" ", "_")
            path = out_dir / f"convergence_{safe_algo}_{largest['dataset']}.png"
            fig.savefig(path, dpi=150)
            plt.close(fig)
            saved.append(path)

    return saved
