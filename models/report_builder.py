"""Tạo báo cáo từ các experiment đã lưu: CSV, Excel hoặc PDF có biểu đồ."""
from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path
from statistics import mean, pstdev

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure

from models.chart_palette import CATEGORICAL, GRID, INK, MUTED, NEUTRAL
from models.experiment_store import (
    ExperimentStore, gap_percent, record_reference, run_family, short_variant,
)

SUMMARY_COLUMNS = (
    ("experiment_id", "Experiment ID"), ("date", "Date"), ("dataset", "Dataset"),
    ("family", "Family"), ("algorithm", "Algorithm"), ("runs", "Runs"),
    ("best", "Best"), ("mean", "Mean"), ("std", "Std. dev."), ("worst", "Worst"),
    ("mean_gap", "Mean gap (%)"), ("optimal_rate", "Optimal rate (%)"),
    ("mean_time", "Mean time (s)"), ("feasibility", "Feasibility (%)"),
)
RUN_COLUMNS = (
    ("experiment_id", "Experiment ID"), ("date", "Date"), ("dataset", "Dataset"),
    ("family", "Family"), ("algorithm", "Algorithm"), ("run", "Run"), ("seed", "Seed"),
    ("best_value", "Best value"), ("gap", "Gap (%)"), ("time", "Time (s)"), ("status", "Status"),
)


class ReportError(RuntimeError):
    """Không tạo được báo cáo (thiếu dữ liệu hoặc thiếu thư viện)."""


def _fmt(value, digits):
    return "--" if value is None else round(float(value), digits)


def summary_rows(records):
    """Một dòng cho mỗi (experiment, biến thể), tính lại từ dữ liệu từng lần chạy."""
    rows = []
    for path, record in records:
        info = ExperimentStore.summarize(record, path)
        reference = record_reference(record)
        grouped = {}
        for run in record.get("runs", []):
            grouped.setdefault(run.get("variant", run.get("algorithm", "--")), []).append(run)
        for variant, runs in grouped.items():
            values = [run["best_value"] for run in runs]
            gaps = [gap_percent(v, reference) for v in values]
            gaps = [g for g in gaps if g is not None]
            judged = [run["passed"] for run in runs if run.get("passed") is not None]
            if not judged and reference is not None:
                judged = [value == reference for value in values]
            rows.append({
                "experiment_id": info["experiment_id"],
                "date": info["created_at"],
                "dataset": info["dataset"],
                "family": run_family(runs[0], record),
                "algorithm": variant,
                "runs": len(runs),
                "best": max(values),
                "mean": _fmt(mean(values), 2),
                "std": _fmt(pstdev(values), 2),
                "worst": min(values),
                "mean_gap": _fmt(mean(gaps), 4) if gaps else "--",
                "optimal_rate": _fmt(100 * sum(judged) / len(judged), 1) if judged else "--",
                "mean_time": _fmt(mean(run["time"] for run in runs), 6),
                "feasibility": _fmt(100 * sum(bool(run.get("feasible")) for run in runs) / len(runs), 1),
            })
    return rows


def run_rows(records):
    rows = []
    for path, record in records:
        rows += ExperimentStore.run_rows(record, path)
    return rows


def write_csv(path, rows, columns):
    with open(path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow([label for _, label in columns])
        for row in rows:
            writer.writerow([row.get(key, "") for key, _ in columns])


def _require(records):
    if not records:
        raise ReportError("No experiment matches this scope. Run or load an experiment first.")


def export_csv(path, records, include_runs=True, scope_label=""):
    """Ghi file tổng hợp; kèm file *_runs.csv chứa từng lần chạy."""
    _require(records)
    path = Path(path)
    write_csv(path, summary_rows(records), SUMMARY_COLUMNS)
    written = [path]
    if include_runs:
        runs_path = path.with_name(f"{path.stem}_runs{path.suffix or '.csv'}")
        write_csv(runs_path, run_rows(records), RUN_COLUMNS)
        written.append(runs_path)
    return written


def export_excel(path, records, include_runs=True, scope_label=""):
    _require(records)
    try:
        import pandas as pd
        import openpyxl  # noqa: F401  (pandas cần openpyxl để ghi .xlsx)
    except ImportError as exc:
        raise ReportError(
            "Excel export needs the openpyxl package. Install it with: python -m pip install openpyxl"
        ) from exc
    summary = pd.DataFrame(summary_rows(records), columns=[k for k, _ in SUMMARY_COLUMNS])
    summary.columns = [label for _, label in SUMMARY_COLUMNS]
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="Summary", index=False)
        if include_runs:
            runs = pd.DataFrame(run_rows(records), columns=[k for k, _ in RUN_COLUMNS])
            runs.columns = [label for _, label in RUN_COLUMNS]
            runs.to_excel(writer, sheet_name="Runs", index=False)
        for sheet in writer.sheets.values():
            for column in sheet.columns:
                width = max(len(str(cell.value or "")) for cell in column)
                sheet.column_dimensions[column[0].column_letter].width = min(max(10, width + 2), 48)
    return [Path(path)]


# ----------------------------------------------------------------------
# PDF
# ----------------------------------------------------------------------

def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#B9C5BD")
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)


def _text_page(pdf, title, lines):
    fig = Figure(figsize=(8.27, 11.69))
    fig.text(0.08, 0.92, title, fontsize=18, fontweight="bold", color=INK)
    y = 0.87
    for line in lines:
        fig.text(0.08, y, line, fontsize=10, color=INK)
        y -= 0.025
    pdf.savefig(fig)


def _table_page(pdf, title, rows, columns, subtitle=""):
    rows = [{**row, "algorithm": short_variant(row.get("algorithm", ""))} for row in rows]
    chunk = 28
    for start in range(0, max(len(rows), 1), chunk):
        part = rows[start:start + chunk]
        fig = Figure(figsize=(11.69, 8.27))
        fig.text(0.04, 0.95, title, fontsize=14, fontweight="bold", color=INK)
        if subtitle:
            fig.text(0.04, 0.92, subtitle, fontsize=9, color=MUTED)
        ax = fig.add_axes([0.04, 0.04, 0.92, 0.85])
        ax.set_axis_off()
        if part:
            table = ax.table(
                cellText=[[str(row.get(k, "")) for k, _ in columns] for row in part],
                colLabels=[label for _, label in columns], loc="upper center", cellLoc="left",
            )
            table.auto_set_font_size(False)
            table.set_fontsize(7.5)
            table.auto_set_column_width(list(range(len(columns))))
            table.scale(1, 1.35)
            for (r, _), cell in table.get_celld().items():
                cell.set_edgecolor("#D5DED8")
                if r == 0:
                    cell.set_facecolor("#E8EFEA")
                    cell.set_text_props(fontweight="bold", color=INK)
        pdf.savefig(fig)


def _chart_page(pdf, path, record):
    info = ExperimentStore.summarize(record, path)
    reference = record_reference(record)
    grouped = {}
    for run in record.get("runs", []):
        grouped.setdefault(run.get("variant", "--"), []).append(run)
    stochastic = {v: r for v, r in grouped.items() if run_family(r[0], record) != "Backtracking"}
    colors = {v: CATEGORICAL[i] if i < len(CATEGORICAL) else NEUTRAL for i, v in enumerate(stochastic)}

    def quality(value):
        return gap_percent(value, reference) if reference else float(value)

    fig = Figure(figsize=(11.69, 8.27))
    fig.text(0.04, 0.95, f"{info['experiment_id']} · {info['dataset']}", fontsize=14, fontweight="bold", color=INK)
    fig.text(0.04, 0.92, "Quality = gap to optimum (%), lower is better" if reference
             else "Quality = best value, higher is better (optimum unknown)", fontsize=9, color=MUTED)

    ax1 = fig.add_axes([0.06, 0.1, 0.42, 0.75])
    _style(ax1)
    for variant, runs in list(stochastic.items())[:len(CATEGORICAL)]:
        histories = [run.get("convergence_history") or [run["best_value"]] for run in runs]
        length = max(len(h) for h in histories)
        padded = np.array([h + [h[-1]] * (length - len(h)) for h in histories], dtype=float)
        curve = np.vectorize(quality)(padded).mean(axis=0)
        ax1.plot(np.arange(length), curve, color=colors[variant], linewidth=2, label=short_variant(variant))
    dashes = [(0, (6, 3)), (0, (2, 2)), (0, (6, 2, 1, 2)), (0, (10, 3))]
    exact_runs = [(v, r) for v, r in grouped.items() if v not in stochastic]
    for (variant, runs), dash in zip(exact_runs, dashes * 4):
        ax1.axhline(quality(runs[0]["best_value"]), color=INK, linestyle=dash, linewidth=1.4,
                    label=f"{short_variant(variant)} ({'exact' if runs[0].get('exact') else 'timeout'})")
    ax1.set_title("Mean quality per iteration", fontsize=10, loc="left", color=INK)
    ax1.set_xlabel("Iteration")
    ax1.set_ylabel("Gap to optimum (%)" if reference else "Best value")
    if len(grouped) >= 2:
        ax1.legend(fontsize=7, frameon=False)

    ax2 = fig.add_axes([0.62, 0.1, 0.34, 0.75])
    _style(ax2)
    names = list(grouped)
    times = [mean(run["time"] for run in grouped[v]) for v in names]
    bar_colors = [colors.get(v, NEUTRAL) for v in names]
    bars = ax2.barh(range(len(names)), times, color=bar_colors, height=0.5, edgecolor="white", linewidth=2)
    for bar, name in zip(bars, names):
        if name not in stochastic:
            bar.set_hatch("////")
    ax2.set_yticks(range(len(names)))
    ax2.set_yticklabels([short_variant(n) for n in names], fontsize=8)
    ax2.invert_yaxis()
    positive = [t for t in times if t > 0]
    if positive and max(positive) / max(min(positive), 1e-9) > 100:
        ax2.set_xscale("log")
    ax2.set_title("Mean runtime (s), hatched = Backtracking", fontsize=10, loc="left", color=INK)
    ax2.grid(False, axis="y")
    pdf.savefig(fig)


def export_pdf(path, records, include_runs=True, scope_label=""):
    _require(records)
    summaries = summary_rows(records)
    with PdfPages(path) as pdf:
        _text_page(pdf, "Knapsack Lab · Experiment report", [
            f"Generated: {datetime.now():%Y-%m-%d %H:%M}",
            f"Scope: {scope_label or 'selected experiments'}",
            f"Experiments: {len(records)}",
            f"Datasets: {', '.join(sorted({ExperimentStore.summarize(r, p)['dataset'] for p, r in records}))}",
            "",
            "Gap (%) = (Z* - Z) / Z* × 100, where Z* is the dataset optimum or an exact",
            "Backtracking result from the same experiment.",
            "Backtracking variants are deterministic and run once per experiment.",
        ])
        _table_page(pdf, "Summary by algorithm", summaries, SUMMARY_COLUMNS)
        for record_path, record in records:
            _chart_page(pdf, record_path, record)
        if include_runs:
            _table_page(pdf, "All runs", run_rows(records), RUN_COLUMNS)
    return [Path(path)]


EXPORTERS = {"CSV": export_csv, "Excel": export_excel, "PDF": export_pdf}
EXTENSIONS = {"CSV": ".csv", "Excel": ".xlsx", "PDF": ".pdf"}
