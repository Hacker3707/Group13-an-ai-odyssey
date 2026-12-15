"""Tab Graphs: biểu đồ so sánh các biến thể sau mỗi lần chạy.

Bốn dạng biểu đồ dùng chung một bộ màu cố định theo từng biến thể:

* Convergence curve (line): giá trị trung bình theo vòng lặp của các biến thể WOA,
  Backtracking vẽ thành đường ngang tham chiếu.
* Time vs quality (scatter): mỗi lần chạy là một điểm.
* Quality distribution (box plot): phân bố chất lượng nghiệm qua các lần chạy.
* Mean runtime (bar): thời gian chạy trung bình.

Chất lượng hiển thị là Gap (%) khi biết giá trị tối ưu (có sẵn trong dataset hoặc
do một biến thể Backtracking chạy hết cây tìm kiếm), ngược lại là Best value.
"""
from __future__ import annotations

import re
from statistics import mean

import matplotlib
import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QBrush, QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFrame, QHBoxLayout,
    QLabel, QListWidget, QListWidgetItem, QPushButton, QVBoxLayout, QWidget,
)

BACKTRACKING_VARIANTS = (
    "Original Backtracking",
    "Backtracking + Branch Ordering",
    "Backtracking + Bound-based Pruning",
    "Branch and Bound",
)
BT_SHORT = {
    "Original Backtracking": "Original BT",
    "Backtracking + Branch Ordering": "BT + Ordering",
    "Backtracking + Bound-based Pruning": "BT + Bound",
    "Branch and Bound": "Branch & Bound",
}
# Backtracking dùng màu mực trung tính, phân biệt bằng nét và ký hiệu.
BT_STYLE = {
    "Original Backtracking": ("#4A4A4A", (0, (6, 3)), "D"),
    "Backtracking + Branch Ordering": ("#4A4A4A", (0, (2, 2)), "s"),
    "Backtracking + Bound-based Pruning": ("#4A4A4A", (0, (6, 2, 1, 2)), "^"),
    "Branch and Bound": ("#111111", (0, (10, 3)), "P"),
}
# Bảng màu phân loại 8 ô (thứ tự cố định, không xoay vòng).
CATEGORICAL = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
MARKERS = ("o", "s", "^", "v", "D", "P", "X", "*")
MAX_WOA_SERIES = len(CATEGORICAL)
# Matplotlib 3.10 thay vert=False bằng orientation="horizontal".
_HORIZONTAL = (
    {"orientation": "horizontal"}
    if tuple(int(p) for p in matplotlib.__version__.split(".")[:2]) >= (3, 10)
    else {"vert": False}
)

CHARTS = (
    ("convergence", "Convergence curve (line)"),
    ("scatter", "Time vs quality (scatter)"),
    ("box", "Quality distribution (box plot)"),
    ("runtime", "Mean runtime (bar)"),
)
INK = "#1F2D26"
MUTED = "#5D6B63"
GRID = "#E3E9E5"

PANEL_STYLE = """
QFrame#graphPane { background:white; border:1px solid #E2EAE4; border-radius:10px; }
QLabel#graphTitle { color:#254936; font-size:10.5pt; font-weight:700; background:transparent; }
QLabel#graphHint { color:#738278; font-size:8.5pt; background:transparent; }
QCheckBox { background:transparent; spacing:6px; }
QCheckBox::indicator { width:15px; height:15px; border:1px solid #8FA898; border-radius:4px; background:white; }
QCheckBox::indicator:checked { background:#28734D; border-color:#28734D; }
QCheckBox#switch { font-weight:700; color:#254936; spacing:8px; }
QCheckBox#switch::indicator { width:34px; height:18px; border-radius:9px; background:#C9D3CC; border:1px solid #B4C2B8; }
QCheckBox#switch::indicator:checked { background:#28734D; border-color:#28734D; }
QListWidget { border:1px solid #DCE6DE; border-radius:7px; padding:4px; background:white; }
"""


def _swatch(color, hatched=False):
    pixmap = QPixmap(14, 14)
    pixmap.fill(QColor("transparent"))
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setBrush(QBrush(QColor(color), Qt.BrushStyle.BDiagPattern if hatched else Qt.BrushStyle.SolidPattern))
    painter.setPen(QColor(color))
    painter.drawRoundedRect(1, 1, 12, 12, 3, 3)
    painter.end()
    return QIcon(pixmap)


def short_label(variant, run=None):
    if variant in BT_SHORT:
        return BT_SHORT[variant]
    preset = (run or {}).get("preset") or {}
    code = preset.get("preset_code")
    if code:
        return code
    match = re.match(r"(IBWOA-\d+[A-Z]?)", variant)
    if match:
        return match.group(1)
    return {"Original Binary WOA": "BWOA", "Binary Vector WOA": "Vector WOA"}.get(variant, variant)


class GraphPanel(QWidget):
    """Biểu đồ của lần chạy gần nhất, kèm so sánh tùy chọn với Backtracking."""

    # (dataset_path, danh sách biến thể Backtracking, timeout)
    backtracking_requested = Signal(str, list, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet(PANEL_STYLE)
        self._dataset = None          # tên dataset hiện tại
        self._dataset_path = None
        self._expected = None         # tối ưu có sẵn trong file dataset
        self._woa = {}                # variant -> list[run]
        self._bt_cache = {}           # dataset_path -> {variant: run}
        self._bt_primary = False      # lượt chạy chính là Backtracking
        self._colors = {}             # variant -> màu, gán một lần, không đổi theo bộ lọc
        self._hover = None
        self._hover_points = []
        self._build()
        self._redraw()

    # ------------------------------------------------------------------
    # Giao diện
    # ------------------------------------------------------------------
    def _build(self):
        root = QVBoxLayout(self); root.setContentsMargins(0, 0, 0, 0); root.setSpacing(12)

        controls = QHBoxLayout(); controls.setSpacing(10)
        self.chart_combo = QComboBox()
        for key, label in CHARTS:
            self.chart_combo.addItem(label, key)
        self.metric_combo = QComboBox()
        self.metric_combo.addItem("Gap to optimum (%)", "gap")
        self.metric_combo.addItem("Best value", "value")
        self.log_check = QCheckBox("Log scale")
        self.log_check.setToolTip("Symmetric log scale for the gap, so small gaps near 0 stay readable.")
        self.save_button = QPushButton("Save PNG")
        chart_label = QLabel("Chart"); chart_label.setObjectName("graphHint")
        metric_label = QLabel("Quality"); metric_label.setObjectName("graphHint")
        controls.addWidget(chart_label); controls.addWidget(self.chart_combo, 2)
        controls.addWidget(metric_label); controls.addWidget(self.metric_combo, 1)
        controls.addWidget(self.log_check)
        controls.addStretch(); controls.addWidget(self.save_button)
        root.addLayout(controls)

        body = QHBoxLayout(); body.setSpacing(12)
        side = QVBoxLayout(); side.setSpacing(8)

        series_pane = QFrame(); series_pane.setObjectName("graphPane")
        sl = QVBoxLayout(series_pane); sl.setContentsMargins(12, 10, 12, 10); sl.setSpacing(6)
        title = QLabel("Series"); title.setObjectName("graphTitle"); sl.addWidget(title)
        hint = QLabel(f"Tick to show. Up to {MAX_WOA_SERIES} WOA variants at once.")
        hint.setObjectName("graphHint"); hint.setWordWrap(True); sl.addWidget(hint)
        self.series_list = QListWidget(); self.series_list.setFixedHeight(210)
        self.series_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        sl.addWidget(self.series_list, 1)
        side.addWidget(series_pane)

        bt_pane = QFrame(); bt_pane.setObjectName("graphPane")
        bl = QVBoxLayout(bt_pane); bl.setContentsMargins(12, 10, 12, 10); bl.setSpacing(6)
        self.compare_switch = QCheckBox("Compare with Backtracking"); self.compare_switch.setObjectName("switch")
        bl.addWidget(self.compare_switch)
        self.bt_box = QWidget(); bb = QVBoxLayout(self.bt_box); bb.setContentsMargins(0, 2, 0, 0); bb.setSpacing(4)
        self.bt_checks = {}
        for variant in BACKTRACKING_VARIANTS:
            check = QCheckBox(BT_SHORT[variant]); check.setToolTip(variant)
            check.setChecked(variant in ("Original Backtracking", "Branch and Bound"))
            bb.addWidget(check); self.bt_checks[variant] = check
        timeout_row = QHBoxLayout()
        tl = QLabel("Timeout (s)"); tl.setObjectName("graphHint")
        self.bt_timeout = QDoubleSpinBox(); self.bt_timeout.setRange(1.0, 600.0); self.bt_timeout.setValue(30.0)
        self.bt_timeout.setDecimals(0); self.bt_timeout.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        timeout_row.addWidget(tl); timeout_row.addWidget(self.bt_timeout)
        bb.addLayout(timeout_row)
        self.bt_run_button = QPushButton("Run Backtracking on this dataset")
        self.bt_run_button.setObjectName("primaryButton")
        bb.addWidget(self.bt_run_button)
        self.bt_status = QLabel(""); self.bt_status.setObjectName("graphHint"); self.bt_status.setWordWrap(True)
        bb.addWidget(self.bt_status)
        bl.addWidget(self.bt_box)
        self.bt_box.setVisible(False)
        side.addWidget(bt_pane)
        side.addStretch(1)

        side_widget = QWidget(); side_widget.setLayout(side); side_widget.setFixedWidth(290)
        body.addWidget(side_widget, 0, Qt.AlignmentFlag.AlignTop)

        canvas_pane = QFrame(); canvas_pane.setObjectName("graphPane")
        cl = QVBoxLayout(canvas_pane); cl.setContentsMargins(8, 8, 8, 8)
        self.figure = Figure(figsize=(8.6, 5.4), dpi=100, facecolor="white")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setFixedHeight(560)
        cl.addWidget(self.canvas, 1)
        self.caption = QLabel(""); self.caption.setObjectName("graphHint"); self.caption.setWordWrap(True)
        cl.addWidget(self.caption)
        body.addWidget(canvas_pane, 1, Qt.AlignmentFlag.AlignTop)
        root.addLayout(body)
        root.addStretch(1)

        self.chart_combo.currentIndexChanged.connect(self._redraw)
        self.metric_combo.currentIndexChanged.connect(self._redraw)
        self.log_check.toggled.connect(self._redraw)
        self.series_list.itemChanged.connect(self._on_series_toggled)
        self.compare_switch.toggled.connect(self._on_switch)
        self.bt_run_button.clicked.connect(self._request_backtracking)
        self.save_button.clicked.connect(self._save_png)
        self.canvas.mpl_connect("motion_notify_event", self._on_hover)
        for combo in (self.chart_combo, self.metric_combo):
            combo.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    # ------------------------------------------------------------------
    # Dữ liệu vào
    # ------------------------------------------------------------------
    def set_experiment(self, data):
        """Nhận kết quả một lần chạy (WOA hoặc Backtracking) và vẽ lại."""
        runs = data.get("runs", [])
        if not runs:
            return
        experiment = data.get("experiment", {})
        path = experiment.get("dataset_path") or self._dataset_path
        family = experiment.get("family") or runs[0].get("family") or "WOA"
        if path != self._dataset_path:
            self._woa = {}
        self._dataset_path = path
        self._dataset = data.get("dataset", experiment.get("dataset"))
        self._expected = runs[0].get("expected", experiment.get("reference_optimum"))
        if family == "Backtracking":
            self._store_backtracking(path, runs)
            self._bt_primary = True
        else:
            self._woa = {}
            self._colors = {}
            for run in runs:
                self._woa.setdefault(run["variant"], []).append(run)
            self._bt_primary = False
            self.series_list.clear()
            for variant in list(self._woa)[:MAX_WOA_SERIES]:
                self._color_for(variant)
        self._rebuild_series_list()
        self._update_bt_status()
        self._redraw()

    def add_backtracking(self, data):
        """Kết quả chạy Backtracking để so sánh trong tab này."""
        runs = data.get("runs", [])
        path = data.get("experiment", {}).get("dataset_path")
        self._store_backtracking(path, runs)
        self.bt_run_button.setEnabled(True)
        if path == self._dataset_path:
            self.compare_switch.setChecked(True)
            self._rebuild_series_list()
        self._update_bt_status()
        self._redraw()

    def show_backtracking_error(self, message):
        self.bt_run_button.setEnabled(True)
        self.bt_status.setText(f"Backtracking failed: {message}")

    def _store_backtracking(self, path, runs):
        cache = self._bt_cache.setdefault(path, {})
        for run in runs:
            cache[run["variant"]] = run

    # ------------------------------------------------------------------
    # Series
    # ------------------------------------------------------------------
    def _color_for(self, variant):
        """Màu gắn với biến thể, giữ nguyên khi bật tắt series khác."""
        if variant not in self._colors:
            in_use = {self._colors[v] for v in self._visible_candidates() if v in self._colors}
            free = [c for c in CATEGORICAL if c not in in_use]
            self._colors[variant] = free[0] if free else CATEGORICAL[-1]
        return self._colors[variant]

    def _visible_candidates(self):
        if self.series_list.count() == 0:
            return list(self._woa)[:MAX_WOA_SERIES]
        return self.visible_woa()

    def _bt_runs(self):
        return self._bt_cache.get(self._dataset_path, {}) if self._dataset_path else {}

    def _bt_visible_by_switch(self):
        return self._bt_primary or self.compare_switch.isChecked()

    def _rebuild_series_list(self):
        checked = {self.series_list.item(i).data(Qt.ItemDataRole.UserRole): self.series_list.item(i).checkState()
                   for i in range(self.series_list.count())}
        self.series_list.blockSignals(True)
        self.series_list.clear()
        woa_count = 0
        for variant, runs in self._woa.items():
            item = QListWidgetItem(short_label(variant, runs[0]))
            item.setData(Qt.ItemDataRole.UserRole, variant)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            default = Qt.CheckState.Checked if woa_count < MAX_WOA_SERIES else Qt.CheckState.Unchecked
            item.setCheckState(checked.get(variant, default))
            if variant in self._colors:
                item.setIcon(_swatch(self._colors[variant]))
            item.setToolTip(f"{variant} · {len(runs)} run(s)")
            self.series_list.addItem(item)
            woa_count += 1
        if self._bt_visible_by_switch():
            for variant in BACKTRACKING_VARIANTS:
                if variant in self._bt_runs():
                    run = self._bt_runs()[variant]
                    suffix = " (stopped at timeout)" if run.get("timed_out") else ""
                    item = QListWidgetItem(f"{BT_SHORT[variant]}{' (timeout)' if suffix else ''}")
                    item.setToolTip(f"{variant}{suffix} · {run['time']:.3f}s")
                    item.setData(Qt.ItemDataRole.UserRole, variant)
                    item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                    item.setCheckState(checked.get(variant, Qt.CheckState.Checked))
                    item.setIcon(_swatch(BT_STYLE[variant][0], hatched=True))
                    self.series_list.addItem(item)
        self.series_list.blockSignals(False)

    def _on_series_toggled(self, item):
        variant = item.data(Qt.ItemDataRole.UserRole)
        if variant in self._woa and item.checkState() == Qt.CheckState.Checked:
            if len(self.visible_woa()) > MAX_WOA_SERIES:
                self.series_list.blockSignals(True)
                item.setCheckState(Qt.CheckState.Unchecked)
                self.series_list.blockSignals(False)
                self.caption.setText(f"At most {MAX_WOA_SERIES} WOA variants can be shown together. Untick one first.")
                return
            if variant not in self._colors:
                self.series_list.blockSignals(True)
                item.setIcon(_swatch(self._color_for(variant)))
                self.series_list.blockSignals(False)
        self._redraw()

    def _checked_variants(self):
        return {self.series_list.item(i).data(Qt.ItemDataRole.UserRole)
                for i in range(self.series_list.count())
                if self.series_list.item(i).checkState() == Qt.CheckState.Checked}

    def visible_woa(self):
        checked = self._checked_variants()
        return [v for v in self._woa if v in checked]

    def visible_backtracking(self):
        if not self._bt_visible_by_switch():
            return []
        checked = self._checked_variants()
        return [v for v in BACKTRACKING_VARIANTS if v in self._bt_runs() and v in checked]

    # ------------------------------------------------------------------
    # Switch Backtracking
    # ------------------------------------------------------------------
    def _on_switch(self, on):
        self.bt_box.setVisible(on)
        self._rebuild_series_list()
        self._update_bt_status()
        self._redraw()

    def selected_backtracking(self):
        return [v for v, check in self.bt_checks.items() if check.isChecked()]

    def _update_bt_status(self):
        if not self._dataset_path:
            self.bt_status.setText("Run an experiment first, then compare on the same dataset.")
            self.bt_run_button.setEnabled(False)
            return
        have = set(self._bt_runs())
        missing = [v for v in self.selected_backtracking() if v not in have]
        if have:
            parts = []
            for variant in BACKTRACKING_VARIANTS:
                if variant in have:
                    run = self._bt_runs()[variant]
                    state = "timeout" if run.get("timed_out") else "exact"
                    parts.append(f"{BT_SHORT[variant]}: {run['best_value']} ({state}, {run['time']:.3f}s)")
            self.bt_status.setText(f"{self._dataset}: " + "; ".join(parts))
        else:
            self.bt_status.setText(f"Dataset: {self._dataset}. No Backtracking result yet.")
        self.bt_run_button.setEnabled(bool(missing))
        self.bt_run_button.setText(
            f"Run {len(missing)} Backtracking variant(s)" if missing else "Selected variants are up to date"
        )

    def _request_backtracking(self):
        have = set(self._bt_runs())
        missing = [v for v in self.selected_backtracking() if v not in have]
        if not missing or not self._dataset_path:
            return
        self.bt_run_button.setEnabled(False)
        self.bt_status.setText(f"Running {len(missing)} variant(s) on {self._dataset}...")
        self.backtracking_requested.emit(self._dataset_path, missing, float(self.bt_timeout.value()))

    # ------------------------------------------------------------------
    # Chất lượng
    # ------------------------------------------------------------------
    def reference(self):
        """(giá trị tối ưu, nguồn) hoặc (None, None)."""
        if self._expected not in (None, 0):
            return self._expected, "dataset optimum"
        exact = [run["best_value"] for run in self._bt_runs().values() if run.get("exact")]
        if exact:
            return max(exact), "exact Backtracking result"
        return None, None

    def _metric(self):
        ref, _ = self.reference()
        return "gap" if self.metric_combo.currentData() == "gap" and ref else "value"

    def _quality(self, value):
        ref, _ = self.reference()
        if self._metric() == "gap":
            return 100.0 * (ref - value) / ref
        return float(value)

    def _use_log(self):
        return self.log_check.isChecked() and self._metric() == "gap"

    def _apply_log(self, ax, axis):
        if self._use_log():
            getattr(ax, f"set_{axis}scale")("symlog", linthresh=0.01)

    def _quality_label(self):
        label = "Gap to optimum (%), lower is better" if self._metric() == "gap" else "Best value, higher is better"
        return label.replace("(%)", "(%, symlog)") if self._use_log() else label

    # ------------------------------------------------------------------
    # Vẽ
    # ------------------------------------------------------------------
    def _style_axes(self, ax):
        ax.set_facecolor("white")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#B9C5BD")
        ax.tick_params(colors=MUTED, labelsize=8.5)
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.xaxis.label.set_color(MUTED); ax.yaxis.label.set_color(MUTED)
        ax.title.set_color(INK)

    def _redraw(self, *_):
        self.figure.clear()
        self._hover = None
        self._hover_points = []
        woa = self.visible_woa()
        bt = self.visible_backtracking()
        chart = self.chart_combo.currentData()
        ax = self.figure.add_subplot(111)
        self._style_axes(ax)
        if not woa and not bt:
            ax.set_axis_off()
            ax.text(0.5, 0.5, "Run an experiment to see the graphs here.",
                    ha="center", va="center", color=MUTED, fontsize=11, transform=ax.transAxes)
            self.caption.setText("")
            self.canvas.draw_idle()
            return
        getattr(self, f"_draw_{chart}")(ax, woa, bt)
        ref, source = self.reference()
        info = f"Dataset: {self._dataset}."
        if self._metric() == "gap":
            info += f" Gap uses optimum {ref} ({source})."
        elif self.metric_combo.currentData() == "gap":
            info += " Optimum unknown: run an exact Backtracking variant to plot the gap."
        hidden = len(self._woa) - len(woa)
        if hidden > 0:
            info += f" {hidden} WOA variant(s) hidden."
        self.caption.setText(info)
        self.figure.tight_layout(pad=1.2)
        self.canvas.draw_idle()

    def _legend(self, ax, handles_count):
        if handles_count >= 2:
            legend = ax.legend(fontsize=8, frameon=False, loc="best")
            for text in legend.get_texts():
                text.set_color(INK)

    def _draw_convergence(self, ax, woa, bt):
        max_len = 1
        for variant in woa:
            runs = self._woa[variant]
            histories = [run.get("convergence_history") or [run["best_value"]] for run in runs]
            length = max(len(h) for h in histories)
            max_len = max(max_len, length)
            padded = np.array([h + [h[-1]] * (length - len(h)) for h in histories], dtype=float)
            quality = np.vectorize(self._quality)(padded)
            mean_curve = quality.mean(axis=0)
            x = np.arange(length)
            color = self._color_for(variant)
            label = short_label(variant, runs[0])
            ax.plot(x, mean_curve, color=color, linewidth=2, label=label)
            if len(runs) > 1:
                lo, hi = np.percentile(quality, 25, axis=0), np.percentile(quality, 75, axis=0)
                ax.fill_between(x, lo, hi, color=color, alpha=0.12, linewidth=0)
            self._hover_points += [(xi, yi, f"{label} · iter {xi}: {yi:.4g}") for xi, yi in zip(x, mean_curve)]
        for variant in bt:
            run = self._bt_runs()[variant]
            color, dash, marker = BT_STYLE[variant]
            y = self._quality(run["best_value"])
            state = "timeout" if run.get("timed_out") else "exact"
            label = f"{BT_SHORT[variant]} ({state})"
            ax.axhline(y, color=color, linestyle=dash, linewidth=1.6, label=label)
            ax.annotate(label, xy=(1.0, y), xycoords=("axes fraction", "data"), xytext=(-4, 3),
                        textcoords="offset points", ha="right", va="bottom", fontsize=7.5, color=INK)
            self._hover_points.append((max_len - 1, y, f"{label}: {y:.4g} in {run['time']:.3f}s"))
        ax.set_xlabel("WOA iteration" if woa else "Iteration (Backtracking shown as reference lines)")
        ax.set_ylabel(self._quality_label())
        ax.set_title("Mean best-so-far quality per iteration (band: 25th to 75th percentile)", fontsize=10, loc="left")
        if self._metric() == "gap":
            ax.set_ylim(bottom=0)
        self._apply_log(ax, "y")
        self._legend(ax, len(woa) + len(bt))

    def _draw_scatter(self, ax, woa, bt):
        all_times = []
        for index, variant in enumerate(woa):
            runs = self._woa[variant]
            label = short_label(variant, runs[0])
            xs = [max(run["time"], 1e-6) for run in runs]
            ys = [self._quality(run["best_value"]) for run in runs]
            all_times += xs
            ax.scatter(xs, ys, s=42, color=self._color_for(variant), marker=MARKERS[index % len(MARKERS)],
                       edgecolor="white", linewidth=1.2, alpha=0.9, label=label, zorder=3)
            self._hover_points += [(x, y, f"{label} · seed {run.get('seed', '--')}: {y:.4g}, {x:.4f}s")
                                   for x, y, run in zip(xs, ys, runs)]
        for variant in bt:
            run = self._bt_runs()[variant]
            color, _, marker = BT_STYLE[variant]
            x, y = max(run["time"], 1e-6), self._quality(run["best_value"])
            all_times.append(x)
            state = "timeout" if run.get("timed_out") else "exact"
            label = f"{BT_SHORT[variant]} ({state})"
            ax.scatter([x], [y], s=110, color=color, marker=marker, edgecolor="white", linewidth=1.5,
                       label=label, zorder=4)
            ax.annotate(BT_SHORT[variant], (x, y), xytext=(6, 6), textcoords="offset points", fontsize=8, color=INK)
            self._hover_points.append((x, y, f"{label}: {y:.4g}, {x:.4f}s"))
        if all_times and max(all_times) / max(min(all_times), 1e-6) > 50:
            ax.set_xscale("log")
        self._apply_log(ax, "y")
        ax.set_xlabel("Runtime (s)" + (", log scale" if ax.get_xscale() == "log" else ""))
        ax.set_ylabel(self._quality_label())
        ax.set_title("Each point is one run: lower-left is fast and accurate" if self._metric() == "gap"
                     else "Each point is one run: upper-left is fast and accurate", fontsize=10, loc="left")
        self._legend(ax, len(woa) + len(bt))

    def _draw_box(self, ax, woa, bt):
        labels, data, colors = [], [], []
        for variant in woa:
            runs = self._woa[variant]
            labels.append(short_label(variant, runs[0]))
            data.append([self._quality(run["best_value"]) for run in runs])
            colors.append(self._color_for(variant))
        positions = list(range(1, len(data) + 1))
        if data:
            box = ax.boxplot(data, positions=positions, **_HORIZONTAL, patch_artist=True, widths=0.55,
                             medianprops={"color": INK, "linewidth": 1.6},
                             whiskerprops={"color": MUTED}, capprops={"color": MUTED},
                             flierprops={"marker": "o", "markersize": 4, "markerfacecolor": MUTED, "markeredgecolor": "white"})
            for patch, color in zip(box["boxes"], colors):
                patch.set_facecolor(color); patch.set_alpha(0.35); patch.set_edgecolor(color); patch.set_linewidth(1.5)
            for pos, values, label in zip(positions, data, labels):
                self._hover_points.append((mean(values), pos, f"{label}: mean {mean(values):.4g}, n={len(values)}"))
        for offset, variant in enumerate(bt, start=len(data) + 1):
            run = self._bt_runs()[variant]
            color, _, marker = BT_STYLE[variant]
            y = self._quality(run["best_value"])
            state = "timeout" if run.get("timed_out") else "exact"
            ax.scatter([y], [offset], s=90, color=color, marker=marker, zorder=3)
            labels.append(f"{BT_SHORT[variant]} ({state})")
            self._hover_points.append((y, offset, f"{BT_SHORT[variant]}: {y:.4g}"))
        ax.set_yticks(range(1, len(labels) + 1))
        ax.set_yticklabels(labels)
        ax.invert_yaxis()
        self._apply_log(ax, "x")
        ax.set_xlabel(self._quality_label())
        ax.set_title("Spread of final quality across runs (Backtracking: single deterministic run)",
                     fontsize=10, loc="left")
        ax.grid(True, axis="x", color=GRID); ax.grid(False, axis="y")

    def _draw_runtime(self, ax, woa, bt):
        labels, values, colors, hatches = [], [], [], []
        for variant in woa:
            runs = self._woa[variant]
            labels.append(short_label(variant, runs[0]))
            values.append(mean(run["time"] for run in runs))
            colors.append(self._color_for(variant)); hatches.append("")
        for variant in bt:
            run = self._bt_runs()[variant]
            labels.append(f"{BT_SHORT[variant]}{' (timeout)' if run.get('timed_out') else ''}")
            values.append(run["time"]); colors.append("#6F7A74"); hatches.append("////")
        positions = np.arange(len(labels))
        bars = ax.barh(positions, values, color=colors, height=0.5, edgecolor="white", linewidth=2)
        for bar, hatch in zip(bars, hatches):
            if hatch:
                bar.set_hatch(hatch); bar.set_edgecolor("white")
        ax.set_yticks(positions); ax.set_yticklabels(labels); ax.invert_yaxis()
        positive = [v for v in values if v > 0]
        if positive and max(positive) / max(min(positive), 1e-9) > 100:
            ax.set_xscale("log")
        for pos, value in zip(positions, values):
            ax.annotate(f"{value:.4f}s", (value, pos), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=8, color=INK)
            self._hover_points.append((value, pos, f"{labels[pos]}: {value:.4f}s"))
        ax.set_xlabel("Mean runtime (s)" + (", log scale" if ax.get_xscale() == "log" else ""))
        ax.set_title("Mean runtime per variant (hatched: Backtracking, single run)", fontsize=10, loc="left")
        ax.grid(True, axis="x", color=GRID); ax.grid(False, axis="y")

    # ------------------------------------------------------------------
    # Hover và lưu ảnh
    # ------------------------------------------------------------------
    def _on_hover(self, event):
        if event.inaxes is None or not self._hover_points:
            if self._hover is not None and self._hover.get_visible():
                self._hover.set_visible(False); self.canvas.draw_idle()
            return
        ax = event.inaxes
        best, best_dist = None, 18.0
        for x, y, text in self._hover_points:
            px, py = ax.transData.transform((x, y))
            dist = ((px - event.x) ** 2 + (py - event.y) ** 2) ** 0.5
            if dist < best_dist:
                best, best_dist = (x, y, text), dist
        if self._hover is None:
            self._hover = ax.annotate("", xy=(0, 0), xytext=(10, 10), textcoords="offset points", fontsize=8,
                                      color=INK, bbox={"boxstyle": "round,pad=0.35", "fc": "white", "ec": "#B9C5BD"},
                                      zorder=10)
            self._hover.set_visible(False)
        if best is None:
            if self._hover.get_visible():
                self._hover.set_visible(False); self.canvas.draw_idle()
            return
        self._hover.xy = (best[0], best[1]); self._hover.set_text(best[2]); self._hover.set_visible(True)
        self.canvas.draw_idle()

    def save_png(self, path):
        if self._hover is not None:
            self._hover.set_visible(False)
        self.figure.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")

    def _save_png(self):
        chart = self.chart_combo.currentData()
        default = f"graph_{chart}_{self._dataset or 'experiment'}.png"
        path, _ = QFileDialog.getSaveFileName(self, "Save chart", default, "PNG image (*.png)")
        if path:
            self.save_png(path)
            self.caption.setText(f"Saved {path}")
