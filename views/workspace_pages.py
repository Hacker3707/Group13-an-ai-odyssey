"""Ba trang Experiments, History và Reports.

Các trang chỉ hiển thị và phát tín hiệu; MainController đọc/ghi
data/experiment_logs qua ExperimentStore và tạo báo cáo qua report_builder.
"""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QFileDialog, QFormLayout, QFrame,
    QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMessageBox, QPushButton,
    QTableWidget, QTableWidgetItem, QTextEdit, QVBoxLayout, QWidget,
)

ROLE_PATH = Qt.ItemDataRole.UserRole


def _table(headers):
    table = QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.verticalHeader().setVisible(False)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.setAlternatingRowColors(True)
    table.setSortingEnabled(True)
    header = table.horizontalHeader()
    header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
    header.setStretchLastSection(True)
    return table


def _fill(table, rows, keys, path_key="path"):
    table.setSortingEnabled(False)
    table.setRowCount(0)
    for row in rows:
        index = table.rowCount()
        table.insertRow(index)
        for column, key in enumerate(keys):
            value = row.get(key, "--")
            item = QTableWidgetItem()
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                item.setData(Qt.ItemDataRole.DisplayRole, value)
            else:
                item.setText("--" if value in (None, "") else str(value))
            if column == 0:
                item.setData(ROLE_PATH, row.get(path_key))
            table.setItem(index, column, item)
    table.setSortingEnabled(True)
    table.resizeColumnsToContents()


def _selected_paths(table):
    rows = sorted({index.row() for index in table.selectionModel().selectedRows()})
    paths = []
    for row in rows:
        item = table.item(row, 0)
        if item is not None and item.data(ROLE_PATH):
            paths.append(item.data(ROLE_PATH))
    return list(dict.fromkeys(paths))


def _toolbar():
    bar = QHBoxLayout()
    bar.setSpacing(10)
    return bar


class ExperimentsPage(QWidget):
    """Danh sách experiment đã lưu: xem lại kết quả, dùng lại cấu hình, xóa."""

    open_requested = Signal(str)
    reuse_requested = Signal(str)
    delete_requested = Signal(list)
    refresh_requested = Signal()
    selection_changed = Signal()

    COLUMNS = (
        ("experiment_id", "Experiment ID"), ("created_at", "Date"), ("family_short", "Family"),
        ("variants_text", "Variants"), ("dataset", "Dataset"), ("run_count", "Runs/variant"),
        ("seed", "Seed"), ("best_value", "Best value"), ("status", "Status"),
    )

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        bar = _toolbar()
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search experiment, variant or dataset...")
        self.refresh_button = QPushButton("Refresh")
        self.open_button = QPushButton("Open Results")
        self.open_button.setObjectName("primaryButton")
        self.reuse_button = QPushButton("Use Configuration")
        self.delete_button = QPushButton("Delete")
        bar.addWidget(self.search, 1)
        for button in (self.refresh_button, self.open_button, self.reuse_button, self.delete_button):
            bar.addWidget(button)
        layout.addLayout(bar)
        self.table = _table([label for _, label in self.COLUMNS])
        layout.addWidget(self.table, 1)
        self.detail = QTextEdit()
        self.detail.setReadOnly(True)
        self.detail.setMaximumHeight(150)
        self.detail.setPlaceholderText("Select an experiment to see its configuration.")
        layout.addWidget(self.detail)
        self.note = QLabel("")
        self.note.setObjectName("muted")
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        self._summaries = {}

        self.search.textChanged.connect(self._apply_filter)
        self.refresh_button.clicked.connect(self.refresh_requested.emit)
        self.open_button.clicked.connect(self._emit_open)
        self.reuse_button.clicked.connect(self._emit_reuse)
        self.delete_button.clicked.connect(self._emit_delete)
        self.table.itemSelectionChanged.connect(self._on_selection)
        self.table.itemDoubleClicked.connect(lambda _item: self._emit_open())
        self._on_selection()

    def set_summaries(self, summaries, note=""):
        self._summaries = {s["path"]: s for s in summaries}
        rows = []
        for summary in summaries:
            row = dict(summary)
            row["variants_text"] = ", ".join(summary["variants_short"])
            row["status"] = "Saved"
            rows.append(row)
        _fill(self.table, rows, [key for key, _ in self.COLUMNS])
        self._apply_filter(self.search.text())
        self.note.setText(note or f"{len(summaries)} experiment(s) saved in data/experiment_logs.")
        self._on_selection()

    def selected_paths(self):
        return _selected_paths(self.table)

    def select_path(self, path):
        for row in range(self.table.rowCount()):
            if self.table.item(row, 0).data(ROLE_PATH) == path:
                self.table.selectRow(row)
                return

    def _apply_filter(self, text):
        needle = text.strip().lower()
        for row in range(self.table.rowCount()):
            content = " ".join(
                self.table.item(row, c).text().lower() for c in range(self.table.columnCount())
                if self.table.item(row, c) is not None
            )
            self.table.setRowHidden(row, bool(needle) and needle not in content)

    def _on_selection(self):
        paths = self.selected_paths()
        self.open_button.setEnabled(len(paths) == 1)
        self.reuse_button.setEnabled(len(paths) == 1)
        self.delete_button.setEnabled(bool(paths))
        if len(paths) == 1 and paths[0] in self._summaries:
            s = self._summaries[paths[0]]
            lines = [
                f"{s['experiment_id']}  ·  {s['created_at']}  ·  {s['family']}",
                f"Dataset: {s['dataset']}  ·  reference optimum: {s['reference'] if s['reference'] is not None else 'unknown'}",
                f"Variants ({len(s['variants'])}): {', '.join(s['variants'])}",
                f"Runs per variant: {s['run_count']}  ·  base seed: {s['seed']}  ·  total runs: {s['total_runs']}",
            ]
            if s.get("population_size"):
                lines.append(f"Population size: {s['population_size']}  ·  max iterations: {s['max_iterations']}")
            lines.append(f"File: {s['path']}")
            self.detail.setPlainText("\n".join(lines))
        else:
            self.detail.clear()
        self.selection_changed.emit()

    def _emit_open(self):
        paths = self.selected_paths()
        if len(paths) == 1:
            self.open_requested.emit(paths[0])

    def _emit_reuse(self):
        paths = self.selected_paths()
        if len(paths) == 1:
            self.reuse_requested.emit(paths[0])

    def _emit_delete(self):
        paths = self.selected_paths()
        if not paths:
            return
        answer = QMessageBox.question(
            self, "Delete experiments",
            f"Delete {len(paths)} saved experiment(s)? Their JSON files are removed from data/experiment_logs.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.delete_requested.emit(paths)


class HistoryPage(QWidget):
    """Lịch sử từng lần chạy của mọi experiment đã lưu."""

    export_requested = Signal(str, list)
    delete_requested = Signal(list)
    open_requested = Signal(str)

    COLUMNS = (
        ("experiment_id", "Experiment ID"), ("date", "Date"), ("family", "Family"),
        ("algorithm", "Algorithm"), ("dataset", "Dataset"), ("run", "Run"), ("seed", "Seed"),
        ("best_value", "Best Value"), ("gap", "Gap (%)"), ("time", "Time (s)"), ("status", "Status"),
    )

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        bar = _toolbar()
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search experiment, algorithm or dataset...")
        self.family_filter = QComboBox()
        self.family_filter.addItems(["All families", "WOA", "Backtracking", "Hybrid", "Benchmark"])
        self.export_button = QPushButton("Export CSV")
        self.open_button = QPushButton("Open Experiment")
        self.delete_button = QPushButton("Delete Selected")
        bar.addWidget(self.search, 1)
        bar.addWidget(self.family_filter)
        for button in (self.open_button, self.export_button, self.delete_button):
            bar.addWidget(button)
        layout.addLayout(bar)
        self.table = _table([label for _, label in self.COLUMNS])
        layout.addWidget(self.table, 1)
        self.count_label = QLabel("")
        self.count_label.setObjectName("muted")
        layout.addWidget(self.count_label)
        self._rows = []
        self._session_rows = []

        self.search.textChanged.connect(self._apply_filter)
        self.family_filter.currentTextChanged.connect(self._apply_filter)
        self.export_button.clicked.connect(self._emit_export)
        self.delete_button.clicked.connect(self._emit_delete)
        self.open_button.clicked.connect(self._emit_open)
        self.table.itemSelectionChanged.connect(self._on_selection)
        self._on_selection()

    def set_rows(self, rows):
        self._rows = list(rows)
        self._render()

    def add_session_rows(self, rows):
        """Dòng không có file record (ví dụ Run Full Benchmark), chỉ giữ trong phiên làm việc."""
        self._session_rows = list(rows) + self._session_rows
        self._render()

    def _render(self):
        _fill(self.table, self._session_rows + self._rows, [key for key, _ in self.COLUMNS])
        self._apply_filter()

    def _apply_filter(self, *_):
        needle = self.search.text().strip().lower()
        family = self.family_filter.currentText()
        family_col = [key for key, _ in self.COLUMNS].index("family")
        shown = 0
        for row in range(self.table.rowCount()):
            content = " ".join(
                self.table.item(row, c).text().lower() for c in range(self.table.columnCount())
                if self.table.item(row, c) is not None
            )
            family_ok = family == "All families" or self.table.item(row, family_col).text() == family
            hidden = (bool(needle) and needle not in content) or not family_ok
            self.table.setRowHidden(row, hidden)
            shown += not hidden
        self.count_label.setText(f"{shown} of {self.table.rowCount()} run(s) shown.")

    def visible_rows(self):
        keys = [key for key, _ in self.COLUMNS]
        rows = []
        for row in range(self.table.rowCount()):
            if self.table.isRowHidden(row):
                continue
            rows.append({key: self.table.item(row, c).text() for c, key in enumerate(keys)})
        return rows

    def _on_selection(self):
        paths = _selected_paths(self.table)
        self.delete_button.setEnabled(bool(paths))
        self.open_button.setEnabled(len(paths) == 1)

    def _emit_open(self):
        paths = _selected_paths(self.table)
        if len(paths) == 1:
            self.open_requested.emit(paths[0])

    def _emit_export(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export history", "experiment_history.csv", "CSV file (*.csv)")
        if path:
            self.export_requested.emit(path, self.visible_rows())

    def _emit_delete(self):
        paths = _selected_paths(self.table)
        if not paths:
            return
        answer = QMessageBox.question(
            self, "Delete history",
            f"The selected runs belong to {len(paths)} experiment(s). Delete those experiments "
            "and all of their runs?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.delete_requested.emit(paths)


class ReportsPage(QWidget):
    """Chọn phạm vi, xem trước bảng tổng hợp rồi xuất CSV / Excel / PDF."""

    preview_requested = Signal()
    generate_requested = Signal(str)

    SCOPES = ("Selected experiment", "Selected dataset", "All experiments")
    PREVIEW_COLUMNS = (
        ("experiment_id", "Experiment"), ("dataset", "Dataset"), ("family", "Family"),
        ("algorithm", "Algorithm"), ("runs", "Runs"), ("best", "Best"), ("mean", "Mean"),
        ("mean_gap", "Mean gap (%)"), ("optimal_rate", "Optimal (%)"), ("mean_time", "Mean time (s)"),
    )

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        frame = QFrame()
        frame.setObjectName("surface")
        form = QFormLayout(frame)
        form.setContentsMargins(18, 16, 18, 16)
        form.setHorizontalSpacing(16)
        form.setVerticalSpacing(10)
        self.scope_combo = QComboBox()
        self.scope_combo.addItems(self.SCOPES)
        self.experiment_combo = QComboBox()
        self.dataset_combo = QComboBox()
        self.format_combo = QComboBox()
        self.format_combo.addItems(["CSV", "Excel", "PDF"])
        self.include_runs = QCheckBox("Include every run (CSV: extra *_runs.csv, Excel: Runs sheet, PDF: run table)")
        self.include_runs.setChecked(True)
        form.addRow("Report scope", self.scope_combo)
        form.addRow("Experiment", self.experiment_combo)
        form.addRow("Dataset", self.dataset_combo)
        form.addRow("Export format", self.format_combo)
        form.addRow("", self.include_runs)
        self._form = form
        layout.addWidget(frame)

        bar = _toolbar()
        self.hint = QLabel("")
        self.hint.setObjectName("muted")
        self.hint.setWordWrap(True)
        self.generate_button = QPushButton("Generate Report")
        self.generate_button.setObjectName("primaryButton")
        bar.addWidget(self.hint, 1)
        bar.addWidget(self.generate_button)
        layout.addLayout(bar)
        title = QLabel("Preview")
        title.setObjectName("sectionTitle")
        layout.addWidget(title)
        self.preview = _table([label for _, label in self.PREVIEW_COLUMNS])
        layout.addWidget(self.preview, 1)

        self.scope_combo.currentTextChanged.connect(self._on_scope)
        for combo in (self.experiment_combo, self.dataset_combo):
            combo.currentIndexChanged.connect(lambda _i: self.preview_requested.emit())
        self.format_combo.currentTextChanged.connect(self._update_hint)
        self.generate_button.clicked.connect(self._emit_generate)
        self._on_scope(self.scope_combo.currentText())

    # ----- dữ liệu -----
    def set_sources(self, summaries, datasets):
        current_exp = self.experiment_combo.currentData()
        current_ds = self.dataset_combo.currentText()
        for combo in (self.experiment_combo, self.dataset_combo):
            combo.blockSignals(True)
            combo.clear()
        for s in summaries:
            self.experiment_combo.addItem(f"{s['experiment_id']} · {s['family_short']} · {s['dataset']}", s["path"])
        self.dataset_combo.addItems(datasets)
        if current_exp:
            index = self.experiment_combo.findData(current_exp)
            self.experiment_combo.setCurrentIndex(max(index, 0))
        if current_ds:
            index = self.dataset_combo.findText(current_ds)
            self.dataset_combo.setCurrentIndex(max(index, 0))
        for combo in (self.experiment_combo, self.dataset_combo):
            combo.blockSignals(False)
        self.preview_requested.emit()

    def select_experiment(self, path):
        index = self.experiment_combo.findData(path)
        if index >= 0:
            self.experiment_combo.setCurrentIndex(index)

    def scope(self):
        """(loại phạm vi, giá trị): ('experiment', path) / ('dataset', tên) / ('all', None)."""
        text = self.scope_combo.currentText()
        if text == "Selected experiment":
            return "experiment", self.experiment_combo.currentData()
        if text == "Selected dataset":
            return "dataset", self.dataset_combo.currentText() or None
        return "all", None

    def scope_label(self):
        kind, value = self.scope()
        if kind == "experiment":
            return f"experiment {self.experiment_combo.currentText()}"
        if kind == "dataset":
            return f"dataset {value}"
        return "all saved experiments"

    def set_preview(self, rows):
        _fill(self.preview, rows, [key for key, _ in self.PREVIEW_COLUMNS], path_key="experiment_id")
        self._preview_count = len(rows)
        self.generate_button.setEnabled(bool(rows))
        self._update_hint()

    # ----- sự kiện -----
    def _on_scope(self, text):
        self._form.setRowVisible(self.experiment_combo, text == "Selected experiment")
        self._form.setRowVisible(self.dataset_combo, text == "Selected dataset")
        self.preview_requested.emit()

    def _update_hint(self, *_):
        count = getattr(self, "_preview_count", 0)
        extra = {
            "CSV": "Opens in Excel or Google Sheets.",
            "Excel": "Summary and Runs sheets in one .xlsx file (needs openpyxl).",
            "PDF": "Summary table plus convergence and runtime charts for each experiment.",
        }[self.format_combo.currentText()]
        self.hint.setText(f"{count} row(s) in this scope. {extra}" if count
                          else "No saved experiment in this scope yet.")

    def _emit_generate(self):
        fmt = self.format_combo.currentText()
        suffix = {"CSV": ".csv", "Excel": ".xlsx", "PDF": ".pdf"}[fmt]
        filters = {"CSV": "CSV file (*.csv)", "Excel": "Excel workbook (*.xlsx)", "PDF": "PDF document (*.pdf)"}[fmt]
        path, _ = QFileDialog.getSaveFileName(self, "Save report", f"knapsack_report{suffix}", filters)
        if path:
            if not path.lower().endswith(suffix):
                path += suffix
            self.generate_requested.emit(path)
