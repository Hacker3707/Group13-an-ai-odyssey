"""Knapsack Lab MainWindow - PySide6 Modern Light UI.

Keeps the legacy MainController API while exposing new configuration getters.
The View does not execute algorithms; Controllers/Workers remain responsible.
"""
import html
from datetime import datetime
from pathlib import Path
from PySide6.QtCore import QCoreApplication, QEvent, QObject, Qt, Signal
from PySide6.QtWidgets import (
    QAbstractScrollArea, QAbstractSpinBox,
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QFormLayout,
    QLabel, QPushButton, QComboBox, QFrame, QTextEdit, QTableWidget,
    QTableWidgetItem, QHeaderView, QMessageBox, QStackedWidget, QTabWidget,
    QListWidget, QListWidgetItem, QSpinBox, QCheckBox, QLineEdit,
    QFileDialog, QAbstractItemView, QSizePolicy, QScrollArea, QProgressBar
)

from models.preset_manager import BUILTIN_DEFINITIONS, MECHANISMS
from views.preset_panel import PresetPanel
from views.graph_panel import BACKTRACKING_VARIANTS, BT_SHORT, GraphPanel
from views.workspace_pages import ExperimentsPage, HistoryPage, ReportsPage


LIGHT_STYLE = """
QMainWindow, QWidget { background:#F5F8F6; color:#20352A; font-family:'Segoe UI'; font-size:10pt; }
QFrame#sidebar { background:#183D32; border:0; }
QFrame#sidebar QWidget { background:transparent; }
QLabel#brand { background:transparent; color:white; font-size:17pt; font-weight:700; letter-spacing:1px; }
QLabel#brandCaption { background:transparent; color:#C7DED0; font-size:8pt; }
QLabel#sideSection { background:transparent; color:#AFCDBA; font-size:8pt; font-weight:700; padding-left:8px; }
QPushButton#navButton { color:#DCEAE1; background:transparent; border:0; border-radius:8px; text-align:left; padding:11px 12px; font-weight:600; }
QPushButton#navButton:hover { background:#285342; }
QPushButton#navButton:checked { color:#183D32; background:#D9EBDD; }
QLabel#pageTitle { color:#1B3D2D; font-size:21pt; font-weight:700; }
QLabel#pageSubtitle, QLabel#muted { color:#738278; font-size:9pt; }
QLabel#sectionTitle { color:#254936; font-size:11pt; font-weight:700; }
QLabel#crossFamily { color:#315641; background:#EEF5F0; border:1px solid #D6E6DA; border-radius:8px; padding:5px 10px; font-size:9pt; }
QPushButton#linkButton { background:transparent; border:none; color:#28734D; font-weight:700; padding:4px 6px; }
QPushButton#linkButton:hover { text-decoration:underline; }
QFrame#surface, QFrame#kpiCard { background:white; border:1px solid #E2EAE4; border-radius:11px; }
QLabel#kpiTitle { color:#718077; font-size:8pt; font-weight:600; }
QLabel#kpiValue { color:#214B35; font-size:18pt; font-weight:700; }
QComboBox, QSpinBox, QLineEdit, QTextEdit, QTableWidget, QListWidget { background:white; border:1px solid #DCE6DE; border-radius:7px; padding:7px; selection-background-color:#DCEDE1; selection-color:#183D32; }
QPushButton { background:#EAF1EC; color:#254936; border:1px solid #D9E5DC; border-radius:7px; padding:8px 14px; font-weight:600; }
QPushButton:hover { background:#DDEBE1; }
QPushButton:disabled { color:#9BA69F; background:#EEF1EF; }
QPushButton#primaryButton { background:#28734D; color:white; border:1px solid #28734D; padding:9px 20px; }
QPushButton#primaryButton:hover { background:#205F3F; }
QTabWidget::pane { background:white; border:1px solid #E2EAE4; border-radius:9px; top:-1px; }
QTabBar::tab { background:transparent; color:#718077; padding:11px 19px; margin-right:4px; border:0; border-bottom:3px solid transparent; font-weight:600; }
QTabBar::tab:selected { color:#28734D; border-bottom:3px solid #28734D; }
QHeaderView::section { background:#EDF4EF; color:#315641; border:0; border-bottom:1px solid #DCE6DE; padding:9px; font-weight:700; }
QTableWidget { gridline-color:#EDF1EE; alternate-background-color:#F7FAF8; }
"""


class _WheelGuard(QObject):
    """Bỏ qua con lăn chuột trên ô chọn và ô số khi chưa được bấm vào.

    Nếu không, lăn chuột để cuộn trang mà con trỏ đi qua các ô này sẽ âm
    thầm đổi dataset, seed, số lần chạy hay tham số preset.
    """

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.Wheel and not obj.hasFocus():
            # Chuyển cú lăn cho vùng cuộn bao ngoài để trang vẫn cuộn bình thường.
            parent = obj.parentWidget()
            while parent is not None and not isinstance(parent, QAbstractScrollArea):
                parent = parent.parentWidget()
            if parent is not None:
                QCoreApplication.sendEvent(parent.viewport(), event)
            return True
        return super().eventFilter(obj, event)


class MainWindow(QMainWindow):
    """Main View for Knapsack Lab; compatible with the existing controller."""
    run_backtracking_requested = Signal()
    run_woa_requested = Signal()
    run_hybrid_requested = Signal()
    run_combined_requested = Signal()
    run_full_benchmark_requested = Signal()
    preset_save_requested = Signal(dict)
    graph_backtracking_requested = Signal(str, list, float)
    preset_delete_requested = Signal(str)

    NAV_ITEMS = [
        ("Overview", "overview"), ("Algorithms", "algorithms"),
        ("Datasets", "datasets"), ("Experiments", "experiments"),
        ("History", "history"), ("Reports", "reports"),
    ]
    BACKTRACKING_VARIANTS = list(BACKTRACKING_VARIANTS)
    # Nhãn của các Built-in Preset (định nghĩa trong models/preset_manager.py).
    WOA_VARIANTS = [label for _, label, _ in BUILTIN_DEFINITIONS]
    HYBRID_VARIANTS = [
        "Hybrid-1 Sequential",
        "Hybrid-2 Adaptive",
        "Hybrid-3 Sequential IBWOA-5",
        "Hybrid-4 Adaptive IBWOA-5",
    ]

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Knapsack Lab | Experiment Studio")
        self.resize(1480, 920)
        self.setMinimumSize(1120, 720)
        self._dataset_paths = []
        self._active_family = "Backtracking"
        # Lựa chọn của các family dùng danh sách thường, giữ lại khi đổi family.
        self._family_checks = {"Backtracking": [], "Hybrid Backtracking + WOA": []}
        self._running = False
        self._full_benchmark_active = False
        self._run_counter = 0
        self._experiment_counter = 0
        self._all_runs = []
        self.kpi_labels = {}
        self.woa_kpi_labels = self.kpi_labels
        self._build_ui()
        self._connect_signals()
        self._install_wheel_guard()

    # ---------- common UI helpers ----------
    def _page(self, title, subtitle):
        page = QWidget(); layout = QVBoxLayout(page)
        layout.setContentsMargins(42, 30, 42, 32); layout.setSpacing(22)
        head = QHBoxLayout(); col = QVBoxLayout()
        t = QLabel(title); t.setObjectName("pageTitle")
        s = QLabel(subtitle); s.setObjectName("pageSubtitle")
        col.addWidget(t); col.addWidget(s); head.addLayout(col); head.addStretch()
        tag = QLabel("0-1 KNAPSACK")
        tag.setStyleSheet("color:#28734D;background:#E4F0E7;border-radius:7px;padding:7px 11px;font-weight:700")
        head.addWidget(tag, alignment=Qt.AlignmentFlag.AlignTop); layout.addLayout(head)
        return page, layout

    @staticmethod
    def _surface():
        f = QFrame(); f.setObjectName("surface"); return f

    @staticmethod
    def _kpi(title):
        f = QFrame(); f.setObjectName("kpiCard"); f.setMinimumHeight(82)
        l = QVBoxLayout(f); l.setContentsMargins(12, 9, 12, 9)
        t = QLabel(title); t.setObjectName("kpiTitle")
        v = QLabel("--"); v.setObjectName("kpiValue")
        l.addWidget(t); l.addWidget(v); l.addStretch()
        return f, v

    @staticmethod
    def _table(headers):
        w = QTableWidget(0, len(headers)); w.setHorizontalHeaderLabels(headers)
        w.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        w.setAlternatingRowColors(True); w.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        w.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers); w.verticalHeader().setVisible(False)
        return w

    @staticmethod
    def _append_row(table, values):
        r = table.rowCount(); table.insertRow(r)
        for c, value in enumerate(values): table.setItem(r, c, QTableWidgetItem(str(value)))
        return r

    # ---------- shell / sidebar ----------
    def _build_ui(self):
        central = QWidget(); self.setCentralWidget(central)
        root = QHBoxLayout(central); root.setContentsMargins(0, 0, 0, 0); root.setSpacing(0)
        self.sidebar = QFrame(); self.sidebar.setObjectName("sidebar"); self.sidebar.setFixedWidth(235)
        side = QVBoxLayout(self.sidebar); side.setContentsMargins(16, 25, 16, 18); side.setSpacing(8)
        brand = QLabel("KNAPSACK LAB"); brand.setObjectName("brand"); side.addWidget(brand)
        caption = QLabel("EXPERIMENT STUDIO"); caption.setObjectName("brandCaption"); side.addWidget(caption)
        side.addSpacing(25)
        section = QLabel("WORKSPACE"); section.setObjectName("sideSection"); side.addWidget(section)
        self.nav_buttons = {}
        for label, key in self.NAV_ITEMS:
            b = QPushButton(label); b.setObjectName("navButton"); b.setCheckable(True); b.setMinimumHeight(42)
            b.clicked.connect(lambda checked=False, k=key: self.navigate(k))
            self.nav_buttons[key] = b; side.addWidget(b)
        side.addStretch()
        ver = QLabel("0-1 KNAPSACK · V2.0"); ver.setObjectName("brandCaption"); side.addWidget(ver)

        self.pages = QStackedWidget()
        self.overview_page = self._build_overview_page()
        self.algorithms_page = self._build_algorithms_page()
        self.datasets_page = self._build_datasets_page()
        self.experiments_page = self._build_experiments_page()
        self.history_page = self._build_history_page()
        self.reports_page = self._build_reports_page()
        for p in (self.overview_page, self.algorithms_page, self.datasets_page,
                  self.experiments_page, self.history_page, self.reports_page):
            self.pages.addWidget(p)
        root.addWidget(self.sidebar); root.addWidget(self.pages, 1)
        self.setStyleSheet(LIGHT_STYLE)
        self.navigate("overview")

    def navigate(self, key):
        mapping = {"overview": self.overview_page, "algorithms": self.algorithms_page,
                   "datasets": self.datasets_page, "experiments": self.experiments_page,
                   "history": self.history_page, "reports": self.reports_page}
        if key in mapping: self.pages.setCurrentWidget(mapping[key])
        for name, button in self.nav_buttons.items(): button.setChecked(name == key)

    # ---------- overview ----------
    def _build_overview_page(self):
        page, layout = self._page("Overview", "A consolidated view of datasets, experiments and algorithm performance.")
        grid = QGridLayout(); grid.setHorizontalSpacing(14); grid.setVerticalSpacing(14); self.overview_kpis = {}
        for i, (label, key) in enumerate([("Total Datasets", "datasets"), ("Algorithms", "algorithms"),
            ("Experiments", "experiments"), ("Runs Completed", "runs"), ("Best Objective", "best")]):
            card, value = self._kpi(label); self.overview_kpis[key] = value; grid.addWidget(card, 0, i)
        layout.addLayout(grid)
        middle = QHBoxLayout()
        middle.setSpacing(20)
        coverage = self._surface(); cl = QVBoxLayout(coverage); cl.setContentsMargins(17, 15, 17, 15); cl.setSpacing(12)
        h = QLabel("Dataset coverage"); h.setObjectName("sectionTitle"); cl.addWidget(h)
        self.coverage_table = self._table(["Dataset", "Type", "Items", "Algorithms Tested", "Status"]); cl.addWidget(self.coverage_table)
        header = self.coverage_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        middle.addWidget(coverage, 2)
        middle.addWidget(self._build_benchmark_panel(), 1)
        layout.addLayout(middle, 1)

        ranking = self._surface(); rl = QVBoxLayout(ranking); rl.setContentsMargins(17, 15, 17, 15); rl.setSpacing(12)
        rh = QLabel("Best-performing algorithms"); rh.setObjectName("sectionTitle"); rl.addWidget(rh)
        self.ranking_table = self._table([
            "Dataset", "Algorithm", "Mean Value", "Mean Gap",
            "Mean Time", "Optimal Rate", "Feasible",
        ]); rl.addWidget(self.ranking_table)
        layout.addWidget(ranking, 1)
        return page

    def _build_benchmark_panel(self):
        panel = self._surface()
        actions = QVBoxLayout(panel)
        actions.setContentsMargins(17, 15, 17, 15)
        actions.setSpacing(8)
        title = QLabel("Standard benchmark")
        title.setObjectName("sectionTitle")
        actions.addWidget(title)
        note = QLabel(
            "Original Backtracking + Binary WOA "
            "across datasets up to n=200. Uses shared run count, seed, population "
            "size and iteration settings (30s solver timeout)."
        )
        note.setObjectName("muted")
        note.setWordWrap(True)
        actions.addWidget(note)
        actions.addStretch()
        self.full_benchmark_status = QLabel("Ready.")
        self.full_benchmark_status.setObjectName("muted")
        self.full_benchmark_status.setWordWrap(True)
        actions.addWidget(self.full_benchmark_status)
        self.full_benchmark_progress = QProgressBar()
        self.full_benchmark_progress.setRange(0, 1)
        self.full_benchmark_progress.setValue(0)
        self.full_benchmark_progress.setVisible(False)
        actions.addWidget(self.full_benchmark_progress)
        self.full_benchmark_button = QPushButton("Run Full Benchmark")
        self.full_benchmark_button.setObjectName("primaryButton")
        self.full_benchmark_button.clicked.connect(self.run_full_benchmark_requested.emit)
        actions.addWidget(self.full_benchmark_button)
        return panel

    # ---------- algorithms page ----------
    def _build_algorithms_page(self):
        page, layout = self._page("Algorithm Experiments", "Choose a family, variants, dataset and shared run budget.")
        config = self._surface(); cl = QVBoxLayout(config); cl.setContentsMargins(20, 18, 20, 18); cl.setSpacing(15)
        config_title = QLabel("Shared settings — applied to every selected variant")
        config_title.setObjectName("sectionTitle")
        cl.addWidget(config_title)
        # Shared settings use two compact rows instead of one wide horizontal row.
        form = QGridLayout()
        form.setHorizontalSpacing(16)
        form.setVerticalSpacing(8)
        form.setColumnStretch(0, 1)
        form.setColumnStretch(1, 2)

        family_label = QLabel("Algorithm family")
        dataset_label = QLabel("Dataset")
        runs_label = QLabel("Number of runs")
        seed_label = QLabel("Random seed")
        population_label = QLabel("Population size")
        iterations_label = QLabel("Max iterations")
        for label in (
            family_label, dataset_label, runs_label, seed_label,
            population_label, iterations_label,
        ):
            label.setObjectName("muted")

        self.algorithm_family_combo = QComboBox()
        self.algorithm_family_combo.addItems(
            ["Backtracking", "WOA", "Hybrid Backtracking + WOA"]
        )
        self.algorithm_family_combo.setMinimumHeight(36)

        self.dataset_combo = QComboBox()
        self.dataset_combo.setMinimumHeight(36)
        self.dataset_combo.setMinimumWidth(0)
        self.dataset_combo.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )

        self.runs_spin = QSpinBox()
        self.runs_spin.setRange(1, 10000)
        self.runs_spin.setValue(30)
        self.runs_spin.setMinimumHeight(36)

        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 2_000_000_000)
        self.seed_spin.setValue(42)
        self.seed_spin.setMinimumHeight(36)

        self.population_size_spin = QSpinBox()
        self.population_size_spin.setRange(2, 1000)
        self.population_size_spin.setValue(30)
        self.population_size_spin.setMinimumHeight(36)

        self.max_iterations_spin = QSpinBox()
        self.max_iterations_spin.setRange(1, 10000)
        self.max_iterations_spin.setValue(100)
        self.max_iterations_spin.setSingleStep(10)
        self.max_iterations_spin.setMinimumHeight(36)

        form.addWidget(family_label, 0, 0)
        form.addWidget(dataset_label, 0, 1)
        form.addWidget(self.algorithm_family_combo, 1, 0)
        form.addWidget(self.dataset_combo, 1, 1)
        form.addWidget(runs_label, 2, 0)
        form.addWidget(seed_label, 2, 1)
        form.addWidget(self.runs_spin, 3, 0)
        form.addWidget(self.seed_spin, 3, 1)
        form.addWidget(population_label, 4, 0)
        form.addWidget(iterations_label, 4, 1)
        form.addWidget(self.population_size_spin, 5, 0)
        form.addWidget(self.max_iterations_spin, 5, 1)
        cl.addLayout(form)

        # Variant selection occupies the full available width.
        variants_col = QVBoxLayout()
        variants_col.setSpacing(10)
        vh = QHBoxLayout()
        vtitle = QLabel("Algorithm variants")
        vtitle.setObjectName("sectionTitle")
        vh.addWidget(vtitle)
        # Các thuật toán đã chọn ở family khác: chạy chung trong cùng experiment.
        self.other_families_label = QLabel("")
        self.other_families_label.setObjectName("crossFamily")
        self.other_families_label.setWordWrap(True)
        self.other_families_label.setTextFormat(Qt.TextFormat.RichText)
        self.other_families_label.setToolTip(
            "These variants were ticked under another family and run together with this one."
        )
        self.clear_other_families_button = QPushButton("Clear")
        self.clear_other_families_button.setObjectName("linkButton")
        self.clear_other_families_button.setToolTip("Untick the variants of the other families")
        self.clear_other_families_button.clicked.connect(self._clear_other_families)
        vh.addSpacing(12)
        vh.addWidget(self.other_families_label, 1)
        vh.addWidget(self.clear_other_families_button)
        self.select_all_variants = QCheckBox("Select all")
        vh.addWidget(self.select_all_variants)
        variants_col.addLayout(vh)

        self.variant_list = QListWidget()
        self.variant_list.setMaximumHeight(142)
        self.variant_list.setMinimumWidth(0)
        self.variant_list.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        # WOA dùng hai panel Preset List + Mechanism Profile; các họ khác giữ danh sách cũ.
        self.preset_panel = PresetPanel()
        self.preset_panel.preset_save_requested.connect(self.preset_save_requested.emit)
        self.preset_panel.preset_delete_requested.connect(self.preset_delete_requested.emit)
        self.preset_panel.selection_changed.connect(self._on_preset_selection_changed)
        self.variant_stack = QStackedWidget()
        self.variant_stack.addWidget(self.variant_list)
        self.variant_stack.addWidget(self.preset_panel)
        variants_col.addWidget(self.variant_stack)
        cl.addLayout(variants_col)
        action = QHBoxLayout(); action.setSpacing(14); self.status_label = QLabel("Ready for experiment."); self.status_label.setObjectName("muted"); self.status_label.setContentsMargins(10, 5, 10, 5); action.addWidget(self.status_label, 1)
        self.run_button = QPushButton("Run Experiment"); self.run_button.setObjectName("primaryButton"); self.run_button.setMinimumHeight(39); action.addWidget(self.run_button); cl.addLayout(action)
        layout.addWidget(config)
        # Legacy aliases required by the current MainController.
        self.woa_dataset_combo = self.dataset_combo; self.run_woa_button = self.run_button; self.woa_status_label = self.status_label
        self.tabs = QTabWidget(); self.tabs.setDocumentMode(True)
        self.results_tab = self._build_results_tab(); self.graphs_tab = self._build_graphs_tab()
        self.comparison_tab = self._build_comparison_tab(); self.algorithm_history_tab = self._build_algorithm_history_tab()
        self.tabs.addTab(self.results_tab, "Results"); self.tabs.addTab(self.graphs_tab, "Graphs")
        self.tabs.addTab(self.comparison_tab, "Comparison"); self.tabs.addTab(self.algorithm_history_tab, "History")
        # The entire Algorithms page (header + configuration + tabs) scrolls
        # as one unit. Individual tab contents do not create nested scrollbars.
        layout.addWidget(self.tabs, 1)

        # Legacy names: current controller appends a single run to self.table.
        self.table = self.results_table

        page.adjustSize()
        page.setMinimumHeight(max(page.sizeHint().height(), 900))

        page_scroll = QScrollArea()
        page_scroll.setObjectName("algorithmsPageScroll")
        page_scroll.setWidgetResizable(True)
        page_scroll.setFrameShape(QFrame.Shape.NoFrame)
        page_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        page_scroll.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        page_scroll.setWidget(page)
        return page_scroll

    def _build_results_tab(self):
        """Results content; vertical scrolling is handled by the whole Algorithms page."""
        content = QWidget()
        content.setMinimumHeight(545)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(20, 18, 20, 20)
        layout.setSpacing(13)

        summary_title = QLabel(
            "Combined batch statistics (all selected variants); compare variants below."
        )
        summary_title.setObjectName("sectionTitle")
        layout.addWidget(summary_title)

        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 2)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(10)
        self.kpi_labels = {}
        self.woa_kpi_labels = self.kpi_labels

        kpi_items = [
            ("Best Value", "best_value"),
            ("Mean Value", "mean_value"),
            ("Worst Value", "worst_value"),
            ("Std. Deviation", "std_value"),

            ("Mean Gap", "mean_gap"),
            ("Mean Time", "mean_time"),
            ("Optimal Rate", "optimal_rate"),
            ("Feasibility Rate", "feasibility_rate"),

            ("Fitness Evaluations", "mean_fitness_evaluations"),
            ("Local Search Moves", "mean_local_search_moves"),
            ("Local Search Checks", "mean_local_search_candidate_checks"),
            ("Backtracking Nodes", "mean_backtracking_nodes"),
        ]
        
        kpi_columns = 4
        for index, (label, key) in enumerate(kpi_items):
            row, column = divmod(index, kpi_columns)
            card, value = self._kpi(label)
            card.setMinimumHeight(88)
            card.setMinimumWidth(0)
            card.setSizePolicy(
                QSizePolicy.Policy.Expanding,
                QSizePolicy.Policy.Fixed,
            )
            self.kpi_labels[key] = value
            grid.addWidget(card, row, column)
        for column in range(kpi_columns):
            grid.setColumnStretch(column, 1)
        for row in range((len(kpi_items) + kpi_columns - 1) // kpi_columns):
            grid.setRowMinimumHeight(row, 88)
        layout.addLayout(grid, 0)

        comparison_title = QLabel(
            "Compare algorithms — sorted by mean value, then optimal rate, then mean runtime."
        )
        comparison_title.setObjectName("sectionTitle")
        layout.addWidget(comparison_title, 0)
        self.algorithm_comparison_table = self._table([
            "Rank", "Algorithm variant", "Best", "Mean", "Std. dev.",
            "Mean time", "Optimal rate", "Feasibility",
        ])
        self.algorithm_comparison_table.setMinimumHeight(150)
        layout.addWidget(self.algorithm_comparison_table, 0)

        self.algorithm_result_tabs = QTabWidget()
        all_runs_page = QWidget()
        all_runs_layout = QVBoxLayout(all_runs_page)
        all_runs_layout.setContentsMargins(8, 8, 8, 8)

        title = QLabel("All runs")
        title.setObjectName("sectionTitle")
        all_runs_layout.addWidget(title, 0)

        self.results_table = self._table([
            "Run", "Algorithm", "Best Value", "Weight",
            "Time (s)", "Seed", "Optimality", "Feasible",
        ])
        self.results_table.setMinimumHeight(210)
        self.results_table.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Fixed,
        )
        all_runs_layout.addWidget(self.results_table, 0)

        detail_title = QLabel("Selected run details")
        detail_title.setObjectName("sectionTitle")
        all_runs_layout.addWidget(detail_title, 0)

        self.details = QTextEdit()
        self.details.setReadOnly(True)
        self.details.setMinimumHeight(112)
        self.details.setMaximumHeight(145)
        self.details.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Fixed,
        )
        self.details.setPlaceholderText(
            "Select a run to inspect selected items, solution vector, "
            "best position, seed and optimality gap."
        )
        self.woa_details = self.details
        all_runs_layout.addWidget(self.details, 0)

        self.algorithm_result_tabs.addTab(all_runs_page, "All runs")
        layout.addWidget(self.algorithm_result_tabs, 1)
        return content

    def _build_graphs_tab(self):
        tab = QWidget(); layout = QVBoxLayout(tab); layout.setContentsMargins(4, 14, 4, 4)
        title = QLabel("Experiment graphs"); title.setObjectName("sectionTitle"); layout.addWidget(title)
        # Biểu đồ được vẽ lại sau mỗi lần chạy; xem views/graph_panel.py.
        self.graph_panel = GraphPanel()
        self.graph_panel.backtracking_requested.connect(self.graph_backtracking_requested.emit)
        layout.addWidget(self.graph_panel, 1); return tab

    def _build_comparison_tab(self):
        tab = QWidget(); layout = QVBoxLayout(tab); layout.setContentsMargins(16, 16, 16, 16)
        title = QLabel("Algorithm comparison"); title.setObjectName("sectionTitle"); layout.addWidget(title)
        row = QHBoxLayout(); row.addWidget(QLabel("Compare with"))
        self.comparison_combo = QComboBox(); self.comparison_combo.addItem("Select a recorded experiment"); row.addWidget(self.comparison_combo, 1); layout.addLayout(row)
        self.comparison_table = self._table(["Metric", "Current Experiment", "Compared Experiment", "Difference"]); layout.addWidget(self.comparison_table, 1)
        note = QLabel("For a fair comparison, use the same dataset and comparable run budgets."); note.setObjectName("muted"); layout.addWidget(note)
        return tab

    def _build_algorithm_history_tab(self):
        tab = QWidget(); layout = QVBoxLayout(tab); layout.setContentsMargins(19, 18, 19, 18); layout.setSpacing(14)
        title = QLabel("Experiment history"); title.setObjectName("sectionTitle"); layout.addWidget(title)
        self.algorithm_history_table = self._table(["Experiment ID", "Algorithm", "Dataset", "Runs", "Date", "Status"]); layout.addWidget(self.algorithm_history_table, 1)
        return tab

    # ---------- other workspace pages ----------
    def _build_datasets_page(self):
        page, layout = self._page("Datasets", "Browse, inspect and validate input datasets.")
        tools = QHBoxLayout(); tools.setSpacing(12); self.dataset_search = QLineEdit(); self.dataset_search.setPlaceholderText("Search dataset..."); tools.addWidget(self.dataset_search, 1)
        self.import_dataset_button = QPushButton("Import Dataset"); self.preview_dataset_button = QPushButton("Preview"); self.validate_dataset_button = QPushButton("Validate")
        tools.addWidget(self.import_dataset_button); tools.addWidget(self.preview_dataset_button); tools.addWidget(self.validate_dataset_button); layout.addLayout(tools)
        self.datasets_table = self._table(["Dataset", "Type", "Items", "Capacity", "Reference", "Status"]); layout.addWidget(self.datasets_table, 1)
        self.dataset_detail = QTextEdit(); self.dataset_detail.setReadOnly(True); self.dataset_detail.setMaximumHeight(120)
        self.dataset_detail.setPlaceholderText("Select a dataset to inspect item IDs, weights, values, ratios, capacity and reference optimum."); layout.addWidget(self.dataset_detail)
        return page

    def _build_experiments_page(self):
        page, layout = self._page("Experiments", "Every experiment is saved with its configuration. Open its results again or reuse its settings.")
        self.experiments_view = ExperimentsPage()
        self.experiments_table = self.experiments_view.table
        layout.addWidget(self.experiments_view, 1)
        return page

    def _build_history_page(self):
        page, layout = self._page("History", "Every run of every saved experiment, with search, CSV export and clean-up.")
        self.history_view = HistoryPage()
        self.global_history_table = self.history_view.table
        self.history_search = self.history_view.search
        self.export_history_button = self.history_view.export_button
        self.delete_history_button = self.history_view.delete_button
        layout.addWidget(self.history_view, 1)
        return page

    def _build_reports_page(self):
        page, layout = self._page("Reports", "Generate and export experiment summaries for research documentation.")
        self.reports_view = ReportsPage()
        self.report_scope_combo = self.reports_view.scope_combo
        self.report_format_combo = self.reports_view.format_combo
        self.generate_report_button = self.reports_view.generate_button
        layout.addWidget(self.reports_view, 1)
        return page

    # ---------- workspace pages ----------
    def set_experiment_records(self, summaries, history_rows, datasets, note=""):
        self.experiments_view.set_summaries(summaries, note)
        self.history_view.set_rows(history_rows)
        self.reports_view.set_sources(summaries, datasets)
        self.overview_kpis["experiments"].setText(str(len(summaries)))
        self.overview_kpis["runs"].setText(str(len(history_rows)))

    def apply_configuration(self, config):
        """Đưa cấu hình của một experiment cũ lên trang Algorithms (chưa chạy)."""
        index = self.dataset_combo.findData(config.get("dataset_path"))
        if index < 0:
            index = self.dataset_combo.findText(config.get("dataset", ""))
        if index >= 0:
            self.dataset_combo.setCurrentIndex(index)
        for spin, key in ((self.runs_spin, "run_count"), (self.seed_spin, "seed"),
                          (self.population_size_spin, "population_size"),
                          (self.max_iterations_spin, "max_iterations")):
            if isinstance(config.get(key), int):
                spin.setValue(config[key])
        self._family_checks["Backtracking"] = list(config.get("backtracking", []))
        self._family_checks["Hybrid Backtracking + WOA"] = list(config.get("hybrid", []))
        self.preset_panel.set_all_checked(False)
        self.preset_panel.set_checked(config.get("woa_presets", []))
        family = config.get("family", "WOA")
        if family not in ("WOA", "Backtracking", "Hybrid Backtracking + WOA"):
            family = "WOA" if config.get("woa_presets") else "Backtracking" if config.get("backtracking") else "Hybrid Backtracking + WOA"
        self._active_family = None  # buộc nạp lại danh sách theo lựa chọn mới
        self.algorithm_family_combo.blockSignals(True)
        self.algorithm_family_combo.setCurrentText(family)
        self.algorithm_family_combo.blockSignals(False)
        self._on_family_changed(family)
        self.navigate("algorithms")

    def _install_wheel_guard(self):
        self._wheel_guard = _WheelGuard(self)
        for widget in self.findChildren(QComboBox) + self.findChildren(QAbstractSpinBox):
            widget.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            widget.installEventFilter(self._wheel_guard)

    # ---------- signals / selection ----------
    def _connect_signals(self):
        self.algorithm_family_combo.currentTextChanged.connect(self._on_family_changed)
        self.select_all_variants.toggled.connect(self._select_all_variants)
        self.run_button.clicked.connect(self._dispatch_run)
        self.variant_list.itemChanged.connect(self._on_variant_item_changed)
        self.results_table.currentCellChanged.connect(
            lambda row, *_args:
            self.details.setPlainText(self._run_details_text(self._all_runs[row]))
            if 0 <= row < len(self._all_runs) else None
        )
        self._on_family_changed("Backtracking")

    FAMILY_SHORT = {"Backtracking": "Backtracking", "WOA": "WOA", "Hybrid Backtracking + WOA": "Hybrid"}

    def _remember_list_checks(self):
        if self._active_family in self._family_checks:
            self._family_checks[self._active_family] = [
                self.variant_list.item(i).text() for i in range(self.variant_list.count())
                if self.variant_list.item(i).checkState() == Qt.CheckState.Checked
            ]

    def _on_family_changed(self, family):
        self._remember_list_checks()
        self._active_family = family
        self.variant_list.blockSignals(True)
        self.variant_list.clear()
        is_woa = family == "WOA"
        is_hybrid = family == "Hybrid Backtracking + WOA"
        self.variant_stack.setCurrentWidget(self.preset_panel if is_woa else self.variant_list)
        self.variant_stack.setMaximumHeight(16777215 if is_woa else 142)
        if not is_woa:
            variants = self.HYBRID_VARIANTS if is_hybrid else self.BACKTRACKING_VARIANTS
            remembered = set(self._family_checks.get(family, []))
            for name in variants:
                item = QListWidgetItem(name); item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(Qt.CheckState.Checked if name in remembered else Qt.CheckState.Unchecked)
                self.variant_list.addItem(item)
        self.variant_list.blockSignals(False)
        self.select_all_variants.setVisible(not is_woa)
        self.select_all_variants.blockSignals(True); self.select_all_variants.setChecked(False); self.select_all_variants.blockSignals(False)
        self._update_cross_family()

    def _on_variant_item_changed(self, _item):
        self._remember_list_checks()
        self._update_cross_family()

    def family_selections(self):
        """{family: [nhãn ngắn]} cho mọi family đang có lựa chọn."""
        self._remember_list_checks()
        selections = {}
        woa = [self.preset_panel.preset(pid) for pid in self.selected_preset_ids()]
        woa = [p.code for p in woa if p is not None]
        if woa:
            selections["WOA"] = woa
        if self._family_checks["Backtracking"]:
            selections["Backtracking"] = [
                BT_SHORT.get(name, name) for name in self._family_checks["Backtracking"]
            ]
        if self._family_checks["Hybrid Backtracking + WOA"]:
            selections["Hybrid Backtracking + WOA"] = list(self._family_checks["Hybrid Backtracking + WOA"])
        return selections

    def _update_cross_family(self):
        others = {f: v for f, v in self.family_selections().items() if f != self._active_family}
        if others:
            parts = [f"<b>{self.FAMILY_SHORT[f]}:</b> {html.escape(', '.join(v))}" for f, v in others.items()]
            self.other_families_label.setText("Also runs with &nbsp;" + " &nbsp;·&nbsp; ".join(parts))
        self.other_families_label.setVisible(bool(others))
        self.clear_other_families_button.setVisible(bool(others))
        if not self._running:
            self.run_button.setText(self._run_button_label())

    def _clear_other_families(self):
        for family in list(self._family_checks):
            if family != self._active_family:
                self._family_checks[family] = []
        if self._active_family != "WOA":
            self.preset_panel.set_all_checked(False)
        self._update_cross_family()

    def selected_backtracking_variants(self):
        self._remember_list_checks()
        return list(self._family_checks["Backtracking"])

    def selected_hybrid_variants(self):
        self._remember_list_checks()
        return list(self._family_checks["Hybrid Backtracking + WOA"])

    def is_combined_run(self):
        selections = self.family_selections()
        return len(selections) > 1 or (bool(selections) and self._active_family not in selections)

    def _run_button_label(self):
        selections = self.family_selections()
        if self.is_combined_run():
            counts = " + ".join(f"{len(v)} {self.FAMILY_SHORT[f]}" for f, v in selections.items())
            return f"Run Experiment ({counts})"
        if self._active_family == "WOA":
            return "Run WOA Experiment"
        if self._active_family == "Hybrid Backtracking + WOA":
            return "Run Hybrid Experiment"
        return "Run Backtracking Experiment"

    def _select_all_variants(self, checked):
        state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        for i in range(self.variant_list.count()): self.variant_list.item(i).setCheckState(state)

    def _on_preset_selection_changed(self):
        self._update_cross_family()
        if self._running:
            return
        count = len(self.preset_panel.checked_preset_ids())
        self.status_label.setText(
            f"{count} preset(s) selected for the next WOA experiment." if count else "Ready for experiment."
        )

    # ---------- presets ----------
    def set_presets(self, presets, usage):
        self.preset_panel.set_presets(presets, usage)

    def selected_preset_ids(self):
        return self.preset_panel.checked_preset_ids()

    def _dispatch_run(self):
        if not self.selected_dataset_path():
            self.show_warning("Please select a dataset."); return
        if self.is_combined_run():
            self.run_combined_requested.emit(); return
        if not self.selected_algorithm_variants():
            self.show_warning("Please select at least one algorithm variant."); return
        # Keep dispatch in the controller; the View only emits the selected request.
        if self._active_family == "WOA":
            self.run_woa_requested.emit()
        elif self._active_family == "Hybrid Backtracking + WOA":
            self.run_hybrid_requested.emit()
        else:
            self.run_backtracking_requested.emit()

    def selected_algorithm_family(self): return self._active_family

    def selected_algorithm_variants(self):
        if self._active_family == "WOA":
            return [self.preset_panel.preset(pid).name for pid in self.selected_preset_ids()
                    if self.preset_panel.preset(pid) is not None]
        return [self.variant_list.item(i).text() for i in range(self.variant_list.count())
                if self.variant_list.item(i).checkState() == Qt.CheckState.Checked]

    def selected_run_count(self): return self.runs_spin.value()
    def selected_seed(self): return self.seed_spin.value()
    def selected_population_size(self): return self.population_size_spin.value()
    def selected_max_iterations(self): return self.max_iterations_spin.value()

    # ---------- legacy MainController API ----------
    def selected_dataset_path(self): return self.dataset_combo.currentData()

    def set_datasets(self, dataset_paths):
        self._dataset_paths = list(dataset_paths); self.dataset_combo.clear()
        self.datasets_table.setRowCount(0); self.coverage_table.setRowCount(0)
        for path in self._dataset_paths:
            p = Path(path); label = p.stem; value = str(p)
            self.dataset_combo.addItem(label, value)
            self._append_row(self.datasets_table, [label, "Not parsed", "--", "--", "--", "Available"])
            self._append_row(self.coverage_table, [label, "Not parsed", "--", "Not tested", "Available"])
        self.overview_kpis["datasets"].setText(str(len(self._dataset_paths)))

    def set_running(self, running):
        self._running = bool(running); self.run_button.setEnabled(not running); self.full_benchmark_button.setEnabled(not running)
        if running:
            self.status_label.setText("Experiment is running... Please wait...")
            self.run_button.setText("Running...")
            self.run_button.setEnabled(False)
        else:
            self.run_button.setText(self._run_button_label())
            self.run_button.setEnabled(True)

    def confirm_full_benchmark(self, dataset_count, run_count):
        message = (
            "Run the standard benchmark across "
            f"{dataset_count} datasets (n ≤ 200)?\n\n"
            "This runs Original Backtracking once and Binary WOA "
            f"{run_count} time(s) per dataset. Runtime depends on the datasets."
        )
        answer = QMessageBox.question(
            self,
            "Confirm Full Benchmark",
            message,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return answer == QMessageBox.StandardButton.Yes

    def set_benchmark_running(self, running, dataset_count=0):
        self._full_benchmark_active = bool(running)
        self.set_running(running)
        if running:
            self.full_benchmark_status.setText("Starting standard benchmark...")
            self.full_benchmark_progress.setRange(0, dataset_count)
            self.full_benchmark_progress.setValue(0)
            self.full_benchmark_progress.setVisible(True)
        else:
            self.full_benchmark_progress.setVisible(False)
            self.status_label.setText("Full benchmark completed.")

    def update_benchmark_progress(self, current, total, dataset_name):
        self.full_benchmark_progress.setRange(0, total)
        self.full_benchmark_progress.setValue(current)
        self.full_benchmark_status.setText(
            f"Running dataset {current}/{total}: {dataset_name}"
        )

    def _clear_algorithm_result_tabs(self):
        while self.algorithm_result_tabs.count() > 1:
            page = self.algorithm_result_tabs.widget(1)
            self.algorithm_result_tabs.removeTab(1)
            page.deleteLater()

    @staticmethod
    def _run_details_text(run):
        solution = run.get("solution")
        if solution is not None:
            try:
                solution_values = list(solution)
            except TypeError:
                solution_values = None
        else:
            solution_values = None
        if solution_values is None:
            selection_path = "--"
        else:
            selection_path = "[" + ", ".join(str(value) for value in solution_values) + "]"
        detail_lines = [
            f'Dataset: {run.get("name", run.get("dataset", "--"))}',
            f'Algorithm: {run.get("algorithm", run.get("algorithm_name", "--"))}',
            f'Items: {run.get("n", run.get("n_items", "--"))}',
            f'Reference optimum: {run.get("expected", run.get("ref_value", "--"))}',
            f'Best value: {run.get("best_value", "--")}',
            f'Total weight: {run.get("weight", run.get("total_weight", "--"))} / '
            f'{run.get("capacity", "--")}',
            f'Execution time: {float(run.get("time", run.get("exec_time", 0.0)) or 0.0):.6f}s',
            f'Feasible: {run.get("feasible", "--")}',
            f'Selected items: {run.get("selected_items", "--")}',
            f'Selection path (item position: 1=take, 0=skip): {selection_path}',
            f'Solution vector: {run.get("solution", "--")}',
            f'Best position: {run.get("best_position", "--")}',
            f'Seed: {run.get("seed", "--")}',
        ]
        if run.get("preset_name"):
            detail_lines.insert(2, f'Preset: {run["preset_name"]} ({run.get("preset_kind", "--")})')
            detail_lines.append(
                f'Shared settings — population size: {run.get("population_size", "--")} · '
                f'max iterations: {run.get("max_iterations", "--")}'
            )
            detail_lines.append(f'Preset parameter — b: {run.get("b", "--")}')
        if "convergence_history" in run:
            detail_lines.append(f'Convergence history: {run["convergence_history"]}')
        return "\n".join(detail_lines)

    @staticmethod
    def _preset_config_lines(snapshot):
        """Cấu hình preset được chụp lúc chạy (không đọc lại từ file preset)."""
        if not snapshot:
            return []
        kind = "Built-in" if snapshot.get("preset_kind") == "builtin" else "Custom"
        lines = [f'Preset: {snapshot.get("preset_name", "--")} ({kind})']
        if snapshot.get("base_preset"):
            lines.append(f'Base preset: {snapshot["base_preset"]}')
        profile = snapshot.get("mechanism_profile", {})
        lines.append("Mechanism profile: " + ", ".join(
            f'{label} {"ON" if profile.get(key) else "OFF"}' for key, label, _ in MECHANISMS
        ))
        lines.append("Parameters at run time: " + ", ".join(
            f"{key}={value}" for key, value in snapshot.get("parameters", {}).items()
        ))
        lines.append("--- solver metadata ---")
        return lines

    def _add_algorithm_result_tab(self, variant, runs, summary):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(10)

        title = QLabel(f"Results and settings for {variant}")
        title.setObjectName("sectionTitle")
        layout.addWidget(title)

        summary_text = (
            f'Best: {summary.get("best_value", "--")}  ·  '
            f'Mean: {summary.get("mean_value", "--")}  ·  '
            f'Worst: {summary.get("worst_value", "--")}  ·  '
            f'Std: {summary.get("std_value", "--")}  ·  '
            f'Mean time: {summary.get("mean_time", "--")}  ·  '
            f'Optimal: {summary.get("optimal_rate", "--")}  ·  '
            f'Feasible: {summary.get("feasibility_rate", "--")}'
        )
        summary_label = QLabel(summary_text)
        summary_label.setWordWrap(True)
        summary_label.setObjectName("muted")
        layout.addWidget(summary_label)

        metadata = runs[0].get("metadata", {}) if runs else {}
        parameter_keys = (
            "population_size",
            "max_iterations",
            "b",

            "v_shaped",
            "two_stage_repair",

            "nonlinear_convergence",
            "cosine_convergence",
            "bit_mutation",
            "mutation_rate",

            "restart_after",
            "restart_fraction",

            "local_search",
            "local_search_passes",
            "local_search_fill",
            "local_search_align",
            "random_key",
            "random_key_ratio",

            "vector_coefficients",
            "best_elitism",
            "chaotic_initialization",
            "opposition_initialization",
        )
        parameters = self._preset_config_lines(runs[0].get("preset")) if runs else []
        parameters += [
            f"{key}: {metadata[key]}" for key in parameter_keys if key in metadata
        ]
        parameters.append("seed: listed per run below")
        configuration = QTextEdit()
        configuration.setReadOnly(True)
        configuration.setMaximumHeight(150)
        configuration.setPlainText("\n".join(parameters))
        layout.addWidget(QLabel(f"Configuration for {variant}"))
        layout.addWidget(configuration)

        run_table = self._table([
            "Run", "Best Value", "Weight", "Time (s)", "Seed",
            "Optimality", "Feasible",
        ])
        for run in runs:
            optimality = (
                "Optimal" if run.get("passed") is True
                else "Not optimal" if run.get("passed") is False
                else "Unknown"
            )
            self._append_row(run_table, [
                run.get("run", "--"), run.get("best_value", "--"),
                f'{run.get("weight", "--")}/{run.get("capacity", "--")}',
                f'{float(run.get("time", 0.0)):.6f}',
                run.get("seed", "--"), optimality,
                "Yes" if run.get("feasible") else "No",
            ])
        run_table.setMinimumHeight(130)
        layout.addWidget(run_table, 1)

        detail = QTextEdit()
        detail.setReadOnly(True)
        detail.setMaximumHeight(135)
        detail.setPlaceholderText("Select a run above to inspect its solution.")
        if runs:
            detail.setPlainText(self._run_details_text(max(
                runs, key=lambda run: run.get("best_value", 0)
            )))
            run_table.currentCellChanged.connect(
                lambda row, *_, output=detail, records=runs:
                output.setPlainText(self._run_details_text(records[row]))
                if 0 <= row < len(records) else None
            )
        layout.addWidget(detail)
        self.algorithm_result_tabs.addTab(page, variant)

    def show_result(self, data):
        """Display one run; legacy payload from the current BacktrackingWorker is supported."""
        self.set_running(False)
        self._run_counter += 1
        self._experiment_counter += 1
        self._clear_algorithm_result_tabs()
        self.algorithm_comparison_table.setRowCount(0)
        best = data.get("best_value", "--"); weight = data.get("total_weight", "--")
        capacity = data.get("capacity", "--"); elapsed = float(data.get("exec_time", 0.0) or 0.0)
        # Individual mode: summary cards describe the currently displayed run.
        # A single run is not a statistical batch: do not fabricate mean,
        # worst, standard deviation or mean-time values from one observation.
        values = {"best_value": best, "mean_value": "--", "worst_value": "--",
                  "std_value": "--", "mean_time": f"{elapsed:.6f}s",
                  "optimal_rate": "100%" if data.get("passed") is True else ("0%" if data.get("passed") is False else "--"),
                  "feasibility_rate": "100%" if data.get("feasible") is True else ("0%" if data.get("feasible") is False else "--")}
        for key, value in values.items(): self.kpi_labels[key].setText(str(value))
        status = "PASS" if data.get("passed") is True else ("FAIL" if data.get("passed") is False else "COMPLETED")
        self.status_label.setText(f"Run completed: {status}")
        detail_data = dict(data)
        detail_data.setdefault("seed", self.selected_seed())
        self.details.setPlainText(self._run_details_text(detail_data))
        self._all_runs = [detail_data]
        self._append_row(self.results_table, [
            self._run_counter, data.get("algorithm_name", self._active_family), best,
            f"{weight}/{capacity}", f"{elapsed:.6f}",
            data.get("seed", self.selected_seed()), status,
            "Yes" if data.get("feasible") else "No",
        ])
        hist = [f"SESSION-{self._run_counter:04d}", data.get("algorithm_name", self._active_family), data.get("name", "--"),
                self._run_counter, best, f"{elapsed:.6f}", "--", status]
        self._append_row(self.global_history_table, hist)
        self.algorithm_comparison_table.setRowCount(0)
        self._append_row(self.algorithm_comparison_table, [
            1, data.get("algorithm_name", self._active_family), best, best, "--",
            f"{elapsed:.6f}s", values["optimal_rate"], values["feasibility_rate"],
        ])
        self.overview_kpis["runs"].setText(str(self._run_counter))
        self.overview_kpis["experiments"].setText(str(self._experiment_counter))
        self.overview_kpis["best"].setText(str(best))
        self.navigate("algorithms"); self.tabs.setCurrentWidget(self.results_tab)

    def show_experiment_results(self, data):
        """Display a comparison table and a separate settings/results tab per variant."""
        self.set_running(False)
        self._experiment_counter += 1
        summary = data.get("summary", {})
        for key in self.kpi_labels:
            if key in summary: self.kpi_labels[key].setText(str(summary[key]))
        self.results_table.setRowCount(0)
        self.algorithm_comparison_table.setRowCount(0)
        self._clear_algorithm_result_tabs()
        runs = data.get("runs", [])
        self._all_runs = runs
        grouped_runs = {}
        for run in runs:
            variant = run.get("variant", run.get("algorithm", "--"))
            grouped_runs.setdefault(variant, []).append(run)
            row_number = self._run_counter + 1
            optimality = (
                "Optimal" if run.get("passed") is True
                else "Not optimal" if run.get("passed") is False
                else "Unknown"
            )
            self._append_row(self.results_table, [
                run.get("run", row_number), variant, run.get("best_value", "--"),
                f'{run.get("weight", "--")}/{run.get("capacity", "--")}',
                f'{float(run.get("time", 0.0)):.6f}',
                run.get("seed", "--"), optimality,
                "Yes" if run.get("feasible") else "No",
            ])
            self._run_counter += 1

        summary_by_algorithm = data.get("summary_by_algorithm", {})
        comparison_rows = sorted(
            summary_by_algorithm.items(),
            key=lambda entry: (
                -float(entry[1].get("mean_value", 0.0)),
                -self._percentage_value(entry[1].get("optimal_rate", "--")),
                float(entry[1].get("mean_time_seconds", 0.0)),
            ),
        )
        for rank, (variant, variant_summary) in enumerate(comparison_rows, start=1):
            self._append_row(self.algorithm_comparison_table, [
                rank, variant, variant_summary.get("best_value", "--"),
                variant_summary.get("mean_value", "--"),
                variant_summary.get("std_value", "--"),
                variant_summary.get("mean_time", "--"),
                variant_summary.get("optimal_rate", "--"),
                variant_summary.get("feasibility_rate", "--"),
            ])
            self._add_algorithm_result_tab(
                variant, grouped_runs.get(variant, []), variant_summary
            )

        dataset_name = data.get("dataset", "--")
        self.ranking_table.setRowCount(0)
        for variant, variant_summary in comparison_rows:
            self._append_row(self.ranking_table, [
                dataset_name, variant, variant_summary.get("mean_value", "--"),
                variant_summary.get("mean_gap", "--"),
                variant_summary.get("mean_time", "--"),
                variant_summary.get("optimal_rate", "--"),
                variant_summary.get("feasibility_rate", "--"),
            ])

        experiment = data.get("experiment", {})
        if experiment:
            self._append_row(self.algorithm_history_table, [
                experiment.get("experiment_id", "--"),
                ", ".join(p.get("preset_name", "--") for p in experiment.get("presets", [])),
                experiment.get("dataset", dataset_name),
                experiment.get("run_count", "--"),
                str(experiment.get("created_at", "--")).replace("T", " "),
                "Saved" if data.get("record_path") else ("Not saved" if data.get("record_error") else "Completed"),
            ])

        best_run = data.get("best_run", {})
        if best_run:
            self.details.setPlainText(self._run_details_text(best_run))
        self.graph_panel.set_experiment(data)
        self.overview_kpis["runs"].setText(str(self._run_counter))
        self.overview_kpis["experiments"].setText(str(self._experiment_counter))
        if best_run:
            self.overview_kpis["best"].setText(str(best_run.get("best_value", "--")))
        status = f"Experiment batch completed: {len(runs)} run(s)."
        if data.get("record_path"):
            status += f" Configuration and results saved to {Path(data['record_path']).name}."
        elif data.get("record_error"):
            status += f" Could not save the record: {data['record_error']}"
        self.status_label.setText(status)
        self.navigate("algorithms")
        self.tabs.setCurrentWidget(self.results_tab)

    @staticmethod
    def _percentage_value(value):
        try:
            return float(str(value).rstrip("%"))
        except (TypeError, ValueError):
            return 0.0

    def show_full_benchmark_results(self, data):
        """Show per-dataset benchmark results without mixing objective scales."""
        self.set_benchmark_running(False)
        self.ranking_table.setRowCount(0)
        for row in data.get("summary", []):
            mean_gap = row.get("mean_gap")
            optimal_rate = row.get("optimal_rate")
            self._append_row(self.ranking_table, [
                row.get("dataset", "--"),
                row.get("algorithm", "--"),
                f'{row.get("mean_value", 0.0):.2f}',
                "--" if mean_gap is None else f"{mean_gap:.2f}%",
                f'{row.get("mean_time", 0.0):.6f}s',
                "--" if optimal_rate is None else f"{100 * optimal_rate:.1f}%",
                "Yes" if row.get("all_feasible") else "No",
            ])

        total_runs = len(data.get("runs", []))
        bench_id = f"BENCH-{datetime.now():%Y%m%d-%H%M%S}"
        bench_date = f"{datetime.now():%Y-%m-%d %H:%M:%S}"
        session_rows = []
        for run in data.get("runs", []):
            self._run_counter += 1
            status = (
                "INFEASIBLE" if not run.get("feasible")
                else "OPTIMAL" if run.get("is_optimal")
                else "COMPLETED"
            )
            gap = run.get("gap")
            session_rows.append({
                "experiment_id": bench_id, "date": bench_date, "family": "Benchmark",
                "algorithm": run.get("algorithm", "--"), "dataset": run.get("dataset", "--"),
                "run": run.get("run", "--"), "seed": run.get("seed", "--"),
                "best_value": run.get("best_value", "--"),
                "gap": "--" if gap is None else f"{gap:.4f}",
                "time": f'{float(run.get("exec_time", 0.0)):.6f}', "status": status,
            })
        # Benchmark không có file record riêng nên chỉ giữ trong phiên làm việc.
        self.history_view.add_session_rows(session_rows)
        self.overview_kpis["best"].setText("See dataset table")
        self.full_benchmark_status.setText(
            f'Completed: {data.get("dataset_count", 0)} datasets, '
            f'{total_runs} runs. Results are grouped by dataset and algorithm.'
        )
        self.navigate("overview")

    def show_error(self, message):
        if self._full_benchmark_active:
            self.full_benchmark_progress.setVisible(False)
            self.full_benchmark_status.setText("Benchmark failed.")
            self._full_benchmark_active = False
        self.set_running(False)
        self.status_label.setText("Experiment error.")
        QMessageBox.critical(self, "Execution Error", str(message))

    def show_warning(self, message): QMessageBox.warning(self, "Warning", str(message))

    def set_status(self, message): self.status_label.setText(str(message))
