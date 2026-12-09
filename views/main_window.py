"""Knapsack Lab MainWindow - PySide6 Modern Light UI.

Keeps the legacy MainController API while exposing new configuration getters.
The View does not execute algorithms; Controllers/Workers remain responsible.
"""
from pathlib import Path
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QFormLayout,
    QLabel, QPushButton, QComboBox, QFrame, QTextEdit, QTableWidget,
    QTableWidgetItem, QHeaderView, QMessageBox, QStackedWidget, QTabWidget,
    QListWidget, QListWidgetItem, QSpinBox, QCheckBox, QLineEdit,
    QFileDialog, QAbstractItemView, QSizePolicy, QScrollArea
)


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


class MainWindow(QMainWindow):
    """Main View for Knapsack Lab; compatible with the existing controller."""
    run_backtracking_requested = Signal()
    run_woa_requested = Signal()
    run_full_benchmark_requested = Signal()

    NAV_ITEMS = [
        ("Overview", "overview"), ("Algorithms", "algorithms"),
        ("Datasets", "datasets"), ("Experiments", "experiments"),
        ("History", "history"), ("Reports", "reports"),
    ]
    BACKTRACKING_VARIANTS = ["Original Backtracking", "Branch and Bound"]
    WOA_VARIANTS = [
        "Original Binary WOA", "Binary Vector WOA", "IBWOA-1 · V-shaped",
        "IBWOA-2 · Two-stage Repair", "IBWOA-3 · Nonlinear + Mutation",
        "IBWOA-4 · Combined", "IBWOA-5 · Repair + Nonlinear",
    ]

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Knapsack Lab | Experiment Studio")
        self.resize(1480, 920)
        self.setMinimumSize(1120, 720)
        self._dataset_paths = []
        self._active_family = "Backtracking"
        self._running = False
        self._run_counter = 0
        self.kpi_labels = {}
        self.woa_kpi_labels = self.kpi_labels
        self._build_ui()
        self._connect_signals()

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
        coverage = self._surface(); cl = QVBoxLayout(coverage); cl.setContentsMargins(17, 15, 17, 15); cl.setSpacing(12)
        h = QLabel("Dataset coverage"); h.setObjectName("sectionTitle"); cl.addWidget(h)
        self.coverage_table = self._table(["Dataset", "Type", "Items", "Algorithms Tested", "Status"]); cl.addWidget(self.coverage_table)
        layout.addWidget(coverage, 1)
        bottom = QHBoxLayout(); bottom.setSpacing(20); ranking = self._surface(); rl = QVBoxLayout(ranking); rl.setContentsMargins(17, 15, 17, 15); rl.setSpacing(12)
        rh = QLabel("Best-performing algorithms"); rh.setObjectName("sectionTitle"); rl.addWidget(rh)
        self.ranking_table = self._table(["Algorithm", "Best Value", "Mean Time", "Optimal Rate"]); rl.addWidget(self.ranking_table)
        actions = QVBoxLayout(); actions.setContentsMargins(4, 8, 4, 8); actions.setSpacing(14); actions.addStretch()
        note = QLabel("Run a benchmark across selected datasets and algorithm variants."); note.setObjectName("muted"); note.setWordWrap(True); actions.addWidget(note)
        self.full_benchmark_button = QPushButton("Run Full Benchmark"); self.full_benchmark_button.setObjectName("primaryButton")
        self.full_benchmark_button.clicked.connect(self.run_full_benchmark_requested.emit); actions.addWidget(self.full_benchmark_button); actions.addStretch()
        bottom.addWidget(ranking, 3); bottom.addLayout(actions, 1); layout.addLayout(bottom, 2)
        return page

    # ---------- algorithms page ----------
    def _build_algorithms_page(self):
        page, layout = self._page("Algorithm Experiments", "Choose a family, variants, dataset and run budget.")
        config = self._surface(); cl = QVBoxLayout(config); cl.setContentsMargins(20, 18, 20, 18); cl.setSpacing(15)
        form = QGridLayout(); form.setHorizontalSpacing(16); form.setVerticalSpacing(10)
        form.addWidget(QLabel("Algorithm family"), 0, 0); form.addWidget(QLabel("Dataset"), 0, 1); form.addWidget(QLabel("Number of runs"), 0, 2)
        self.algorithm_family_combo = QComboBox(); self.algorithm_family_combo.addItems(["Backtracking", "WOA"]); self.algorithm_family_combo.setMinimumHeight(36)
        self.dataset_combo = QComboBox(); self.dataset_combo.setMinimumHeight(36); self.dataset_combo.setMinimumWidth(260)
        self.runs_spin = QSpinBox(); self.runs_spin.setRange(1, 10000); self.runs_spin.setValue(30); self.runs_spin.setMinimumHeight(36)
        form.addWidget(self.algorithm_family_combo, 1, 0); form.addWidget(self.dataset_combo, 1, 1); form.addWidget(self.runs_spin, 1, 2); cl.addLayout(form)
        middle = QHBoxLayout(); middle.setSpacing(22); variants_col = QVBoxLayout(); variants_col.setSpacing(10); vh = QHBoxLayout()
        vtitle = QLabel("Algorithm variants"); vtitle.setObjectName("sectionTitle"); vh.addWidget(vtitle); vh.addStretch()
        self.select_all_variants = QCheckBox("Select all"); vh.addWidget(self.select_all_variants); variants_col.addLayout(vh)
        self.variant_list = QListWidget(); self.variant_list.setMaximumHeight(142); self.variant_list.setMinimumWidth(340); variants_col.addWidget(self.variant_list)
        middle.addLayout(variants_col, 2)
        seed_col = QVBoxLayout(); seed_col.setSpacing(10); st = QLabel("Random seed"); st.setObjectName("sectionTitle"); seed_col.addWidget(st)
        seed_note = QLabel("A base seed is incremented for independent runs to support reproducibility."); seed_note.setObjectName("muted"); seed_note.setWordWrap(True); seed_col.addWidget(seed_note)
        self.seed_spin = QSpinBox(); self.seed_spin.setRange(0, 2_000_000_000); self.seed_spin.setValue(42); seed_col.addWidget(self.seed_spin); seed_col.addStretch()
        middle.addLayout(seed_col, 1); cl.addLayout(middle)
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

        # KPI summary: seven evenly sized cards in one row.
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
            ("Mean Time", "mean_time"),
            ("Optimal Rate", "optimal_rate"),
            ("Feasibility Rate", "feasibility_rate"),
        ]
        for column, (label, key) in enumerate(kpi_items):
            card, value = self._kpi(label)
            card.setMinimumHeight(88)
            card.setSizePolicy(
                QSizePolicy.Policy.Expanding,
                QSizePolicy.Policy.Fixed,
            )
            self.kpi_labels[key] = value
            grid.addWidget(card, 0, column)
            grid.setColumnStretch(column, 1)
        grid.setRowMinimumHeight(0, 88)
        layout.addLayout(grid, 0)

        title = QLabel("Individual run results")
        title.setObjectName("sectionTitle")
        layout.addWidget(title, 0)

        self.results_table = self._table([
            "Run", "Algorithm", "Best Value", "Weight",
            "Time (s)", "Seed", "Status"
        ])
        self.results_table.setMinimumHeight(210)
        self.results_table.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Fixed,
        )
        layout.addWidget(self.results_table, 0)

        detail_title = QLabel("Selected run details")
        detail_title.setObjectName("sectionTitle")
        layout.addWidget(detail_title, 0)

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
        layout.addWidget(self.details, 0)

        # Keep remaining vertical room below the details instead of compressing
        # the KPI/table/details sections into one another.
        layout.addStretch(1)
        return content

    def _build_graphs_tab(self):
        tab = QWidget(); layout = QVBoxLayout(tab); layout.setContentsMargins(20, 20, 20, 20); layout.setSpacing(14)
        title = QLabel("Experiment graphs"); title.setObjectName("sectionTitle"); layout.addWidget(title)
        self.graph_filter_combo = QComboBox(); self.graph_filter_combo.addItems(["All selected algorithms", "Current algorithm"]); layout.addWidget(self.graph_filter_combo)
        self.graph_placeholder = QLabel("Planned visualizations\n\nConvergence Curve · Box Plot · Execution Time vs Best Value · Performance Comparison")
        self.graph_placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter); self.graph_placeholder.setWordWrap(True)
        self.graph_placeholder.setStyleSheet("background:#F5F9F6;border:1px dashed #B9CDBF;border-radius:10px;color:#7B8D81;padding:35px")
        layout.addWidget(self.graph_placeholder, 1); return tab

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
        page, layout = self._page("Experiments", "Manage experiment configurations and benchmark batches.")
        self.experiments_table = self._table(["Experiment ID", "Family", "Variants", "Dataset", "Runs", "Seed", "Status"]); layout.addWidget(self.experiments_table, 1)
        note = QLabel("Saved configurations and batch execution will be connected through the Experiment Controller."); note.setObjectName("muted"); layout.addWidget(note)
        return page

    def _build_history_page(self):
        page, layout = self._page("History", "Review previous runs and experiment batches.")
        tools = QHBoxLayout(); self.history_search = QLineEdit(); self.history_search.setPlaceholderText("Search experiment, algorithm or dataset..."); tools.addWidget(self.history_search, 1)
        self.export_history_button = QPushButton("Export CSV"); self.delete_history_button = QPushButton("Delete Selected")
        tools.addWidget(self.export_history_button); tools.addWidget(self.delete_history_button); layout.addLayout(tools)
        self.global_history_table = self._table(["Experiment ID", "Algorithm", "Dataset", "Run", "Best Value", "Time", "Date", "Status"]); layout.addWidget(self.global_history_table, 1)
        return page

    def _build_reports_page(self):
        page, layout = self._page("Reports", "Generate and export experiment summaries for research documentation.")
        frame = self._surface(); form = QFormLayout(frame)
        self.report_scope_combo = QComboBox(); self.report_scope_combo.addItems(["Selected experiment", "Selected dataset", "All experiments"])
        self.report_format_combo = QComboBox(); self.report_format_combo.addItems(["CSV", "Excel", "PDF"])
        form.addRow("Report scope", self.report_scope_combo); form.addRow("Export format", self.report_format_combo); layout.addWidget(frame)
        self.generate_report_button = QPushButton("Generate Report"); self.generate_report_button.setObjectName("primaryButton"); layout.addWidget(self.generate_report_button); layout.addStretch()
        return page

    # ---------- signals / selection ----------
    def _connect_signals(self):
        self.algorithm_family_combo.currentTextChanged.connect(self._on_family_changed)
        self.select_all_variants.toggled.connect(self._select_all_variants)
        self.run_button.clicked.connect(self._dispatch_run)
        self._on_family_changed("Backtracking")

    def _on_family_changed(self, family):
        self._active_family = family; self.variant_list.clear()
        variants = self.WOA_VARIANTS if family == "WOA" else self.BACKTRACKING_VARIANTS
        for name in variants:
            item = QListWidgetItem(name); item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable); item.setCheckState(Qt.CheckState.Unchecked); self.variant_list.addItem(item)
        self.select_all_variants.blockSignals(True); self.select_all_variants.setChecked(False); self.select_all_variants.blockSignals(False)
        self.run_button.setText("Run WOA Experiment" if family == "WOA" else "Run Backtracking Experiment")

    def _select_all_variants(self, checked):
        state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        for i in range(self.variant_list.count()): self.variant_list.item(i).setCheckState(state)

    def _dispatch_run(self):
        if not self.selected_dataset_path():
            self.show_warning("Please select a dataset."); return
        if not self.selected_algorithm_variants():
            self.show_warning("Please select at least one algorithm variant."); return
        # Legacy signals: existing controller can still receive the request.
        # It currently runs its existing single solver; batch dispatch requires controller work.
        if self._active_family == "WOA": self.run_woa_requested.emit()
        else: self.run_backtracking_requested.emit()

    def selected_algorithm_family(self): return self._active_family

    def selected_algorithm_variants(self):
        return [self.variant_list.item(i).text() for i in range(self.variant_list.count())
                if self.variant_list.item(i).checkState() == Qt.CheckState.Checked]

    def selected_run_count(self): return self.runs_spin.value()
    def selected_seed(self): return self.seed_spin.value()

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
        if running: self.status_label.setText("Experiment is running...")
        else: self.run_button.setText("Run WOA Experiment" if self._active_family == "WOA" else "Run Backtracking Experiment")

    def show_result(self, data):
        """Display one run; legacy payload from the current BacktrackingWorker is supported."""
        self.set_running(False); self._run_counter += 1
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
        detail_lines = [f'Dataset: {data.get("name", "--")}', f'Algorithm: {data.get("algorithm_name", self._active_family)}',
            f'Items: {data.get("n", "--")}', f'Reference optimum: {data.get("expected", "--")}',
            f'Best value: {best}', f'Total weight: {weight} / {capacity}', f'Execution time: {elapsed:.6f}s',
            f'Feasible: {data.get("feasible", "--")}', f'Selected items: {data.get("selected_items", "--")}',
            f'Solution vector: {data.get("solution", "--")}', f'Best position: {data.get("best_position", "--")}',
            f'Seed: {data.get("seed", self.selected_seed())}']
        self.details.setPlainText("\n".join(detail_lines))
        self._append_row(self.results_table, [self._run_counter, data.get("algorithm_name", self._active_family), best,
            f"{weight}/{capacity}", f"{elapsed:.6f}", data.get("seed", self.selected_seed()), status])
        hist = [f"SESSION-{self._run_counter:04d}", data.get("algorithm_name", self._active_family), data.get("name", "--"),
                self._run_counter, best, f"{elapsed:.6f}", "--", status]
        self._append_row(self.global_history_table, hist)
        self.overview_kpis["runs"].setText(str(self._run_counter)); self.overview_kpis["experiments"].setText(str(self._run_counter)); self.overview_kpis["best"].setText(str(best))
        self.navigate("algorithms"); self.tabs.setCurrentWidget(self.results_tab)

    def show_experiment_results(self, data):
        """Future API for multi-run summaries and individual run rows."""
        summary = data.get("summary", {})
        for key in self.kpi_labels:
            if key in summary: self.kpi_labels[key].setText(str(summary[key]))
        self.results_table.setRowCount(0)
        for run in data.get("runs", []):
            self._append_row(self.results_table, [run.get("run", "--"), run.get("algorithm", "--"), run.get("best_value", "--"),
                run.get("weight", "--"), run.get("time", "--"), run.get("seed", "--"), run.get("status", "COMPLETED")])
        self.status_label.setText("Experiment batch completed."); self.navigate("algorithms"); self.tabs.setCurrentWidget(self.results_tab)

    def show_error(self, message):
        self.set_running(False); self.status_label.setText("Experiment error.")
        QMessageBox.critical(self, "Execution Error", str(message))

    def show_warning(self, message): QMessageBox.warning(self, "Warning", str(message))

    def show_woa_not_connected(self):
        QMessageBox.information(self, "WOA not connected", "The WOA interface is ready, but the current MainController does not yet dispatch selected variants and run count to the WOA experiment runner.")

    def set_status(self, message): self.status_label.setText(str(message))
