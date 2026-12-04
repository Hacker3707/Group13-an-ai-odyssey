from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QLabel, QPushButton, QComboBox, QFrame, QTextEdit,
    QTableWidget, QTableWidgetItem, QHeaderView, QMessageBox,
    QStackedWidget
)

from views.styles import MAIN_STYLE


class MainWindow(QMainWindow):
    """View: tạo giao diện và hiển thị dữ liệu; không chạy thuật toán."""

    run_backtracking_requested = Signal()
    run_woa_requested = Signal()

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Knapsack Experiment Dashboard")
        self.resize(1250, 800)
        self.kpi_labels = {}
        self.woa_kpi_labels = {}
        self._setup_ui()

    def _setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)

        root_layout = QHBoxLayout(central)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # ---------------- SIDEBAR ----------------
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(225)
        side_layout = QVBoxLayout(sidebar)
        side_layout.setContentsMargins(16, 24, 16, 20)
        side_layout.setSpacing(7)

        logo = QLabel("KNAPSACK LAB")
        logo.setObjectName("logo")
        side_layout.addWidget(logo)
        side_layout.addSpacing(24)

        self.dashboard_button = QPushButton("⌄  Dashboard")
        self.dashboard_button.setObjectName("menuButton")
        self.dashboard_button.setCheckable(True)
        self.dashboard_button.setChecked(True)
        self.dashboard_button.clicked.connect(self._toggle_dashboard_menu)
        side_layout.addWidget(self.dashboard_button)

        self.algorithm_menu = QFrame()
        self.algorithm_menu.setObjectName("subMenu")
        sub_layout = QVBoxLayout(self.algorithm_menu)
        sub_layout.setContentsMargins(12, 2, 0, 5)
        sub_layout.setSpacing(4)

        self.backtracking_nav = QPushButton("↳  Backtracking")
        self.backtracking_nav.setObjectName("subMenuButton")
        self.backtracking_nav.setCheckable(True)
        self.backtracking_nav.setChecked(True)
        self.backtracking_nav.clicked.connect(
            lambda: self.show_algorithm_page("backtracking")
        )

        self.woa_nav = QPushButton("↳  WOA")
        self.woa_nav.setObjectName("subMenuButton")
        self.woa_nav.setCheckable(True)
        self.woa_nav.clicked.connect(
            lambda: self.show_algorithm_page("woa")
        )

        sub_layout.addWidget(self.backtracking_nav)
        sub_layout.addWidget(self.woa_nav)
        side_layout.addWidget(self.algorithm_menu)

        for name in ["Datasets", "Experiments", "Reports"]:
            button = QPushButton(name)
            button.setObjectName("menuButton")
            button.setEnabled(False)  # Chưa gắn chức năng điều hướng
            side_layout.addWidget(button)

        side_layout.addStretch()
        version = QLabel("Version 1.1")
        version.setObjectName("version")
        side_layout.addWidget(version)

        # ---------------- CONTENT STACK ----------------
        self.pages = QStackedWidget()
        self.backtracking_page = self._build_backtracking_page()
        self.woa_page = self._build_woa_page()
        self.pages.addWidget(self.backtracking_page)
        self.pages.addWidget(self.woa_page)

        root_layout.addWidget(sidebar)
        root_layout.addWidget(self.pages, 1)
        self.setStyleSheet(MAIN_STYLE)

    def _build_page_header(self, title_text, description_text):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(30, 25, 30, 25)
        layout.setSpacing(18)

        header = QHBoxLayout()
        title = QLabel(title_text)
        title.setObjectName("pageTitle")
        header.addWidget(title)
        header.addStretch()
        subtitle = QLabel("0-1 Knapsack")
        subtitle.setObjectName("subtitle")
        header.addWidget(subtitle)
        layout.addLayout(header)

        description = QLabel(description_text)
        description.setObjectName("description")
        layout.addWidget(description)
        return page, layout

    def _build_backtracking_page(self):
        page, layout = self._build_page_header(
            "Backtracking Dashboard",
            "Run and evaluate Original Backtracking algorithm"
        )

        selector = QFrame()
        selector.setObjectName("card")
        selector_layout = QHBoxLayout(selector)
        selector_layout.addWidget(QLabel("Select Dataset:"))

        self.dataset_combo = QComboBox()
        self.dataset_combo.setMinimumWidth(350)
        selector_layout.addWidget(self.dataset_combo)

        self.run_button = QPushButton("Run Backtracking")
        self.run_button.setObjectName("runButton")
        self.run_button.clicked.connect(self.run_backtracking_requested.emit)
        selector_layout.addWidget(self.run_button)
        layout.addWidget(selector)

        cards = QGridLayout()
        cards.setSpacing(15)
        for index, (label_text, key) in enumerate([
            ("Best Value", "best_value"),
            ("Total Weight", "total_weight"),
            ("Execution Time", "exec_time"),
            ("Nodes Visited", "nodes_visited"),
        ]):
            card, value = self._make_kpi_card(label_text)
            self.kpi_labels[key] = value
            cards.addWidget(card, 0, index)
        layout.addLayout(cards)

        self.status_label = QLabel("Waiting for experiment...")
        self.status_label.setObjectName("status")
        layout.addWidget(self.status_label)

        detail_frame = QFrame()
        detail_frame.setObjectName("card")
        detail_layout = QVBoxLayout(detail_frame)
        detail_title = QLabel("Experiment Details")
        detail_title.setObjectName("sectionTitle")
        detail_layout.addWidget(detail_title)

        self.details = QTextEdit()
        self.details.setReadOnly(True)
        self.details.setMinimumHeight(130)
        detail_layout.addWidget(self.details)
        layout.addWidget(detail_frame)

        table_title = QLabel("Experiment History")
        table_title.setObjectName("sectionTitle")
        layout.addWidget(table_title)

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels([
            "Dataset", "Items", "Best Value", "Weight", "Time (s)", "Status"
        ])
        self.table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        self.table.setAlternatingRowColors(True)
        layout.addWidget(self.table, 1)
        return page

    def _build_woa_page(self):
        page, layout = self._build_page_header(
            "Whale Optimization Dashboard",
            "Run and evaluate the WOA algorithm for 0-1 Knapsack"
        )

        selector = QFrame()
        selector.setObjectName("card")
        selector_layout = QHBoxLayout(selector)
        selector_layout.addWidget(QLabel("Select Dataset:"))

        self.woa_dataset_combo = QComboBox()
        self.woa_dataset_combo.setMinimumWidth(350)
        selector_layout.addWidget(self.woa_dataset_combo)

        self.run_woa_button = QPushButton("Run WOA")
        self.run_woa_button.setObjectName("runButton")
        self.run_woa_button.clicked.connect(self.run_woa_requested.emit)
        selector_layout.addWidget(self.run_woa_button)
        layout.addWidget(selector)

        cards = QGridLayout()
        cards.setSpacing(15)
        for index, (label_text, key) in enumerate([
            ("Best Value", "best_value"),
            ("Total Weight", "total_weight"),
            ("Execution Time", "exec_time"),
            ("Best Fitness", "best_fitness"),
        ]):
            card, value = self._make_kpi_card(label_text)
            self.woa_kpi_labels[key] = value
            cards.addWidget(card, 0, index)
        layout.addLayout(cards)

        self.woa_status_label = QLabel(
            "WOA is not connected to a solver yet."
        )
        self.woa_status_label.setObjectName("status")
        layout.addWidget(self.woa_status_label)

        info = QFrame()
        info.setObjectName("card")
        info_layout = QVBoxLayout(info)
        heading = QLabel("WOA Experiment")
        heading.setObjectName("sectionTitle")
        info_layout.addWidget(heading)

        self.woa_details = QTextEdit()
        self.woa_details.setReadOnly(True)
        self.woa_details.setPlaceholderText(
            "Kết quả WOA sẽ hiển thị tại đây sau khi kết nối BinaryWOASolver."
        )
        self.woa_details.setMinimumHeight(180)
        info_layout.addWidget(self.woa_details)
        layout.addWidget(info)
        layout.addStretch()
        return page

    @staticmethod
    def _make_kpi_card(label_text):
        card = QFrame()
        card.setObjectName("card")
        card_layout = QVBoxLayout(card)

        label = QLabel(label_text)
        label.setObjectName("kpiTitle")
        value = QLabel("--")
        value.setObjectName("kpiValue")
        card_layout.addWidget(label)
        card_layout.addWidget(value)
        return card, value

    def _toggle_dashboard_menu(self, checked):
        self.algorithm_menu.setVisible(checked)
        self.dashboard_button.setText(
            "⌄  Dashboard" if checked else "›  Dashboard"
        )

    def show_algorithm_page(self, algorithm):
        is_backtracking = algorithm == "backtracking"
        self.pages.setCurrentWidget(
            self.backtracking_page if is_backtracking else self.woa_page
        )
        self.backtracking_nav.setChecked(is_backtracking)
        self.woa_nav.setChecked(not is_backtracking)
        self.dashboard_button.setChecked(True)
        self.algorithm_menu.setVisible(True)

    def set_datasets(self, dataset_paths):
        self.dataset_combo.clear()
        self.woa_dataset_combo.clear()
        for path in dataset_paths:
            label = path.name
            value = str(path)
            self.dataset_combo.addItem(label, value)
            self.woa_dataset_combo.addItem(label, value)

    def selected_dataset_path(self):
        return self.dataset_combo.currentData()

    def set_running(self, running):
        self.run_button.setEnabled(not running)
        self.run_button.setText(
            "Running..." if running else "Run Backtracking"
        )
        if running:
            self.status_label.setText("Backtracking is running...")

    def show_result(self, data):
        self.set_running(False)
        self.kpi_labels["best_value"].setText(str(data["best_value"]))
        self.kpi_labels["total_weight"].setText(
            f'{data["total_weight"]} / {data["capacity"]}'
        )
        self.kpi_labels["exec_time"].setText(f'{data["exec_time"]:.6f}s')
        self.kpi_labels["nodes_visited"].setText(f'{data["nodes_visited"]:,}')

        status = "PASS" if data["passed"] else "FAIL"
        self.status_label.setText(f"Experiment Status: {status}")
        self.details.setPlainText(
            f'Dataset: {data["name"]}\n'
            f'Number of Items: {data["n"]}\n'
            f'Expected Optimal Value: {data["expected"]}\n'
            f'Best Value: {data["best_value"]}\n'
            f'Feasible: {data["feasible"]}\n'
            f'Selected Items: {data["selected_items"]}\n'
            f'Solution Vector: {data["solution"]}'
        )

        row = self.table.rowCount()
        self.table.insertRow(row)
        values = [
            data["name"], str(data["n"]), str(data["best_value"]),
            str(data["total_weight"]), f'{data["exec_time"]:.6f}', status
        ]
        for column, value in enumerate(values):
            self.table.setItem(row, column, QTableWidgetItem(value))

    def show_error(self, message):
        self.set_running(False)
        self.status_label.setText("Experiment Error")
        QMessageBox.critical(self, "Execution Error", message)

    def show_warning(self, message):
        QMessageBox.warning(self, "Warning", message)

    def show_woa_not_connected(self):
        QMessageBox.information(
            self,
            "WOA chưa được kết nối",
            "Giao diện WOA đã có. Cần kết nối BinaryWOASolver "
            "và định dạng kết quả trước khi chạy thực nghiệm."
        )
