from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QLabel, QPushButton, QComboBox, QFrame, QTextEdit,
    QTableWidget, QTableWidgetItem, QHeaderView, QMessageBox
)

from views.styles import MAIN_STYLE


class MainWindow(QMainWindow):
    """View: chỉ tạo giao diện và hiển thị dữ liệu."""

    run_requested = Signal()

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Knapsack Experiment Dashboard")
        self.resize(1250, 800)
        self.kpi_labels = {}
        self._setup_ui()

    def _setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)

        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(220)
        side_layout = QVBoxLayout(sidebar)
        side_layout.setContentsMargins(18, 25, 18, 20)

        logo = QLabel("KNAPSACK LAB")
        logo.setObjectName("logo")
        side_layout.addWidget(logo)
        side_layout.addSpacing(30)

        for name in ["Dashboard", "Datasets", "Algorithms", "Experiments", "Reports"]:
            button = QPushButton(name)
            button.setObjectName("menuButton")
            side_layout.addWidget(button)

        side_layout.addStretch()
        version = QLabel("Version 1.0")
        version.setObjectName("version")
        side_layout.addWidget(version)

        content = QWidget()
        content.setObjectName("content")
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(30, 25, 30, 25)
        content_layout.setSpacing(20)

        header = QHBoxLayout()
        title = QLabel("Backtracking Dashboard")
        title.setObjectName("pageTitle")
        header.addWidget(title)
        header.addStretch()
        subtitle = QLabel("0-1 Knapsack")
        subtitle.setObjectName("subtitle")
        header.addWidget(subtitle)
        content_layout.addLayout(header)

        description = QLabel("Run and evaluate Original Backtracking algorithm")
        description.setObjectName("description")
        content_layout.addWidget(description)

        selector_frame = QFrame()
        selector_frame.setObjectName("card")
        selector_layout = QHBoxLayout(selector_frame)
        selector_layout.addWidget(QLabel("Select Dataset:"))

        self.dataset_combo = QComboBox()
        self.dataset_combo.setMinimumWidth(350)
        selector_layout.addWidget(self.dataset_combo)

        self.run_button = QPushButton("Run Backtracking")
        self.run_button.setObjectName("runButton")
        self.run_button.clicked.connect(self.run_requested.emit)
        selector_layout.addWidget(self.run_button)
        content_layout.addWidget(selector_frame)

        cards_layout = QGridLayout()
        cards_layout.setSpacing(15)
        for index, (title_text, key) in enumerate([
            ("Best Value", "best_value"),
            ("Total Weight", "total_weight"),
            ("Execution Time", "exec_time"),
            ("Nodes Visited", "nodes_visited"),
        ]):
            card = QFrame()
            card.setObjectName("card")
            layout = QVBoxLayout(card)

            label = QLabel(title_text)
            label.setObjectName("kpiTitle")
            value = QLabel("--")
            value.setObjectName("kpiValue")
            layout.addWidget(label)
            layout.addWidget(value)

            self.kpi_labels[key] = value
            cards_layout.addWidget(card, 0, index)

        content_layout.addLayout(cards_layout)

        self.status_label = QLabel("Waiting for experiment...")
        self.status_label.setObjectName("status")
        content_layout.addWidget(self.status_label)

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
        content_layout.addWidget(detail_frame)

        table_title = QLabel("Experiment History")
        table_title.setObjectName("sectionTitle")
        content_layout.addWidget(table_title)

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels([
            "Dataset", "Items", "Best Value", "Weight", "Time (s)", "Status"
        ])
        self.table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        self.table.setAlternatingRowColors(True)
        content_layout.addWidget(self.table)

        main_layout.addWidget(sidebar)
        main_layout.addWidget(content)
        self.setStyleSheet(MAIN_STYLE)

    def set_datasets(self, dataset_paths):
        self.dataset_combo.clear()
        for path in dataset_paths:
            self.dataset_combo.addItem(path.name, str(path))

    def selected_dataset_path(self):
        return self.dataset_combo.currentData()

    def set_running(self, running):
        self.run_button.setEnabled(not running)
        self.run_button.setText("Running..." if running else "Run Backtracking")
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
