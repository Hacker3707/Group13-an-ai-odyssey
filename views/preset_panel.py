"""Hai panel Preset List và Mechanism Profile cho trang Algorithm Experiments.

View này chỉ hiển thị và phát tín hiệu. Việc lưu, sửa, xóa Custom Preset do
MainController thực hiện qua PresetStore; Controller gọi lại ``set_presets``
để làm mới giao diện.
"""
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDoubleSpinBox, QFrame, QGridLayout,
    QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMessageBox, QPushButton,
    QSizePolicy, QSpinBox, QTableWidget, QTableWidgetItem, QTreeWidget,
    QTreeWidgetItem, QVBoxLayout, QWidget,
)

from models.preset_manager import (
    BUILTIN, DEFAULT_PARAMETERS, MECHANISMS, MECHANISM_KEYS, normalize_mechanisms,
)

ROLE_ID = Qt.ItemDataRole.UserRole
BLANK_TEMPLATE = "__blank__"

MECHANISM_GROUPS = [
    (
        "BINARY REPRESENTATION & FEASIBILITY",
        ["v_shaped", "random_key", "random_key_ratio", "two_stage_repair"],
    ),
    (
        "SEARCH STRATEGY & OPERATORS",
        [
            "bit_mutation",
            "local_search",
            "local_search_fill",
            "local_search_align",
            "vector_coefficients",
        ],
    ),
    (
        "INITIALIZATION STRATEGY",
        [
            "chaotic_initialization",
            "opposition_initialization"
        ],
    ),
    (
        "CONVERGENCE CONTROL",
        [   "nonlinear_convergence",
            "cosine_convergence"
        ],
    ),
    (
        "POPULATION & SOLUTION MANAGEMENT",
        [   "best_elitism",
            "restart",
        ],
    ),
]

PANEL_STYLE = """
QFrame#presetPane { background:white; border:1px solid #E2EAE4; border-radius:10px; }
QLabel#paneTitle { color:#254936; font-size:10.5pt; font-weight:700; background:transparent; }
QLabel#paneHint { color:#738278; font-size:8.5pt; background:transparent; }
QLabel#presetName { color:#1B3D2D; font-size:12pt; font-weight:700; background:transparent; }
QLabel#editBanner { color:#7A4B00; background:#FFF7E6; border:1px solid #F3D9A4; border-radius:7px; padding:6px 10px; }
QTreeWidget { border:1px solid #DCE6DE; border-radius:7px; padding:4px; background:white; }
QTreeWidget::item { padding:4px 2px; }
QTreeWidget::item:selected { background:#DCEDE1; color:#183D32; }
QSpinBox, QDoubleSpinBox { background:white; border:1px solid #DCE6DE; border-radius:7px; padding:6px; }
QSpinBox:disabled, QDoubleSpinBox:disabled, QLineEdit:disabled { color:#5D6B63; background:#F4F7F5; }
QCheckBox { background:transparent; font-weight:700; color:#254936; spacing:6px; }
QCheckBox::indicator { width:15px; height:15px; border:1px solid #8FA898; border-radius:4px; background:white; }
QCheckBox::indicator:checked { background:#28734D; border-color:#28734D; }
QCheckBox::indicator:disabled { background:#EEF1EF; border-color:#C9D3CC; }
QPushButton#dangerButton { color:#A32626; background:#FBECEC; border:1px solid #F1D0D0; }
QPushButton#dangerButton:hover { background:#F6DCDC; }
"""

KIND_STYLES = {
    "BUILT-IN": "color:#315641;background:#E4F0E7;border-radius:6px;padding:3px 8px;font-weight:700;font-size:8pt",
    "CUSTOM": "color:#7A4B00;background:#FCEFD6;border-radius:6px;padding:3px 8px;font-weight:700;font-size:8pt",
}
ON_STYLE = "color:#1E6B43;background:#DDF1E4;border-radius:6px;padding:2px 10px;font-weight:700"
OFF_STYLE = "color:#8A958E;background:#F0F3F1;border-radius:6px;padding:2px 10px;font-weight:700"


class PresetPanel(QWidget):
    """Preset List (trái) và Mechanism Profile (phải)."""

    selection_changed = Signal()
    focus_changed = Signal(str)
    # payload: mode ("create"/"update"), preset_id, name, mechanisms, parameters, base_preset
    preset_save_requested = Signal(dict)
    preset_delete_requested = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._presets = {}
        self._order = []
        self._usage = {}
        self._focused_id = None
        self._editing = None        # None hoặc dict(mode, preset_id)
        self._editor_checks = {}
        self.setStyleSheet(PANEL_STYLE)
        self._build()

    # ------------------------------------------------------------------
    # Dựng giao diện
    # ------------------------------------------------------------------
    def _build(self):
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(14)
        root.addWidget(self._build_left(), 2)
        root.addWidget(self._build_right(), 3)

    def _build_left(self):
        pane = QFrame(); pane.setObjectName("presetPane")
        layout = QVBoxLayout(pane); layout.setContentsMargins(14, 12, 14, 12); layout.setSpacing(8)
        head = QHBoxLayout()
        title = QLabel("Preset List"); title.setObjectName("paneTitle")
        self.selected_count_label = QLabel("0 selected"); self.selected_count_label.setObjectName("paneHint")
        head.addWidget(title); head.addStretch(); head.addWidget(self.selected_count_label)
        layout.addLayout(head)
        hint = QLabel("Tick để đưa vào lượt chạy · click tên để xem cơ chế")
        hint.setObjectName("paneHint"); hint.setWordWrap(True)
        layout.addWidget(hint)

        self.preset_tree = QTreeWidget()
        self.preset_tree.setHeaderHidden(True)
        self.preset_tree.setRootIsDecorated(False)
        self.preset_tree.setIndentation(10)
        self.preset_tree.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.preset_tree.setMinimumHeight(420)
        self.builtin_group = QTreeWidgetItem(["BUILT-IN PRESETS"])
        self.custom_group = QTreeWidgetItem(["CUSTOM PRESETS"])
        for group in (self.builtin_group, self.custom_group):
            group.setFlags(Qt.ItemFlag.ItemIsEnabled)
            font = group.font(0); font.setBold(True); font.setPointSizeF(8.0)
            group.setFont(0, font)
            group.setForeground(0, Qt.GlobalColor.darkGray)
            self.preset_tree.addTopLevelItem(group)
        self.preset_tree.itemChanged.connect(self._on_item_changed)
        self.preset_tree.currentItemChanged.connect(self._on_current_changed)
        layout.addWidget(self.preset_tree, 1)

        buttons = QHBoxLayout(); buttons.setSpacing(8)
        self.check_all_button = QPushButton("Select all")
        self.clear_checks_button = QPushButton("Clear")
        self.check_all_button.clicked.connect(lambda: self.set_all_checked(True))
        self.clear_checks_button.clicked.connect(lambda: self.set_all_checked(False))
        buttons.addWidget(self.check_all_button); buttons.addWidget(self.clear_checks_button); buttons.addStretch()
        layout.addLayout(buttons)
        return pane

    def _build_right(self):
        pane = QFrame(); pane.setObjectName("presetPane")
        layout = QVBoxLayout(pane); layout.setContentsMargins(16, 12, 16, 12); layout.setSpacing(9)

        head = QHBoxLayout(); head.setSpacing(8)
        title = QLabel("Mechanism Profile"); title.setObjectName("paneTitle")
        head.addWidget(title); head.addStretch()
        self.create_button = QPushButton("Create New Preset")
        self.edit_button = QPushButton("Edit")
        self.delete_button = QPushButton("Delete"); self.delete_button.setObjectName("dangerButton")
        self.create_button.clicked.connect(self._start_create)
        self.edit_button.clicked.connect(self._start_edit)
        self.delete_button.clicked.connect(self._request_delete)
        for button in (self.create_button, self.edit_button, self.delete_button):
            head.addWidget(button)
        layout.addLayout(head)

        name_row = QHBoxLayout(); name_row.setSpacing(8)
        self.focus_name_label = QLabel("Chọn một preset ở danh sách bên trái")
        self.focus_name_label.setObjectName("presetName")
        self.focus_kind_label = QLabel(""); self.focus_kind_label.setVisible(False)
        name_row.addWidget(self.focus_name_label); name_row.addWidget(self.focus_kind_label); name_row.addStretch()
        layout.addLayout(name_row)
        self.focus_note_label = QLabel(""); self.focus_note_label.setObjectName("paneHint"); self.focus_note_label.setWordWrap(True)
        layout.addWidget(self.focus_note_label)

        # Thanh chỉnh sửa (chỉ hiện ở chế độ tạo/sửa preset)
        self.edit_box = QWidget()
        edit_layout = QVBoxLayout(self.edit_box); edit_layout.setContentsMargins(0, 0, 0, 0); edit_layout.setSpacing(6)
        self.edit_banner = QLabel(""); self.edit_banner.setObjectName("editBanner"); self.edit_banner.setWordWrap(True)
        edit_layout.addWidget(self.edit_banner)
        form = QGridLayout(); form.setHorizontalSpacing(10); form.setVerticalSpacing(6)
        name_label = QLabel("Preset name"); name_label.setObjectName("paneHint")
        base_label = QLabel("Start from"); base_label.setObjectName("paneHint")
        self.name_edit = QLineEdit(); self.name_edit.setPlaceholderText("Ví dụ: My IBWOA-11"); self.name_edit.setMaxLength(60)
        self.template_combo = QComboBox()
        self.template_combo.currentIndexChanged.connect(self._on_template_changed)
        form.addWidget(name_label, 0, 0); form.addWidget(base_label, 0, 1)
        form.addWidget(self.name_edit, 1, 0); form.addWidget(self.template_combo, 1, 1)
        form.setColumnStretch(0, 1); form.setColumnStretch(1, 1)
        edit_layout.addLayout(form)
        self.edit_box.setVisible(False)
        layout.addWidget(self.edit_box)

        # Mechanism table with grouped sections.
        mechanism_map = {
            key: (label, description)
            for key, label, description in MECHANISMS
        }

        grouped_keys = [
            key
            for _, keys in MECHANISM_GROUPS
            for key in keys
        ]

        # Prevent missing or duplicated mechanisms.
        if (
            len(grouped_keys) != len(set(grouped_keys))
            or set(grouped_keys) != set(mechanism_map)
        ):
            raise ValueError(
                "MECHANISM_GROUPS must contain every mechanism exactly once."
            )

        total_rows = len(MECHANISMS) + len(MECHANISM_GROUPS)

        self.mechanism_table = QTableWidget(total_rows, 3)
        self.mechanism_table.setHorizontalHeaderLabels([
            "Mechanism", "Trạng thái", "Preset sử dụng"
        ])

        header = self.mechanism_table.horizontalHeader()
        header.setSectionResizeMode(
            0, QHeaderView.ResizeMode.ResizeToContents
        )
        header.setSectionResizeMode(
            1, QHeaderView.ResizeMode.Fixed
        )
        header.setSectionResizeMode(
            2, QHeaderView.ResizeMode.Stretch
        )

        self.mechanism_table.verticalHeader().setVisible(False)
        self.mechanism_table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
        )
        self.mechanism_table.setSelectionMode(
            QAbstractItemView.SelectionMode.NoSelection
        )
        self.mechanism_table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.mechanism_table.setWordWrap(True)
        self.mechanism_table.verticalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Fixed
        )
        self.mechanism_table.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        self.mechanism_table.setVerticalScrollMode(
            QAbstractItemView.ScrollMode.ScrollPerPixel
        )
        self.mechanism_table.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding
        )

        self._status_labels = {}
        self._editor_checks_all = {}
        self._usage_labels = {}

        row = 0

        for group_name, keys in MECHANISM_GROUPS:

            # Group title: merge all three columns.
            group_item = QTableWidgetItem(group_name)
            group_item.setFlags(Qt.ItemFlag.ItemIsEnabled)
            group_item.setBackground(QColor("#EAF2EC"))
            group_item.setForeground(QColor("#315641"))
            group_item.setTextAlignment(
                Qt.AlignmentFlag.AlignVCenter
                | Qt.AlignmentFlag.AlignLeft
            )

            font = group_item.font()
            font.setBold(True)
            font.setPointSize(8)
            group_item.setFont(font)

            self.mechanism_table.setItem(row, 0, group_item)
            self.mechanism_table.setSpan(row, 0, 1, 3)
            self.mechanism_table.setRowHeight(row, 30)

            row += 1

            # Mechanisms belonging to this group.
            for key in keys:
                label, description = mechanism_map[key]

                item = QTableWidgetItem(label)
                item.setToolTip(description)
                self.mechanism_table.setItem(row, 0, item)

                holder = QWidget()
                holder.setStyleSheet("background:transparent")

                h = QHBoxLayout(holder)
                h.setContentsMargins(10, 4, 10, 4)

                status = QLabel("OFF")
                status.setAlignment(Qt.AlignmentFlag.AlignCenter)
                status.setFixedSize(52, 24)

                check = QCheckBox("OFF")
                check.toggled.connect(
                    lambda on, c=check:
                    c.setText("ON" if on else "OFF")
                )
                check.toggled.connect(
                    lambda _on: self._sync_parameter_states()
                )

                h.addWidget(status, alignment=Qt.AlignmentFlag.AlignCenter)
                h.addWidget(check, alignment=Qt.AlignmentFlag.AlignCenter)

                self.mechanism_table.setCellWidget(row, 1, holder)

                usage = QLabel("")
                usage.setTextFormat(Qt.TextFormat.RichText)
                usage.setWordWrap(True)
                usage.setStyleSheet(
                    "background:transparent;"
                    "padding:2px 6px;"
                    "font-size:8.5pt"
                )

                self.mechanism_table.setCellWidget(row, 2, usage)

                # Preserve key-based access for existing logic.
                self._status_labels[key] = status
                self._editor_checks_all[key] = check
                self._usage_labels[key] = usage

                self.mechanism_table.setRowHeight(row, 46)
                row += 1

        self.mechanism_table.setColumnWidth(1, 96)
        self._editor_checks_all["local_search"].toggled.connect(self._on_local_search_toggled)

        self.mechanism_table.setMinimumHeight(
            46 * len(MECHANISMS)
            + 30 * len(MECHANISM_GROUPS)
            + 56
        )

        layout.addWidget(self.mechanism_table, 1)

        params_title = QLabel("Parameters"); params_title.setObjectName("paneTitle")
        layout.addWidget(params_title)
        grid = QGridLayout(); grid.setHorizontalSpacing(10); grid.setVerticalSpacing(4)
        self.param_widgets = {}

        def spin(minimum, maximum, value, step=1):
            widget = QSpinBox(); widget.setRange(minimum, maximum); widget.setValue(value); widget.setSingleStep(step)
            return widget

        def dspin(minimum, maximum, value, step, decimals):
            widget = QDoubleSpinBox(); widget.setRange(minimum, maximum); widget.setDecimals(decimals)
            widget.setSingleStep(step); widget.setValue(value)
            return widget

        self.param_widgets["b"] = dspin(0.01, 10.0, 1.0, 0.1, 2)
        mutation = dspin(0.0, 1.0, 0.0, 0.005, 4)
        mutation.setSpecialValueText("1/n (auto)")    # 0 nghĩa là dùng 1/n
        self.param_widgets["mutation_rate"] = mutation
        self.param_widgets["restart_after"] = spin(1, 10000, 15)
        self.param_widgets["restart_fraction"] = dspin(0.05, 1.0, 0.5, 0.05, 2)
        self.param_widgets["local_search_passes"] = spin(1, 1000, 20)
        labels = (
            ("b", "Spiral b"), ("mutation_rate", "Mutation rate"),
            ("restart_after", "Restart after (iters)"), ("restart_fraction", "Restart fraction"),
            ("local_search_passes", "Local search passes"),
        )
        for index, (key, text) in enumerate(labels):
            row, col = divmod(index, 4)
            label = QLabel(text); label.setObjectName("paneHint")
            grid.addWidget(label, row * 2, col)
            grid.addWidget(self.param_widgets[key], row * 2 + 1, col)
        for col in range(4):
            grid.setColumnStretch(col, 1)
        layout.addLayout(grid)

        self.save_bar = QWidget()
        bar = QHBoxLayout(self.save_bar); bar.setContentsMargins(0, 4, 0, 0); bar.setSpacing(8)
        bar.addStretch()
        self.cancel_button = QPushButton("Cancel")
        self.save_button = QPushButton("Save Preset"); self.save_button.setObjectName("primaryButton")
        self.cancel_button.clicked.connect(self.cancel_edit)
        self.save_button.clicked.connect(self._request_save)
        bar.addWidget(self.cancel_button); bar.addWidget(self.save_button)
        self.save_bar.setVisible(False)
        layout.addWidget(self.save_bar)

        self._show_profile(None)
        return pane

    # ------------------------------------------------------------------
    # Dữ liệu
    # ------------------------------------------------------------------
    def set_presets(self, presets, usage):
        """Nạp lại danh sách, giữ nguyên các checkbox và preset đang focus."""
        checked = set(self.checked_preset_ids())
        focused = self._focused_id
        self._presets = {preset.id: preset for preset in presets}
        self._order = [preset.id for preset in presets]
        self._usage = usage

        self.preset_tree.blockSignals(True)
        for group in (self.builtin_group, self.custom_group):
            group.takeChildren()
        custom_count = 0
        for preset in presets:
            item = QTreeWidgetItem([preset.name])
            item.setData(0, ROLE_ID, preset.id)
            item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(0, Qt.CheckState.Checked if preset.id in checked else Qt.CheckState.Unchecked)
            if preset.kind == BUILTIN:
                self.builtin_group.addChild(item)
            else:
                item.setToolTip(0, f"Custom preset · tạo từ {preset.base_preset or 'cấu hình trống'}")
                self.custom_group.addChild(item)
                custom_count += 1
        self.custom_group.setText(0, f"CUSTOM PRESETS ({custom_count})")
        if custom_count == 0:
            empty = QTreeWidgetItem(["Chưa có. Bấm Create New Preset để tạo."])
            empty.setFlags(Qt.ItemFlag.ItemIsEnabled)
            empty.setForeground(0, Qt.GlobalColor.gray)
            self.custom_group.addChild(empty)
        self.preset_tree.expandAll()
        self.preset_tree.blockSignals(False)

        if focused not in self._presets:
            focused = None
        if focused:
            self.focus_preset(focused)
        else:
            self._focused_id = None
            self._show_profile(None)
        self._update_count()

    def preset(self, preset_id):
        return self._presets.get(preset_id)

    def _items(self):
        for group in (self.builtin_group, self.custom_group):
            for index in range(group.childCount()):
                item = group.child(index)
                if item.data(0, ROLE_ID):
                    yield item

    def _item_for(self, preset_id):
        for item in self._items():
            if item.data(0, ROLE_ID) == preset_id:
                return item
        return None

    def checked_preset_ids(self):
        return [item.data(0, ROLE_ID) for item in self._items()
                if item.checkState(0) == Qt.CheckState.Checked]

    def set_checked(self, preset_ids, checked=True):
        state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        self.preset_tree.blockSignals(True)
        for item in self._items():
            if item.data(0, ROLE_ID) in set(preset_ids):
                item.setCheckState(0, state)
        self.preset_tree.blockSignals(False)
        self._update_count()
        self.selection_changed.emit()

    def set_all_checked(self, checked):
        self.set_checked([item.data(0, ROLE_ID) for item in self._items()], checked)

    def focused_preset_id(self):
        return self._focused_id

    def focus_preset(self, preset_id):
        """Đổi preset đang xem mà không đụng tới các checkbox."""
        item = self._item_for(preset_id)
        if item is None:
            return
        self.preset_tree.blockSignals(True)
        self.preset_tree.setCurrentItem(item)
        self.preset_tree.blockSignals(False)
        self._set_focus(preset_id)

    def _set_focus(self, preset_id):
        self._focused_id = preset_id
        if self._editing is None:
            self._show_profile(self._presets.get(preset_id))
        else:
            self._refresh_usage_column()
        self.focus_changed.emit(preset_id or "")

    def _update_count(self):
        count = len(self.checked_preset_ids())
        self.selected_count_label.setText(f"{count} selected")

    # ------------------------------------------------------------------
    # Sự kiện Preset List
    # ------------------------------------------------------------------
    def _on_item_changed(self, item, column):
        preset_id = item.data(0, ROLE_ID)
        if not preset_id:
            return
        self._update_count()
        # Tick một preset cũng đưa nó lên panel chi tiết.
        if item.checkState(0) == Qt.CheckState.Checked:
            self.focus_preset(preset_id)
        self.selection_changed.emit()

    def _on_current_changed(self, current, previous):
        if current is None:
            return
        preset_id = current.data(0, ROLE_ID)
        if preset_id:
            self._set_focus(preset_id)

    # ------------------------------------------------------------------
    # Mechanism Profile: chế độ xem
    # ------------------------------------------------------------------
    def _badges_html(self, key):
        focused_code = self._presets[self._focused_id].code if self._focused_id in self._presets else None
        chips = []
        for code in self._usage.get(key, []):
            if code == focused_code:
                style = "background-color:#28734D;color:white;"
            else:
                style = "background-color:#EAF1EC;color:#315641;"
            chips.append(f'<span style="{style}font-weight:600;">&nbsp;{code}&nbsp;</span>')
        return "&nbsp; ".join(chips) if chips else '<span style="color:#9BA69F;">chưa có preset nào</span>'

    def _refresh_usage_column(self):
        for key, _, _ in MECHANISMS:
            self._usage_labels[key].setText(self._badges_html(key))

    def _show_profile(self, preset):
        editing = self._editing is not None
        self.edit_box.setVisible(editing)
        self.save_bar.setVisible(editing)
        self.create_button.setVisible(not editing)
        self.edit_button.setVisible(not editing)
        self.delete_button.setVisible(not editing)
        self.check_all_button.setEnabled(True)
        if editing:
            return
        self._editor_checks = {}
        is_custom = preset is not None and preset.kind != BUILTIN
        self.edit_button.setEnabled(is_custom)
        self.delete_button.setEnabled(is_custom)
        self.edit_button.setToolTip("" if is_custom else "Built-in preset không được sửa. Dùng Create New Preset.")

        if preset is None:
            self.focus_name_label.setText("Chọn một preset ở danh sách bên trái")
            self.focus_kind_label.setVisible(False)
            self.focus_note_label.setText("Bảng dưới cho biết preset nào đang dùng từng cơ chế.")
            mechanisms, parameters = {}, dict(DEFAULT_PARAMETERS)
        else:
            self.focus_name_label.setText(preset.name)
            self.focus_kind_label.setVisible(True)
            self._set_kind("BUILT-IN" if preset.kind == BUILTIN else "CUSTOM")
            base = self._presets.get(preset.base_preset)
            base_text = f"Kế thừa cơ chế từ {base.code}. " if base else ""
            if preset.kind == BUILTIN:
                note = base_text + "Định nghĩa sẵn trong source code, chỉ xem. Muốn đổi cơ chế hãy bấm Create New Preset."
            else:
                origin = f"Tạo từ {base.code if base else preset.base_preset}. " if preset.base_preset else "Tạo từ cấu hình trống. "
                note = origin + f"Lưu trong data/custom_presets.json, cập nhật {(preset.updated_at or '--').replace('T', ' ')}."
            self.focus_note_label.setText(note)
            mechanisms, parameters = preset.mechanisms, preset.parameters

        for key, _, _ in MECHANISMS:
            self._editor_checks_all[key].setVisible(False)
            status = self._status_labels[key]
            status.setVisible(preset is not None)
            on = bool(mechanisms.get(key))
            status.setText("ON" if on else "OFF")
            status.setStyleSheet(ON_STYLE if on else OFF_STYLE)
        self._refresh_usage_column()
        self._load_parameters(parameters, preset is not None and preset.kind == BUILTIN and "mutation_rate" not in parameters)
        self._set_parameters_enabled(False)

    def _set_kind(self, kind):
        self.focus_kind_label.setText(kind)
        self.focus_kind_label.setStyleSheet(KIND_STYLES[kind])

    def _load_parameters(self, parameters, woa_only=False):
        params = {**DEFAULT_PARAMETERS, **(parameters or {})}
        for key, widget in self.param_widgets.items():
            value = params.get(key)
            if key == "mutation_rate":
                widget.setValue(0.0 if value is None else float(value))
            elif key == "restart_after" and value is None:
                widget.setValue(DEFAULT_PARAMETERS["restart_after"])
            elif value is not None:
                widget.setValue(value)
        # Original/Vector WOA không có các tham số của IBWOA.
        for key in ("mutation_rate", "restart_after", "restart_fraction", "local_search_passes"):
            self.param_widgets[key].setVisible(not woa_only)

    def _set_parameters_enabled(self, enabled):
        for widget in self.param_widgets.values():
            widget.setEnabled(enabled)
        if enabled:
            self._sync_parameter_states()

    def _sync_parameter_states(self):
        checks = self._editor_checks
        if not checks:
            return
        self.param_widgets["mutation_rate"].setEnabled(checks["bit_mutation"].isChecked())
        self.param_widgets["restart_after"].setEnabled(checks["restart"].isChecked())
        self.param_widgets["restart_fraction"].setEnabled(checks["restart"].isChecked())
        local_search = checks["local_search"].isChecked()
        self.param_widgets["local_search_passes"].setEnabled(local_search)
        for key in ("local_search_fill", "local_search_align"):
            checks[key].setEnabled(local_search)
        random_key = checks["random_key"].isChecked()
        checks["random_key_ratio"].setEnabled(random_key)
        # V-shaped và Random-key là hai cách giải mã, chỉ bật được một.
        checks["v_shaped"].setEnabled(not random_key)
        checks["random_key"].setEnabled(not checks["v_shaped"].isChecked())

    def _on_local_search_toggled(self, on):
        """Bật swap 1-1 thì bật sẵn hai bước phụ, giống Local Search gộp trước đây."""
        if on and self._editor_checks:
            for key in ("local_search_fill", "local_search_align"):
                self._editor_checks[key].setChecked(True)

    # ------------------------------------------------------------------
    # Mechanism Profile: chế độ tạo / sửa
    # ------------------------------------------------------------------
    def is_editing(self):
        return self._editing is not None

    def _fill_template_combo(self, selected_id):
        self.template_combo.blockSignals(True)
        self.template_combo.clear()
        self.template_combo.addItem("Blank configuration (all OFF)", BLANK_TEMPLATE)
        for preset_id in self._order:
            preset = self._presets[preset_id]
            self.template_combo.addItem(preset.name, preset_id)
        index = self.template_combo.findData(selected_id) if selected_id else 0
        self.template_combo.setCurrentIndex(max(index, 0))
        self.template_combo.blockSignals(False)

    def _start_create(self):
        source = self._presets.get(self._focused_id)
        self._enter_editor({"mode": "create", "preset_id": None}, source)
        self.edit_banner.setText(
            "Tạo preset mới: bật/tắt cơ chế, đặt tên rồi bấm Save. "
            "Preset gốc không bị thay đổi."
        )
        suggestion = f"{source.code} custom" if source else "My IBWOA"
        self.name_edit.setText(suggestion)
        self.name_edit.selectAll(); self.name_edit.setFocus()

    def _start_edit(self):
        preset = self._presets.get(self._focused_id)
        if preset is None or preset.kind == BUILTIN:
            return
        self._enter_editor({"mode": "update", "preset_id": preset.id}, preset)
        self.edit_banner.setText(
            "Đang sửa custom preset. Kết quả các lần chạy trước vẫn giữ cấu hình cũ."
        )
        self.name_edit.setText(preset.name)

    def _enter_editor(self, state, source):
        self._editing = state
        self._show_profile(None)
        self.focus_name_label.setText("Create New Preset" if state["mode"] == "create" else f"Edit · {source.name}")
        self.focus_kind_label.setVisible(True)
        self._set_kind("CUSTOM")
        self.focus_note_label.setText("Cột Trạng thái cho phép bật/tắt từng cơ chế.")
        self.template_combo.setEnabled(state["mode"] == "create")
        self._editor_checks = dict(self._editor_checks_all)
        for key, _, _ in MECHANISMS:
            self._status_labels[key].setVisible(False)
            self._editor_checks[key].setVisible(True)
        self._refresh_usage_column()
        self._fill_template_combo(source.id if source else None)
        self._apply_template(source)
        self._set_parameters_enabled(True)

    def _apply_template(self, source):
        mechanisms = source.mechanisms if source else {}
        for key, check in self._editor_checks.items():
            check.setChecked(bool(mechanisms.get(key)))
            check.setText("ON" if check.isChecked() else "OFF")
        self._load_parameters(source.parameters if source else DEFAULT_PARAMETERS)
        self._sync_parameter_states()

    def _on_template_changed(self, index):
        if self._editing is None:
            return
        preset_id = self.template_combo.itemData(index)
        self._apply_template(self._presets.get(preset_id))

    def editor_values(self):
        mechanisms = {key: check.isChecked() for key, check in self._editor_checks.items()}
        mechanisms = normalize_mechanisms(mechanisms)
        mutation = self.param_widgets["mutation_rate"].value()
        parameters = {
            "b": round(self.param_widgets["b"].value(), 4),
            "mutation_rate": None if mutation == 0.0 else round(mutation, 6),
            "restart_after": self.param_widgets["restart_after"].value(),
            "restart_fraction": round(self.param_widgets["restart_fraction"].value(), 4),
            "local_search_passes": self.param_widgets["local_search_passes"].value(),
        }
        base = None
        if self._editing and self._editing["mode"] == "create":
            data = self.template_combo.currentData()
            base = None if data == BLANK_TEMPLATE else data
        return mechanisms, parameters, base

    def _request_save(self):
        if self._editing is None:
            return
        mechanisms, parameters, base = self.editor_values()
        self.preset_save_requested.emit({
            "mode": self._editing["mode"],
            "preset_id": self._editing["preset_id"],
            "name": self.name_edit.text().strip(),
            "mechanisms": mechanisms,
            "parameters": parameters,
            "base_preset": base,
        })

    def finish_edit(self, focus_id=None):
        """Controller gọi sau khi lưu thành công."""
        self._editing = None
        if focus_id:
            self.focus_preset(focus_id)
        else:
            self._show_profile(self._presets.get(self._focused_id))

    def cancel_edit(self):
        self._editing = None
        self._show_profile(self._presets.get(self._focused_id))

    def _request_delete(self):
        preset = self._presets.get(self._focused_id)
        if preset is None or preset.kind == BUILTIN:
            return
        answer = QMessageBox.question(
            self, "Delete Custom Preset",
            f"Xóa preset '{preset.name}'?\n\nKết quả thực nghiệm đã lưu vẫn giữ nguyên cấu hình lúc chạy.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.preset_delete_requested.emit(preset.id)


__all__ = ["PresetPanel", "MECHANISM_KEYS"]
