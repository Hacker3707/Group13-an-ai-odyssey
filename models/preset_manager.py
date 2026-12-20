"""Preset và Mechanism Profile cho họ WOA/IBWOA.

Một Preset là một tập cơ chế cải tiến cùng các tham số của solver.

* Built-in Preset: định nghĩa sẵn trong source code (Original Binary WOA,
  IBWOA-1 đến IBWOA-10). Profile ON/OFF được đọc trực tiếp
  từ thuộc tính của solver thật do ``build_builtin_solver`` tạo ra, nên giao
  diện không thể lệch với cấu hình thực tế.
* Custom Preset: do người dùng tạo, lưu trong ``data/custom_presets.json`` và
  luôn được thực thi bằng ``ImprovedBinaryWOASolver`` với đúng tham số đã lưu.
"""
from __future__ import annotations

import copy
import json
import os
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from algorithms.bwoa import BinaryWOASolver
from algorithms.ibwoa import (
    ImprovedBinaryWOASolver,
    build_extra_variants,
    build_ibwoa_variants,
)
BUILTIN = "builtin"
CUSTOM = "custom"
SCHEMA_VERSION = 1
DEFAULT_STORE_PATH = Path(__file__).resolve().parents[1] / "data" / "custom_presets.json"

# Thứ tự hiển thị trên Mechanism Profile.
MECHANISMS = (
    ("v_shaped", "V-shaped transfer",
     "Hàm chuyển chữ V: xác suất lật bit hiện tại bằng |tanh(Δy)|."),
    ("random_key", "Random-key decoding",
     "Giải mã kiểu random-key: xếp đồ vật theo vị trí giảm dần rồi cho vào túi mọi vật còn vừa. "
     "Không bật chung với V-shaped transfer."),
    ("random_key_ratio", "Random-key: v/w bias",
     "Độ ưu tiên = (v/w) · sigmoid(vị trí) thay cho vị trí. Chỉ có tác dụng khi bật Random-key decoding."),
    ("two_stage_repair", "Two-stage repair",
     "Bỏ vật có v/w thấp đến khi hợp lệ, rồi thêm vật v/w cao còn vừa túi."),
    ("nonlinear_convergence", "Nonlinear convergence",
     "Tham số a giảm phi tuyến a = 2(1 - (t/T)^2)."),
    ("cosine_convergence", "Cosine convergence",
     "Tham số a giảm theo cosine: a = 1 + cos(pi * t/T)."),
    ("bit_mutation", "Bit mutation",
     "Lật từng bit với xác suất mutation_rate (mặc định 1/n)."),
    ("restart", "Restart",
     "Khởi tạo lại một phần quần thể khi nghiệm tốt nhất đứng yên restart_after vòng."),
    ("local_search", "Local search: swap 1-1",
     "Leo đồi trên nghiệm tốt nhất: đổi 1 vật đang chọn lấy 1 vật chưa chọn, chọn cặp tăng giá trị nhiều nhất."),
    ("local_search_fill", "Local search: greedy fill",
     "Sau mỗi lần swap, thêm vật v/w cao còn vừa túi. Chỉ có tác dụng khi bật Local search: swap 1-1."),
    ("local_search_align", "Local search: align leader",
     "Leo đồi tìm ra nghiệm tốt hơn thì chỉnh vị trí thực của con đầu đàn theo nghiệm đó. "
     "Chỉ có tác dụng khi bật Local search: swap 1-1."),
    ("vector_coefficients", "Vector coefficients",
     "Hệ số A và C dạng vector, mỗi chiều một giá trị ngẫu nhiên."),
    ("best_elitism", "Best elitism",
     "Đưa nghiệm tốt nhất toàn cục trở lại quần thể (thay cá thể kém nhất)."),
    (
        "chaotic_initialization", "Chaotic Initialization - Logistic Map",
        "Tạo quần thể ban đầu bằng chuỗi hỗn loạn (chaotic sequence), nhằm tăng tính đa dạng và khả năng phân bố nghiệm theo Logistic Map",
    ),
    (
        "opposition_initialization", "Opposition-Based Initialization",
        "Tạo thêm các nghiệm đối lập với nghiệm ban đầu, rồi chọn lọc để có quần thể khởi đầu tốt hơn."
    ),
)
MECHANISM_KEYS = tuple(key for key, _, _ in MECHANISMS)
# Hai bước phụ của Local Search: chỉ có tác dụng khi bật swap 1-1.
LOCAL_SEARCH_STEPS = ("local_search_fill", "local_search_align")


def normalize_mechanisms(mechanisms) -> Dict[str, bool]:
    """
    Đưa profile về đủ mọi khóa. Profile cũ (trước khi tách Local Search) không có
    hai bước phụ: khi đó chúng đi theo local_search, đúng như Local Search gộp trước đây.
    """
    raw = dict(mechanisms or {})
    for key in LOCAL_SEARCH_STEPS:
        raw.setdefault(key, bool(raw.get("local_search")))
    profile = {key: bool(raw.get(key, False)) for key in MECHANISM_KEYS}
    for key in LOCAL_SEARCH_STEPS:
        profile[key] = profile[key] and profile["local_search"]
    profile["random_key_ratio"] = profile["random_key_ratio"] and profile["random_key"]
    return profile
MECHANISM_LABELS = {key: label for key, label, _ in MECHANISMS}

DEFAULT_PARAMETERS = {
    "b": 1.0,
    "mutation_rate": None,       # None nghĩa là 1/n
    "restart_after": 15,
    "restart_fraction": 0.5,
    "local_search_passes": 20,
}

# (solver_key, nhãn hiển thị, mã ngắn dùng cho badge)
BUILTIN_DEFINITIONS = (
    ("Original Binary WOA", "Original Binary WOA", "BWOA"),
    ("IBWOA-1 V-shaped", "IBWOA-1 · V-shaped", "IBWOA-1"),
    ("IBWOA-2 Two-stage Repair", "IBWOA-2 · Two-stage Repair", "IBWOA-2"),
    ("IBWOA-3A Nonlinear Convergence", "IBWOA-3A · Nonlinear Convergence", "IBWOA-3A"),
    ("IBWOA-3B Bit Mutation", "IBWOA-3B · Bit Mutation", "IBWOA-3B"),
    ("IBWOA-3C Nonlinear + Mutation", "IBWOA-3C · Nonlinear + Mutation", "IBWOA-3C"),
    ("IBWOA-4 Combined", "IBWOA-4 · Combined", "IBWOA-4"),
    ("IBWOA-5 Repair + Nonlinear + Mutation", "IBWOA-5 · Repair + Nonlinear + Mutation", "IBWOA-5"),
    ("IBWOA-6 Restart", "IBWOA-6 · Restart", "IBWOA-6"),
    ("IBWOA-7 Local Search", "IBWOA-7 · Local Search", "IBWOA-7"),
    ("IBWOA-8 Vector Coefficients", "IBWOA-8 · Vector Coefficients", "IBWOA-8"),
    ("IBWOA-9 Restart + Local Search", "IBWOA-9 · Restart + Local Search", "IBWOA-9"),
    ("IBWOA-10 Best Elitism", "IBWOA-10 · Best Elitism", "IBWOA-10"),
)
BUILTIN_SOLVER_KEYS = tuple(key for key, _, _ in BUILTIN_DEFINITIONS)
BUILTIN_BASE = {
    "IBWOA-6 Restart": "IBWOA-5 Repair + Nonlinear + Mutation",
    "IBWOA-7 Local Search": "IBWOA-5 Repair + Nonlinear + Mutation",
    "IBWOA-8 Vector Coefficients": "IBWOA-5 Repair + Nonlinear + Mutation",
    "IBWOA-9 Restart + Local Search": "IBWOA-5 Repair + Nonlinear + Mutation",
    "IBWOA-10 Best Elitism": "IBWOA-5 Repair + Nonlinear + Mutation",
}


class PresetError(ValueError):
    """Cấu hình Preset không hợp lệ hoặc thao tác không được phép."""


# ----------------------------------------------------------------------
# Solver factory dùng chung cho Model và cho việc đọc profile
# ----------------------------------------------------------------------

def build_builtin_solver(solver_key, population_size=30, max_iterations=100, seed=None):
    """Tạo solver của một Built-in Preset đúng như logic chạy cũ."""
    if solver_key == "Original Binary WOA":
        return BinaryWOASolver(population_size, max_iterations, seed=seed)
    variants = build_ibwoa_variants(population_size, max_iterations, seed=seed)
    variants.update(build_extra_variants(population_size, max_iterations, seed=seed))
    if solver_key not in variants:
        raise PresetError(f"Unsupported WOA variant: {solver_key}")
    return variants[solver_key]


def profile_from_solver(solver) -> Dict[str, bool]:
    """Đọc trạng thái ON/OFF của từng cơ chế từ một solver thật."""
    profile = {key: False for key in MECHANISM_KEYS}
    if isinstance(solver, ImprovedBinaryWOASolver):
        profile.update(
            v_shaped=bool(solver.v_shaped),
            two_stage_repair=bool(solver.two_stage_repair),
            nonlinear_convergence=bool(solver.nonlinear_convergence),
            cosine_convergence=bool(solver.cosine_convergence),
            bit_mutation=bool(solver.bit_mutation),
            restart=solver.restart_after is not None,
            random_key=bool(solver.random_key),
            random_key_ratio=bool(solver.random_key and solver.random_key_ratio),
            local_search=bool(solver.local_search),
            local_search_fill=bool(solver.local_search and solver.local_search_fill),
            local_search_align=bool(solver.local_search and solver.local_search_align),
            vector_coefficients=bool(solver.vector_coefficients),
            best_elitism=bool(solver.best_elitism),
            chaotic_initialization=bool(solver.chaotic_initialization),
            opposition_initialization=bool(solver.opposition_initialization),
        )
    elif isinstance(solver, BinaryWOASolver):
        # Binary WOA gốc chỉ lưu riêng nghiệm tốt nhất (global best archive),
        # không đưa nghiệm đó trở lại quần thể nên Best Elitism là OFF.
        pass
    else:
        raise PresetError(f"Unknown solver type: {type(solver).__name__}")
    return profile


def parameters_from_solver(solver) -> Dict:
    params = {"b": solver.b}
    if isinstance(solver, ImprovedBinaryWOASolver):
        params.update(
            mutation_rate=solver.mutation_rate,
            restart_after=solver.restart_after,
            restart_fraction=solver.restart_fraction,
            local_search_passes=solver.local_search_passes,
        )
    return params


# ----------------------------------------------------------------------
# Preset
# ----------------------------------------------------------------------

@dataclass
class Preset:
    id: str
    name: str
    kind: str
    code: str
    mechanisms: Dict[str, bool]
    parameters: Dict
    solver_key: Optional[str] = None
    base_preset: Optional[str] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None
    extra: Dict = field(default_factory=dict)

    @property
    def is_builtin(self) -> bool:
        return self.kind == BUILTIN

    @property
    def run_key(self) -> str:
        """Khóa dùng để nhóm kết quả: tên variant cũ cho built-in, tên preset cho custom."""
        return self.solver_key if self.is_builtin else self.name

    def solver_kwargs(self, population_size=30, max_iterations=100) -> Dict:
        """Tham số truyền vào ImprovedBinaryWOASolver cho Custom Preset."""
        if self.is_builtin:
            raise PresetError("Built-in presets are executed by their original solver.")
        return custom_solver_kwargs(
            self.mechanisms,
            self.parameters,
            population_size=population_size,
            max_iterations=max_iterations,
        )

    def build_solver(self, seed=None, population_size=30, max_iterations=100):
        if self.is_builtin:
            return build_builtin_solver(self.solver_key, population_size, max_iterations, seed)
        return ImprovedBinaryWOASolver(
            seed=seed,
            name=self.name,
            **self.solver_kwargs(population_size, max_iterations),
        )

    def snapshot(self) -> Dict:
        """Bản sao bất biến của cấu hình tại thời điểm chạy, dùng để tái lập thực nghiệm."""
        snap = {
            "preset_id": self.id,
            "preset_name": self.name,
            "preset_kind": self.kind,
            "preset_code": self.code,
            "base_preset": self.base_preset,
            "solver_key": self.solver_key,
            "mechanism_profile": dict(self.mechanisms),
            "parameters": {
                key: value
                for key, value in self.parameters.items()
                if key in DEFAULT_PARAMETERS
            },
            "preset_updated_at": self.updated_at,
        }
        return copy.deepcopy(snap)

    def to_json(self) -> Dict:
        return {
            "id": self.id,
            "name": self.name,
            "base_preset": self.base_preset,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "mechanisms": {key: bool(self.mechanisms.get(key, False)) for key in MECHANISM_KEYS},
            "parameters": {
                key: value
                for key, value in self.parameters.items()
                if key in DEFAULT_PARAMETERS
            },
        }


def custom_solver_kwargs(
    mechanisms: Dict[str, bool],
    parameters: Dict,
    population_size=30,
    max_iterations=100,
) -> Dict:
    m = normalize_mechanisms(mechanisms)
    p = {
        **DEFAULT_PARAMETERS,
        **{
            key: value
            for key, value in (parameters or {}).items()
            if key in DEFAULT_PARAMETERS
        },
    }
    return {
        "population_size": int(population_size),
        "max_iterations": int(max_iterations),
        "b": float(p["b"]),
        "v_shaped": m["v_shaped"],
        "two_stage_repair": m["two_stage_repair"],
        "nonlinear_convergence": m["nonlinear_convergence"],
        "cosine_convergence": m["cosine_convergence"],
        "bit_mutation": m["bit_mutation"],
        "mutation_rate": (
            None if not m["bit_mutation"] or p["mutation_rate"] is None
            else float(p["mutation_rate"])
        ),
        "restart_after": int(p["restart_after"]) if m["restart"] else None,
        "restart_fraction": float(p["restart_fraction"]),
        "random_key": m["random_key"],
        "random_key_ratio": m["random_key_ratio"],
        "local_search": m["local_search"],
        "local_search_fill": m["local_search_fill"],
        "local_search_align": m["local_search_align"],
        "local_search_passes": int(p["local_search_passes"]),
        "vector_coefficients": m["vector_coefficients"],
        "best_elitism": m["best_elitism"],
        "chaotic_initialization": m["chaotic_initialization"],
        "opposition_initialization": m["opposition_initialization"],
    }


def _builtin_presets() -> List[Preset]:
    presets = []
    for solver_key, label, code in BUILTIN_DEFINITIONS:
        solver = build_builtin_solver(solver_key)
        presets.append(Preset(
            id=solver_key,
            name=label,
            kind=BUILTIN,
            code=code,
            mechanisms=profile_from_solver(solver),
            parameters=parameters_from_solver(solver),
            solver_key=solver_key,
            base_preset=BUILTIN_BASE.get(solver_key),
        ))
    return presets


BUILTIN_PRESETS = tuple(_builtin_presets())


def usage_map(presets) -> Dict[str, List[str]]:
    """Cơ chế nào được preset nào dùng (đã tính cả cơ chế kế thừa)."""
    usage = {key: [] for key in MECHANISM_KEYS}
    for preset in presets:
        for key in MECHANISM_KEYS:
            if preset.mechanisms.get(key):
                usage[key].append(preset.code)
    return usage


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:30] or "preset"


# ----------------------------------------------------------------------
# Lưu trữ Custom Preset
# ----------------------------------------------------------------------

class PresetStore:
    """Quản lý Built-in Preset (chỉ đọc) và Custom Preset (lưu JSON)."""

    def __init__(self, path=DEFAULT_STORE_PATH):
        self.path = Path(path)
        self.load_warning = None
        self._custom: List[Preset] = []
        self.reload()

    # ----- đọc / ghi -----
    def reload(self):
        self.load_warning = None
        self._custom = []
        self._invalid_raw = []
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            items = data.get("presets", []) if isinstance(data, dict) else data
            if not isinstance(items, list):
                raise ValueError("'presets' must be a list")
        except (OSError, ValueError, AttributeError) as exc:
            backup = self.path.with_name(
                f"{self.path.stem}.corrupt-{datetime.now():%Y%m%d-%H%M%S}{self.path.suffix}"
            )
            try:
                self.path.replace(backup)
                where = f" Bản cũ được giữ tại {backup.name}."
            except OSError:
                where = ""
            self.load_warning = f"Không đọc được {self.path.name} ({exc}).{where}"
            return
        skipped = []
        for item in items:
            try:
                self._custom.append(self._from_json(item))
            except (PresetError, ValueError, TypeError, KeyError, AttributeError) as exc:
                # Giữ nguyên bản ghi lỗi trong file, chỉ không hiển thị.
                self._invalid_raw.append(item)
                name = item.get("name", "?") if isinstance(item, dict) else "?"
                skipped.append(f"{name}: {exc}")
        if skipped:
            self.load_warning = "Bỏ qua preset không hợp lệ: " + "; ".join(skipped)

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": SCHEMA_VERSION,
            "presets": [preset.to_json() for preset in self._custom] + list(self._invalid_raw),
        }
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)

    def _from_json(self, item) -> Preset:
        mechanisms = normalize_mechanisms(item.get("mechanisms", {}))
        parameters = {
            key: value
            for key, value in item.get("parameters", {}).items()
            if key in DEFAULT_PARAMETERS
        }
        parameters = {**DEFAULT_PARAMETERS, **parameters}
        self._validate(item["name"], mechanisms, parameters, check_unique=False)
        return Preset(
            id=item["id"],
            name=item["name"],
            kind=CUSTOM,
            code=item["name"],
            mechanisms=mechanisms,
            parameters=parameters,
            base_preset=item.get("base_preset"),
            created_at=item.get("created_at"),
            updated_at=item.get("updated_at"),
        )

    # ----- truy vấn -----
    def builtin_presets(self) -> List[Preset]:
        return list(BUILTIN_PRESETS)

    def custom_presets(self) -> List[Preset]:
        return list(self._custom)

    def all_presets(self) -> List[Preset]:
        return self.builtin_presets() + self.custom_presets()

    def get(self, preset_id) -> Preset:
        for preset in self.all_presets():
            if preset.id == preset_id:
                return preset
        raise PresetError(f"Preset not found: {preset_id}")

    def usage_map(self):
        return usage_map(self.all_presets())

    # ----- kiểm tra -----
    def _reserved_names(self, exclude_id=None):
        names = set()
        for preset in BUILTIN_PRESETS:
            names.update({preset.name.lower(), preset.code.lower(), preset.solver_key.lower()})
        for preset in self._custom:
            if preset.id != exclude_id:
                names.add(preset.name.lower())
        return names

    def _validate(self, name, mechanisms, parameters, check_unique=True, exclude_id=None):
        name = (name or "").strip()
        if not name:
            raise PresetError("Tên preset không được để trống.")
        if len(name) > 60:
            raise PresetError("Tên preset tối đa 60 ký tự.")
        if check_unique and name.lower() in self._reserved_names(exclude_id):
            raise PresetError(f"Tên '{name}' đã được dùng. Hãy đặt tên khác.")
        unknown = set(mechanisms) - set(MECHANISM_KEYS)
        if unknown:
            raise PresetError(f"Cơ chế không hợp lệ: {', '.join(sorted(unknown))}")
        allowed_parameters = set(DEFAULT_PARAMETERS) | {
            "population_size",
            "max_iterations",
        }
        unknown_parameters = set(parameters) - allowed_parameters
        if unknown_parameters:
            raise PresetError(
                f"Tham số preset không hợp lệ: {', '.join(sorted(unknown_parameters))}"
            )
        p = {
            **DEFAULT_PARAMETERS,
            **{
                key: value
                for key, value in parameters.items()
                if key in DEFAULT_PARAMETERS
            },
        }
        if p["mutation_rate"] is not None and not 0.0 < float(p["mutation_rate"]) <= 1.0:
            raise PresetError("Mutation rate phải nằm trong (0, 1] hoặc để 1/n.")
        # Constructor thật kiểm tra các ràng buộc còn lại (b > 0, restart, passes...).
        try:
            ImprovedBinaryWOASolver(**custom_solver_kwargs(mechanisms, p))
        except ValueError as exc:
            raise PresetError(str(exc)) from exc
        return name, p

    # ----- thao tác -----
    def create(self, name, mechanisms, parameters=None, base_preset=None) -> Preset:
        mechanisms = normalize_mechanisms(mechanisms)
        name, params = self._validate(name, mechanisms, parameters or {})
        now = _now()
        preset = Preset(
            id=f"custom:{_slug(name)}-{uuid.uuid4().hex[:8]}",
            name=name,
            kind=CUSTOM,
            code=name,
            mechanisms=mechanisms,
            parameters=params,
            base_preset=base_preset,
            created_at=now,
            updated_at=now,
        )
        self._custom.append(preset)
        self._save()
        return preset

    def update(self, preset_id, name, mechanisms, parameters=None) -> Preset:
        preset = self.get(preset_id)
        if preset.is_builtin:
            raise PresetError("Không thể sửa Built-in Preset. Hãy lưu thành Preset mới.")
        mechanisms = normalize_mechanisms(mechanisms)
        name, params = self._validate(name, mechanisms, parameters or {}, exclude_id=preset_id)
        updated = Preset(
            id=preset.id,
            name=name,
            kind=CUSTOM,
            code=name,
            mechanisms=mechanisms,
            parameters=params,
            base_preset=preset.base_preset,
            created_at=preset.created_at,
            updated_at=_now(),
        )
        self._custom = [updated if p.id == preset_id else p for p in self._custom]
        self._save()
        return updated

    def delete(self, preset_id):
        preset = self.get(preset_id)
        if preset.is_builtin:
            raise PresetError("Không thể xóa Built-in Preset.")
        self._custom = [p for p in self._custom if p.id != preset_id]
        self._save()
