from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import threading
import time
from typing import Any, Callable

from .gjf import (
    GjfError,
    build_nmr_gjf,
    build_opt_gjf,
    read_structure_coordinates,
    resolve_single_solvent,
)
from .mm_conversion import MoeUnavailable, convert_one, validate_moe_configuration
from .storage import (
    get_compute_settings,
    list_tasks,
    update_calculation,
    update_mm_status,
    utc_now,
)


class CalculationUnavailable(RuntimeError):
    """Raised when Gaussian cannot be started with the current configuration."""


class MMPreparationError(RuntimeError):
    """Raised when the automatic MOE/MM preparation for one task fails."""


def _resolve_executable(value: str) -> str:
    candidate = Path(value).expanduser()
    if candidate.is_absolute() or "/" in value:
        if not candidate.is_file() or not os.access(candidate, os.X_OK):
            raise CalculationUnavailable(f"Gaussian 可执行文件不可用：{value}")
        return str(candidate)
    resolved = shutil.which(value)
    if not resolved:
        raise CalculationUnavailable(
            f"找不到 Gaussian 可执行文件 {value!r}，请在计算配置中填写 g16 的完整路径"
        )
    return resolved


def _normal_termination(log_path: Path) -> bool:
    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    return "Normal termination of Gaussian" in text


@dataclass
class CalculationState:
    status: str = "idle"
    current: int = 0
    total: int = 0
    ref_id: str = ""
    molecule_id: str = ""
    stage: str = ""
    mode: str = "full"
    message: str = ""
    started_at: str | None = None
    finished_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


@dataclass
class PreparedNmrInput:
    label: str
    solvent: str | None
    nmr_gjf: Path
    nmr_chk: Path
    nmr_log: Path
    warning: str

    def record(self, status: str = "pending", message: str = "") -> dict[str, Any]:
        return {
            "label": self.label,
            "solvent": self.solvent,
            "gjf_path": str(self.nmr_gjf),
            "chk_path": str(self.nmr_chk),
            "log_path": str(self.nmr_log),
            "status": status,
            "message": message or self.warning,
        }


@dataclass
class PreparedInputs:
    effective_task: dict[str, Any]
    opt_gjf: Path
    opt_chk: Path
    opt_log: Path
    nmr_inputs: list[PreparedNmrInput]
    warning: str


def _nmr_targets(task: dict[str, Any]) -> list[tuple[str, str | None]]:
    """Build one NMR target per distinct 1H/13C experimental solvent."""

    proton = str(task.get("proton_solvent") or "").strip() or None
    carbon = str(task.get("carbon_solvent") or "").strip() or None
    if not proton and not carbon:
        return [("NMR", str(task.get("solvent") or "").strip() or None)]

    grouped: list[tuple[list[str], str]] = []
    for label, solvent in (("1H", proton), ("13C", carbon)):
        if not solvent:
            continue
        existing = next((item for item in grouped if item[1] == solvent), None)
        if existing:
            existing[0].append(label)
        else:
            grouped.append(([label], solvent))
    return [("+".join(labels), solvent) for labels, solvent in grouped]


def _nmr_jobs_json(records: list[dict[str, Any]]) -> str:
    return json.dumps(records, ensure_ascii=False, separators=(",", ":"))


class CalculationManager:
    """Run one task at a time and create GJF files only when a run starts."""

    def __init__(self, data_root: str | Path) -> None:
        self.root = Path(data_root).resolve()
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._process: subprocess.Popen[bytes] | None = None
        self._state = CalculationState()

    def status(self) -> dict[str, Any]:
        with self._lock:
            return self._state.to_dict()

    def start(
        self,
        *,
        force: bool = False,
        task_refs: list[tuple[str, str]] | None = None,
        mode: str = "full",
    ) -> dict[str, Any]:
        with self._lock:
            if self._thread and self._thread.is_alive():
                raise CalculationUnavailable("计算队列已经在运行")
            settings = get_compute_settings(self.root)
            _resolve_executable(settings["gaussian_executable"])
            if mode not in {"full", "opt", "nmr"}:
                raise CalculationUnavailable(f"不支持的计算模式：{mode}")
            selected = set(task_refs or [])
            tasks = [
                task
                for task in list_tasks(self.root)
                if task.get("mol_path")
                and (not selected or (str(task["ref_id"]), str(task["molecule_id"])) in selected)
                and (
                    force
                    or mode != "full"
                    or task.get("calc_status") not in {"completed", "running"}
                )
            ]
            if mode in {"full", "opt"} and any(self._needs_mm(task) for task in tasks):
                try:
                    validate_moe_configuration()
                except (MoeUnavailable, OSError, ValueError) as exc:
                    raise CalculationUnavailable(f"无法自动执行 MM 优化：{exc}") from exc
            self._stop.clear()
            self._state = CalculationState(
                status="queued", total=len(tasks), mode=mode, message="已建立计算队列"
            )
            self._thread = threading.Thread(
                target=self._run, args=(tasks, force, mode), name="nmr-calculation", daemon=True
            )
            self._thread.start()
            return self._state.to_dict()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        with self._lock:
            process = self._process
        if process and process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except (OSError, ProcessLookupError):
                process.terminate()
        return self.status()

    def close(self) -> None:
        self.stop()
        thread = self._thread
        if thread and thread.is_alive():
            thread.join(timeout=5)

    def prepare_gjf(
        self,
        *,
        force: bool = True,
        task_refs: list[tuple[str, str]] | None = None,
    ) -> dict[str, Any]:
        """Generate optimization and NMR inputs without starting Gaussian."""
        with self._lock:
            if self._thread and self._thread.is_alive():
                raise CalculationUnavailable("计算队列已经在运行，请等待当前任务结束")
        settings = get_compute_settings(self.root)
        selected = set(task_refs or [])
        tasks = [
            task for task in list_tasks(self.root)
            if task.get("mol_path")
            and (not selected or (str(task["ref_id"]), str(task["molecule_id"])) in selected)
        ]
        generated = failed = 0
        messages: list[str] = []
        self._set_state(
            status="preparing", current=0, total=len(tasks), stage="GJF生成",
            message="正在生成 GJF 文件", started_at=utc_now(), finished_at=None,
        )
        for index, task in enumerate(tasks, start=1):
            self._set_state(current=index, ref_id=task["ref_id"], molecule_id=task["molecule_id"])
            try:
                prepared = self._prepare_task_inputs(task, settings, mark_prepared=True)
                generated += 1
                if prepared.warning:
                    messages.append(f"{task['molecule_id']}：{prepared.warning}")
            except (OSError, GjfError, CalculationUnavailable) as exc:
                failed += 1
                message = f"{task['molecule_id']}：{exc}"
                messages.append(message)
                update_calculation(
                    self.root, task["ref_id"], task["molecule_id"],
                    {"calc_status": "failed", "calc_stage": "GJF生成", "calc_message": str(exc), "calc_finished_at": utc_now()},
                )
        status = "failed" if failed and not generated else "completed"
        self._set_state(
            status=status, stage="", message=f"已生成 {generated}，失败 {failed}，共 {len(tasks)} 个任务",
            finished_at=utc_now(),
        )
        return {
            "status": status,
            "total": len(tasks),
            "generated": generated,
            "failed": failed,
            "messages": messages,
        }

    def _set_state(self, **values: Any) -> None:
        with self._lock:
            for key, value in values.items():
                setattr(self._state, key, value)

    @staticmethod
    def _expected_mol2(task: dict[str, Any]) -> Path:
        configured = task.get("mol2_path")
        if configured:
            return Path(str(configured)).resolve()
        return Path(str(task["mol_path"])).resolve().with_suffix(".mol2")

    @classmethod
    def _needs_mm(cls, task: dict[str, Any]) -> bool:
        return not cls._expected_mol2(task).is_file()

    def _ensure_mm_structure(self, task: dict[str, Any]) -> dict[str, Any]:
        """Create the minimized MOL2 before GJF generation when it is absent."""

        mol_path = Path(str(task["mol_path"])).resolve()
        mol2_path = self._expected_mol2(task)
        if mol2_path.is_file():
            if task.get("mol2_path") != str(mol2_path) or task.get("mm_status") != "completed":
                update_mm_status(
                    self.root, task["ref_id"], task["molecule_id"],
                    "completed", str(mol2_path), "已发现现有 MOL2 文件",
                )
            return {**task, "mol2_path": str(mol2_path), "mm_status": "completed"}

        self._set_state(stage="MM优化", message="正在执行 MOE/MM 优化")
        update_calculation(
            self.root, task["ref_id"], task["molecule_id"],
            {
                "calc_status": "running", "calc_stage": "MM优化",
                "calc_message": "正在生成三维 MOL2 结构",
                "calc_started_at": utc_now(), "calc_finished_at": None,
            },
        )
        update_mm_status(
            self.root, task["ref_id"], task["molecule_id"],
            "running", None, "MOE Minimize 运行中",
        )
        try:
            convert_one(mol_path, mol2_path)
        except (MoeUnavailable, OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
            message = str(exc) or type(exc).__name__
            status = "stopped" if self._stop.is_set() else "failed"
            update_mm_status(
                self.root, task["ref_id"], task["molecule_id"], status, None, message
            )
            update_calculation(
                self.root, task["ref_id"], task["molecule_id"],
                {
                    "calc_status": status, "calc_stage": "MM优化",
                    "calc_message": message, "calc_finished_at": utc_now(),
                },
            )
            raise MMPreparationError(message) from exc
        update_mm_status(
            self.root, task["ref_id"], task["molecule_id"],
            "completed", str(mol2_path), "MOE Minimize 完成",
        )
        return {**task, "mol2_path": str(mol2_path), "mm_status": "completed"}

    def _prepare_task_inputs(
        self,
        task: dict[str, Any],
        settings: dict[str, Any],
        *,
        mark_prepared: bool = False,
        include_nmr: bool = True,
    ) -> PreparedInputs:
        mol_path = Path(str(task["mol_path"])).resolve()
        if not mol_path.is_file():
            raise GjfError("MOL 文件不存在")
        task_dir = mol_path.parent
        mol2_value = task.get("mol2_path")
        mol2_path = Path(str(mol2_value)).resolve() if mol2_value else mol_path.with_suffix(".mol2")
        effective_task = dict(task)
        if not effective_task.get("solvent") and settings.get("default_solvent"):
            effective_task["solvent"] = settings["default_solvent"]
        targets = _nmr_targets(effective_task)
        if settings.get("require_solvent_for_nmr"):
            invalid_targets = [
                label for label, solvent in targets
                if resolve_single_solvent(solvent)[0] is None
            ]
            if invalid_targets:
                raise GjfError(
                    f"NMR 计算要求有效的单一溶剂，但 {'、'.join(invalid_targets)} 没有可用溶剂"
                )
        atoms = read_structure_coordinates(mol_path, mol2_path if mol2_path.is_file() else None)
        opt_gjf = task_dir / f"{task['molecule_id']}-opt.gjf"
        opt_chk = task_dir / f"{task['molecule_id']}-opt.chk"
        opt_log = task_dir / f"{task['molecule_id']}-opt.log"
        opt_text, opt_warning = build_opt_gjf(effective_task, settings, atoms, opt_chk.name)
        task_dir.mkdir(parents=True, exist_ok=True)
        nmr_inputs: list[PreparedNmrInput] = []
        multiple_targets = len(targets) > 1
        for label, solvent in targets:
            suffix = f"-{label.lower()}" if multiple_targets else ""
            nmr_gjf = task_dir / f"{task['molecule_id']}-nmr{suffix}.gjf"
            nmr_chk = task_dir / f"{task['molecule_id']}-nmr{suffix}.chk"
            nmr_log = task_dir / f"{task['molecule_id']}-nmr{suffix}.log"
            nmr_task = {**effective_task, "solvent": solvent, "nmr_label": label}
            nmr_text, nmr_warning = build_nmr_gjf(
                nmr_task, settings, opt_chk.name, nmr_chk.name
            )
            if include_nmr:
                nmr_gjf.write_text(nmr_text, encoding="utf-8", newline="\n")
            nmr_inputs.append(
                PreparedNmrInput(label, solvent, nmr_gjf, nmr_chk, nmr_log, nmr_warning or "")
            )
        opt_gjf.write_text(opt_text, encoding="utf-8", newline="\n")
        warning_parts = [opt_warning] if opt_warning else []
        warning_parts.extend(
            f"{item.label}：{item.warning}" for item in nmr_inputs if item.warning
        )
        warning = "；".join(warning_parts)
        primary_nmr = nmr_inputs[0]
        job_status = "prepared" if include_nmr else "pending"
        values: dict[str, Any] = {
            "opt_gjf_path": str(opt_gjf), "nmr_gjf_path": str(primary_nmr.nmr_gjf),
            "opt_log_path": str(opt_log), "nmr_log_path": str(primary_nmr.nmr_log),
            "nmr_jobs_json": _nmr_jobs_json(
                [item.record(job_status) for item in nmr_inputs]
            ),
            "calc_nproc_shared": settings["nproc_shared"],
            "calc_memory_gb": settings["memory_gb"], "basis": settings["opt_basis"],
            "nmr_basis": settings["nmr_basis"],
        }
        if mark_prepared:
            values.update({
                "calc_status": "prepared", "calc_stage": "GJF已生成",
                "calc_message": warning, "calc_started_at": None,
                "calc_finished_at": utc_now(),
            })
        update_calculation(self.root, task["ref_id"], task["molecule_id"], values)
        return PreparedInputs(effective_task, opt_gjf, opt_chk, opt_log, nmr_inputs, warning)

    def _run_stage(
        self,
        executable: str,
        gjf_path: Path,
        log_path: Path,
        task: dict[str, Any],
        stage: str,
    ) -> tuple[bool, str]:
        self._set_state(stage=stage, message=f"正在运行 {stage}")
        with log_path.open("w", encoding="utf-8", errors="replace") as log_stream:
            with gjf_path.open("r", encoding="utf-8") as input_stream:
                process = subprocess.Popen(
                    [executable],
                    stdin=input_stream,
                    stdout=log_stream,
                    stderr=subprocess.STDOUT,
                    cwd=gjf_path.parent,
                    start_new_session=True,
                )
            with self._lock:
                self._process = process
            while process.poll() is None:
                if self._stop.wait(0.25):
                    try:
                        os.killpg(process.pid, signal.SIGTERM)
                    except (OSError, ProcessLookupError):
                        process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        # A Gaussian child may ignore SIGTERM while writing a
                        # checkpoint.  Do not leave the manager thread stuck;
                        # terminate the whole process group after the grace
                        # period and continue with a stopped task state.
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except (OSError, ProcessLookupError):
                            process.kill()
                        process.wait()
                    with self._lock:
                        self._process = None
                    return False, "用户停止了计算"
            return_code = process.returncode
            with self._lock:
                self._process = None

        if return_code != 0:
            return False, f"{stage}进程退出码为 {return_code}"
        if not _normal_termination(log_path):
            return False, f"{stage}日志没有找到 Gaussian 正常结束标志"
        return True, f"{stage}完成"

    def _run_one(self, task: dict[str, Any], index: int, total: int, force: bool) -> bool:
        settings = get_compute_settings(self.root)
        executable = _resolve_executable(settings["gaussian_executable"])
        try:
            task = self._ensure_mm_structure(task)
            if self._stop.is_set():
                update_calculation(
                    self.root, task["ref_id"], task["molecule_id"],
                    {
                        "calc_status": "stopped", "calc_stage": "MM优化",
                        "calc_message": "用户停止了计算", "calc_finished_at": utc_now(),
                    },
                )
                raise MMPreparationError("用户停止了计算")
            prepared = self._prepare_task_inputs(task, settings, include_nmr=False)
            # Always regenerate the runtime input so a changed management-panel
            # resource setting is captured in the next task run.
            warning = prepared.warning
            job_records = [item.record("pending") for item in prepared.nmr_inputs]
            primary_nmr = prepared.nmr_inputs[0]
            update_calculation(
                self.root, task["ref_id"], task["molecule_id"],
                {
                    "calc_status": "running", "calc_stage": "结构优化",
                    "calc_message": warning, "opt_gjf_path": str(prepared.opt_gjf),
                    "nmr_gjf_path": None, "opt_log_path": str(prepared.opt_log),
                    "nmr_log_path": str(primary_nmr.nmr_log),
                    "nmr_jobs_json": _nmr_jobs_json(job_records),
                    "calc_started_at": utc_now(),
                    "calc_finished_at": None, "calc_nproc_shared": settings["nproc_shared"],
                    "calc_memory_gb": settings["memory_gb"], "basis": settings["opt_basis"],
                    "nmr_basis": settings["nmr_basis"],
                },
            )
            self._set_state(ref_id=task["ref_id"], molecule_id=task["molecule_id"], stage="结构优化")
            ok, message = self._run_stage(executable, prepared.opt_gjf, prepared.opt_log, task, "结构优化")
            if not ok:
                update_calculation(
                    self.root, task["ref_id"], task["molecule_id"],
                    {"calc_status": "stopped" if self._stop.is_set() else "failed", "calc_stage": "结构优化", "calc_message": message, "calc_finished_at": utc_now()},
                )
                return False
            for job_index, nmr_input in enumerate(prepared.nmr_inputs):
                nmr_task = {
                    **prepared.effective_task,
                    "solvent": nmr_input.solvent,
                    "nmr_label": nmr_input.label,
                }
                nmr_text, nmr_warning = build_nmr_gjf(
                    nmr_task, settings, prepared.opt_chk.name, nmr_input.nmr_chk.name
                )
                nmr_input.nmr_gjf.write_text(nmr_text, encoding="utf-8", newline="\n")
                stage = f"NMR 计算 · {nmr_input.label}"
                job_records[job_index] = nmr_input.record("running", nmr_warning or "")
                update_calculation(
                    self.root, task["ref_id"], task["molecule_id"],
                    {
                        "calc_stage": stage,
                        "calc_message": warning,
                        "nmr_gjf_path": str(nmr_input.nmr_gjf),
                        "nmr_log_path": str(nmr_input.nmr_log),
                        "nmr_jobs_json": _nmr_jobs_json(job_records),
                    },
                )
                self._set_state(
                    stage=stage,
                    message=f"正在运行 {nmr_input.label}（{nmr_input.solvent or '无溶剂'}）NMR",
                )
                ok, message = self._run_stage(
                    executable, nmr_input.nmr_gjf, nmr_input.nmr_log, task, stage
                )
                job_records[job_index] = nmr_input.record(
                    "completed" if ok else ("stopped" if self._stop.is_set() else "failed"),
                    nmr_warning or ("" if ok else message),
                )
                update_calculation(
                    self.root, task["ref_id"], task["molecule_id"],
                    {"nmr_jobs_json": _nmr_jobs_json(job_records)},
                )
                if not ok:
                    update_calculation(
                        self.root, task["ref_id"], task["molecule_id"],
                        {
                            "calc_status": "stopped" if self._stop.is_set() else "failed",
                            "calc_stage": stage,
                            "calc_message": message,
                            "calc_finished_at": utc_now(),
                        },
                    )
                    return False
            update_calculation(
                self.root, task["ref_id"], task["molecule_id"],
                {
                    "calc_status": "completed", "calc_stage": "完成",
                    "calc_message": warning, "calc_finished_at": utc_now(),
                    "nmr_gjf_path": str(primary_nmr.nmr_gjf),
                    "nmr_log_path": str(primary_nmr.nmr_log),
                    "nmr_jobs_json": _nmr_jobs_json(job_records),
                },
            )
            return True
        except MMPreparationError:
            return False
        except (OSError, GjfError, CalculationUnavailable) as exc:
            update_calculation(
                self.root, task["ref_id"], task["molecule_id"],
                {"calc_status": "failed", "calc_stage": "准备", "calc_message": str(exc), "calc_finished_at": utc_now()},
            )
            return False

    def _run_opt_only(
        self, task: dict[str, Any], index: int, total: int, force: bool
    ) -> bool:
        settings = get_compute_settings(self.root)
        executable = _resolve_executable(settings["gaussian_executable"])
        try:
            task = self._ensure_mm_structure(task)
            if self._stop.is_set():
                update_calculation(
                    self.root, task["ref_id"], task["molecule_id"],
                    {
                        "calc_status": "stopped", "calc_stage": "MM优化",
                        "calc_message": "用户停止了计算", "calc_finished_at": utc_now(),
                    },
                )
                raise MMPreparationError("用户停止了计算")
            prepared = self._prepare_task_inputs(task, settings, include_nmr=False)
            update_calculation(
                self.root, task["ref_id"], task["molecule_id"],
                {
                    "calc_status": "running", "calc_stage": "结构优化",
                    "calc_message": prepared.warning,
                    "opt_gjf_path": str(prepared.opt_gjf),
                    "opt_log_path": str(prepared.opt_log),
                    "calc_started_at": utc_now(), "calc_finished_at": None,
                    "calc_nproc_shared": settings["nproc_shared"],
                    "calc_memory_gb": settings["memory_gb"], "basis": settings["opt_basis"],
                    "nmr_basis": settings["nmr_basis"],
                },
            )
            self._set_state(
                ref_id=task["ref_id"], molecule_id=task["molecule_id"], stage="结构优化"
            )
            ok, message = self._run_stage(
                executable, prepared.opt_gjf, prepared.opt_log, task, "结构优化"
            )
            update_calculation(
                self.root, task["ref_id"], task["molecule_id"],
                {
                    "calc_status": "opt_completed" if ok else (
                        "stopped" if self._stop.is_set() else "failed"
                    ),
                    "calc_stage": "结构优化完成" if ok else "结构优化",
                    "calc_message": prepared.warning if ok else message,
                    "calc_finished_at": utc_now(),
                },
            )
            return ok
        except MMPreparationError:
            return False
        except (OSError, GjfError, CalculationUnavailable) as exc:
            update_calculation(
                self.root, task["ref_id"], task["molecule_id"],
                {
                    "calc_status": "failed", "calc_stage": "结构优化准备",
                    "calc_message": str(exc), "calc_finished_at": utc_now(),
                },
            )
            return False

    def _run_nmr_only(
        self, task: dict[str, Any], index: int, total: int, force: bool
    ) -> bool:
        settings = get_compute_settings(self.root)
        executable = _resolve_executable(settings["gaussian_executable"])
        try:
            prepared = self._prepare_task_inputs(task, settings, include_nmr=False)
            if not prepared.opt_chk.is_file():
                raise GjfError("找不到结构优化 CHK，请先执行结构优化")
            job_records = [item.record("pending") for item in prepared.nmr_inputs]
            primary_nmr = prepared.nmr_inputs[0]
            update_calculation(
                self.root, task["ref_id"], task["molecule_id"],
                {
                    "calc_status": "running", "calc_stage": "NMR 准备",
                    "calc_message": prepared.warning,
                    "nmr_gjf_path": str(primary_nmr.nmr_gjf),
                    "nmr_log_path": str(primary_nmr.nmr_log),
                    "nmr_jobs_json": _nmr_jobs_json(job_records),
                    "calc_started_at": utc_now(), "calc_finished_at": None,
                    "calc_nproc_shared": settings["nproc_shared"],
                    "calc_memory_gb": settings["memory_gb"],
                },
            )
            for job_index, nmr_input in enumerate(prepared.nmr_inputs):
                nmr_task = {
                    **prepared.effective_task,
                    "solvent": nmr_input.solvent,
                    "nmr_label": nmr_input.label,
                }
                nmr_text, nmr_warning = build_nmr_gjf(
                    nmr_task, settings, prepared.opt_chk.name, nmr_input.nmr_chk.name
                )
                nmr_input.nmr_gjf.write_text(nmr_text, encoding="utf-8", newline="\n")
                stage = f"NMR 计算 · {nmr_input.label}"
                job_records[job_index] = nmr_input.record("running", nmr_warning or "")
                update_calculation(
                    self.root, task["ref_id"], task["molecule_id"],
                    {
                        "calc_stage": stage,
                        "nmr_gjf_path": str(nmr_input.nmr_gjf),
                        "nmr_log_path": str(nmr_input.nmr_log),
                        "nmr_jobs_json": _nmr_jobs_json(job_records),
                    },
                )
                self._set_state(
                    ref_id=task["ref_id"], molecule_id=task["molecule_id"],
                    stage=stage,
                )
                ok, message = self._run_stage(
                    executable, nmr_input.nmr_gjf, nmr_input.nmr_log, task, stage
                )
                job_records[job_index] = nmr_input.record(
                    "completed" if ok else (
                        "stopped" if self._stop.is_set() else "failed"
                    ),
                    nmr_warning or ("" if ok else message),
                )
                update_calculation(
                    self.root, task["ref_id"], task["molecule_id"],
                    {"nmr_jobs_json": _nmr_jobs_json(job_records)},
                )
                if not ok:
                    update_calculation(
                        self.root, task["ref_id"], task["molecule_id"],
                        {
                            "calc_status": "stopped" if self._stop.is_set() else "failed",
                            "calc_stage": stage, "calc_message": message,
                            "calc_finished_at": utc_now(),
                        },
                    )
                    return False
            update_calculation(
                self.root, task["ref_id"], task["molecule_id"],
                {
                    "calc_status": "completed", "calc_stage": "完成",
                    "calc_message": prepared.warning, "calc_finished_at": utc_now(),
                    "nmr_gjf_path": str(primary_nmr.nmr_gjf),
                    "nmr_log_path": str(primary_nmr.nmr_log),
                    "nmr_jobs_json": _nmr_jobs_json(job_records),
                },
            )
            return True
        except (OSError, GjfError, CalculationUnavailable) as exc:
            update_calculation(
                self.root, task["ref_id"], task["molecule_id"],
                {
                    "calc_status": "failed", "calc_stage": "NMR 准备",
                    "calc_message": str(exc), "calc_finished_at": utc_now(),
                },
            )
            return False

    def _run(self, tasks: list[dict[str, Any]], force: bool, mode: str = "full") -> None:
        started = utc_now()
        self._set_state(status="running", started_at=started, current=0, message="开始处理计算队列")
        completed = failed = 0
        for index, task in enumerate(tasks, start=1):
            if self._stop.is_set():
                break
            self._set_state(current=index, ref_id=task["ref_id"], molecule_id=task["molecule_id"])
            runner = {
                "full": self._run_one,
                "opt": self._run_opt_only,
                "nmr": self._run_nmr_only,
            }[mode]
            if runner(task, index, len(tasks), force):
                completed += 1
            else:
                failed += 1
        status = "stopped" if self._stop.is_set() else ("failed" if failed else "completed")
        self._set_state(
            status=status,
            stage="",
            message=f"完成 {completed}，失败 {failed}，共 {len(tasks)} 个任务",
            finished_at=utc_now(),
        )
