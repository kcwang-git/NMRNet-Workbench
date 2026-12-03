from __future__ import annotations

from dataclasses import asdict, dataclass
import os
from pathlib import Path
import shlex
import shutil
import subprocess
from typing import Callable

from .storage import list_tasks, update_mm_status


class MoeUnavailable(RuntimeError):
    pass


@dataclass
class MMItemResult:
    ref_id: str
    molecule_id: str
    status: str
    mol2_path: str | None
    message: str = ""


@dataclass
class MMBatchResult:
    total: int
    completed: int
    skipped: int
    failed: int
    items: list[MMItemResult]

    def to_dict(self) -> dict:
        return asdict(self)


def find_moe_executable() -> Path:
    configured = os.environ.get("NMR_MOE_EXECUTABLE", "").strip()
    candidates: list[str | Path] = []
    if configured:
        candidates.append(configured)
    discovered = shutil.which("moebatch")
    if discovered:
        candidates.append(discovered)
    moe_root = os.environ.get("MOE", "").strip()
    if moe_root:
        candidates.append(Path(moe_root) / "bin" / "moebatch")
    # 常见的个人/系统安装位置，便于未设置环境变量时直接使用。
    home = Path.home()
    candidates.extend(sorted(home.glob("moe*/bin/moebatch"), reverse=True))
    candidates.extend(sorted(Path("/opt").glob("moe*/bin/moebatch"), reverse=True))

    seen: set[Path] = set()
    for candidate in candidates:
        path = Path(candidate).expanduser()
        if path in seen:
            continue
        seen.add(path)
        if path.is_file() and os.access(path, os.X_OK):
            return path.resolve()
    raise MoeUnavailable(
        "未找到 MOE/batch。请设置 NMR_MOE_EXECUTABLE=/实际路径/moebatch，并确认 MOE 许可证可用。"
    )


def _forcefield_path() -> Path | None:
    """返回显式配置的力场文件；未配置时沿用 MOE 批处理默认 Potential。"""
    configured = os.environ.get("NMR_MOE_FORCEFIELD", "").strip()
    if not configured:
        return None
    path = Path(configured).expanduser()
    if not path.is_file():
        raise ValueError(f"MOE 力场文件不存在：{path}")
    return path.resolve()


def validate_moe_configuration() -> Path:
    executable = find_moe_executable()
    _forcefield_path()
    return executable


def _svl_quote(path: Path) -> str:
    text = str(path)
    if "'" in text or "\n" in text or "\r" in text:
        raise ValueError(f"MOE 输入路径包含不支持的字符：{text}")
    return text


def build_moe_command(input_mol: Path, output_mol2: Path) -> list[str]:
    executable = find_moe_executable()
    forcefield = _forcefield_path()
    template = os.environ.get("NMR_MOE_COMMAND_TEMPLATE", "").strip()
    values = {
        "executable": str(executable),
        "input": str(input_mol),
        "output": str(output_mol2),
        "forcefield": str(forcefield) if forcefield else "",
    }
    if template:
        return shlex.split(template.format(**values))

    # Reproduce the GUI small-molecule workflow behind the "Minimize" button:
    # read the 2D MOL, generate 3D coordinates with explicit hydrogens
    # (conf_Embed3D, the same routine MOE uses for DB/3D import), then run
    # potential energy minimization with the current/default forcefield.
    # MOE 2024's default potential is Amber:EHT; set NMR_MOE_FORCEFIELD to
    # override it. `MM []` alone would keep the flat 2D coordinates and the
    # implicit hydrogens, which is not a usable 3D structure.
    expression = (
        f"ReadMDLMOL '{_svl_quote(input_mol)}'; "
        + (f"pot_Load '{_svl_quote(forcefield)}'; " if forcefield else "")
        + "conf_Embed3D Atoms[]; "
        + "MM [pot_finalize:1]; "
        + f"WriteTriposMOL2 '{_svl_quote(output_mol2)}'; "
        + "Close [];"
    )
    return [str(executable), "-exit", "-exec", expression]


def convert_one(input_mol: Path, output_mol2: Path, *, timeout: int = 1800) -> str:
    command = build_moe_command(input_mol.resolve(), output_mol2.resolve())
    output_mol2.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_mol2.with_name(f".{output_mol2.stem}.tmp.mol2")
    temporary.unlink(missing_ok=True)
    command = [str(temporary) if part == str(output_mol2.resolve()) else part for part in command]
    # The default SVL expression embeds the path, so rebuild it for the temporary output.
    if not os.environ.get("NMR_MOE_COMMAND_TEMPLATE", "").strip():
        command = build_moe_command(input_mol.resolve(), temporary.resolve())
    try:
        completed = subprocess.run(
            command,
            cwd=str(input_mol.parent),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "MOE/batch 执行失败").strip()
            raise RuntimeError(detail[-2000:])
        if not temporary.is_file() or temporary.stat().st_size == 0:
            raise RuntimeError("MOE/batch 未生成 MOL2 文件")
        header = temporary.read_text(encoding="utf-8", errors="ignore")[:4096]
        if "@<TRIPOS>MOLECULE" not in header:
            raise RuntimeError("MOE 输出不是有效的 Tripos MOL2 文件")
        temporary.replace(output_mol2)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return (completed.stdout or "").strip()[-2000:]


def run_mm_batch(
    data_root: str | Path,
    *,
    force: bool = False,
    task_refs: list[tuple[str, str]] | None = None,
    progress: Callable[[int, int, str], None] | None = None,
) -> MMBatchResult:
    root = Path(data_root).resolve()
    # Fail before changing task states when MOE is not installed/configured.
    validate_moe_configuration()
    selected = set(task_refs or [])
    tasks = [
        task for task in list_tasks(root)
        if task.get("mol_path")
        and (not selected or (str(task["ref_id"]), str(task["molecule_id"])) in selected)
    ]
    results: list[MMItemResult] = []
    completed_count = skipped = failed = 0
    total = len(tasks)

    for index, task in enumerate(tasks, start=1):
        ref_id = str(task["ref_id"])
        molecule_id = str(task["molecule_id"])
        input_mol = Path(str(task["mol_path"]))
        output_mol2 = input_mol.with_suffix(".mol2")
        if progress:
            progress(index, total, molecule_id)
        if output_mol2.is_file() and not force:
            skipped += 1
            update_mm_status(root, ref_id, molecule_id, "completed", str(output_mol2), "已存在，跳过")
            results.append(MMItemResult(ref_id, molecule_id, "skipped", str(output_mol2), "已存在"))
            continue

        update_mm_status(root, ref_id, molecule_id, "running", None, "MOE Minimize 运行中")
        try:
            convert_one(input_mol, output_mol2)
        except (OSError, RuntimeError, subprocess.TimeoutExpired, ValueError) as exc:
            failed += 1
            message = str(exc) or type(exc).__name__
            update_mm_status(root, ref_id, molecule_id, "failed", None, message)
            results.append(MMItemResult(ref_id, molecule_id, "failed", None, message))
            continue

        completed_count += 1
        update_mm_status(root, ref_id, molecule_id, "completed", str(output_mol2), "MOE Minimize 完成")
        results.append(MMItemResult(ref_id, molecule_id, "completed", str(output_mol2)))

    return MMBatchResult(total, completed_count, skipped, failed, results)
