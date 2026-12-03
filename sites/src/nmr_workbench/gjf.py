from __future__ import annotations

from pathlib import Path
import re
from typing import Any


class GjfError(ValueError):
    """Raised when a molecule cannot be converted to a Gaussian input."""


SOLVENT_TO_GAUSSIAN = {
    "DMSO-d6": "DMSO",
    "CDCl3": "Chloroform",
    "D2O": "Water",
    "CD3OD": "Methanol",
    "CD3CN": "Acetonitrile",
    "acetone-d6": "Acetone",
    "DMF-d7": "DMF",
    "THF-d8": "THF",
    "C6D6": "Benzene",
    "CD2Cl2": "Dichloromethane",
    "pyridine-d5": "Pyridine",
}


def _element(value: str) -> str:
    match = re.match(r"([A-Za-z]{1,2})", value.strip())
    if not match:
        raise GjfError(f"无法识别原子元素：{value!r}")
    raw = match.group(1)
    return raw[0].upper() + raw[1:].lower()


def _float(value: str, label: str) -> float:
    try:
        return float(value)
    except ValueError as exc:
        raise GjfError(f"无法读取{label}坐标：{value!r}") from exc


def _format_coordinate(value: float) -> str:
    return f"{value:.8f}"


def read_mol2_coordinates(text: str) -> list[tuple[str, float, float, float]]:
    lines = text.splitlines()
    try:
        start = next(index for index, line in enumerate(lines) if line.strip().upper() == "@<TRIPOS>ATOM")
    except StopIteration:
        return []
    atoms: list[tuple[str, float, float, float]] = []
    for line in lines[start + 1 :]:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("@<TRIPOS>"):
            break
        fields = stripped.split()
        if len(fields) < 6:
            continue
        atoms.append(
            (
                _element(fields[1]),
                _float(fields[2], "X"),
                _float(fields[3], "Y"),
                _float(fields[4], "Z"),
            )
        )
    return atoms


def read_mol_coordinates(text: str) -> list[tuple[str, float, float, float]]:
    lines = text.splitlines()
    if any("V3000" in line for line in lines):
        atoms: list[tuple[str, float, float, float]] = []
        for line in lines:
            match = re.search(
                r"M\s+V30\s+\d+\s+([A-Za-z]{1,2})\s+"
                r"([-+0-9.eEdD]+)\s+([-+0-9.eEdD]+)\s+([-+0-9.eEdD]+)",
                line,
            )
            if not match:
                continue
            atoms.append(
                (
                    _element(match.group(1)),
                    _float(match.group(2).replace("D", "E").replace("d", "e"), "X"),
                    _float(match.group(3).replace("D", "E").replace("d", "e"), "Y"),
                    _float(match.group(4).replace("D", "E").replace("d", "e"), "Z"),
                )
            )
        if atoms:
            return atoms

    counts_index = next((index for index, line in enumerate(lines) if "V2000" in line), None)
    if counts_index is None or counts_index + 1 >= len(lines):
        raise GjfError("MOL 文件不是有效的 V2000/V3000 结构")
    counts = lines[counts_index]
    try:
        atom_count = int(counts[:3].strip())
    except ValueError:
        try:
            atom_count = int(counts.split()[0])
        except (ValueError, IndexError) as exc:
            raise GjfError("无法读取 MOL 原子数量") from exc

    atoms = []
    for line in lines[counts_index + 1 : counts_index + 1 + atom_count]:
        if len(line) >= 34:
            x, y, z, symbol = line[:10].strip(), line[10:20].strip(), line[20:30].strip(), line[31:34]
            fields = (x, y, z, symbol.strip())
        else:
            fields = tuple(line.split()[:4])
        if len(fields) < 4:
            raise GjfError("MOL 原子行格式不完整")
        atoms.append(
            (
                _element(fields[3]),
                _float(fields[0], "X"),
                _float(fields[1], "Y"),
                _float(fields[2], "Z"),
            )
        )
    if not atoms:
        raise GjfError("MOL 文件没有原子坐标")
    return atoms


def read_structure_coordinates(mol_path: str | Path, mol2_path: str | Path | None = None) -> list[tuple[str, float, float, float]]:
    """Prefer MOE's MOL2 coordinates, falling back to the original MOL."""

    candidates = [Path(mol2_path)] if mol2_path else []
    candidates.append(Path(mol_path))
    errors: list[str] = []
    for candidate in candidates:
        if not candidate or not candidate.is_file():
            continue
        try:
            text = candidate.read_text(encoding="utf-8", errors="replace")
            atoms = read_mol2_coordinates(text) if candidate.suffix.lower() == ".mol2" else read_mol_coordinates(text)
            if atoms:
                return atoms
        except GjfError as exc:
            errors.append(f"{candidate.name}: {exc}")
    detail = "；".join(errors) or "找不到 MOL/MOL2 文件"
    raise GjfError(detail)


def _resource_lines(settings: dict[str, Any], chk_name: str, old_chk_name: str | None = None) -> list[str]:
    memory = float(settings["memory_gb"])
    memory_text = f"{int(memory)}GB" if memory.is_integer() else f"{memory:g}GB"
    lines = [f"%NProcShared={int(settings['nproc_shared'])}", f"%Mem={memory_text}"]
    if old_chk_name:
        lines.append(f"%OldChk={old_chk_name}")
    lines.append(f"%Chk={chk_name}")
    return lines


def _route(method: str, basis: str, action: str, solvent: str | None) -> str:
    route = f"#p {method}/{basis} {action}"
    if solvent:
        route += f" SCRF=(SMD,Solvent={solvent})"
    return route


def resolve_single_solvent(value: str | None) -> tuple[str | None, str | None]:
    """Return Gaussian's solvent token, or a warning when it is ambiguous."""

    text = str(value or "").strip()
    if not text:
        return None, "未提供溶剂，当前计算将不启用 SCRF 溶剂模型"
    names = [part.strip() for part in text.split(";") if part.strip()]
    if len(names) != 1:
        return None, f"检测到多个溶剂（{text}），当前计算将不启用 SCRF 溶剂模型"
    token = SOLVENT_TO_GAUSSIAN.get(names[0])
    if token is None:
        return None, f"未配置 Gaussian 溶剂名称：{names[0]}"
    return token, None


def _geometry_text(atoms: list[tuple[str, float, float, float]]) -> str:
    return "\n".join(
        f"{element:<2} {_format_coordinate(x):>14} {_format_coordinate(y):>14} {_format_coordinate(z):>14}"
        for element, x, y, z in atoms
    )


def build_opt_gjf(task: dict[str, Any], settings: dict[str, Any], atoms: list[tuple[str, float, float, float]], chk_name: str) -> tuple[str, str | None]:
    solvent, warning = resolve_single_solvent(task.get("solvent"))
    title = f"{task['ref_id']}/{task['molecule_id']} structure optimization"
    body = [
        *_resource_lines(settings, chk_name),
        "",
        _route(settings["opt_method"], settings["opt_basis"], "Opt", solvent),
        "",
        title,
        "",
        f"{int(settings['charge'])} {int(settings['multiplicity'])}",
        _geometry_text(atoms),
        "",
    ]
    # Gaussian's Z-matrix/Cartesian reader requires a blank record after the
    # final atom.  ``join`` with one trailing empty item only emits one newline,
    # so append another newline to terminate the geometry section correctly.
    return "\n".join(body) + "\n", warning


def build_nmr_gjf(task: dict[str, Any], settings: dict[str, Any], old_chk_name: str, chk_name: str) -> tuple[str, str | None]:
    solvent, warning = resolve_single_solvent(task.get("solvent"))
    body = [
        *_resource_lines(settings, chk_name, old_chk_name),
        "",
        _route(settings["nmr_method"], settings["nmr_basis"], "NMR Geom=AllCheck Guess=Read", solvent),
        "",
    ]
    # Geom=AllCheck reads the title, charge, multiplicity and geometry from the
    # old checkpoint.  No molecule/title section may follow the route section.
    return "\n".join(body) + "\n", warning
