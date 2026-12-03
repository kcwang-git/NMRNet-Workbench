from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import NamedTemporaryFile

from .xlsx_reader import MoleculeRecord, read_molecule_records
from .chemistry import mol_from_smiles


SAFE_NAME = re.compile(r"^[^/\\\x00]+$")


@dataclass
class ImportItem:
    molecule_id: str
    source_row: int
    folder: str
    mol_file: str | None
    status: str
    solvent: str | None = None
    proton_solvent: str | None = None
    carbon_solvent: str | None = None
    message: str = ""


@dataclass
class ImportResult:
    source_file: str
    reference_id: str
    reference_folder: str
    total: int
    created: int
    skipped: int
    failed: int
    dry_run: bool
    items: list[ImportItem]

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["imported_at"] = datetime.now(timezone.utc).isoformat()
        return payload


def _safe_name(value: str, label: str) -> str:
    value = value.strip()
    if not value or value in {".", ".."} or not SAFE_NAME.fullmatch(value):
        raise ValueError(f"Invalid {label}: {value!r}")
    return value


def _looks_like_mol(block: str) -> bool:
    return ("V2000" in block or "V3000" in block) and "M  END" in block


def _mol_from_smiles(smiles: str) -> tuple[str | None, str]:
    executable = shutil.which("obabel")
    if executable is None:
        mol_block = mol_from_smiles(smiles)
        if mol_block:
            return mol_block, "converted from SMILES with RDKit"
        return None, "MOL 为空，无法从 SMILES 生成有效结构"
    completed = subprocess.run(
        [executable, f"-:{smiles}", "-omol"],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0 or not _looks_like_mol(completed.stdout):
        detail = completed.stderr.strip() or "Open Babel did not return a valid MOL block"
        return None, detail
    return completed.stdout, "converted from SMILES with Open Babel"


def _record_mol(record: MoleculeRecord) -> tuple[str | None, str]:
    if record.mol_block:
        if not _looks_like_mol(record.mol_block):
            return None, "MOL cell does not contain a valid V2000/V3000 block"
        return record.mol_block, "extracted from MOL cell"
    if record.smiles:
        return _mol_from_smiles(record.smiles)
    return None, "both MOL and SMILES cells are empty"


def import_workbook(
    workbook_path: str | Path,
    data_root: str | Path,
    *,
    reference_id: str | None = None,
    force: bool = False,
    dry_run: bool = False,
    molecule_ids: set[str] | None = None,
    only_changed: bool = False,
) -> ImportResult:
    source = Path(workbook_path).resolve()
    ref_id = _safe_name(reference_id or source.stem, "reference ID")
    root = Path(data_root).resolve()
    reference_folder = root / ref_id
    records = read_molecule_records(source)

    items: list[ImportItem] = []
    created = skipped = failed = 0
    if not dry_run and molecule_ids is None:
        reference_folder.mkdir(parents=True, exist_ok=True)
        destination_workbook = reference_folder / source.name
        if source != destination_workbook:
            if destination_workbook.exists() and not force:
                pass
            else:
                shutil.copy2(source, destination_workbook)

    for record in records:
        if molecule_ids is not None and record.molecule_id not in molecule_ids:
            continue
        molecule_id = _safe_name(record.molecule_id, "molecule ID")
        molecule_folder = reference_folder / molecule_id
        mol_path = molecule_folder / f"{molecule_id}.mol"
        if (only_changed or molecule_ids is not None) and mol_path.resolve() != mol_path:
            raise ValueError(f"{molecule_id} 的 MOL 文件路径无效")
        mol_block, message = _record_mol(record)

        if mol_block is None:
            failed += 1
            items.append(
                ImportItem(
                    molecule_id=molecule_id,
                    source_row=record.source_row,
                    folder=str(molecule_folder),
                    mol_file=None,
                    status="failed",
                    solvent=record.solvent,
                    proton_solvent=record.proton_solvent,
                    carbon_solvent=record.carbon_solvent,
                    message=message,
                )
            )
            continue

        mol_text = mol_block.rstrip().replace("\r\n", "\n").replace("\r", "\n") + "\n"
        unchanged = only_changed and mol_path.is_file() and mol_path.read_text(encoding="utf-8-sig").rstrip() == mol_text.rstrip()
        if unchanged or (mol_path.exists() and not force):
            skipped += 1
            items.append(
                ImportItem(
                    molecule_id=molecule_id,
                    source_row=record.source_row,
                    folder=str(molecule_folder),
                    mol_file=str(mol_path),
                    status="skipped",
                    solvent=record.solvent,
                    proton_solvent=record.proton_solvent,
                    carbon_solvent=record.carbon_solvent,
                    message=message if unchanged else "MOL file already exists; use --force to replace it",
                )
            )
            continue

        created += 1
        status = "planned" if dry_run else "created"
        if not dry_run:
            molecule_folder.mkdir(parents=True, exist_ok=True)
            if only_changed:
                with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=molecule_folder,
                                        suffix=".tmp", delete=False) as stream:
                    temporary = Path(stream.name)
                    try:
                        stream.write(mol_text)
                        stream.close()
                        temporary.replace(mol_path)
                    finally:
                        temporary.unlink(missing_ok=True)
            else:
                mol_path.write_text(mol_text, encoding="utf-8", newline="\n")
        items.append(
            ImportItem(
                molecule_id=molecule_id,
                source_row=record.source_row,
                folder=str(molecule_folder),
                mol_file=str(mol_path),
                status=status,
                solvent=record.solvent,
                proton_solvent=record.proton_solvent,
                carbon_solvent=record.carbon_solvent,
                message=message,
            )
        )

    result = ImportResult(
        source_file=str(source),
        reference_id=ref_id,
        reference_folder=str(reference_folder),
        total=len(records),
        created=created,
        skipped=skipped,
        failed=failed,
        dry_run=dry_run,
        items=items,
    )
    return result

