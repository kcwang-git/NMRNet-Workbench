from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path

from .chemistry import validate_structures
from .identifiers import is_reference_id, reference_sort_key
from .importer import import_workbook
from .storage import (
    connect,
    get_compute_settings,
    get_literature,
    list_literature,
    list_tasks,
    mark_solvent_checked,
    remove_missing_literature,
    replace_literature,
    tasks_have_missing_files,
    update_task_solvent,
    update_task_nmr_solvents,
    utc_now,
)
from .xlsx_reader import WorkbookReadError, read_molecule_records


WORKBOOK_SUFFIXES = {".xlsx", ".xls", ".xlsm"}


@dataclass
class ScanSummary:
    data_root: str
    found: int
    imported: int
    unchanged: int
    failed: int
    removed: list[str]
    messages: list[str]

    def to_dict(self) -> dict:
        payload = asdict(self)
        data_root = payload.pop("data_root")
        payload["literature"] = list_literature(data_root)
        payload["tasks"] = list_tasks(data_root)
        return payload


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _discover(data_root: Path) -> dict[str, tuple[Path, Path | None]]:
    discovered: dict[str, tuple[Path, Path | None]] = {}
    if not data_root.is_dir():
        return discovered
    folders = [
        path
        for path in data_root.iterdir()
        if path.is_dir() and is_reference_id(path.name)
    ]
    for folder in sorted(folders, key=lambda path: reference_sort_key(path.name)):
        candidates = [
            path
            for path in folder.iterdir()
            if path.is_file() and path.suffix.lower() in WORKBOOK_SUFFIXES
        ]
        exact = [path for path in candidates if path.stem == folder.name]
        ranked = sorted(exact or candidates, key=lambda path: (path.suffix.lower() != ".xlsx", path.name))
        discovered[folder.name] = (folder, ranked[0] if ranked else None)
    return discovered


def _sync_existing_mol2_files(connection) -> int:
    """Reconcile MM conversion state with files already present on disk.

    A workbook re-import replaces task metadata.  The MOL2 files themselves are
    deliberately kept, so restore their MM-complete state in the same import
    operation instead of making the task list look unprocessed.
    """

    rows = connection.execute(
        "SELECT ref_id, molecule_id, mol_path, mol2_path, mm_status FROM tasks "
        "WHERE mol_path IS NOT NULL"
    ).fetchall()
    updated = 0
    for row in rows:
        mol_path = Path(row["mol_path"])
        mol2_path = mol_path.with_suffix(".mol2")
        if mol2_path.is_file():
            expected = str(mol2_path)
            if row["mol2_path"] != expected or row["mm_status"] != "completed":
                connection.execute(
                    """
                    UPDATE tasks
                    SET mol2_path = ?, mm_status = 'completed',
                        mm_message = '已发现现有 MOL2 文件', mm_updated_at = ?
                    WHERE ref_id = ? AND molecule_id = ?
                    """,
                    (expected, utc_now(), row["ref_id"], row["molecule_id"]),
                )
                updated += 1
        elif row["mol2_path"] or row["mm_status"] == "completed":
            connection.execute(
                """
                UPDATE tasks
                SET mol2_path = NULL, mm_status = '', mm_message = '', mm_updated_at = ?
                WHERE ref_id = ? AND molecule_id = ?
                """,
                (utc_now(), row["ref_id"], row["molecule_id"]),
            )
            updated += 1
    return updated


def extract_selected_mol(root: Path, refs: list[tuple[str, str]]) -> dict:
    if not refs:
        raise ValueError("请先选择需要提取 MOL 的任务")
    selected: dict[str, set[str]] = {}
    known = {(task["ref_id"], task["molecule_id"]) for task in list_tasks(root)}
    for ref_id, molecule_id in refs:
        if (ref_id, molecule_id) not in known:
            raise ValueError(f"找不到任务 {ref_id} / {molecule_id}")
        selected.setdefault(ref_id, set()).add(molecule_id)

    counts = {"created": 0, "skipped": 0, "failed": 0}
    issues = []
    with connect(root) as connection:
        for ref_id, molecule_ids in selected.items():
            literature = get_literature(connection, ref_id)
            workbook_path = (literature or {}).get("workbook_path")
            if not workbook_path:
                raise ValueError(f"找不到文献 {ref_id} 的工作簿")
            workbook = Path(workbook_path).resolve()
            if not workbook.is_relative_to(root / ref_id) or not workbook.is_file():
                raise ValueError(f"找不到文献 {ref_id} 的工作簿")
            result = import_workbook(workbook, root, reference_id=ref_id, molecule_ids=molecule_ids)
            for name in counts:
                counts[name] += getattr(result, name)
            missing = molecule_ids - {item.molecule_id for item in result.items}
            counts["failed"] += len(missing)
            issues.extend(f"{molecule_id}：当前工作簿中找不到此编号" for molecule_id in sorted(missing))
            issues.extend(f"{item.molecule_id}：{item.message}" for item in result.items if item.status == "failed")
            extracted = [item for item in result.items if item.mol_file]
            smiles = dict(connection.execute("SELECT molecule_id, smiles FROM tasks WHERE ref_id=?", (ref_id,)))
            structures = [(Path(item.mol_file).read_text(encoding="utf-8-sig"), smiles[item.molecule_id])
                          for item in extracted]
            for item, validation in zip(extracted, validate_structures(structures)):
                connection.execute(
                    "UPDATE tasks SET mol_path=?, import_status=?, validation_status=?, issue=?, updated_at=? "
                    "WHERE ref_id=? AND molecule_id=?",
                    (item.mol_file, item.status, validation.status, validation.message, utc_now(), ref_id, item.molecule_id),
                )
    return {**counts, "issues": issues}


def _backfill_structure_validation(connection, root: Path) -> None:
    rows = connection.execute(
        "SELECT ref_id, molecule_id, mol_path, smiles FROM tasks "
        "WHERE validation_status='unverified' AND issue LIKE '%未安装 RDKit%' AND mol_path IS NOT NULL"
    ).fetchall()
    items = []
    structures = []
    for row in rows:
        path = Path(row["mol_path"])
        try:
            if not path.resolve().is_relative_to(root):
                continue
            block = path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError):
            continue
        items.append(row)
        structures.append((block, row["smiles"]))
    for row, validation in zip(items, validate_structures(structures)):
        if validation.status == "unverified":
            continue
        connection.execute("UPDATE tasks SET validation_status=?, issue=? WHERE ref_id=? AND molecule_id=?",
                           (validation.status, validation.message, row["ref_id"], row["molecule_id"]))


def scan_data_root(data_root: str | Path) -> ScanSummary:
    root = Path(data_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    discovered = _discover(root)
    default_basis = get_compute_settings(root)["opt_basis"]
    imported = unchanged = failed = 0
    messages: list[str] = []

    with connect(root) as connection:
        removed = remove_missing_literature(connection, set(discovered))
        for ref_id, (folder, workbook) in discovered.items():
            now = utc_now()
            previous = get_literature(connection, ref_id)
            if workbook is None:
                failed += 1
                message = f"文献 {ref_id}：文件夹中没有 Excel 文件"
                messages.append(message)
                replace_literature(
                    connection,
                    {
                        "ref_id": ref_id,
                        "folder_path": str(folder),
                        "workbook_path": None,
                        "workbook_name": None,
                        "workbook_sha256": None,
                        "status": "error",
                        "message": message,
                        "molecule_count": previous["molecule_count"] if previous else 0,
                        "updated_at": now,
                    },
                    None,
                )
                continue

            workbook_hash = _sha256(workbook)
            changed = previous is None or previous["workbook_sha256"] != workbook_hash
            missing_files = previous is not None and tasks_have_missing_files(connection, ref_id)
            # 旧数据库升级后只回填一次；literature.solvent_checked 记录是否已处理过。
            missing_solvent = previous is not None and not previous.get("solvent_checked", 0)
            missing_nmr_solvents = previous is not None and not previous.get("nmr_solvents_checked", 0)
            if not changed and not missing_files and not missing_solvent and not missing_nmr_solvents:
                unchanged += 1
                continue

            try:
                records = read_molecule_records(workbook)
                if not changed and not missing_files:
                    # 只有溶剂元数据缺失时原地补全，保留 MOL/MOL2 和 MM 状态。
                    if not any(record.solvent for record in records):
                        mark_solvent_checked(connection, ref_id)
                        unchanged += 1
                        continue
                    updated = 0
                    for record in records:
                        updated += update_task_nmr_solvents(
                            connection, ref_id, record.molecule_id, record.solvent,
                            record.proton_solvent, record.carbon_solvent,
                        )
                    mark_solvent_checked(connection, ref_id)
                    unchanged += 1
                    if updated:
                        messages.append(f"文献 {ref_id}：已补全溶剂信息")
                    continue
                previous_tasks = {
                    row["molecule_id"]: dict(row)
                    for row in connection.execute("SELECT * FROM tasks WHERE ref_id = ?", (ref_id,))
                }
                result = import_workbook(
                    workbook,
                    root,
                    reference_id=ref_id,
                    force=changed,
                    only_changed=True,
                )
                result_by_id = {item.molecule_id: item for item in result.items}
                structures = [
                    (Path(item.mol_file).read_text(encoding="utf-8-sig") if item.mol_file else record.mol_block,
                     record.smiles)
                    for record in records
                    for item in [result_by_id[record.molecule_id]]
                ]
                tasks: list[dict] = []
                review_count = 0
                for record, validation in zip(records, validate_structures(structures)):
                    item = result_by_id[record.molecule_id]
                    if validation.status == "needs_review":
                        review_count += 1
                    issue_parts = [part for part in (item.message, validation.message) if part]
                    mol2_path = (
                        str(Path(item.mol_file).with_suffix(".mol2"))
                        if item.mol_file and Path(item.mol_file).with_suffix(".mol2").is_file()
                        else None
                    )
                    task = {
                        "ref_id": ref_id,
                        "molecule_id": record.molecule_id,
                        "source_row": record.source_row,
                        "basis": default_basis,
                        "smiles": record.smiles,
                        "solvent": record.solvent,
                        "proton_solvent": record.proton_solvent,
                        "carbon_solvent": record.carbon_solvent,
                        "mol_path": item.mol_file,
                        "import_status": item.status,
                        "validation_status": validation.status,
                        "issue": "；".join(issue_parts),
                        "updated_at": now,
                        "mol2_path": mol2_path,
                        "mm_status": "completed" if mol2_path else "",
                        "mm_message": "已发现现有 MOL2 文件" if mol2_path else "",
                        "mm_updated_at": now if mol2_path else None,
                    }
                    existing = previous_tasks.get(record.molecule_id)
                    if existing and item.status in {"skipped", "failed"} and item.mol_file == existing["mol_path"]:
                        metadata = {key: task[key] for key in (
                            "source_row", "smiles", "solvent", "proton_solvent", "carbon_solvent", "validation_status",
                        )}
                        if item.status == "failed" or metadata["smiles"] != existing["smiles"] or validation.status != existing["validation_status"]:
                            metadata["issue"] = task["issue"]
                        task = {**existing, **metadata}
                        if task != existing:
                            task["updated_at"] = now
                    tasks.append(task)
                status = "needs_review" if review_count else ("error" if result.failed else "ready")
                message = (
                    f"读取 {len(records)} 个分子，{review_count} 个结构需要人工核对"
                    if review_count
                    else f"读取 {len(records)} 个分子"
                )
                replace_literature(
                    connection,
                    {
                        "ref_id": ref_id,
                        "folder_path": str(folder),
                        "workbook_path": str(workbook),
                        "workbook_name": workbook.name,
                        "workbook_sha256": workbook_hash,
                        "status": status,
                        "message": message,
                        "molecule_count": len(tasks),
                        "updated_at": now,
                        "solvent_checked": 1,
                        "nmr_solvents_checked": 1,
                    },
                    tasks,
                )
                imported += 1
                messages.append(f"文献 {ref_id}：{message}")
            except (WorkbookReadError, OSError, ValueError) as exc:
                failed += 1
                message = f"文献 {ref_id}：{exc}"
                messages.append(message)
                replace_literature(
                    connection,
                    {
                        "ref_id": ref_id,
                        "folder_path": str(folder),
                        "workbook_path": str(workbook),
                        "workbook_name": workbook.name,
                        "workbook_sha256": None,
                        "status": "error",
                        "message": str(exc),
                        "molecule_count": previous["molecule_count"] if previous else 0,
                        "updated_at": now,
                    },
                    None,
                )
        _backfill_structure_validation(connection, root)
        mol2_synced = _sync_existing_mol2_files(connection)
        if mol2_synced:
            messages.append(f"已同步 {mol2_synced} 个已有 MOL2 文件")

    summary = ScanSummary(
        data_root=str(root),
        found=len(discovered),
        imported=imported,
        unchanged=unchanged,
        failed=failed,
        removed=removed,
        messages=messages,
    )
    return summary
