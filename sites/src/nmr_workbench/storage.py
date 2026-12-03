from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Iterator

from .compute_config import (
    DEFAULT_COMPUTE_SETTINGS,
    clamp_settings_to_host,
    default_settings_with_host_resources,
    normalize_compute_settings,
    validate_host_resources,
)
from .identifiers import reference_sort_key


STATE_DIRECTORY = ".nmr-workbench"
DATABASE_NAME = "state.sqlite3"


def database_path(data_root: str | Path) -> Path:
    return Path(data_root).resolve() / STATE_DIRECTORY / DATABASE_NAME


@contextmanager
def connect(data_root: str | Path) -> Iterator[sqlite3.Connection]:
    path = database_path(data_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS literature (
            ref_id TEXT PRIMARY KEY,
            folder_path TEXT NOT NULL,
            workbook_path TEXT,
            workbook_name TEXT,
            workbook_sha256 TEXT,
            status TEXT NOT NULL,
            message TEXT NOT NULL DEFAULT '',
            molecule_count INTEGER NOT NULL DEFAULT 0,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS tasks (
            ref_id TEXT NOT NULL,
            molecule_id TEXT NOT NULL,
            source_row INTEGER NOT NULL,
            basis TEXT,
            smiles TEXT,
            mol_path TEXT,
            import_status TEXT NOT NULL,
            validation_status TEXT NOT NULL,
            issue TEXT NOT NULL DEFAULT '',
            updated_at TEXT NOT NULL,
            PRIMARY KEY (ref_id, molecule_id),
            FOREIGN KEY (ref_id) REFERENCES literature(ref_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS nmrnet_tasks (
            ref_id TEXT NOT NULL,
            molecule_id TEXT NOT NULL,
            status TEXT NOT NULL,
            stage TEXT NOT NULL,
            message TEXT NOT NULL,
            started_at TEXT,
            finished_at TEXT,
            log_path TEXT,
            PRIMARY KEY (ref_id, molecule_id)
        );

        CREATE TABLE IF NOT EXISTS nmrnet_result_metadata (
            ref_id TEXT NOT NULL,
            molecule_id TEXT NOT NULL,
            out_sha256 TEXT NOT NULL,
            metadata_json TEXT NOT NULL,
            PRIMARY KEY (ref_id, molecule_id, out_sha256)
        );

        CREATE TABLE IF NOT EXISTS compute_settings (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            gaussian_executable TEXT NOT NULL,
            nproc_shared INTEGER NOT NULL,
            memory_gb REAL NOT NULL,
            opt_method TEXT NOT NULL,
            opt_basis TEXT NOT NULL,
            nmr_method TEXT NOT NULL,
            nmr_basis TEXT NOT NULL,
            charge INTEGER NOT NULL,
            multiplicity INTEGER NOT NULL,
            default_solvent TEXT NOT NULL DEFAULT '',
            require_solvent_for_nmr INTEGER NOT NULL DEFAULT 0,
            updated_at TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS tasks_molecule_id_idx ON tasks(molecule_id);
        """
    )
    task_columns = {row[1] for row in connection.execute("PRAGMA table_info(tasks)")}
    needs_nmr_solvent_migration = not {
        "proton_solvent", "carbon_solvent"
    }.issubset(task_columns)
    migrations = {
        "basis": "ALTER TABLE tasks ADD COLUMN basis TEXT",
        "nmr_basis": "ALTER TABLE tasks ADD COLUMN nmr_basis TEXT",
        "mol2_path": "ALTER TABLE tasks ADD COLUMN mol2_path TEXT",
        "mm_status": "ALTER TABLE tasks ADD COLUMN mm_status TEXT NOT NULL DEFAULT ''",
        "mm_message": "ALTER TABLE tasks ADD COLUMN mm_message TEXT NOT NULL DEFAULT ''",
        "mm_updated_at": "ALTER TABLE tasks ADD COLUMN mm_updated_at TEXT",
        "solvent": "ALTER TABLE tasks ADD COLUMN solvent TEXT",
        "proton_solvent": "ALTER TABLE tasks ADD COLUMN proton_solvent TEXT",
        "carbon_solvent": "ALTER TABLE tasks ADD COLUMN carbon_solvent TEXT",
        "nmr_jobs_json": "ALTER TABLE tasks ADD COLUMN nmr_jobs_json TEXT NOT NULL DEFAULT '[]'",
        "calc_status": "ALTER TABLE tasks ADD COLUMN calc_status TEXT NOT NULL DEFAULT ''",
        "calc_stage": "ALTER TABLE tasks ADD COLUMN calc_stage TEXT NOT NULL DEFAULT ''",
        "calc_message": "ALTER TABLE tasks ADD COLUMN calc_message TEXT NOT NULL DEFAULT ''",
        "opt_gjf_path": "ALTER TABLE tasks ADD COLUMN opt_gjf_path TEXT",
        "nmr_gjf_path": "ALTER TABLE tasks ADD COLUMN nmr_gjf_path TEXT",
        "opt_log_path": "ALTER TABLE tasks ADD COLUMN opt_log_path TEXT",
        "nmr_log_path": "ALTER TABLE tasks ADD COLUMN nmr_log_path TEXT",
        "calc_started_at": "ALTER TABLE tasks ADD COLUMN calc_started_at TEXT",
        "calc_finished_at": "ALTER TABLE tasks ADD COLUMN calc_finished_at TEXT",
        "calc_nproc_shared": "ALTER TABLE tasks ADD COLUMN calc_nproc_shared INTEGER",
        "calc_memory_gb": "ALTER TABLE tasks ADD COLUMN calc_memory_gb REAL",
    }
    for column, statement in migrations.items():
        if column not in task_columns:
            connection.execute(statement)
    if needs_nmr_solvent_migration:
        legacy_rows = connection.execute(
            "SELECT ref_id, molecule_id, solvent FROM tasks WHERE solvent IS NOT NULL"
        ).fetchall()
        for row in legacy_rows:
            parts = [part.strip() for part in str(row["solvent"]).split(";") if part.strip()]
            if not parts:
                continue
            proton_solvent = parts[0]
            carbon_solvent = parts[1] if len(parts) > 1 else parts[0]
            reset_calculation = len(parts) > 1
            connection.execute(
                """
                UPDATE tasks SET
                    proton_solvent = ?, carbon_solvent = ?,
                    nmr_jobs_json = CASE WHEN ? THEN '[]' ELSE nmr_jobs_json END,
                    nmr_gjf_path = CASE WHEN ? THEN NULL ELSE nmr_gjf_path END,
                    nmr_log_path = CASE WHEN ? THEN NULL ELSE nmr_log_path END,
                    calc_status = CASE WHEN ? THEN '' ELSE calc_status END,
                    calc_stage = CASE WHEN ? THEN '' ELSE calc_stage END,
                    calc_message = CASE WHEN ? THEN '' ELSE calc_message END
                WHERE ref_id = ? AND molecule_id = ?
                """,
                (
                    proton_solvent, carbon_solvent,
                    reset_calculation, reset_calculation, reset_calculation,
                    reset_calculation, reset_calculation, reset_calculation,
                    row["ref_id"], row["molecule_id"],
                ),
            )
    literature_columns = {row[1] for row in connection.execute("PRAGMA table_info(literature)")}
    if "solvent_checked" not in literature_columns:
        connection.execute(
            "ALTER TABLE literature ADD COLUMN solvent_checked INTEGER NOT NULL DEFAULT 0"
        )
    if "nmr_solvents_checked" not in literature_columns:
        connection.execute(
            "ALTER TABLE literature ADD COLUMN nmr_solvents_checked INTEGER NOT NULL DEFAULT 0"
        )
    settings = default_settings_with_host_resources()
    connection.execute(
        """
        INSERT OR IGNORE INTO compute_settings (
            id, gaussian_executable, nproc_shared, memory_gb, opt_method, opt_basis,
            nmr_method, nmr_basis, charge, multiplicity, default_solvent,
            require_solvent_for_nmr, updated_at
        ) VALUES (
            1, :gaussian_executable, :nproc_shared, :memory_gb, :opt_method, :opt_basis,
            :nmr_method, :nmr_basis, :charge, :multiplicity, :default_solvent,
            :require_solvent_for_nmr, :updated_at
        )
        """,
        {**settings, "require_solvent_for_nmr": int(settings["require_solvent_for_nmr"]), "updated_at": utc_now()},
    )
    connection.execute(
        "UPDATE tasks SET basis = (SELECT opt_basis FROM compute_settings WHERE id = 1) "
        "WHERE basis IS NULL OR basis = ''"
    )
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def get_compute_settings(data_root: str | Path) -> dict:
    with connect(data_root) as connection:
        row = connection.execute("SELECT * FROM compute_settings WHERE id = 1").fetchone()
    if row is None:
        return default_settings_with_host_resources()
    result = dict(row)
    result["require_solvent_for_nmr"] = bool(result["require_solvent_for_nmr"])
    updated_at = result.get("updated_at")
    result = clamp_settings_to_host(normalize_compute_settings(result))
    if updated_at:
        result["updated_at"] = updated_at
    return result


def update_compute_settings(data_root: str | Path, values: dict) -> dict:
    current = get_compute_settings(data_root)
    normalized = normalize_compute_settings({**current, **values})
    validate_host_resources(normalized)
    with connect(data_root) as connection:
        connection.execute(
            """
            UPDATE compute_settings SET
                gaussian_executable = :gaussian_executable,
                nproc_shared = :nproc_shared,
                memory_gb = :memory_gb,
                opt_method = :opt_method,
                opt_basis = :opt_basis,
                nmr_method = :nmr_method,
                nmr_basis = :nmr_basis,
                charge = :charge,
                multiplicity = :multiplicity,
                default_solvent = :default_solvent,
                require_solvent_for_nmr = :require_solvent_for_nmr,
                updated_at = :updated_at
            WHERE id = 1
            """,
            {
                **normalized,
                "require_solvent_for_nmr": int(normalized["require_solvent_for_nmr"]),
                "updated_at": utc_now(),
            },
        )
    normalized["updated_at"] = utc_now()
    return normalized


def remove_missing_literature(connection: sqlite3.Connection, ref_ids: set[str]) -> list[str]:
    existing = {row[0] for row in connection.execute("SELECT ref_id FROM literature")}
    removed = sorted(existing - ref_ids, key=reference_sort_key)
    if removed:
        connection.executemany("DELETE FROM literature WHERE ref_id = ?", ((item,) for item in removed))
    return removed


def get_literature(connection: sqlite3.Connection, ref_id: str) -> dict | None:
    row = connection.execute("SELECT * FROM literature WHERE ref_id = ?", (ref_id,)).fetchone()
    return dict(row) if row else None


def tasks_have_missing_files(connection: sqlite3.Connection, ref_id: str) -> bool:
    rows = connection.execute(
        "SELECT mol_path FROM tasks WHERE ref_id = ? AND mol_path IS NOT NULL", (ref_id,)
    )
    return any(not Path(row[0]).is_file() for row in rows)


def update_task_solvent(
    connection: sqlite3.Connection,
    ref_id: str,
    molecule_id: str,
    solvent: str | None,
) -> int:
    cursor = connection.execute(
        """
        UPDATE tasks SET solvent = ?
        WHERE ref_id = ? AND molecule_id = ? AND (solvent IS NULL OR solvent = '')
        """,
        (solvent, ref_id, molecule_id),
    )
    return cursor.rowcount


def update_task_nmr_solvents(
    connection: sqlite3.Connection,
    ref_id: str,
    molecule_id: str,
    solvent: str | None,
    proton_solvent: str | None,
    carbon_solvent: str | None,
) -> int:
    current = connection.execute(
        """
        SELECT solvent, proton_solvent, carbon_solvent
        FROM tasks WHERE ref_id = ? AND molecule_id = ?
        """,
        (ref_id, molecule_id),
    ).fetchone()
    if current is None:
        return 0
    next_values = (solvent, proton_solvent, carbon_solvent)
    if tuple(current) == next_values:
        return 0
    cursor = connection.execute(
        """
        UPDATE tasks SET
            solvent = ?, proton_solvent = ?, carbon_solvent = ?,
            nmr_jobs_json = '[]', nmr_gjf_path = NULL, nmr_log_path = NULL,
            calc_status = '', calc_stage = '', calc_message = '',
            calc_started_at = NULL, calc_finished_at = NULL
        WHERE ref_id = ? AND molecule_id = ?
        """,
        (solvent, proton_solvent, carbon_solvent, ref_id, molecule_id),
    )
    return cursor.rowcount


def mark_solvent_checked(connection: sqlite3.Connection, ref_id: str) -> None:
    connection.execute(
        "UPDATE literature SET solvent_checked = 1, nmr_solvents_checked = 1 WHERE ref_id = ?",
        (ref_id,),
    )


def replace_literature(
    connection: sqlite3.Connection,
    literature: dict,
    tasks: list[dict] | None,
) -> None:
    literature = {
        **literature,
        "solvent_checked": literature.get("solvent_checked", 0),
        "nmr_solvents_checked": literature.get("nmr_solvents_checked", 0),
    }
    connection.execute(
        """
        INSERT INTO literature (
            ref_id, folder_path, workbook_path, workbook_name, workbook_sha256,
            status, message, molecule_count, updated_at, solvent_checked,
            nmr_solvents_checked
        ) VALUES (
            :ref_id, :folder_path, :workbook_path, :workbook_name, :workbook_sha256,
            :status, :message, :molecule_count, :updated_at, :solvent_checked,
            :nmr_solvents_checked
        )
        ON CONFLICT(ref_id) DO UPDATE SET
            folder_path = excluded.folder_path,
            workbook_path = excluded.workbook_path,
            workbook_name = excluded.workbook_name,
            workbook_sha256 = excluded.workbook_sha256,
            status = excluded.status,
            message = excluded.message,
            molecule_count = excluded.molecule_count,
            updated_at = excluded.updated_at,
            solvent_checked = excluded.solvent_checked,
            nmr_solvents_checked = excluded.nmr_solvents_checked
        """,
        literature,
    )
    if tasks is None:
        return
    ref_id = literature["ref_id"]
    previous = {row["molecule_id"]: dict(row) for row in connection.execute("SELECT * FROM tasks WHERE ref_id = ?", (ref_id,))}
    remaining = {task["molecule_id"] for task in tasks}
    connection.executemany("DELETE FROM tasks WHERE ref_id = ? AND molecule_id = ?",
                           [(ref_id, molecule_id) for molecule_id in previous.keys() - remaining])
    if tasks:
        default_basis_row = connection.execute(
            "SELECT opt_basis, nmr_basis FROM compute_settings WHERE id = 1"
        ).fetchone()
        task_defaults = {
            "basis": default_basis_row[0] if default_basis_row else DEFAULT_COMPUTE_SETTINGS["opt_basis"],
            "nmr_basis": default_basis_row[1] if default_basis_row else DEFAULT_COMPUTE_SETTINGS["nmr_basis"],
            "mol2_path": None,
            "mm_status": "",
            "mm_message": "",
            "mm_updated_at": None,
            "solvent": None,
            "proton_solvent": None,
            "carbon_solvent": None,
            "nmr_jobs_json": "[]",
            "calc_status": "",
            "calc_stage": "",
            "calc_message": "",
            "opt_gjf_path": None,
            "nmr_gjf_path": None,
            "opt_log_path": None,
            "nmr_log_path": None,
            "calc_started_at": None,
            "calc_finished_at": None,
            "calc_nproc_shared": None,
            "calc_memory_gb": None,
        }
        tasks = [{**task_defaults, **task} for task in tasks]
        tasks = [task for task in tasks if task != previous.get(task["molecule_id"])]
        connection.executemany(
            """
            INSERT OR REPLACE INTO tasks (
                ref_id, molecule_id, source_row, basis, nmr_basis, smiles, mol_path, import_status,
                validation_status, issue, updated_at, mol2_path, mm_status,
                mm_message, mm_updated_at, solvent, proton_solvent, carbon_solvent,
                nmr_jobs_json, calc_status, calc_stage,
                calc_message, opt_gjf_path, nmr_gjf_path, opt_log_path, nmr_log_path,
                calc_started_at, calc_finished_at, calc_nproc_shared, calc_memory_gb
            ) VALUES (
                :ref_id, :molecule_id, :source_row, :basis, :nmr_basis, :smiles, :mol_path, :import_status,
                :validation_status, :issue, :updated_at, :mol2_path, :mm_status,
                :mm_message, :mm_updated_at, :solvent, :proton_solvent, :carbon_solvent,
                :nmr_jobs_json, :calc_status, :calc_stage,
                :calc_message, :opt_gjf_path, :nmr_gjf_path, :opt_log_path, :nmr_log_path,
                :calc_started_at, :calc_finished_at, :calc_nproc_shared, :calc_memory_gb
            )
            """,
            tasks,
        )


def list_tasks(data_root: str | Path) -> list[dict]:
    with connect(data_root) as connection:
        rows = connection.execute(
            """
            SELECT t.*, l.workbook_name, l.folder_path, l.status AS literature_status
            FROM tasks AS t
            JOIN literature AS l ON l.ref_id = t.ref_id
            ORDER BY
                CAST(t.ref_id AS INTEGER) ASC,
                t.ref_id ASC,
                t.source_row ASC,
                t.molecule_id COLLATE NOCASE ASC
            """
        ).fetchall()
    tasks: list[dict] = []
    for row in rows:
        task = dict(row)
        try:
            task["nmr_jobs"] = json.loads(task.get("nmr_jobs_json") or "[]")
        except (TypeError, ValueError):
            task["nmr_jobs"] = []
        tasks.append(task)
    return tasks


def list_literature(data_root: str | Path) -> list[dict]:
    with connect(data_root) as connection:
        rows = connection.execute(
            """
            SELECT * FROM literature
            ORDER BY CAST(ref_id AS INTEGER) ASC, ref_id ASC
            """
        ).fetchall()
    return [dict(row) for row in rows]


def update_mm_status(
    data_root: str | Path,
    ref_id: str,
    molecule_id: str,
    status: str,
    mol2_path: str | None,
    message: str = "",
) -> None:
    with connect(data_root) as connection:
        connection.execute(
            """
            UPDATE tasks
            SET mm_status = ?, mm_message = ?, mm_updated_at = ?, mol2_path = ?
            WHERE ref_id = ? AND molecule_id = ?
            """,
            (status, message, utc_now(), mol2_path, ref_id, molecule_id),
        )


def update_calculation(
    data_root: str | Path,
    ref_id: str,
    molecule_id: str,
    values: dict,
) -> None:
    allowed = {
        "basis", "nmr_basis", "calc_status", "calc_stage", "calc_message", "opt_gjf_path",
        "nmr_gjf_path", "opt_log_path", "nmr_log_path", "calc_started_at",
        "calc_finished_at", "calc_nproc_shared", "calc_memory_gb", "nmr_jobs_json",
    }
    updates = {key: value for key, value in values.items() if key in allowed}
    if not updates:
        return
    assignments = ", ".join(f"{key} = ?" for key in updates)
    parameters = [updates[key] for key in updates]
    parameters.extend([ref_id, molecule_id])
    with connect(data_root) as connection:
        connection.execute(
            f"UPDATE tasks SET {assignments} WHERE ref_id = ? AND molecule_id = ?",
            parameters,
        )
