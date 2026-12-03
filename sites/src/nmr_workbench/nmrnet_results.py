"""Compact NMRNet result files and their plain-text shift logs."""

from __future__ import annotations

import csv
import hashlib
from io import StringIO
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .storage import connect


NUCLEI = ("1H", "13C")
LEGACY_OUT_HEADER = "# NMRNet result v1\n"
MODEL_OUTPUT_SECTION = "\n# NMRNet model output\n"
COLUMNS = ("nucleus", "atom_index", "original_atom_index", "hydrogen_parent_original_atom_index", "shift_ppm")


def shift_log_name(molecule_id: str, nucleus: str) -> str:
    if nucleus not in NUCLEI:
        raise ValueError("核种必须为 1H 或 13C")
    return f"{molecule_id}_{nucleus}.log"


def atomic_text(path: Path, content: str) -> None:
    temporary_path = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent,
                                prefix=f".{path.name}.", suffix=".tmp", delete=False) as stream:
            temporary_path = Path(stream.name)
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        temporary_path.replace(path)
    finally:
        if temporary_path:
            temporary_path.unlink(missing_ok=True)


def out_first_line(path: Path) -> str:
    with path.open(encoding="utf-8", errors="replace") as stream:
        return stream.readline(max(len(path.stem) + 2, len(LEGACY_OUT_HEADER)))


def write_out(path: Path, data_root: Path, result: dict) -> None:
    if path.is_symlink():
        raise ValueError("结果文件路径无效")
    molecule_id = result["molecule_id"]
    title = f"{molecule_id}\n"
    if path.exists() and out_first_line(path) not in {title, LEGACY_OUT_HEADER}:
        raise ValueError("同名 .out 已存在，请先移开该文件")
    metadata = {key: value for key, value in result.items()
                if key not in {"atoms", "predictions", "counts", "model_output"}}
    output = StringIO()
    output.write(title)
    writer = csv.writer(output, delimiter="\t", lineterminator="\n")
    writer.writerows(tuple(row[key] for key in COLUMNS) for row in result["predictions"])
    if "model_output" in result:
        output.write(MODEL_OUTPUT_SECTION)
        fields = [f"  {json.dumps(key)}: {json.dumps(value, ensure_ascii=False, allow_nan=False)}"
                  for key, value in result["model_output"].items()]
        output.write("{\n" + ",\n".join(fields) + "\n}\n")
    content = output.getvalue()
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
    key = (result["ref_id"], molecule_id, digest)
    # Keep the previous metadata available until its file has been replaced.
    with connect(data_root) as connection:
        connection.execute(
            "INSERT INTO nmrnet_result_metadata (ref_id, molecule_id, out_sha256, metadata_json) VALUES (?,?,?,?) "
            "ON CONFLICT(ref_id,molecule_id,out_sha256) DO UPDATE SET metadata_json=excluded.metadata_json",
            (*key, json.dumps(metadata, ensure_ascii=False, allow_nan=False, separators=(",", ":"))),
        )
    atomic_text(path, content)
    with connect(data_root) as connection:
        connection.execute(
            "DELETE FROM nmrnet_result_metadata WHERE ref_id=? AND molecule_id=? AND out_sha256<>?", key,
        )


def read_out(path: Path, data_root: Path, ref_id: str, molecule_id: str) -> dict:
    content = path.read_bytes()
    stream = StringIO(content.decode("utf-8"), newline="")
    header = stream.readline()
    if header == LEGACY_OUT_HEADER:
        meta = stream.readline()
        reader = csv.reader([stream.readline()], delimiter="\t")
        if not meta.startswith("# ") or next(reader, []) != list(COLUMNS):
            raise ValueError("结果文件格式无效")
        result = json.loads(meta[2:])
    elif header == f"{molecule_id}\n":
        digest = hashlib.sha256(content).hexdigest()
        with connect(data_root) as connection:
            meta = connection.execute(
                "SELECT metadata_json FROM nmrnet_result_metadata WHERE ref_id=? AND molecule_id=? AND out_sha256=?",
                (ref_id, molecule_id, digest),
            ).fetchone()
        if meta is None:
            raise ValueError(".out 与后台记录不匹配，请重新预测")
        result = json.loads(meta[0])
    else:
        raise ValueError("结果文件格式无效")
    if not isinstance(result, dict):
        raise ValueError("结果文件格式无效")
    body, section, details = stream.read().partition(MODEL_OUTPUT_SECTION)
    if section:
        model_output = json.loads(details)
        if not isinstance(model_output, dict):
            raise ValueError("模型输出格式无效")
        result["model_output"] = model_output
    rows = []
    counts = dict.fromkeys(NUCLEI, 0)
    for nucleus, atom, original, parent, ppm in csv.reader(StringIO(body, newline=""), delimiter="\t"):
        shift = float(ppm)
        if nucleus not in counts or not math.isfinite(shift):
            raise ValueError("预测位移无效")
        counts[nucleus] += 1
        rows.append({
            "nucleus": nucleus, "atom_index": int(atom), "original_atom_index": int(original) if original else None,
            "hydrogen_parent_original_atom_index": int(parent) if parent else None, "shift_ppm": shift,
        })
    return {**result, "predictions": rows, "counts": counts}


def sync_shift_logs(path: Path, result: dict) -> dict[str, str]:
    logs = {}
    for nucleus in NUCLEI:
        shifts = sorted(row["shift_ppm"] for row in result["predictions"] if row["nucleus"] == nucleus)
        text = "".join(f"{ppm:.4f}\n" for ppm in shifts)
        log = path.with_name(shift_log_name(path.stem, nucleus))
        if log.is_symlink():
            raise ValueError("位移日志路径无效")
        try:
            current = log.read_text(encoding="utf-8")
        except (FileNotFoundError, UnicodeError):
            current = None
        if current != text:
            atomic_text(log, text)
        logs[nucleus] = log.name
    return logs
