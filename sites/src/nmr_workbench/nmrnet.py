from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import subprocess
import threading
from typing import Any

from .chemistry import model_environment
from .nmrnet_results import NUCLEI, out_first_line, read_out, shift_log_name, sync_shift_logs, write_out
from .nmrnet_worker import digest_files
from .storage import connect, get_literature, list_tasks, utc_now
from .xlsx_reader import read_molecule_records


BUSY = {"queued", "preparing", "running", "stopping"}
PREPARATION_WORKERS = 2
MODEL_LOG = ".nmr-workbench/nmrnet-worker.log"
PIPE_ERRORS = (EOFError, BrokenPipeError, json.JSONDecodeError)


class PredictionBusy(RuntimeError):
    pass


class ModelUnavailable(RuntimeError):
    pass


def _key(task: dict) -> tuple[str, str]:
    return task["ref_id"], task["molecule_id"]


@dataclass
class WorkItem:
    ref_id: str
    molecule_id: str
    mol_path: Path
    data_root: Path
    smiles: str | None
    started_at: str | None = None
    digest: str = ""

    @property
    def key(self) -> tuple[str, str]:
        return self.ref_id, self.molecule_id

    @property
    def result_path(self) -> Path:
        return self.mol_path.with_suffix(".out")

    @property
    def legacy_result_path(self) -> Path:
        return self.mol_path.with_suffix(".json")

    @property
    def log_path(self) -> Path:
        return self.mol_path.parent / "nmrnet.log"

    def digest_mol(self) -> str:
        return hashlib.sha256(self.mol_path.read_bytes()).hexdigest()

    def read_result(self) -> dict:
        if self.result_path.is_symlink():
            raise ValueError("结果文件路径无效")
        try:
            result = read_out(self.result_path, self.data_root, self.ref_id, self.molecule_id)
        except FileNotFoundError:
            legacy = self.legacy_result_path
            if legacy.is_symlink():
                raise ValueError("结果文件路径无效")
            result = json.loads(legacy.read_text(encoding="utf-8"))
        if not isinstance(result, dict) or (
            result.get("ref_id"), result.get("molecule_id")
        ) != self.key or not isinstance(result.get("predictions"), list):
            raise ValueError("结果文件格式无效")
        return result

    def is_current(self, result: dict, model: dict) -> bool:
        if not self.mol_path.is_file() or result.get("mol_sha256") != self.digest_mol():
            return False
        keys = ("files_sha256", "revision", "structure")
        return all(key not in model or result.get("model", {}).get(key) == model[key] for key in keys)

    def log(self, message: str, *, reset: bool = False) -> None:
        if self.log_path.is_symlink() or not self.log_path.resolve().is_relative_to(self.data_root):
            raise ValueError("日志文件路径无效")
        with self.log_path.open("w" if reset else "a", encoding="utf-8") as stream:
            stream.write(f"[{utc_now()}] {message}\n")


class NmrNetManager:
    def __init__(self, data_root: Path):
        self.root = data_root
        self.model_root, self.python, self.environment = model_environment()
        self.device = os.environ.get("NMRNET_DEVICE", "auto")
        self.lock = threading.RLock()
        self.result_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.process: subprocess.Popen | None = None
        self.queue: threading.Thread | None = None
        self.closed = False
        self.model: dict = {}
        self.devices: list[dict] = []
        self.model_status = "unloaded"
        self.asset_stamp: tuple = ()
        self.model_error = ""
        self.active_log = ""
        self.job: dict[str, Any] = {"status": "idle", "current": 0, "total": 0, "molecule_id": "", "message": ""}

    def initialize(self) -> None:
        with connect(self.root) as connection:
            connection.execute(
                "UPDATE nmrnet_tasks SET status = 'stopped', stage = '', message = ?, finished_at = ? "
                "WHERE status IN ('queued', 'preparing', 'running')",
                ("服务已重启，请重新提交预测", utc_now()),
            )
        self.check_model_assets()

    def _refresh_model_identity(self) -> None:
        model_dir = self.model_root / "model" / "weights" / "liquid_all_fold_0"
        assets = [model_dir / name for name in ("checkpoint_best.pt", "mol_dict.txt", "target_scaler.ss")]
        stamp = tuple((info.st_ino, info.st_size, info.st_mtime_ns) for info in (path.stat() for path in assets))
        revision_path = self.model_root / "model" / "upstream" / "REVISION"
        revision = revision_path.read_text().strip() if revision_path.is_file() else None
        if stamp != self.asset_stamp or revision != self.model.get("revision"):
            self.model = {
                "name": "NMRNet 液态 All / fold_0", "device": self.device, "precision": "FP32",
                "files_sha256": digest_files(model_dir), "revision": revision,
            }
            self.asset_stamp = stamp

    def check_model_assets(self) -> None:
        with self.lock:
            if self.closed or self.is_busy():
                return
            try:
                self._refresh_model_identity()
            except OSError as exc:
                self._fail_process(exc)
            else:
                self.model_status = "unloaded"
                self.model_error = ""

    def _load(self) -> None:
        log = self.root / MODEL_LOG
        with self.lock, log.open("ab") as stderr:
            if self.closed:
                raise ModelUnavailable("服务正在关闭")
            self.process = subprocess.Popen(
                [self.python, "-u", str(Path(__file__).with_name("nmrnet_worker.py")),
                 str(self.model_root), self.device, str(PREPARATION_WORKERS)],
                cwd=self.model_root, env=self.environment, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=stderr, text=True, encoding="utf-8", bufsize=1,
            )
        event = self._receive()
        if event["event"] != "ready":
            raise ModelUnavailable(event.get("message", "推理进程启动失败"))
        with self.lock:
            self.model = event["model"]
            self.devices = event["devices"]
            self.model_status = "ready"

    def _fail_process(self, error: Exception) -> None:
        with self.lock:
            self.model_status = "error"
            self.model_error = f"{error} · 日志 {MODEL_LOG}"

    def _release_worker(self) -> None:
        with self.lock:
            process = self.process
            if process is not None:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                if process.stdin is not None:
                    process.stdin.close()
                if process.stdout is not None:
                    process.stdout.close()
                self.process = None
            if self.model_status != "error":
                self.model_status = "unloaded"

    def _receive(self) -> dict:
        assert self.process is not None and self.process.stdout is not None
        line = self.process.stdout.readline()
        if not line:
            raise EOFError("NMRNet 推理进程已退出")
        return json.loads(line)

    def _send(self, action: str, **payload) -> None:
        assert self.process is not None and self.process.stdin is not None
        self.process.stdin.write(json.dumps({"action": action, **payload}, ensure_ascii=False) + "\n")
        self.process.stdin.flush()

    def status(self) -> dict:
        with self.lock:
            process = self.process
            if process and process.poll() is not None and self.model_status == "ready":
                self._fail_process(EOFError("NMRNet 推理进程已退出"))
            return {
                **self.job, "model": self.model, "model_status": self.model_status,
                "model_error": self.model_error, "worker_pid": process.pid if process and process.poll() is None else None,
                "settings": {"preparation_workers": PREPARATION_WORKERS, "batch_size": 1},
            }

    def is_busy(self) -> bool:
        with self.lock:
            return self.job["status"] in BUSY

    def _item(self, task: dict) -> WorkItem:
        ref_id, molecule_id = _key(task)
        for part in (ref_id, molecule_id):
            if part in {"", ".", ".."} or Path(part).name != part or any(c in part for c in "\\\r\n"):
                raise ValueError("分子编号无效")
        name = f"{molecule_id}.mol"
        folder = self.root / ref_id / molecule_id
        expected = folder / name
        if folder.resolve() != folder or not folder.is_relative_to(self.root) or expected.resolve() != expected:
            raise ValueError("分子结构文件路径无效")
        if task.get("mol_path") and Path(task["mol_path"]) != expected:
            raise ValueError("分子结构文件路径无效")
        return WorkItem(ref_id, molecule_id, expected, self.root, task.get("smiles"))

    def task_views(self, tasks: list[dict]) -> list[dict]:
        with connect(self.root) as connection:
            states = {_key(dict(row)): dict(row) for row in connection.execute("SELECT * FROM nmrnet_tasks")}
        with self.lock:
            model = self.model
        for task in tasks:
            state = states.get(_key(task), {}).copy()
            state.pop("ref_id", None)
            state.pop("molecule_id", None)
            try:
                item = self._item(task)
                task["mol_missing"] = not item.mol_path.is_file()
                if item.log_path.is_file() and not item.log_path.is_symlink():
                    state["log_path"] = item.log_path.relative_to(self.root).as_posix()
                with self.result_lock:
                    result = item.read_result()
                    stale = not item.is_current(result, model)
                    state.update(result_available=not stale, stale=stale)
                    if not stale:
                        state["result_logs"] = self._publish_result_logs(item, result)
                        state["result_out"] = item.result_path.name
                    if not state.get("status"):
                        state.update(status="completed", started_at=result.get("started_at"),
                                     finished_at=result.get("finished_at"))
            except FileNotFoundError:
                pass
            except (OSError, ValueError, TypeError):
                state.update(result_available=False, stale=True)
            task["nmrnet"] = state
        return tasks

    @staticmethod
    def _publish_result_logs(item: WorkItem, result: dict) -> dict[str, str]:
        try:
            first_line = out_first_line(item.result_path)
        except FileNotFoundError:
            first_line = ""
        if first_line != f"{item.molecule_id}\n":
            write_out(item.result_path, item.data_root, result)
        return sync_shift_logs(item.result_path, result)

    def _find_item(self, ref_id: str, molecule_id: str) -> WorkItem:
        for task in list_tasks(self.root):
            if _key(task) == (ref_id, molecule_id):
                return self._item(task)
        raise FileNotFoundError("找不到分子任务")

    def _current_result(self, item: WorkItem) -> dict:
        result = item.read_result()
        if not item.is_current(result, self.model):
            raise ValueError("结构或模型已变更，请重新预测")
        return result

    def result(self, ref_id: str, molecule_id: str) -> dict:
        item = self._find_item(ref_id, molecule_id)
        with self.result_lock:
            return self._current_result(item)

    def result_out(self, ref_id: str, molecule_id: str) -> bytes:
        item = self._find_item(ref_id, molecule_id)
        with self.result_lock:
            self._publish_result_logs(item, self._current_result(item))
            return item.result_path.read_bytes()

    def shift_log(self, ref_id: str, molecule_id: str, nucleus: str) -> str:
        name = shift_log_name(molecule_id, nucleus)
        item = self._find_item(ref_id, molecule_id)
        with self.result_lock:
            self._publish_result_logs(item, self._current_result(item))
            return item.result_path.with_name(name).read_text(encoding="utf-8")

    def export(self, refs: list[tuple[str, str]]) -> tuple[bytes, int]:
        tasks = {_key(task): task for task in list_tasks(self.root)}
        predictions = []
        for key in refs:
            if key not in tasks:
                continue
            task = tasks[key]
            try:
                item = self._item(task)
                with self.result_lock:
                    result = self._current_result(item)
            except (OSError, ValueError, TypeError):
                continue
            result.pop("model_output", None)
            predictions.append({**result, "proton_solvent": task["proton_solvent"],
                                "carbon_solvent": task["carbon_solvent"]})
        if not predictions:
            raise ValueError("所选任务没有可导出的预测结果")
        try:
            response = subprocess.run(
                [self.python, str(Path(__file__).with_name("nmrnet_export.py"))],
                input=json.dumps(predictions, ensure_ascii=False).encode("utf-8"),
                capture_output=True, check=True, timeout=60, env=self.environment,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise ModelUnavailable(f"Excel 导出失败：{exc}") from exc
        return response.stdout, len(predictions)

    def start(self, refs: list[tuple[str, str]], force: bool) -> dict:
        if not refs:
            raise ValueError("请先选择要预测的任务")
        tasks = {_key(task): task for task in list_tasks(self.root)}
        with self.lock:
            if self.is_busy():
                raise PredictionBusy("预测队列运行中，请等待本批任务完成")
            if self.closed:
                raise ModelUnavailable("服务正在关闭")
            self.check_model_assets()
            if self.model_status == "error":
                raise ModelUnavailable(self.model_error)
            items, skipped, rejected = [], 0, []
            for ref_id, molecule_id in refs:
                task = tasks.get((ref_id, molecule_id))
                try:
                    if task is None:
                        raise ValueError("找不到任务")
                    if task["validation_status"] == "needs_review":
                        raise ValueError("MOL 和 SMILES 待核对")
                    item = self._item(task)
                    if not task["mol_path"] or task["import_status"] == "failed" or not item.mol_path.is_file():
                        raise ValueError("缺少 MOL 文件")
                except (OSError, ValueError) as exc:
                    rejected.append(f"{molecule_id}（{exc}）")
                    continue
                if not force:
                    try:
                        with self.result_lock:
                            current = self._current_result(item)
                            if "model_output" in current:
                                self._publish_result_logs(item, current)
                                skipped += 1
                                continue
                    except (OSError, ValueError, TypeError):
                        pass
                items.append(item)
            if not items and not skipped:
                raise ValueError("；".join(rejected))
            self.stop_event.clear()
            with connect(self.root) as connection:
                connection.executemany(
                    "INSERT INTO nmrnet_tasks (ref_id,molecule_id,status,stage,message) VALUES (?,?,'queued','','') "
                    "ON CONFLICT(ref_id,molecule_id) DO UPDATE SET status='queued', stage='', message='', "
                    "started_at=NULL, finished_at=NULL, log_path=NULL",
                    [item.key for item in items],
                )
            self.job = {
                "status": "queued" if items else "completed", "current": 0, "total": len(items),
                "submitted_at": utc_now(),
                "molecule_id": "", "completed": 0, "failed": 0, "skipped": skipped,
                "rejected": rejected, "message": "等待预测" if items else f"已复用 {skipped} 个已有结果",
            }
            if items:
                self.model_status = "loading"
                self.queue = threading.Thread(target=self._run, args=(items,), name="nmrnet-queue", daemon=True)
                self.queue.start()
            return self.status()

    def stop(self) -> dict:
        with self.lock:
            if self.is_busy():
                self.stop_event.set()
                self.job.update(status="stopping", message="当前分子完成后停止")
            return self.status()

    def _record(self, item: WorkItem, status: str, stage: str = "", message: str = "") -> None:
        with connect(self.root) as connection:
            connection.execute(
                "UPDATE nmrnet_tasks SET status=?, stage=?, message=?, started_at=?, finished_at=?, log_path=? "
                "WHERE ref_id=? AND molecule_id=?",
                (status, stage, message, item.started_at, None if status in BUSY else utc_now(),
                 item.log_path.relative_to(self.root).as_posix() if item.started_at else None, *item.key),
            )

    def _prepare(self, token: int, item: WorkItem) -> None:
        content = item.mol_path.read_bytes()
        item.digest = hashlib.sha256(content).hexdigest()
        self._send("prepare", token=token, molecule_id=item.molecule_id, mol_block=content.decode("utf-8-sig"),
                   smiles=item.smiles)

    def _experimental_references(self, items: list[WorkItem]) -> dict[tuple[str, str], dict]:
        selected = {item.key for item in items}
        with connect(self.root) as connection:
            literature = {ref_id: get_literature(connection, ref_id) for ref_id in {item.ref_id for item in items}}

        references = {}
        for ref_id, entry in literature.items():
            workbook_path = (entry or {}).get("workbook_path")
            if not workbook_path:
                continue
            try:
                workbook = Path(workbook_path).resolve()
                if not workbook.is_relative_to(self.root / ref_id):
                    continue
                records = read_molecule_records(workbook)
            except (OSError, ValueError) as exc:
                for item in items:
                    if item.ref_id == ref_id:
                        references[item.key] = {"workbook": Path(workbook_path).name, "error": str(exc)}
                continue
            for record in records:
                key = (ref_id, record.molecule_id)
                if key in selected and (record.proton_nmr or record.carbon_nmr):
                    references[key] = {"workbook": workbook.name, "sheet": record.sheet_name, "row": record.source_row,
                                       "1H": record.proton_nmr, "13C": record.carbon_nmr}
        return references

    def _predict(self, token: int, item: WorkItem, reference: dict | None) -> None:
        device = "GPU" if self.model["device"].startswith("cuda") else "CPU"
        self._send("predict", token=token)
        event = self._receive()
        if event.get("event") == "running" and event.get("token") == token:
            stage = f"{device} 推理"
            with self.lock:
                if not self.stop_event.is_set():
                    self.job["status"] = "running"
                self.model_status = "running"
            try:
                self._record(item, "running", stage)
                item.log(f"结构准备完成（{event['prep_seconds']:.3f} 秒），开始{stage}")
            finally:
                event = self._receive()
        if event.get("token") != token or event.get("event") not in {"result", "error"}:
            raise EOFError("推理进程返回了无效的任务事件")
        if event["event"] == "error":
            raise ValueError(event["message"])
        if item.digest_mol() != item.digest:
            raise ValueError("预测期间 MOL 文件已变更，请重新提交")
        predictions = event["predictions"]
        counts = {name: sum(row["nucleus"] == name for row in predictions) for name in NUCLEI}
        result = {
            "schema_version": 1, "ref_id": item.ref_id, "molecule_id": item.molecule_id,
            "mol_file": item.mol_path.name, "mol_sha256": item.digest, "model": self.model,
            "started_at": item.started_at, "finished_at": utc_now(), "counts": counts,
            "timing_seconds": {"preparation": event["prep_seconds"], "inference": event["inference_seconds"]},
            "atom_index_base": 1, "predictions": predictions,
            "model_output": {
                **event["model_output"],
                # Prediction from a MOL block has no atom-aligned experimental labels.
                "target": None, "loss": None, "experimental_reference": reference,
            },
        }
        with self.result_lock:
            write_out(item.result_path, item.data_root, result)
            sync_shift_logs(item.result_path, result)
        item.log(f"结果已保存至 {item.result_path.name}，¹H {counts['1H']} 个，¹³C {counts['13C']} 个")

    def _run(self, items: list[WorkItem]) -> None:
        remaining = iter(enumerate(items, start=1))
        pending: deque[tuple[int, WorkItem, Exception | None]] = deque()
        processed = failed = 0
        process_error = None
        try:
            if not self.stop_event.is_set():
                self._load()
            references = self._experimental_references(items)
            while not self.stop_event.is_set():
                while len(pending) < PREPARATION_WORKERS + 1 and not self.stop_event.is_set():
                    next_item = next(remaining, None)
                    if next_item is None:
                        break
                    token, item = next_item
                    try:
                        self._prepare(token, item)
                    except PIPE_ERRORS:
                        raise
                    except (OSError, ValueError) as exc:
                        pending.append((token, item, exc))
                    else:
                        pending.append((token, item, None))
                if not pending or self.stop_event.is_set():
                    break
                token, item, error = pending.popleft()
                item.started_at = utc_now()
                with self.lock:
                    self.active_log = item.log_path.relative_to(self.root).as_posix()
                    if not self.stop_event.is_set():
                        self.job.update(status="preparing", current=token, molecule_id=item.molecule_id)
                try:
                    self._record(item, "preparing", "结构准备")
                    item.log(f"开始预测 {item.molecule_id} · {self.model['name']} · {self.model['device']} · FP32", reset=True)
                    if error is not None:
                        raise error
                    self._predict(token, item, references.get(item.key))
                except (OSError, ValueError, EOFError) as exc:
                    failed += 1
                    try:
                        item.log(f"预测失败：{exc}")
                    except (OSError, ValueError):
                        pass
                    self._record(item, "failed", message=str(exc))
                    if isinstance(exc, PIPE_ERRORS):
                        raise
                else:
                    self._record(item, "completed", message="预测完成")
                finally:
                    processed = token
                    with self.lock:
                        self.active_log = ""
                        self.model_status = "ready"
        except Exception as exc:
            process_error = exc
            self._fail_process(exc)
        finally:
            self._release_worker()
            for item in items[processed:]:
                self._record(item, "stopped", message="队列已停止" if process_error is None else str(process_error))
            with self.lock:
                stopped = self.stop_event.is_set()
                succeeded = processed - failed
                skipped = self.job["skipped"]
                state = "stopped" if stopped else "failed" if process_error or failed == len(items) else "completed"
                message = f"完成 {succeeded}，复用 {skipped}，失败 {failed}"
                if processed < len(items):
                    message += f"，停止 {len(items) - processed}"
                self.job.update(status=state, current=processed, molecule_id="", message=message, completed=succeeded, failed=failed)

    def close(self) -> None:
        with self.lock:
            self.closed = True
            self.stop_event.set()
        if self.queue is not None:
            self.queue.join(timeout=3)
        self._release_worker()
        if self.queue is not None:
            self.queue.join(timeout=2)
