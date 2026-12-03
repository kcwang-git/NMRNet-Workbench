from __future__ import annotations

import asyncio
from dataclasses import asdict
import hmac
from pathlib import Path
import subprocess
import threading
import time
from typing import Any

from fastapi import Body, FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
import psutil
import uvicorn

from .identifiers import is_reference_id
from .auth import AuthSettings, COOKIE_NAME, LOGIN_PAGE
from .calculation import CalculationManager, CalculationUnavailable
from .compute_config import host_resource_limits
from .hardware import GpuSampler, cpu_model
from .mm_conversion import MoeUnavailable, run_mm_batch, validate_moe_configuration
from .nmrnet import ModelUnavailable, NmrNetManager, PredictionBusy
from .nmrnet_results import LEGACY_OUT_HEADER, NUCLEI, out_first_line, shift_log_name
from .scanner import extract_selected_mol, scan_data_root
from .storage import get_compute_settings, list_literature, list_tasks, update_compute_settings
from .terminal import (
    TerminalLimitReached,
    TerminalManager,
    TerminalUnavailable,
    parse_client_message,
)


LOG_SUFFIXES = {".log", ".out"}
CALCULATION_EXECUTABLES = {
    "g09",
    "g16",
    "gaussian",
    "linda",
    "orca",
    "xtb",
    "nwchem",
    "qchem",
    "psi4",
    "molpro",
}


class CpuUsageSampler:
    """Continuously sample CPU usage on one stable thread.

    psutil keeps the baseline for ``cpu_percent(interval=None)`` per calling
    thread. Sampling from FastAPI's shared worker pool can therefore yield a
    spurious 0.0 whenever a request lands on a worker without a prior sample.
    A dedicated sampler produces one continuous time series for every client.
    """

    def __init__(self, interval: float = 0.5) -> None:
        self.interval = interval
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._value = float(psutil.cpu_percent(interval=0.1))
        self._thread = threading.Thread(
            target=self._run, name="cpu-usage-sampler", daemon=True
        )
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            value = float(psutil.cpu_percent(interval=self.interval))
            with self._lock:
                self._value = value

    def value(self) -> float:
        with self._lock:
            return self._value

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=self.interval + 0.25)


def _task_refs(payload: dict[str, Any] | None) -> list[tuple[str, str]]:
    """Validate the optional composite task selection sent by the task table."""

    raw_tasks = (payload or {}).get("tasks", [])
    if not isinstance(raw_tasks, list) or len(raw_tasks) > 2000:
        raise ValueError("任务选择格式无效")
    result: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for item in raw_tasks:
        if not isinstance(item, dict):
            raise ValueError("任务选择格式无效")
        ref_id = str(item.get("ref_id") or "").strip()
        molecule_id = str(item.get("molecule_id") or "").strip()
        if not ref_id or not molecule_id:
            raise ValueError("任务选择缺少文献号或分子号")
        key = (ref_id, molecule_id)
        if key not in seen:
            seen.add(key)
            result.append(key)
    return result


def _inside(root: Path, candidate: Path) -> bool:
    try:
        candidate.relative_to(root)
        return True
    except ValueError:
        return False


def _is_calculation_process(name: str, command: list[str]) -> bool:
    process_name = Path(name).name.lower()
    executable = Path(command[0]).name.lower() if command else process_name
    return process_name in CALCULATION_EXECUTABLES or executable in CALCULATION_EXECUTABLES


def _active_log_paths(data_root: Path) -> set[str]:
    root = data_root.resolve()
    active: set[str] = set()
    for process in psutil.process_iter(["name", "cmdline"]):
        try:
            if not _is_calculation_process(
                process.info.get("name") or "", process.info.get("cmdline") or []
            ):
                continue
            for opened in process.open_files():
                path = Path(opened.path).resolve()
                if _inside(root, path) and path.suffix.lower() in LOG_SUFFIXES:
                    active.add(path.relative_to(root).as_posix())
        except (psutil.AccessDenied, psutil.NoSuchProcess, psutil.ZombieProcess, OSError):
            continue
    return active


def _log_files(data_root: Path, active_prediction_log: str = "") -> list[dict[str, Any]]:
    files: list[dict[str, Any]] = []
    active_paths = _active_log_paths(data_root)
    if active_prediction_log:
        active_paths.add(active_prediction_log)
    reference_folders = [
        path for path in data_root.iterdir() if path.is_dir() and is_reference_id(path.name)
    ]
    for folder in reference_folders:
        for path in folder.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in LOG_SUFFIXES:
                continue
            molecule_id = path.parent.name
            if path.name in {shift_log_name(molecule_id, nucleus) for nucleus in NUCLEI}:
                continue
            if path.name == f"{molecule_id}.out":
                try:
                    if out_first_line(path) in {LEGACY_OUT_HEADER, f"{molecule_id}\n"}:
                        continue
                except OSError:
                    continue
            stat = path.stat()
            relative_path = path.relative_to(data_root).as_posix()
            files.append(
                {
                    "path": relative_path,
                    "name": path.name,
                    "molecule_id": path.parent.name if path.name == "nmrnet.log" else path.stem,
                    "size": stat.st_size,
                    "modified": stat.st_mtime,
                    "active": relative_path in active_paths,
                }
            )
    files.sort(key=lambda item: (not item["active"], -item["modified"], item["path"]))
    return files[:500]


def _tail_log(data_root: Path, relative_path: str, lines: int) -> dict[str, Any]:
    root = data_root.resolve()
    path = (root / relative_path).resolve()
    if not _inside(root, path) or not path.is_file() or path.suffix.lower() not in LOG_SUFFIXES:
        raise ValueError("日志路径无效")
    with path.open("rb") as stream:
        stream.seek(0, 2)
        size = stream.tell()
        stream.seek(max(0, size - 1024 * 1024))
        raw = stream.read()
    text = raw.decode("utf-8", errors="replace")
    selected = "\n".join(text.splitlines()[-max(1, min(lines, 2000)) :])
    return {
        "path": path.relative_to(root).as_posix(),
        "content": selected,
        "size": path.stat().st_size,
    }


def _process_metrics() -> tuple[int, int, int]:
    processes = 0
    threads = 0
    calculation_processes = 0
    for process in psutil.process_iter(["name", "cmdline", "num_threads"]):
        try:
            processes += 1
            threads += int(process.info.get("num_threads") or 0)
            command = process.info.get("cmdline") or []
            if _is_calculation_process(process.info.get("name") or "", command):
                calculation_processes += 1
        except (psutil.AccessDenied, psutil.NoSuchProcess, psutil.ZombieProcess, OSError):
            continue
    return processes, threads, calculation_processes


def _system_metrics(cpu_percent: float | None = None) -> dict[str, Any]:
    frequency = psutil.cpu_freq()
    temperature: float | None = None
    try:
        groups = psutil.sensors_temperatures()
        readings = [item.current for values in groups.values() for item in values if item.current]
        if readings:
            temperature = round(max(readings), 1)
    except (AttributeError, OSError):
        pass
    memory = psutil.virtual_memory()
    processes, threads, calculation_processes = _process_metrics()
    return {
        # Non-blocking sampling: the browser polls this endpoint continuously,
        # so the delta since the previous call is more useful than making every
        # page visit wait for a new 100 ms sample.
        "cpu_percent": float(cpu_percent) if cpu_percent is not None else psutil.cpu_percent(interval=0.1),
        "cpu_model": cpu_model(),
        "logical_cores": psutil.cpu_count(logical=True),
        "physical_cores": psutil.cpu_count(logical=False),
        "processes": processes,
        "threads": threads,
        "calculation_processes": calculation_processes,
        "frequency_ghz": round(frequency.current / 1000, 2) if frequency else None,
        "temperature_c": temperature,
        "memory_total_gb": round(memory.total / 1024**3, 1),
        "memory_available_gb": round(memory.available / 1024**3, 1),
        "memory_used_gb": round(memory.used / 1024**3, 1),
        "memory_percent": round(memory.percent, 1),
        "compute_limits": host_resource_limits(),
    }


def create_app(frontend_dir: Path, data_root: Path) -> FastAPI:
    frontend = frontend_dir.resolve()
    root = data_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    app = FastAPI(title="NMR Workbench", docs_url=None, redoc_url=None)
    app.state.scan_lock = asyncio.Lock()
    app.state.mm_lock = asyncio.Lock()
    app.state.mm_job = {"status": "idle", "current": 0, "total": 0, "molecule_id": ""}
    app.state.terminals = TerminalManager(root, max_sessions=4)
    app.state.calculation = CalculationManager(root)
    app.state.cpu_sampler = CpuUsageSampler()
    nmrnet = NmrNetManager(root)
    gpu_sampler = GpuSampler()
    app.state.auth = AuthSettings.from_environment()
    failed_logins: dict[str, list[float]] = {}

    def calculation_is_busy() -> bool:
        manager: CalculationManager = app.state.calculation
        return manager.status().get("status") in {"queued", "running", "preparing"}

    async def scan_now():
        lock: asyncio.Lock = app.state.scan_lock
        async with lock:
            return await asyncio.to_thread(scan_data_root, root)

    def check_structure_access() -> None:
        if app.state.scan_lock.locked():
            raise HTTPException(status_code=409, detail="任务导入或 MOL 提取正在运行")
        if app.state.mm_lock.locked() or calculation_is_busy() or nmrnet.is_busy():
            raise HTTPException(status_code=409, detail="计算队列正在运行，请稍后再试")

    def prediction_tasks() -> list[dict]:
        return nmrnet.task_views(list_tasks(root))

    @app.middleware("http")
    async def require_login(request: Request, call_next):
        auth: AuthSettings | None = app.state.auth
        if auth is None or request.url.path in {"/login", "/api/auth/login"}:
            return await call_next(request)
        if auth.valid_session(request.cookies.get(COOKIE_NAME)):
            return await call_next(request)
        if request.url.path.startswith("/api/"):
            return JSONResponse({"detail": "请先登录"}, status_code=401)
        return RedirectResponse("/login", status_code=303)

    @app.get("/login", response_class=HTMLResponse)
    async def login_page(request: Request):
        auth: AuthSettings | None = app.state.auth
        if auth is None or auth.valid_session(request.cookies.get(COOKIE_NAME)):
            return RedirectResponse("/", status_code=303)
        return HTMLResponse(LOGIN_PAGE, headers={"Cache-Control": "no-store"})

    @app.post("/api/auth/login")
    async def login(request: Request, payload: dict[str, Any] = Body(...)):
        auth: AuthSettings | None = app.state.auth
        if auth is None:
            raise HTTPException(status_code=404, detail="登录认证未启用")
        client = request.client.host if request.client else "unknown"
        now = time.monotonic()
        attempts = [stamp for stamp in failed_logins.get(client, []) if now - stamp < 300]
        if len(attempts) >= 5:
            raise HTTPException(status_code=429, detail="登录失败次数过多，请稍后再试")
        username = str(payload.get("username") or "")
        password = str(payload.get("password") or "")
        if not (
            hmac.compare_digest(username, auth.username) and auth.verify_password(password)
        ):
            attempts.append(now)
            failed_logins[client] = attempts
            raise HTTPException(status_code=401, detail="用户名或密码错误")
        failed_logins.pop(client, None)
        response = JSONResponse({"status": "ok", "username": auth.username})
        response.set_cookie(
            COOKIE_NAME, auth.issue_session(), max_age=auth.session_ttl_seconds,
            httponly=True, samesite="strict", secure=auth.cookie_secure, path="/",
        )
        return response

    @app.post("/api/auth/logout")
    async def logout(request: Request):
        auth: AuthSettings | None = app.state.auth
        if auth is not None:
            auth.revoke_session(request.cookies.get(COOKIE_NAME))
        response = JSONResponse({"status": "ok"})
        response.delete_cookie(COOKIE_NAME, path="/")
        return response

    @app.get("/api/auth/session")
    async def auth_session() -> dict[str, Any]:
        auth: AuthSettings | None = app.state.auth
        return {"authenticated": auth is not None, "username": auth.username if auth else ""}

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "data_root": str(root), "terminal_supported": True}

    @app.get("/api/tasks")
    async def tasks() -> dict[str, Any]:
        return {
            "tasks": await asyncio.to_thread(prediction_tasks),
            "literature": await asyncio.to_thread(list_literature, root),
        }

    @app.get("/api/nmrnet/status")
    async def nmrnet_status() -> dict:
        return nmrnet.status()

    @app.post("/api/nmrnet/reload", status_code=202)
    async def nmrnet_reload() -> dict:
        await asyncio.to_thread(nmrnet.check_model_assets)
        return nmrnet.status()

    @app.post("/api/nmrnet/start", status_code=202)
    async def nmrnet_start(force: bool = False, payload: dict[str, Any] | None = Body(default=None)) -> dict:
        check_structure_access()
        try:
            task_refs = _task_refs(payload)
            async with app.state.scan_lock:
                return await asyncio.to_thread(nmrnet.start, task_refs, force)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except PredictionBusy as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ModelUnavailable as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/api/nmrnet/stop")
    async def nmrnet_stop() -> dict:
        return nmrnet.stop()

    @app.get("/api/nmrnet/result")
    async def nmrnet_result(ref_id: str, molecule_id: str) -> JSONResponse:
        try:
            result = await asyncio.to_thread(nmrnet.result, ref_id, molecule_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail="找不到该分子的预测结果") from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return JSONResponse(result, headers={"Cache-Control": "no-store"})

    @app.get("/api/nmrnet/result-out")
    async def nmrnet_result_out(ref_id: str, molecule_id: str) -> PlainTextResponse:
        try:
            content = await asyncio.to_thread(nmrnet.result_out, ref_id, molecule_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail="找不到该分子的预测结果") from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return PlainTextResponse(content, headers={"Cache-Control": "no-store"})

    @app.get("/api/nmrnet/shift-log")
    async def nmrnet_shift_log(ref_id: str, molecule_id: str, nucleus: str) -> PlainTextResponse:
        if nucleus not in NUCLEI:
            raise HTTPException(status_code=400, detail="核种必须为 1H 或 13C")
        try:
            content = await asyncio.to_thread(nmrnet.shift_log, ref_id, molecule_id, nucleus)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail="找不到该分子的预测结果") from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return PlainTextResponse(content, headers={"Cache-Control": "no-store"})

    @app.post("/api/nmrnet/export")
    async def nmrnet_export(payload: dict[str, Any] | None = Body(default=None)) -> Response:
        try:
            content, count = await asyncio.to_thread(nmrnet.export, _task_refs(payload))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ModelUnavailable as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return Response(content, media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        headers={"Content-Disposition": 'attachment; filename="nmrnet_results.xlsx"',
                                 "X-Prediction-Count": str(count)})

    @app.post("/api/import/extract-mol")
    async def extract_mol(payload: dict[str, Any] | None = Body(default=None)) -> dict:
        check_structure_access()
        try:
            async with app.state.scan_lock:
                result = await asyncio.to_thread(extract_selected_mol, root, _task_refs(payload))
        except (OSError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {**result, "tasks": await asyncio.to_thread(prediction_tasks)}

    @app.get("/api/settings/compute")
    async def compute_settings() -> dict[str, Any]:
        return await asyncio.to_thread(get_compute_settings, root)

    @app.patch("/api/settings/compute")
    async def save_compute_settings(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(update_compute_settings, root, payload)
        except (OSError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/calculation/status")
    async def calculation_status() -> dict[str, Any]:
        manager: CalculationManager = app.state.calculation
        return manager.status()

    @app.post("/api/calculation/start", status_code=202)
    async def calculation_start(
        force: bool = False,
        mode: str = "full",
        payload: dict[str, Any] | None = Body(default=None),
    ) -> dict[str, Any]:
        if nmrnet.is_busy():
            raise HTTPException(status_code=409, detail="NMRNet 预测运行中")
        if app.state.scan_lock.locked():
            raise HTTPException(status_code=409, detail="任务导入运行中，请稍后再试")
        if app.state.mm_lock.locked():
            raise HTTPException(status_code=409, detail="MM 转化运行中，请稍后再试")
        manager: CalculationManager = app.state.calculation
        try:
            task_refs = _task_refs(payload)
            return manager.start(
                force=force or bool(task_refs), task_refs=task_refs or None, mode=mode
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except CalculationUnavailable as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/api/calculation/prepare-gjf", status_code=200)
    async def calculation_prepare_gjf(
        force: bool = True,
        payload: dict[str, Any] | None = Body(default=None),
    ) -> dict[str, Any]:
        if nmrnet.is_busy():
            raise HTTPException(status_code=409, detail="NMRNet 预测运行中")
        if app.state.scan_lock.locked():
            raise HTTPException(status_code=409, detail="任务导入运行中，请稍后再试")
        if app.state.mm_lock.locked():
            raise HTTPException(status_code=409, detail="MM 转化运行中，请稍后再试")
        manager: CalculationManager = app.state.calculation
        try:
            task_refs = _task_refs(payload)
            return await asyncio.to_thread(
                manager.prepare_gjf, force=force, task_refs=task_refs or None
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except CalculationUnavailable as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/calculation/stop")
    async def calculation_stop() -> dict[str, Any]:
        manager: CalculationManager = app.state.calculation
        return manager.stop()

    @app.post("/api/import/scan")
    async def scan() -> dict[str, Any]:
        lock: asyncio.Lock = app.state.scan_lock
        if lock.locked():
            raise HTTPException(status_code=409, detail="任务导入正在运行")
        if app.state.mm_lock.locked():
            raise HTTPException(status_code=409, detail="MM 转化运行中，暂不能重新导入")
        if calculation_is_busy() or nmrnet.is_busy():
            raise HTTPException(status_code=409, detail="计算队列运行中，暂不能重新导入")
        try:
            summary = await scan_now()
        except (OSError, ValueError) as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        payload = await asyncio.to_thread(summary.to_dict)
        payload["tasks"] = await asyncio.to_thread(nmrnet.task_views, payload["tasks"])
        return payload

    @app.get("/api/mm/status")
    async def mm_status() -> dict[str, Any]:
        return dict(app.state.mm_job)

    @app.post("/api/mm/run", status_code=202)
    async def mm_run(
        force: bool = False,
        payload: dict[str, Any] | None = Body(default=None),
    ) -> dict[str, Any]:
        if nmrnet.is_busy():
            raise HTTPException(status_code=409, detail="NMRNet 预测运行中")
        lock: asyncio.Lock = app.state.mm_lock
        if lock.locked():
            raise HTTPException(status_code=409, detail="MM 转化正在运行")
        if app.state.scan_lock.locked():
            raise HTTPException(status_code=409, detail="任务导入运行中，请稍后再试")
        try:
            task_refs = _task_refs(payload)
            executable = await asyncio.to_thread(validate_moe_configuration)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except MoeUnavailable as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        async def execute() -> None:
            async with lock:
                app.state.mm_job = {
                    "status": "running", "current": 0, "total": 0,
                    "molecule_id": "", "message": "正在准备 MOE/batch",
                }

                def progress(current: int, total: int, molecule_id: str) -> None:
                    app.state.mm_job.update(
                        current=current, total=total, molecule_id=molecule_id,
                        message=f"正在处理 {molecule_id}",
                    )

                try:
                    result = await asyncio.to_thread(
                        run_mm_batch, root, force=force,
                        task_refs=task_refs or None, progress=progress
                    )
                except Exception as exc:
                    app.state.mm_job.update(status="failed", message=str(exc))
                else:
                    app.state.mm_job = {
                        "status": "completed", "current": result.total,
                        "total": result.total, "molecule_id": "",
                        "completed": result.completed, "skipped": result.skipped,
                        "failed": result.failed,
                        "message": f"完成 {result.completed}，跳过 {result.skipped}，失败 {result.failed}",
                    }

        asyncio.create_task(execute())
        return {"status": "started", "executable": str(executable)}

    @app.get("/api/system")
    async def system_metrics() -> dict[str, Any]:
        metrics, devices = await asyncio.gather(
            asyncio.to_thread(_system_metrics, app.state.cpu_sampler.value()),
            asyncio.to_thread(gpu_sampler.value, nmrnet.devices),
        )
        return {**metrics, "gpus": devices}

    @app.get("/api/logs")
    async def logs() -> dict[str, Any]:
        return {"logs": await asyncio.to_thread(_log_files, root, nmrnet.active_log)}

    @app.get("/api/logs/tail")
    async def log_tail(
        path: str = Query(..., min_length=1), lines: int = Query(400, ge=1, le=2000)
    ) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(_tail_log, root, path, lines)
        except (OSError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/terminals")
    async def terminals() -> dict[str, Any]:
        manager: TerminalManager = app.state.terminals
        return {"terminals": [asdict(item) for item in manager.list()]}

    @app.post("/api/terminals", status_code=201)
    async def create_terminal() -> dict[str, Any]:
        manager: TerminalManager = app.state.terminals
        try:
            session = manager.create()
        except TerminalLimitReached as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except TerminalUnavailable as exc:
            raise HTTPException(status_code=501, detail=str(exc)) from exc
        return asdict(session.info)

    @app.delete("/api/terminals/{terminal_id}", status_code=204)
    async def delete_terminal(terminal_id: str) -> None:
        manager: TerminalManager = app.state.terminals
        if manager.get(terminal_id) is None:
            raise HTTPException(status_code=404, detail="终端不存在")
        await manager.remove(terminal_id)

    @app.websocket("/ws/terminals/{terminal_id}")
    async def terminal_socket(websocket: WebSocket, terminal_id: str) -> None:
        auth: AuthSettings | None = app.state.auth
        if auth is not None and not auth.valid_session(websocket.cookies.get(COOKIE_NAME)):
            await websocket.close(code=4401)
            return
        manager: TerminalManager = app.state.terminals
        session = manager.get(terminal_id)
        if session is None:
            await websocket.close(code=4404)
            return
        if session.connected:
            await websocket.close(code=4409)
            return

        await websocket.accept()
        session.connected = True

        async def send_output() -> None:
            while True:
                data = await session.queue.get()
                if data is None:
                    await websocket.send_json({"type": "exit", "code": session.process.poll()})
                    return
                await websocket.send_bytes(data)

        async def receive_input() -> None:
            while True:
                raw = await websocket.receive_text()
                message_type, payload = parse_client_message(raw)
                if message_type == "input":
                    session.write(str(payload.get("data", "")))
                elif message_type == "resize":
                    session.resize(int(payload.get("cols", 80)), int(payload.get("rows", 24)))

        sender = asyncio.create_task(send_output())
        receiver = asyncio.create_task(receive_input())
        try:
            done, pending = await asyncio.wait(
                {sender, receiver}, return_when=asyncio.FIRST_COMPLETED
            )
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            for task in done:
                task.result()
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            session.connected = False
            await manager.remove(terminal_id)

    @app.on_event("startup")
    async def startup() -> None:
        await asyncio.to_thread(nmrnet.initialize)

    @app.on_event("shutdown")
    async def shutdown() -> None:
        app.state.cpu_sampler.close()
        app.state.calculation.close()
        await asyncio.to_thread(nmrnet.close)
        await app.state.terminals.close_all()

    app.mount("/", StaticFiles(directory=str(frontend), html=True), name="frontend")
    return app


def serve(frontend_dir: Path, data_root: Path, host: str, port: int) -> None:
    app = create_app(frontend_dir, data_root)
    display_host = host
    if host in {"0.0.0.0", "::"}:
        display_host = "127.0.0.1"
        try:
            if "microsoft" in Path("/proc/version").read_text(errors="ignore").lower():
                addresses = subprocess.check_output(["hostname", "-I"], text=True).split()
                if addresses:
                    display_host = addresses[0]
        except (OSError, subprocess.SubprocessError):
            pass
    print(f"启动完成： http://{display_host}:{port}")
    print(f"数据目录： {data_root.resolve()}")
    print("按 Ctrl+C 停止服务。")
    uvicorn.run(app, host=host, port=port, log_level="warning")
