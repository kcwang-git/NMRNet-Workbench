from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
import os
from pathlib import Path
import signal
import subprocess
import uuid


class TerminalUnavailable(RuntimeError):
    pass


class TerminalLimitReached(RuntimeError):
    pass


@dataclass(frozen=True)
class TerminalInfo:
    id: str
    name: str
    cwd: str
    shell: str


class TerminalSession:
    def __init__(self, number: int, cwd: Path) -> None:
        if os.name != "posix":
            raise TerminalUnavailable("交互终端只能在 Linux/WSL 中运行")

        import fcntl
        import pty

        self.id = uuid.uuid4().hex
        self.name = f"终端 {number}"
        self.cwd = cwd
        self.loop = asyncio.get_running_loop()
        self.queue: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=1024)
        self.closed = False
        self.connected = False

        configured_shell = os.environ.get("SHELL", "")
        self.shell = configured_shell if Path(configured_shell).is_file() else "/bin/bash"
        master_fd, slave_fd = pty.openpty()
        self.master_fd = master_fd
        flags = fcntl.fcntl(master_fd, fcntl.F_GETFL)
        fcntl.fcntl(master_fd, fcntl.F_SETFL, flags | os.O_NONBLOCK)

        environment = os.environ.copy()
        environment.update(
            {
                "TERM": "xterm-256color",
                "COLORTERM": "truecolor",
                "NMR_WORKBENCH_TERMINAL": "1",
            }
        )
        shell_args = [self.shell, "-l"]
        startup_fd: int | None = None
        pass_fds: tuple[int, ...] = ()
        if Path(self.shell).name == "bash":
            startup_fd, startup_writer = os.pipe()
            startup_script = (
                'if [[ -r "$HOME/.bashrc" ]]; then source "$HOME/.bashrc"; fi\n'
                'export LS_COLORS="${LS_COLORS:+${LS_COLORS}:}'
                'ow=01;36:tw=01;36"\n'
                "printf '\\033[2J\\033[H'\n"
            )
            os.write(startup_writer, startup_script.encode("utf-8"))
            os.close(startup_writer)
            shell_args = [
                self.shell,
                "--noprofile",
                "--rcfile",
                f"/dev/fd/{startup_fd}",
                "-i",
            ]
            pass_fds = (startup_fd,)
        try:
            self.process = subprocess.Popen(
                shell_args,
                stdin=slave_fd,
                stdout=slave_fd,
                stderr=slave_fd,
                cwd=str(cwd),
                env=environment,
                start_new_session=True,
                close_fds=True,
                pass_fds=pass_fds,
            )
        finally:
            os.close(slave_fd)
            if startup_fd is not None:
                os.close(startup_fd)
        self.loop.add_reader(self.master_fd, self._read_ready)

    @property
    def info(self) -> TerminalInfo:
        return TerminalInfo(self.id, self.name, str(self.cwd), self.shell)

    def _read_ready(self) -> None:
        if self.closed:
            return
        try:
            data = os.read(self.master_fd, 65536)
        except BlockingIOError:
            return
        except OSError:
            data = b""
        if not data:
            self._stop_reader()
            try:
                self.queue.put_nowait(None)
            except asyncio.QueueFull:
                pass
            return
        try:
            self.queue.put_nowait(data)
        except asyncio.QueueFull:
            # Keep the terminal responsive if a disconnected client stops reading.
            try:
                self.queue.get_nowait()
                self.queue.put_nowait(data)
            except (asyncio.QueueEmpty, asyncio.QueueFull):
                pass

    def _stop_reader(self) -> None:
        try:
            self.loop.remove_reader(self.master_fd)
        except (OSError, RuntimeError):
            pass

    def write(self, data: str) -> None:
        if not self.closed:
            os.write(self.master_fd, data.encode("utf-8"))

    def resize(self, cols: int, rows: int) -> None:
        if self.closed:
            return
        import fcntl
        import struct
        import termios

        safe_cols = max(2, min(int(cols), 500))
        safe_rows = max(2, min(int(rows), 300))
        size = struct.pack("HHHH", safe_rows, safe_cols, 0, 0)
        fcntl.ioctl(self.master_fd, termios.TIOCSWINSZ, size)

    async def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self._stop_reader()
        try:
            self.queue.put_nowait(None)
        except asyncio.QueueFull:
            pass
        try:
            os.close(self.master_fd)
        except OSError:
            pass

        if self.process.poll() is None:
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass
            try:
                await asyncio.wait_for(asyncio.to_thread(self.process.wait), timeout=1.5)
            except asyncio.TimeoutError:
                try:
                    os.killpg(self.process.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
                await asyncio.to_thread(self.process.wait)


class TerminalManager:
    def __init__(self, cwd: Path, max_sessions: int = 4) -> None:
        self.cwd = cwd.resolve()
        self.max_sessions = max_sessions
        self.sessions: dict[str, TerminalSession] = {}
        self.next_number = 1

    def create(self) -> TerminalSession:
        if len(self.sessions) >= self.max_sessions:
            raise TerminalLimitReached(f"最多同时打开 {self.max_sessions} 个终端")
        session = TerminalSession(self.next_number, self.cwd)
        self.next_number += 1
        self.sessions[session.id] = session
        return session

    def get(self, terminal_id: str) -> TerminalSession | None:
        return self.sessions.get(terminal_id)

    async def remove(self, terminal_id: str) -> None:
        session = self.sessions.pop(terminal_id, None)
        if session is not None:
            await session.close()

    async def close_all(self) -> None:
        for terminal_id in list(self.sessions):
            await self.remove(terminal_id)

    def list(self) -> list[TerminalInfo]:
        return [session.info for session in self.sessions.values()]


def parse_client_message(raw: str) -> tuple[str, dict]:
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return "input", {"data": raw}
    if not isinstance(payload, dict):
        return "invalid", {}
    return str(payload.get("type", "invalid")), payload
