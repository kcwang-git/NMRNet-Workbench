from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
import webbrowser

from .importer import import_workbook
from .scanner import scan_data_root
from .xlsx_reader import WorkbookReadError


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FRONTEND = PROJECT_ROOT / "dist"


def _browser_host(host: str) -> str:
    """Choose a Windows-reachable URL when the server runs under WSL."""

    if host not in {"0.0.0.0", "::"}:
        return host
    try:
        if "microsoft" in Path("/proc/version").read_text(errors="ignore").lower():
            addresses = subprocess.check_output(["hostname", "-I"], text=True).split()
            if addresses:
                return addresses[0]
    except (OSError, subprocess.SubprocessError):
        pass
    return "127.0.0.1"


def _open_browser(url: str) -> None:
    time.sleep(0.5)
    try:
        if "microsoft" in Path("/proc/version").read_text(errors="ignore").lower():
            subprocess.Popen(
                ["powershell.exe", "-NoProfile", "-Command", "Start-Process", url],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return
    except OSError:
        pass
    webbrowser.open(url)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nmr-workbench",
        description="Import NMR reference workbooks and run the local web console.",
    )
    subparsers = parser.add_subparsers(dest="command")

    import_parser = subparsers.add_parser(
        "import", help="create reference/molecule folders and extract MOL files"
    )
    import_parser.add_argument("workbook", type=Path)
    import_parser.add_argument("--data-root", type=Path, default=Path.cwd())
    import_parser.add_argument("--ref-id")
    import_parser.add_argument("--force", action="store_true")
    import_parser.add_argument("--dry-run", action="store_true")

    scan_parser = subparsers.add_parser(
        "scan", help="synchronize literature folders such as 13 or 13s with the task database"
    )
    scan_parser.add_argument("--data-root", type=Path, default=Path.cwd())

    serve_parser = subparsers.add_parser("serve", help="start the local web console")
    serve_parser.add_argument("--data-root", type=Path, default=Path.cwd())
    serve_parser.add_argument("--frontend", type=Path, default=DEFAULT_FRONTEND)
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8000)
    serve_parser.add_argument("--no-open", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command is None:
        args = parser.parse_args(["serve"])
    command = args.command

    if command == "import":
        try:
            result = import_workbook(
                args.workbook,
                args.data_root,
                reference_id=args.ref_id,
                force=args.force,
                dry_run=args.dry_run,
            )
        except (WorkbookReadError, OSError, ValueError) as exc:
            print(f"Import failed: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
        return 1 if result.failed else 0

    if command == "scan":
        try:
            result = scan_data_root(args.data_root)
        except (OSError, ValueError) as exc:
            print(f"Scan failed: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
        return 1 if result.failed else 0

    if command == "serve":
        # Keep import/scan usable even when optional Web dependencies are not installed.
        from .server import serve

        frontend = args.frontend
        if not frontend.joinpath("index.html").is_file():
            print(f"Frontend index.html not found: {frontend}", file=sys.stderr)
            return 2
        url_host = _browser_host(args.host)
        url = f"http://{url_host}:{args.port}"
        if not args.no_open and sys.stdout.isatty():
            threading.Thread(target=_open_browser, args=(url,), daemon=True).start()
        serve(frontend, args.data_root, args.host, args.port)
        return 0

    parser.print_help()
    return 2

