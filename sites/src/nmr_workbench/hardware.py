from __future__ import annotations

import csv
from functools import lru_cache
import os
from pathlib import Path
import platform
import re
import subprocess
import threading
import time


def _read(path: Path) -> str:
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def _number(value: str) -> float | None:
    try:
        return float(value)
    except ValueError:
        return None


def _command(arguments: list[str]) -> str:
    try:
        return subprocess.check_output(arguments, text=True, stderr=subprocess.DEVNULL,
                                       timeout=2, env={**os.environ, "LC_ALL": "C"})
    except (OSError, subprocess.SubprocessError):
        return ""


@lru_cache(maxsize=1)
def cpu_model() -> str | None:
    for line in _read(Path("/proc/cpuinfo")).splitlines():
        key, _, value = line.partition(":")
        if key.strip() in {"model name", "Hardware"} and value.strip():
            return value.strip()
    return platform.processor() or None


def _nvidia_devices() -> list[dict]:
    output = _command(["nvidia-smi", "--format=csv,noheader,nounits", "--query-gpu="
                       "name,memory.total,memory.used,utilization.gpu,temperature.gpu,power.draw"])
    rows = csv.reader(output.splitlines(), skipinitialspace=True)
    return [
        dict(name=name.strip(), memory_total_mib=_number(total), memory_used_mib=_number(used),
             utilization_percent=_number(util), temperature_c=_number(temp), power_w=_number(power))
        for name, total, used, util, temp, power in (row for row in rows if len(row) == 6)
    ]


@lru_cache(maxsize=32)
def _pci_name(slot: str) -> str:
    output = _command(["lspci", "-D", "-s", slot]).strip()
    return output.partition(": ")[2].split(" (rev ", 1)[0]


def _drm_devices(skip_nvidia: bool) -> list[dict]:
    devices = []
    for card in sorted(Path("/sys/class/drm").glob("card*")):
        if not re.fullmatch(r"card\d+", card.name):
            continue
        device = (card / "device").resolve()
        vendor = _read(device / "vendor")
        if not vendor or (skip_nvidia and vendor == "0x10de"):
            continue
        total = _number(_read(device / "mem_info_vram_total"))
        used = _number(_read(device / "mem_info_vram_used"))
        temp = _number(_read(next(device.glob("hwmon/hwmon*/temp1_input"), device / "temp1_input")))
        power = _number(_read(next(device.glob("hwmon/hwmon*/power1_average"), device / "power1_average")))
        devices.append(dict(
            name=_pci_name(device.name) or f"GPU {vendor}:{_read(device / 'device')} ({device.name})",
            memory_total_mib=total / 1024**2 if total is not None else None,
            memory_used_mib=used / 1024**2 if used is not None else None,
            utilization_percent=_number(_read(device / "gpu_busy_percent")),
            temperature_c=round(temp / 1000, 1) if temp is not None else None,
            power_w=round(power / 10**6, 1) if power is not None else None,
        ))
    return devices


class GpuSampler:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sampled_at = float("-inf")
        self._devices: list[dict] = []

    def value(self, cuda_devices: list[dict]) -> list[dict]:
        with self._lock:
            if time.monotonic() - self._sampled_at >= 1:
                nvidia = _nvidia_devices()
                self._devices = nvidia + _drm_devices(bool(nvidia))
                self._sampled_at = time.monotonic()
            sm_counts = {item["name"]: item["sm_count"] for item in cuda_devices}
            return [{**item, "sm_count": sm_counts.get(item["name"])} for item in self._devices]
