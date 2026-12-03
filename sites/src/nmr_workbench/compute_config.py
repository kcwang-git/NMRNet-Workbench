from __future__ import annotations

import math
import os
import re
from typing import Any

import psutil


DEFAULT_COMPUTE_SETTINGS: dict[str, Any] = {
    "gaussian_executable": "g16",
    "nproc_shared": 4,
    "memory_gb": 8.0,
    "opt_method": "B3LYP",
    "opt_basis": "6-311+G(2d,p)",
    "nmr_method": "B3LYP",
    "nmr_basis": "6-311+G(2d,p)",
    "charge": 0,
    "multiplicity": 1,
    "default_solvent": "",
    "require_solvent_for_nmr": False,
}

_ROUTE_TOKEN = re.compile(r"^[A-Za-z0-9+()_,*/=\-]+$")


def host_resource_limits() -> dict[str, int | float]:
    """Return the resource range that is valid on the current host."""

    logical_cores = psutil.cpu_count(logical=True) or os.cpu_count() or 1
    total_memory_gb = psutil.virtual_memory().total / 1024**3
    return {
        "min_nproc_shared": 1,
        "max_nproc_shared": max(1, int(logical_cores)),
        "min_memory_gb": 0.1,
        "max_memory_gb": max(0.1, math.floor(total_memory_gb * 100) / 100),
    }


def validate_host_resources(settings: dict[str, Any]) -> None:
    """Reject settings that ask Gaussian for more than this machine owns."""

    limits = host_resource_limits()
    if settings["nproc_shared"] > limits["max_nproc_shared"]:
        raise ValueError(
            f"内核数不能超过本机逻辑核心数 {limits['max_nproc_shared']}"
        )
    if settings["memory_gb"] > limits["max_memory_gb"]:
        raise ValueError(
            f"内存不能超过本机总内存 {limits['max_memory_gb']:g} GB"
        )


def clamp_settings_to_host(settings: dict[str, Any]) -> dict[str, Any]:
    """Make persisted legacy settings safe when hardware has changed."""

    result = dict(settings)
    limits = host_resource_limits()
    result["nproc_shared"] = min(
        int(result["nproc_shared"]), int(limits["max_nproc_shared"])
    )
    result["memory_gb"] = min(
        float(result["memory_gb"]), float(limits["max_memory_gb"])
    )
    return result


def _text(value: Any, field: str, default: str, *, max_length: int = 160) -> str:
    result = str(value if value is not None else default).strip()
    if not result:
        result = default
    if "\n" in result or "\r" in result or len(result) > max_length:
        raise ValueError(f"{field} 格式无效")
    return result


def _route_token(value: Any, field: str, default: str) -> str:
    result = _text(value, field, default, max_length=80)
    if not _ROUTE_TOKEN.fullmatch(result):
        raise ValueError(f"{field} 只能包含方法/基组名称字符")
    return result


def normalize_compute_settings(values: dict[str, Any] | None = None) -> dict[str, Any]:
    """Validate settings before they are persisted or put into a Gaussian input."""

    incoming = values or {}
    result = dict(DEFAULT_COMPUTE_SETTINGS)
    result["gaussian_executable"] = _text(
        incoming.get("gaussian_executable"),
        "Gaussian 可执行文件",
        str(DEFAULT_COMPUTE_SETTINGS["gaussian_executable"]),
        max_length=512,
    )
    for field in ("opt_method", "nmr_method"):
        result[field] = _route_token(incoming.get(field), field, str(result[field]))
    for field in ("opt_basis", "nmr_basis"):
        result[field] = _route_token(incoming.get(field), field, str(result[field]))

    try:
        result["nproc_shared"] = int(incoming.get("nproc_shared", result["nproc_shared"]))
    except (TypeError, ValueError) as exc:
        raise ValueError("逻辑内核数必须是整数") from exc
    if not 1 <= result["nproc_shared"] <= 4096:
        raise ValueError("逻辑内核数必须在 1 到 4096 之间")

    try:
        result["memory_gb"] = float(incoming.get("memory_gb", result["memory_gb"]))
    except (TypeError, ValueError) as exc:
        raise ValueError("内存必须是数字，单位为 GB") from exc
    if not 0.1 <= result["memory_gb"] <= 4096:
        raise ValueError("内存必须在 0.1 到 4096 GB 之间")
    result["memory_gb"] = round(result["memory_gb"], 2)

    try:
        result["charge"] = int(incoming.get("charge", result["charge"]))
        result["multiplicity"] = int(incoming.get("multiplicity", result["multiplicity"]))
    except (TypeError, ValueError) as exc:
        raise ValueError("电荷和自旋多重度必须是整数") from exc
    if result["multiplicity"] < 1:
        raise ValueError("自旋多重度必须大于等于 1")

    result["default_solvent"] = _text(
        incoming.get("default_solvent"), "默认溶剂", "", max_length=80
    )
    result["require_solvent_for_nmr"] = bool(
        incoming.get("require_solvent_for_nmr", result["require_solvent_for_nmr"])
    )
    return result


def default_settings_with_host_resources() -> dict[str, Any]:
    """Choose conservative first-run defaults without reserving the whole node."""

    return clamp_settings_to_host(normalize_compute_settings())
