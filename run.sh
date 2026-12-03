#!/usr/bin/env bash
set -euo pipefail

WORKSPACE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${WORKSPACE_DIR}/sites"
DEFAULT_DATA_ROOT="${NMR_WORKBENCH_DATA_ROOT:-${WORKSPACE_DIR}/data}"
DEFAULT_SERVE_HOST="127.0.0.1"
# Recent WSL installations can lose Windows' loopback forwarding after a
# networking restart.  Binding all WSL interfaces keeps the local Windows
# browser reachable at 127.0.0.1 while native Linux remains loopback-only.
if grep -qiE 'microsoft|wsl' /proc/version 2>/dev/null; then
  DEFAULT_SERVE_HOST="0.0.0.0"
fi
RUNTIME_DIR="${PROJECT_DIR}/.runtime"
DEPS_DIR="${RUNTIME_DIR}/site-packages"
PIP_ZIPAPP="${RUNTIME_DIR}/pip.pyz"
DEPS_MARKER="${RUNTIME_DIR}/dependencies.version"
INSTALL_LOG="${RUNTIME_DIR}/dependency-install.log"
DEPS_SPEC_VERSION="2026-11-12-1"
export PYTHONPATH="${PROJECT_DIR}/src:${DEPS_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONDONTWRITEBYTECODE=1

# Keep machine-readable commands (import/scan) clean: progress messages go to
# stderr while the command result remains valid JSON on stdout.
printf '\n核磁计算控制台\n' >&2
echo "[1/3] 正在检查运行环境..." >&2

dependencies_healthy=false
if [[ -f "${DEPS_MARKER}" ]] \
  && grep -qxF "${DEPS_SPEC_VERSION}" "${DEPS_MARKER}" \
  && python3 -c "import fastapi, pydantic, pydantic_core, psutil, uvicorn" >/dev/null 2>&1; then
  dependencies_healthy=true
fi

if [[ "${dependencies_healthy}" == false ]]; then
  echo "[2/3] 首次运行，正在准备必要组件..." >&2
  mkdir -p "${RUNTIME_DIR}"
  : > "${INSTALL_LOG}"
  if [[ ! -f "${PIP_ZIPAPP}" ]]; then
    if ! curl -fsSL "https://bootstrap.pypa.io/pip/pip.pyz" -o "${PIP_ZIPAPP}" >> "${INSTALL_LOG}" 2>&1; then
      echo "组件下载失败，请检查网络连接。" >&2
      echo "详细信息：${INSTALL_LOG}" >&2
      exit 1
    fi
  fi

  INSTALL_DIR="$(mktemp -d "${RUNTIME_DIR}/site-packages.tmp.XXXXXX")"
  cleanup_runtime_install() {
    if [[ -n "${INSTALL_DIR:-}" && -d "${INSTALL_DIR}" ]]; then
      rm -rf -- "${INSTALL_DIR}"
    fi
  }
  trap cleanup_runtime_install EXIT

  if ! python3 "${PIP_ZIPAPP}" install --disable-pip-version-check --target "${INSTALL_DIR}" \
    "fastapi>=0.115,<1" "psutil>=6,<8" "uvicorn[standard]>=0.34,<1" \
    >> "${INSTALL_LOG}" 2>&1; then
    echo "组件安装失败，错误摘要：" >&2
    tail -n 12 "${INSTALL_LOG}" >&2
    echo "完整日志：${INSTALL_LOG}" >&2
    exit 1
  fi

  if ! PYTHONPATH="${PROJECT_DIR}/src:${INSTALL_DIR}" python3 -c \
    "from pydantic_core import ArgsKwargs; import fastapi, pydantic, psutil, uvicorn" \
    >> "${INSTALL_LOG}" 2>&1; then
    echo "组件校验失败，错误摘要：" >&2
    tail -n 12 "${INSTALL_LOG}" >&2
    echo "完整日志：${INSTALL_LOG}" >&2
    exit 1
  fi

  rm -rf -- "${DEPS_DIR}"
  mv -- "${INSTALL_DIR}" "${DEPS_DIR}"
  INSTALL_DIR=""
  printf '%s\n' "${DEPS_SPEC_VERSION}" > "${DEPS_MARKER}"
  trap - EXIT
  echo "[2/3] 运行环境准备完成。" >&2
else
  echo "[2/3] 运行环境已就绪。" >&2
fi

if [[ $# -eq 0 ]]; then
  set -- serve --host "${DEFAULT_SERVE_HOST}" --data-root "${DEFAULT_DATA_ROOT}"
elif [[ "$1" == "serve" || "$1" == "scan" || "$1" == "import" ]]; then
  has_data_root=false
  has_host=false
  for argument in "$@"; do
    if [[ "${argument}" == "--data-root" || "${argument}" == --data-root=* ]]; then
      has_data_root=true
    fi
    if [[ "${argument}" == "--host" || "${argument}" == --host=* ]]; then
      has_host=true
    fi
  done
  if [[ "${has_data_root}" == false ]]; then
    command_name="$1"
    shift
    set -- "${command_name}" --data-root "${DEFAULT_DATA_ROOT}" "$@"
  fi
  if [[ "$1" == "serve" && "${has_host}" == false ]]; then
    command_name="$1"
    shift
    set -- "${command_name}" --host "${DEFAULT_SERVE_HOST}" "$@"
  fi
fi

if [[ "$1" == "serve" ]]; then
  echo "[3/3] 正在启动网页服务..." >&2
else
  echo "[3/3] 正在执行任务..." >&2
fi

exec python3 -m nmr_workbench "$@"
