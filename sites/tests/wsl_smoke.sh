#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
WORKSPACE_DIR="$(cd -- "${PROJECT_DIR}/.." && pwd)"
TEST_DIR="$(mktemp -d /tmp/nmr-workbench-test.XXXXXX)"
SERVER_PID=""
CALC_PID=""

cleanup() {
  if [[ -n "${SERVER_PID}" ]]; then
    kill "${SERVER_PID}" 2>/dev/null || true
    wait "${SERVER_PID}" 2>/dev/null || true
  fi
  if [[ -n "${CALC_PID}" ]]; then
    kill "${CALC_PID}" 2>/dev/null || true
    wait "${CALC_PID}" 2>/dev/null || true
  fi
  if [[ "${TEST_DIR}" == /tmp/nmr-workbench-test.* ]]; then
    rm -rf -- "${TEST_DIR}"
  fi
}
trap cleanup EXIT

cd "${PROJECT_DIR}"
export PYTHONPATH="${PROJECT_DIR}/src"

bash "${WORKSPACE_DIR}/run.sh" import \
  "${WORKSPACE_DIR}/data/10/10.xlsx" \
  --data-root "${TEST_DIR}" > "${TEST_DIR}/import.json"

python3 - "${TEST_DIR}" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
data = json.loads((root / "import.json").read_text())
mol_files = list((root / "10").glob("*/*.mol"))
assert data["total"] == 15, data
assert data["created"] == 15, data
assert len(mol_files) == 15, len(mol_files)
assert all("M  END" in path.read_text() for path in mol_files)
assert not (root / "10" / "import-manifest.json").exists()
print(f"import_ok total={data['total']} mol_files={len(mol_files)}")
PY

ln -s /bin/sleep "${TEST_DIR}/g16"
"${TEST_DIR}/g16" 30 > "${TEST_DIR}/10/10-6a/10-6a.log" 2>&1 &
CALC_PID=$!

bash "${WORKSPACE_DIR}/run.sh" serve \
  --data-root "${TEST_DIR}" \
  --host 127.0.0.1 \
  --port 8765 \
  --no-open > "${TEST_DIR}/server.log" 2>&1 &
SERVER_PID=$!

for _ in {1..100}; do
  if curl -fsS http://127.0.0.1:8765/api/health > "${TEST_DIR}/health.json" 2>/dev/null; then
    break
  fi
  sleep 0.1
done

curl -fsS http://127.0.0.1:8765/ > "${TEST_DIR}/index.html"
curl -fsS -X POST http://127.0.0.1:8765/api/import/scan > "${TEST_DIR}/scan.json"
curl -fsS http://127.0.0.1:8765/api/tasks > "${TEST_DIR}/tasks.json"
curl -fsS http://127.0.0.1:8765/api/system > "${TEST_DIR}/system.json"
curl -fsS http://127.0.0.1:8765/api/logs > "${TEST_DIR}/logs.json"

PYTHONPATH="${PROJECT_DIR}/src:${PROJECT_DIR}/.runtime/site-packages" python3 - <<'PY'
import json
import urllib.request
from websockets.sync.client import connect

request = urllib.request.Request("http://127.0.0.1:8765/api/terminals", method="POST")
with urllib.request.urlopen(request) as response:
    terminal = json.load(response)

output = bytearray()
with connect(f"ws://127.0.0.1:8765/ws/terminals/{terminal['id']}") as websocket:
    websocket.send(json.dumps({"type": "input", "data": "printf '__WEB_TERMINAL_OK__\\n'\n"}))
    for _ in range(20):
        message = websocket.recv(timeout=2)
        if isinstance(message, bytes):
            output.extend(message)
        if b"__WEB_TERMINAL_OK__" in output:
            break

assert b"__WEB_TERMINAL_OK__" in output, output
print("terminal_ok")
PY

kill "${SERVER_PID}"
wait "${SERVER_PID}" || true
SERVER_PID=""

python3 - "${TEST_DIR}" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
health = json.loads((root / "health.json").read_text())
scan = json.loads((root / "scan.json").read_text())
tasks = json.loads((root / "tasks.json").read_text())
system = json.loads((root / "system.json").read_text())
logs = json.loads((root / "logs.json").read_text())
html = (root / "index.html").read_text()
assert health["status"] == "ok"
assert scan["found"] == 1, scan
assert len(tasks["tasks"]) == 15, len(tasks["tasks"])
assert (root / ".nmr-workbench" / "state.sqlite3").exists()
assert "cpu_percent" in system
assert system["logical_cores"] > 0
assert system["threads"] > 0
assert system["memory_total_gb"] > 0
assert system["memory_available_gb"] > 0
assert system["memory_used_gb"] >= 0
assert "calculation_processes" in system
assert system["calculation_processes"] >= 1
assert logs["logs"][0]["path"] == "10/10-6a/10-6a.log", logs
assert logs["logs"][0]["active"] is True, logs
assert "NMR Workbench" in html
print(f"server_ok health={health['status']} tasks={len(tasks['tasks'])}")
PY
