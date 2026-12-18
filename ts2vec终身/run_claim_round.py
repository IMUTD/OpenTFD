"""Start the five claim ablations after the gate shell exits."""

from __future__ import annotations

import ctypes
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
GATE_PID = 22116
ARMS = ["no_discover", "oracle_k", "no_memory", "static_quota", "no_confirm"]


def _alive(pid: int) -> bool:
    handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
    if not handle:
        return False
    ctypes.windll.kernel32.CloseHandle(handle)
    return True


def _command(pid: int) -> str:
    result = subprocess.run(
        [
            "powershell", "-NoProfile", "-Command",
            f"(Get-CimInstance Win32_Process -Filter 'ProcessId={pid}').CommandLine",
        ],
        capture_output=True, text=True,
    )
    return result.stdout or ""


def _is_gate(pid: int) -> bool:
    command = _command(pid)
    if "--gate" in command and "run.py" in command:
        return True
    marker = "-File "
    start = command.find(marker)
    if start < 0:
        return False
    script = command[start + len(marker):].strip().strip('"')
    path = Path(script)
    if not path.is_file():
        return False
    text = path.read_text(encoding="utf-8", errors="replace")
    return "--gate" in text and "fill_gate_report.py" in text


def main() -> int:
    if _alive(GATE_PID):
        if not _is_gate(GATE_PID):
            print("pid 22116 is not the gate shell", flush=True)
            print(_command(GATE_PID), flush=True)
            return 2
        print(f"waiting for gate pid {GATE_PID}", flush=True)
        while _alive(GATE_PID):
            time.sleep(30)
        print("gate process exited", flush=True)
    else:
        print("gate process already exited", flush=True)
    for arm in ARMS:
        print(f"start {arm}", flush=True)
        result = subprocess.run([sys.executable, "-u", "run.py", "--ablation", arm], cwd=ROOT)
        if result.returncode != 0:
            print(f"{arm} failed {result.returncode}", flush=True)
            return int(result.returncode)
    result = subprocess.run([sys.executable, "-u", "fill_claim_report.py"], cwd=ROOT)
    if result.returncode != 0:
        print(f"report failed {result.returncode}", flush=True)
    else:
        print("claim round finished", flush=True)
    return int(result.returncode)


if __name__ == "__main__":
    sys.exit(main())
