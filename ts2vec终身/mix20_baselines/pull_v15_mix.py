"""Copy each finished mixed-split v15 result home, then remove the remote copy.

The SSH password is read from AUTODL_SSH_PW. It is not stored in this file.
The baseline result notes are not rewritten.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import paramiko

HERE = Path(__file__).resolve().parent
LIFE = HERE.parent
LOCAL = LIFE / "runs" / "v15_mix2026"
REPORT = LIFE / "结果_v15_mix2026.md"
HOST = "connect.bjb2.seetacloud.com"
PORT = 34589
USER = "root"
POLL_SECONDS = 30

REMOTE_SCAN = r"""
import json
from pathlib import Path
root = Path("/root/autodl-tmp/mix20/OpenTFD")
life = next(path for path in root.iterdir() if (path / "loop.py").is_file() and (path / "run_v15_all.py").is_file())
runs = life / "runs" / "v15_mix2026"
files = []
if runs.exists():
    for path in sorted(item for item in runs.rglob("*") if item.is_file()):
        files.append({"path": str(path), "rel": path.relative_to(runs).as_posix(), "size": path.stat().st_size})
print(json.dumps({"runs": str(runs), "files": files}, ensure_ascii=False))
"""


def connect() -> paramiko.SSHClient:
    password = os.environ.get("AUTODL_SSH_PW", "")
    if not password:
        raise SystemExit("AUTODL_SSH_PW is not set")
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(
        HOST, port=PORT, username=USER, password=password, timeout=30, banner_timeout=30, auth_timeout=30,
    )
    return client


def remote_json(client: paramiko.SSHClient, script: str) -> dict:
    stdin, stdout, stderr = client.exec_command("/root/miniconda3/bin/python -", timeout=120)
    stdin.write(script.encode("utf-8"))
    stdin.channel.shutdown_write()
    text = stdout.read().decode("utf-8")
    error = stderr.read().decode("utf-8", "replace")
    status = stdout.channel.recv_exit_status()
    if status != 0:
        raise RuntimeError(error.strip() or text.strip() or f"remote python exited {status}")
    return json.loads(text)


def remote_text(client: paramiko.SSHClient, command: str) -> str:
    stdin, stdout, stderr = client.exec_command(command, timeout=60)
    text = stdout.read().decode("utf-8", "replace")
    error = stderr.read().decode("utf-8", "replace")
    status = stdout.channel.recv_exit_status()
    if status != 0:
        raise RuntimeError(error.strip() or text.strip() or f"remote command exited {status}")
    return text


def training_running(client: paramiko.SSHClient) -> bool:
    text = remote_text(client, "ps -eo args | grep '[r]un_v15_mix_search.py' || true")
    return "run_v15_mix_search.py" in text


def pull_once(client: paramiko.SSHClient) -> dict:
    listing = remote_json(client, REMOTE_SCAN)
    sftp = client.open_sftp()
    try:
        for item in listing["files"]:
            destination = LOCAL / Path(item["rel"])
            if destination.is_file() and destination.stat().st_size == item["size"]:
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_suffix(destination.suffix + ".part")
            sftp.get(item["path"], str(temporary))
            if temporary.stat().st_size != item["size"]:
                temporary.unlink(missing_ok=True)
                raise RuntimeError(f"size mismatch {item['rel']}")
            temporary.replace(destination)
            print(f"pulled {item['rel']}", flush=True)
    finally:
        sftp.close()
    return listing


def _complete(listing: dict) -> bool:
    if not listing["files"]:
        return False
    for item in listing["files"]:
        destination = LOCAL / Path(item["rel"])
        if not destination.is_file() or destination.stat().st_size != item["size"]:
            return False
    best = LOCAL / "best.json"
    return best.is_file() and any(item["rel"] == "best.json" for item in listing["files"])


def main() -> None:
    LOCAL.mkdir(parents=True, exist_ok=True)
    misses = 0
    listing = {"runs": "", "files": []}
    while True:
        try:
            client = connect()
            try:
                listing = pull_once(client)
                running = training_running(client)
                if _complete(listing) and not running:
                    remote_text(client, f"rm -rf -- {listing['runs']}")
                    print("removed remote results", flush=True)
                    break
                if running or (LOCAL / "best.json").is_file():
                    misses = 0
                else:
                    misses += 1
                    print(f"search not running, miss {misses}", flush=True)
                    if misses >= 3:
                        log = remote_text(client, "tail -n 40 /root/autodl-tmp/mix20/v15_mix_search.log || true")
                        print(log, flush=True)
                        raise SystemExit(1)
            finally:
                client.close()
        except SystemExit:
            raise
        except Exception as exc:
            print(f"pull retry {type(exc).__name__}: {exc}", flush=True)
        time.sleep(POLL_SECONDS)
    sys.path.insert(0, str(LIFE))
    from run_v15_mix_search import render_report

    best = json.loads((LOCAL / "best.json").read_text(encoding="utf-8"))
    REPORT.write_text(render_report(best), encoding="utf-8")
    print(f"wrote {REPORT.name} six {best['six_mean']:.4f} config {best['config']}", flush=True)


if __name__ == "__main__":
    main()
