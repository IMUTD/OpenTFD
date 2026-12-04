"""Pull each finished dataset home, then delete it on the remote.

The SSH password is read from AUTODL_SSH_PW. It is not stored in this file.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import paramiko

HERE = Path(__file__).resolve().parent
OPEN = HERE.parents[1]
TASK = OPEN.parent / "sysbaseline" / "task-sys"
sys.path.insert(0, str(OPEN))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(TASK))

from mix20_baselines.report_mix import write_report

HOST = "connect.bjb2.seetacloud.com"
PORT = 34589
USER = "root"
RUNS = HERE.parent / "runs_mix20_baselines"
REPORT = HERE.parent / "结果_mix20_baselines.md"
POLL_SECONDS = 20
ALREADY_LOCAL = [
    ("promptccd", "Fungi"),
    ("promptccd", "GestureMidAirD1"),
    ("promptccd", "SwedishLeaf"),
    ("promptccd", "CharacterTrajectories"),
]

REMOTE_SCAN = r"""
import json
from pathlib import Path
root = Path("/root/autodl-tmp/mix20/OpenTFD")
life = next(path for path in root.iterdir() if (path / "mix20_baselines" / "run_mix.py").is_file())
runs = life / "runs_mix20_baselines"
ready = []
if runs.exists():
    for method_dir in sorted(path for path in runs.iterdir() if path.is_dir()):
        if method_dir.name in {"split", "done"}:
            continue
        for dataset_dir in sorted(path for path in method_dir.iterdir() if path.is_dir()):
            complete = all((dataset_dir / f"s{session}.npz").is_file() for session in range(5))
            complete = complete and (dataset_dir / "process.json").is_file() and (dataset_dir / "result.md").is_file()
            if complete and not (dataset_dir / "promptccd_store").exists():
                names = ["process.json", "result.md"] + [f"s{session}.npz" for session in range(5)]
                ready.append({
                    "method": method_dir.name,
                    "dataset": dataset_dir.name,
                    "dir": str(dataset_dir),
                    "files": {name: (dataset_dir / name).stat().st_size for name in names},
                })
print(json.dumps({"runs": str(runs), "ready": ready}, ensure_ascii=False))
"""


def connect() -> paramiko.SSHClient:
    password = os.environ.get("AUTODL_SSH_PW", "")
    if not password:
        raise SystemExit("AUTODL_SSH_PW is not set")
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(
        HOST,
        port=PORT,
        username=USER,
        password=password,
        timeout=30,
        banner_timeout=30,
        auth_timeout=30,
    )
    return client


def remote_json(client: paramiko.SSHClient, script: str) -> dict:
    payload = script.encode("utf-8")
    command = "/root/miniconda3/bin/python -"
    stdin, stdout, stderr = client.exec_command(command, timeout=120)
    stdin.write(payload)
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
    text = remote_text(client, "ps -eo args | grep '[r]un_mix.py' || true")
    return "run_mix.py" in text


def write_marker(client: paramiko.SSHClient, runs: str, method: str, dataset: str) -> None:
    remote_text(client, f"mkdir -p -- {runs}/done/{method}")
    payload = json.dumps({"method": method, "dataset": dataset}, ensure_ascii=False).encode("utf-8")
    sftp = client.open_sftp()
    try:
        with sftp.file(f"{runs}/done/{method}/{dataset}.json", "w") as handle:
            handle.write(payload.decode("utf-8"))
    finally:
        sftp.close()


def clear_already_local(client: paramiko.SSHClient) -> None:
    found = remote_json(client, REMOTE_SCAN)
    runs = found["runs"]
    for method, dataset in ALREADY_LOCAL:
        folder = f"{runs}/{method}/{dataset}"
        remote_text(client, f"rm -rf -- {folder}")
        write_marker(client, runs, method, dataset)
        print(f"cleared remote {method} {dataset}", flush=True)


def pull_ready(client: paramiko.SSHClient) -> int:
    found = remote_json(client, REMOTE_SCAN)
    pulled = 0
    sftp = client.open_sftp()
    try:
        for item in found["ready"]:
            local_dir = RUNS / item["method"] / item["dataset"]
            local_dir.mkdir(parents=True, exist_ok=True)
            for name, size in item["files"].items():
                remote_path = item["dir"] + "/" + name
                local_path = local_dir / name
                sftp.get(remote_path, str(local_path))
                if local_path.stat().st_size != int(size):
                    raise RuntimeError(f"size mismatch {local_path}")
            remote_text(client, "rm -rf -- " + item["dir"])
            write_marker(client, found["runs"], item["method"], item["dataset"])
            write_report(RUNS, REPORT)
            pulled += 1
            print(f"pulled {item['method']} {item['dataset']}", flush=True)
    finally:
        sftp.close()
    return pulled


def main() -> None:
    client = connect()
    try:
        clear_already_local(client)
        seen_training = training_running(client)
        while True:
            pull_ready(client)
            if training_running(client):
                seen_training = True
            elif seen_training:
                pull_ready(client)
                print("remote training is not running", flush=True)
                return
            time.sleep(POLL_SECONDS)
    finally:
        client.close()


if __name__ == "__main__":
    main()
