"""
Retrain worker: runs edge-node retrains on this machine's GPU, for nodes on
another machine (`models.retrain_process: "remote"`, see remote_retrain.py).

On the machine with the GPU, from the project root, on the same git commit as
the nodes:

    python -m edge_system.edge.retrain_worker
    #  -> prints its address and a token, then waits for jobs

On the machine running the system:

    python -m edge_system.run_system --scenario demo \\
        --retrain-worker http://<address>:8040 --retrain-token <token>

Each job is the folder `retrain_local` writes for `"subprocess"` mode. The
worker checks the job's fingerprint against its own (same commit, same data and
checkpoints), then runs the unchanged `retrain_child` on it and sends back the
result. One job at a time: a 4 GB card does not hold two fits, and the nodes'
requests simply queue.

Only answers requests carrying the token. Allow it through Windows Firewall on
Private networks only, and use a home network.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response

from ..config import PROJECT_ROOT
from . import remote_retrain as rr

DEFAULT_PORT = 8040
#: A child that has not finished by then is stuck, not slow (as retrain_local).
CHILD_TIMEOUT_S = 1800


def describe_device() -> str:
    try:
        import torch  # noqa: PLC0415
        if torch.cuda.is_available():
            return f"cuda: {torch.cuda.get_device_name(0)}"
    except Exception:  # noqa: BLE001
        pass
    return "cpu"


def own_fingerprint(env: dict) -> dict:
    """This machine's fingerprint for the node's settings (a seam for tests)."""
    return rr.fingerprint(env)


def _run_child(job: Path, env: dict) -> subprocess.CompletedProcess:
    with open(job / "child.log", "w") as log:
        return subprocess.run(
            [sys.executable, "-m", "edge_system.edge.retrain_child", str(job)],
            cwd=str(PROJECT_ROOT), env=env, stdout=log, stderr=subprocess.STDOUT,
            timeout=CHILD_TIMEOUT_S)


def create_app(token: str, name: str, device: str) -> FastAPI:
    app = FastAPI(title="FYP retrain worker", version="1.0")
    lock = threading.Lock()
    state = {"busy": False, "jobs": 0, "last": None}

    def authorise(request: Request) -> None:
        if not secrets.compare_digest(request.headers.get("X-Token", ""), token):
            raise HTTPException(403, "bad token")

    def check(meta: dict) -> None:
        theirs = meta.get("fingerprint", {})
        problems = rr.compare(theirs, own_fingerprint(meta.get("env", {})))
        if problems:
            raise HTTPException(409, {"mismatch": problems})

    def run_job(data: bytes) -> bytes:
        with lock:                     # one fit at a time on this card
            state["busy"] = True
            work = Path(tempfile.mkdtemp(prefix="fyp_remote_retrain_"))
            try:
                rr.unpack(data, work, rr.JOB_FILES | {"remote.json"})
                if not (work / "remote.json").exists() or not (work / "job.json").exists():
                    raise HTTPException(400, "not a retrain job")
                meta = json.loads((work / "remote.json").read_text())
                check(meta)
                job = json.loads((work / "job.json").read_text())

                env = os.environ.copy()
                env.update(rr.local_env(meta.get("env", {})))
                env.setdefault("PYTHONIOENCODING", "utf-8")
                started = time.time()
                try:
                    proc = _run_child(work, env)
                except subprocess.TimeoutExpired as exc:
                    raise HTTPException(500, {"error": "retrain child timed out"}) from exc
                if proc.returncode != 0 or not (work / "result.json").exists():
                    tail = (work / "child.log").read_text(errors="replace").strip().splitlines()[-3:]
                    raise HTTPException(500, {"error": f"retrain child exited {proc.returncode}",
                                              "log": " | ".join(tail)})

                result = json.loads((work / "result.json").read_text())
                result.update({"worker": name, "device": device,
                               "worker_seconds": time.time() - started})
                (work / "result.json").write_text(json.dumps(result))
                state["jobs"] += 1
                state["last"] = {"node": job.get("node"), "kind": job.get("kind"),
                                 "seconds": result["worker_seconds"]}
                print(f"[worker] {job.get('node')} {job.get('kind')} retrained in "
                      f"{result['worker_seconds']:.0f}s", flush=True)
                return rr.pack(work, rr.RESULT_FILES)
            finally:
                state["busy"] = False
                shutil.rmtree(work, ignore_errors=True)

    @app.get("/health")
    def health(request: Request) -> dict:
        authorise(request)
        return {"ok": True, "name": name, "device": device, **state,
                **rr.code_version()}

    @app.post("/check")
    async def preflight(request: Request) -> dict:
        authorise(request)
        meta = json.loads(await request.body())
        await run_in_threadpool(check, meta)
        return {"ok": True, "name": name, "device": device}

    @app.post("/jobs")
    async def jobs(request: Request) -> Response:
        authorise(request)
        data = await request.body()
        out = await run_in_threadpool(run_job, data)
        return Response(out, media_type="application/zip")

    return app


def lan_ips() -> list:
    """Same approach as experiments/laptop_transfer.py."""
    ips = set()
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))      # no packet is sent
        ips.add(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    try:
        ips.update(a[4][0] for a in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET))
    except OSError:
        pass
    return sorted(i for i in ips if not i.startswith("127."))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run edge-node retrains for remote nodes.")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--bind", default="0.0.0.0")
    ap.add_argument("--name", default=socket.gethostname())
    ap.add_argument("--token", help="default: a new random token each start")
    a = ap.parse_args(argv)

    import uvicorn  # noqa: PLC0415

    token = a.token or secrets.token_urlsafe(12)
    device = describe_device()
    code = rr.code_version()
    print(f"[worker] {a.name}: {device}, code at {str(code['commit'])[:7]}"
          + (f" with uncommitted changes in {', '.join(code['dirty'][:3])}"
             if code["dirty"] else ""))
    if device == "cpu":
        print("[worker] WARNING: no CUDA GPU visible - retrains here will be slow")
    print("\nReady. On the machine running the system, add to run_system:\n")
    for ip in lan_ips() or ["<this machine's IP>"]:
        print(f"    --retrain-worker http://{ip}:{a.port} --retrain-token {token}")
    print("\nCtrl+C to stop.\n", flush=True)
    uvicorn.run(create_app(token, a.name, device), host=a.bind, port=a.port,
                log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
