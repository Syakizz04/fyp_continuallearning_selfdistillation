"""
Retraining on another machine (`models.retrain_process: "remote"`).

The node writes the same job folder it writes for `"subprocess"` mode (see
`retrain_child`), ships it to `retrain_worker` on a machine with a GPU, and gets
back the same `result.*` files. The worker runs the SAME `retrain_child` - the
training code is not duplicated, only moved.

The one new risk is that the worker trains from ITS OWN copy of the data and
base checkpoints, and its own checkout of the code. A mismatch would not fail -
it would train a plausible, different model. So every job carries a
fingerprint (git commit, uncommitted changes under the code the child runs, and
sha256 of every data/checkpoint file the child loads), and the worker refuses a
job whose fingerprint differs from its own.

Paths cross the wire project-relative ("@project/data/processed_m5_v4"), so a
Linux node and a Windows worker each resolve them against their own checkout.

This module is shared by both sides and imports no torch.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ..config import PROJECT_ROOT

#: The code a retrain child executes. Uncommitted edits here on either side
#: mean the two machines would not run the same retrain.
CODE_DIRS = ("drift_pipeline", "edge_system")

#: Prefix for a path inside the project, resolved on each machine separately.
PROJECT_PREFIX = "@project/"

#: The worker's own address and secret are not settings a child needs.
_NOT_FORWARDED = {"FYP_RETRAIN_WORKER_URL", "FYP_RETRAIN_WORKER_TOKEN"}

#: What may come back from the worker, and what may be sent to it.
RESULT_FILES = {"result.pt", "result.zip", "result.json"}
JOB_FILES = {"job.json", "forecaster.pt", "pricer.zip", "realised.pkl"}


class RemoteRetrainError(RuntimeError):
    """The remote retrain did not produce a result; the caller falls back."""


# ─── Paths across machines ───────────────────────────────────────────────────

def portable_env(env: Dict[str, str], root: Path = PROJECT_ROOT) -> Dict[str, str]:
    """Rewrite values that are paths inside `root` as project-relative."""
    out = {}
    root = root.resolve()
    for key, value in env.items():
        if key in _NOT_FORWARDED:
            continue
        if value and Path(value).is_absolute():
            try:
                value = PROJECT_PREFIX + Path(value).resolve().relative_to(root).as_posix()
            except (ValueError, OSError):
                pass                      # outside the project: sent as-is
        out[key] = value
    return out


def local_env(env: Dict[str, str], root: Path = PROJECT_ROOT) -> Dict[str, str]:
    """Inverse of `portable_env`, against this machine's checkout."""
    return {k: str(root / v[len(PROJECT_PREFIX):]) if v.startswith(PROJECT_PREFIX) else v
            for k, v in env.items()}


# ─── Fingerprint ─────────────────────────────────────────────────────────────

def code_version(root: Path = PROJECT_ROOT) -> Dict:
    """The commit, and any uncommitted changes to the code a child runs."""
    def git(*args: str) -> Optional[str]:
        try:
            r = subprocess.run(["git", *args], cwd=root, capture_output=True,
                               text=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            return None
        return r.stdout.strip() if r.returncode == 0 else None

    commit = git("rev-parse", "HEAD") or os.environ.get("FYP_GIT_COMMIT")
    status = git("status", "--porcelain", "--untracked-files=no", "--", *CODE_DIRS)
    return {"commit": commit,
            "dirty": sorted(line[3:] for line in (status or "").splitlines())}


def artifact_paths(env: Dict[str, str]) -> List[str]:
    """Project-relative paths of every file a retrain child loads from disk.

    `env` is a portable env; a path outside the project cannot be compared and
    is returned as-is so the comparison reports it rather than skipping it.
    """
    data_dir = env.get("FYP_DATA_DIR", "")
    ckpt_dir = env.get("FYP_BASE_CKPT_DIR", "")
    paths = [f"{data_dir}/demand_forecasting.csv", f"{data_dir}/rl_environment.csv"]
    ckpt = Path(local_env({"d": ckpt_dir})["d"])
    names = sorted(p.name for p in ckpt.iterdir() if p.is_file()) if ckpt.is_dir() else []
    paths += [f"{ckpt_dir}/{n}" for n in names]
    if "calibration.json" not in names:
        # inference.load() falls back to the shared drift results directory.
        paths.append(PROJECT_PREFIX + "outputs/drift/results/calibration.json")
    return paths


_HASH_CACHE: Dict[Tuple[str, int, int], str] = {}


def file_hash(path: Path) -> Optional[str]:
    """sha256, cached on (path, size, mtime) - the CSVs are ~100 MB."""
    import hashlib  # noqa: PLC0415
    try:
        st = path.stat()
    except OSError:
        return None
    key = (str(path), st.st_size, st.st_mtime_ns)
    if key not in _HASH_CACHE:
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        _HASH_CACHE[key] = h.hexdigest()
    return _HASH_CACHE[key]


def fingerprint(env: Dict[str, str], root: Path = PROJECT_ROOT) -> Dict:
    """Everything that must be equal on both machines, for this env."""
    files = {}
    for rel in artifact_paths(env):
        if rel.startswith(PROJECT_PREFIX):
            files[rel] = file_hash(root / rel[len(PROJECT_PREFIX):])
        else:
            files[rel] = "outside the project: cannot be compared"
    return {**code_version(root), "files": files}


def compare(theirs: Dict, ours: Dict) -> List[str]:
    """Human-readable differences; empty means the two machines agree."""
    problems = []
    if not ours.get("commit") or ours.get("commit") != theirs.get("commit"):
        problems.append(f"code: node at {str(theirs.get('commit'))[:7]}, "
                        f"worker at {str(ours.get('commit'))[:7]} (git pull on both)")
    for side, fp in (("node", theirs), ("worker", ours)):
        if fp.get("dirty"):
            problems.append(f"{side} has uncommitted code changes: "
                            + ", ".join(fp["dirty"][:5]))
    for rel, digest in theirs.get("files", {}).items():
        mine = ours.get("files", {}).get(rel)
        if digest is None:
            problems.append(f"{rel}: missing on the node")
        elif mine is None:
            problems.append(f"{rel}: missing on the worker")
        elif mine != digest:
            problems.append(f"{rel}: differs")
    return problems


# ─── Zips ────────────────────────────────────────────────────────────────────

def pack(folder: Path, names, extra: Optional[Dict[str, bytes]] = None) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for name in sorted(names):
            if (folder / name).is_file():
                z.write(folder / name, name)
        for name, data in (extra or {}).items():
            z.writestr(name, data)
    return buf.getvalue()


def unpack(data: bytes, folder: Path, allowed) -> List[str]:
    """Extract only flat, expected names - never a path from the other side."""
    got = []
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for name in z.namelist():
            if name in allowed:
                (folder / name).write_bytes(z.read(name))
                got.append(name)
    return got


# ─── Client ──────────────────────────────────────────────────────────────────

def _client_env() -> Dict[str, str]:
    from ..config import service_env  # noqa: PLC0415
    return portable_env(service_env())


def _post(url: str, token: str, path: str, content: bytes, *,
          content_type: str, read_timeout: float):
    import httpx  # noqa: PLC0415
    timeout = httpx.Timeout(read_timeout, connect=3.0)
    try:
        return httpx.post(f"{url.rstrip('/')}{path}", content=content, timeout=timeout,
                          headers={"X-Token": token, "Content-Type": content_type})
    except httpx.TimeoutException as exc:
        raise RemoteRetrainError(f"worker timed out ({type(exc).__name__})") from exc
    except httpx.HTTPError as exc:
        raise RemoteRetrainError(f"worker unreachable at {url}") from exc


def _raise_for(resp) -> None:
    if resp.status_code == 200:
        return
    try:
        body = resp.json()
    except ValueError:
        body = {"detail": resp.text[:300]}
    detail = body.get("detail", body)
    if resp.status_code == 403:
        raise RemoteRetrainError("worker rejected the token")
    if resp.status_code == 409:
        items = detail.get("mismatch", []) if isinstance(detail, dict) else [str(detail)]
        raise RemoteRetrainError("worker differs from this node: " + "; ".join(items[:3]))
    if isinstance(detail, dict):
        detail = " | ".join(str(v) for v in detail.values())
    raise RemoteRetrainError(f"worker retrain failed ({resp.status_code}): {detail}")


def run_remote(job_dir: Path, url: str, token: str, *, read_timeout: float) -> Dict:
    """Send `job_dir` to the worker; write its result.* into `job_dir`.

    Returns the worker's result.json. Raises RemoteRetrainError for anything
    that means "no result" - the caller decides what to do about it.
    """
    env = _client_env()
    meta = json.dumps({"env": env, "fingerprint": fingerprint(env)}).encode()
    body = pack(job_dir, JOB_FILES, extra={"remote.json": meta})
    resp = _post(url, token, "/jobs", body, content_type="application/zip",
                 read_timeout=read_timeout)
    _raise_for(resp)
    got = unpack(resp.content, job_dir, RESULT_FILES)
    if "result.json" not in got or not ({"result.pt", "result.zip"} & set(got)):
        raise RemoteRetrainError(f"worker returned an incomplete result: {sorted(got)}")
    return json.loads((job_dir / "result.json").read_text())


def check_worker(url: str, token: str) -> Tuple[bool, str]:
    """Preflight: is the worker up, and would it train what this machine would?"""
    env = _client_env()
    body = json.dumps({"env": env, "fingerprint": fingerprint(env)}).encode()
    try:
        resp = _post(url, token, "/check", body, content_type="application/json",
                     read_timeout=120.0)
        _raise_for(resp)
    except RemoteRetrainError as exc:
        return False, str(exc)
    h = resp.json()
    return True, f"{h.get('name')} @ {url}: ready, {h.get('device')}, fingerprint match"


def worker_settings() -> Tuple[str, str]:
    from ..config import SYSTEM_CONFIG  # noqa: PLC0415
    m = SYSTEM_CONFIG["models"]
    return m.get("retrain_worker_url", ""), m.get("retrain_worker_token", "")

