"""Remote retraining: the worker refuses what it should, runs what it should,
the client reads every failure as "no result", and a node falls back to
retraining locally - saying so - rather than losing the retrain."""

import io
import json
import subprocess
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from edge_system.edge import remote_retrain as rr
from edge_system.edge import retrain_worker as rw
from edge_system.edge.retrain_local import LocalRetrainer, RetrainRecord

FP = {"commit": "abc1234", "dirty": [],
      "files": {"@project/data/x/demand_forecasting.csv": "h1"}}
TOKEN = "t0ken"


# ─── Paths and fingerprints ──────────────────────────────────────────────────

def test_paths_cross_machines_project_relative(tmp_path):
    root = tmp_path / "proj"
    (root / "data" / "v4").mkdir(parents=True)
    env = {"FYP_DATA_DIR": str(root / "data" / "v4"), "FYP_SDFT_ALPHA": "0.5",
           "FYP_RESULTS_DIR": "/elsewhere/results",
           "FYP_RETRAIN_WORKER_TOKEN": "secret"}
    portable = rr.portable_env(env, root)
    assert portable["FYP_DATA_DIR"] == "@project/data/v4"
    assert portable["FYP_SDFT_ALPHA"] == "0.5"                  # not a path
    assert portable["FYP_RESULTS_DIR"] == "/elsewhere/results"  # outside: as-is
    assert "FYP_RETRAIN_WORKER_TOKEN" not in portable            # never forwarded
    other = tmp_path / "windows_checkout"
    assert rr.local_env(portable, other)["FYP_DATA_DIR"] == str(other / "data/v4")


def test_compare_names_every_difference():
    assert rr.compare(FP, json.loads(json.dumps(FP))) == []
    ours = {"commit": "def5678", "dirty": ["edge_system/x.py"],
            "files": {"@project/data/x/demand_forecasting.csv": "h2"}}
    problems = " ".join(rr.compare(FP, ours))
    assert "code:" in problems and "worker has uncommitted" in problems
    assert "differs" in problems
    assert "missing on the worker" in " ".join(rr.compare(FP, {**FP, "files": {}}))
    no_git = {**FP, "commit": None}
    assert rr.compare(no_git, no_git)                 # unknown is never a match


def test_artifact_paths_cover_data_and_every_checkpoint_file(tmp_path, monkeypatch):
    ckpt = tmp_path / "outputs" / "ck"
    ckpt.mkdir(parents=True)
    for n in ("base_tft.ckpt", "base_ppo.zip"):
        (ckpt / n).write_text("x")
    monkeypatch.setattr(rr, "local_env", lambda env, root=tmp_path: {
        k: str(tmp_path / v[len(rr.PROJECT_PREFIX):]) for k, v in env.items()})
    paths = rr.artifact_paths({"FYP_DATA_DIR": "@project/data/v4",
                               "FYP_BASE_CKPT_DIR": "@project/outputs/ck"})
    assert "@project/data/v4/rl_environment.csv" in paths
    assert "@project/outputs/ck/base_tft.ckpt" in paths
    # No calibration.json beside the checkpoint: the shared one is loaded instead.
    assert "@project/outputs/drift/results/calibration.json" in paths


# ─── The worker ──────────────────────────────────────────────────────────────

def job_zip(fp=FP, kind="forecasting"):
    tmp = io.BytesIO()
    with zipfile.ZipFile(tmp, "w") as z:
        z.writestr("job.json", json.dumps({"kind": kind, "node": "pos", "origin": "d1",
                                           "reason": "r", "strategy": "sdft"}))
        z.writestr("forecaster.pt", b"weights")
        z.writestr("remote.json", json.dumps({"env": {}, "fingerprint": fp}))
        z.writestr("../evil.txt", b"never extracted")
    return tmp.getvalue()


@pytest.fixture
def worker(monkeypatch):
    monkeypatch.setattr(rw, "own_fingerprint", lambda env: FP)
    ran = []

    def fake_child(job: Path, env):
        ran.append(sorted(p.name for p in job.iterdir()))
        (job / "result.pt").write_bytes(b"new weights")
        (job / "result.json").write_text(json.dumps({"ok": True, "seconds": 1.0}))
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(rw, "_run_child", fake_child)
    return TestClient(rw.create_app(TOKEN, "old-laptop", "cuda: RTX 3050")), ran


def test_worker_rejects_a_bad_token(worker):
    client, ran = worker
    assert client.post("/jobs", content=job_zip(), headers={"X-Token": "nope"}).status_code == 403
    assert client.get("/health").status_code == 403
    assert ran == []


def test_worker_refuses_a_job_it_would_train_differently(worker):
    client, ran = worker
    r = client.post("/jobs", content=job_zip({**FP, "commit": "zzz9999"}),
                    headers={"X-Token": TOKEN})
    assert r.status_code == 409 and "code:" in r.json()["detail"]["mismatch"][0]
    assert ran == []


def test_worker_runs_the_child_and_returns_only_results(worker):
    client, ran = worker
    r = client.post("/jobs", content=job_zip(), headers={"X-Token": TOKEN})
    assert r.status_code == 200
    # The child saw the job files and remote.json, nothing from outside the folder.
    assert ran == [["child.log", "forecaster.pt", "job.json", "remote.json"]] or \
        ran == [["forecaster.pt", "job.json", "remote.json"]]
    names = zipfile.ZipFile(io.BytesIO(r.content)).namelist()
    assert sorted(names) == ["result.json", "result.pt"]
    result = json.loads(zipfile.ZipFile(io.BytesIO(r.content)).read("result.json"))
    assert result["worker"] == "old-laptop" and result["device"] == "cuda: RTX 3050"
    h = client.get("/health", headers={"X-Token": TOKEN}).json()
    assert h["jobs"] == 1 and not h["busy"]


def test_worker_reports_a_failed_child(worker, monkeypatch):
    client, _ = worker

    def failing(job, env):
        (job / "child.log").write_text("Traceback\nCUDA out of memory\n")
        return SimpleNamespace(returncode=1)
    monkeypatch.setattr(rw, "_run_child", failing)
    r = client.post("/jobs", content=job_zip(), headers={"X-Token": TOKEN})
    assert r.status_code == 500 and "out of memory" in r.json()["detail"]["log"]


def test_worker_reports_a_stuck_child(worker, monkeypatch):
    client, _ = worker

    def stuck(job, env):
        raise subprocess.TimeoutExpired("retrain_child", 1)
    monkeypatch.setattr(rw, "_run_child", stuck)
    r = client.post("/jobs", content=job_zip(), headers={"X-Token": TOKEN})
    assert r.status_code == 500 and "timed out" in r.json()["detail"]["error"]


# ─── The client, through the real worker app ─────────────────────────────────

@pytest.fixture
def wired(worker, monkeypatch, tmp_path):
    client, ran = worker
    monkeypatch.setattr(rr, "_client_env", lambda: {})
    monkeypatch.setattr(rr, "fingerprint", lambda env: FP)

    def post(url, token, path, content, *, content_type, read_timeout):
        return client.post(path, content=content,
                           headers={"X-Token": token, "Content-Type": content_type})
    monkeypatch.setattr(rr, "_post", post)
    job = tmp_path / "job"
    job.mkdir()
    (job / "job.json").write_text(json.dumps({"kind": "forecasting", "node": "pos"}))
    (job / "forecaster.pt").write_bytes(b"w")
    return job, ran


def test_client_gets_the_result_into_the_job_folder(wired):
    job, ran = wired
    info = rr.run_remote(job, "http://w", TOKEN, read_timeout=5)
    assert (job / "result.pt").read_bytes() == b"new weights"
    assert info["worker"] == "old-laptop"
    ok, msg = rr.check_worker("http://w", TOKEN)
    assert ok and "fingerprint match" in msg


def test_client_turns_every_refusal_into_a_remote_error(wired, monkeypatch):
    job, _ = wired
    with pytest.raises(rr.RemoteRetrainError, match="token"):
        rr.run_remote(job, "http://w", "wrong", read_timeout=5)
    monkeypatch.setattr(rr, "fingerprint", lambda env: {**FP, "commit": "old0000"})
    with pytest.raises(rr.RemoteRetrainError, match="differs"):
        rr.run_remote(job, "http://w", TOKEN, read_timeout=5)


def test_unreachable_worker_is_a_remote_error():
    with pytest.raises(rr.RemoteRetrainError, match="unreachable"):
        rr._post("http://127.0.0.1:9", TOKEN, "/jobs", b"", content_type="x",
                 read_timeout=1)


# ─── The node: remote first, local fallback, and the record says which ──────

@pytest.fixture
def remote_mode(monkeypatch):
    from edge_system.config import SYSTEM_CONFIG
    models = dict(SYSTEM_CONFIG["models"], retrain_process="remote",
                  retrain_worker_url="http://w", retrain_worker_token=TOKEN)
    monkeypatch.setitem(SYSTEM_CONFIG, "models", models)
    local_runs = []
    monkeypatch.setattr(LocalRetrainer, "_execute_local",
                        lambda self, job, root: local_runs.append(job))
    monkeypatch.setattr(LocalRetrainer, "_local_device", staticmethod(lambda: "cpu"))
    return local_runs


def rec():
    return RetrainRecord(tick=1, sim_date="d1", kind="forecasting", strategy="sdft",
                         reason="r", started_at=0.0)


def test_node_uses_the_worker_when_it_delivers(remote_mode, monkeypatch, tmp_path):
    monkeypatch.setattr(rr, "run_remote", lambda job, url, token, read_timeout:
                        {"worker": "old-laptop", "device": "cuda: RTX 3050"})
    r = rec()
    LocalRetrainer("pos", None)._execute(r, tmp_path, tmp_path)
    assert remote_mode == []
    assert r.trained_on == "remote:old-laptop" and r.device == "cuda: RTX 3050"
    assert r.fallback_reason is None and r.as_dict()["trained_on"] == "remote:old-laptop"


def test_node_falls_back_to_local_and_says_why(remote_mode, monkeypatch, tmp_path):
    def down(job, url, token, read_timeout):
        (job / "result.json").write_text("{}")          # a partial result
        raise rr.RemoteRetrainError("worker unreachable at http://w")
    monkeypatch.setattr(rr, "run_remote", down)
    r = rec()
    LocalRetrainer("pos", None)._execute(r, tmp_path, tmp_path)
    assert remote_mode == [tmp_path]
    assert not (tmp_path / "result.json").exists()      # never mixed with the local run
    assert r.trained_on == "local" and r.device == "cpu"
    assert "unreachable" in r.fallback_reason
