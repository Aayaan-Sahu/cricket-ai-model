"""Worker wiring tests — claim/deliver/process logic with HTTP and the
analysis subprocess stubbed out. The real subprocess path is covered by
scripts/smoke_synthetic.py."""

import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

spec = importlib.util.spec_from_file_location("worker_module", REPO / "worker" / "worker.py")
worker = importlib.util.module_from_spec(spec)
sys.modules["worker_module"] = worker
spec.loader.exec_module(worker)


def test_normalizers():
    assert worker.normalize_category("BATTING") == "batting"
    assert worker.normalize_category(" pace ") == "pace"
    assert worker.normalize_category(None) == ""
    assert worker.normalize_handedness("LEFT") == "left"
    assert worker.normalize_handedness(None) == "right"
    assert worker.normalize_handedness("ambidextrous") == "right"


def test_video_suffix_from_signed_url():
    signed = "https://storage.example/object/sign/player-videos/a/b/clip.MOV?token=x.y.z"
    assert worker.video_suffix(signed) == ".mov"
    assert worker.video_suffix("https://storage.example/sign/clip.mp4?token=t") == ".mp4"
    # No or unknown extension still yields one the video loader accepts.
    assert worker.video_suffix("https://storage.example/signed") == ".mp4"
    assert worker.video_suffix("https://storage.example/clip.exe?token=t") == ".mp4"


def _job():
    return {
        "videoId": "11111111-1111-4111-8111-111111111111",
        "signedUrl": "https://storage.example/signed",
        "meta": {"category": "batting", "handedness": "left", "heightCm": 172},
    }


def test_process_delivers_ready(monkeypatch):
    delivered = {}

    monkeypatch.setattr(worker, "download", lambda url, dest: Path(dest).write_bytes(b"x"))
    monkeypatch.setattr(
        worker,
        "run_analysis",
        lambda video_path, category, height_cm, handedness: (
            {"coverage": {"scored": True}, "shots": [], "echo": [category, height_cm, handedness]},
            None,
        ),
    )
    monkeypatch.setattr(worker, "model_version", lambda: "test/0")
    monkeypatch.setattr(worker, "deliver", lambda video_id, body: delivered.update(id=video_id, body=body))

    worker.process(_job())

    assert delivered["id"] == _job()["videoId"]
    body = delivered["body"]
    assert body["status"] == "ready"
    assert body["schema_version"] == worker.SCHEMA_VERSION
    assert body["model_version"] == "test/0"
    # Meta flows through to the analysis untouched.
    assert body["payload"]["echo"] == ["batting", 172, "left"]


def test_process_delivers_failure_on_analysis_error(monkeypatch):
    delivered = {}

    monkeypatch.setattr(worker, "download", lambda url, dest: Path(dest).write_bytes(b"x"))
    monkeypatch.setattr(
        worker, "run_analysis",
        lambda *args, **kwargs: (None, worker.ERROR_TIMEOUT),
    )
    monkeypatch.setattr(worker, "model_version", lambda: "test/0")
    monkeypatch.setattr(worker, "deliver", lambda video_id, body: delivered.update(id=video_id, body=body))

    worker.process(_job())

    body = delivered["body"]
    assert body["status"] == "failed"
    assert body["error"] == worker.ERROR_TIMEOUT
    assert "payload" not in body


def test_process_delivers_failure_on_download_error(monkeypatch):
    delivered = {}

    def boom(url, dest):
        raise RuntimeError("network down")

    monkeypatch.setattr(worker, "download", boom)
    monkeypatch.setattr(worker, "model_version", lambda: "test/0")
    monkeypatch.setattr(worker, "deliver", lambda video_id, body: delivered.update(id=video_id, body=body))

    worker.process(_job())

    assert delivered["body"]["status"] == "failed"
    assert delivered["body"]["error"] == worker.ERROR_DOWNLOAD
