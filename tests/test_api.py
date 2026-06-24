import io
import time
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


FAKE_RESULT = {
    "language": "en",
    "duration": 12.5,
    "segments": [
        {"start": 0.0, "end": 4.2, "text": "Hello, this is a test."},
        {"start": 4.2, "end": 12.5, "text": "Checking timestamps work correctly."},
    ],
}


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_rejects_unsupported_format():
    fake_file = io.BytesIO(b"not real audio")
    resp = client.post(
        "/transcribe",
        files={"file": ("clip.xyz", fake_file, "application/octet-stream")},
    )
    assert resp.status_code == 400


@patch("app.main.transcribe_audio", return_value=FAKE_RESULT)
def test_transcribe_accepts_wav_and_returns_segments(mock_transcribe):
    fake_file = io.BytesIO(b"RIFF....fake wav bytes....")
    resp = client.post(
        "/transcribe",
        files={"file": ("clip.wav", fake_file, "audio/wav")},
    )
    assert resp.status_code == 202
    job_id = resp.json()["job_id"]
    assert resp.json()["status"] == "pending"

    # BackgroundTasks run synchronously after the response in TestClient,
    # so the job should already be processed by the time we poll.
    for _ in range(10):
        result = client.get(f"/transcriptions/{job_id}").json()
        if result["status"] == "completed":
            break
        time.sleep(0.1)

    assert result["status"] == "completed"
    assert result["language"] == "en"
    assert len(result["segments"]) == 2
    assert result["segments"][0]["text"] == "Hello, this is a test."


def test_get_unknown_job_returns_404():
    resp = client.get("/transcriptions/does-not-exist")
    assert resp.status_code == 404


@patch("app.main.transcribe_audio", side_effect=RuntimeError("model exploded"))
def test_failed_transcription_marks_job_failed(mock_transcribe):
    fake_file = io.BytesIO(b"RIFF....fake wav bytes....")
    resp = client.post(
        "/transcribe",
        files={"file": ("clip.wav", fake_file, "audio/wav")},
    )
    job_id = resp.json()["job_id"]

    for _ in range(10):
        result = client.get(f"/transcriptions/{job_id}").json()
        if result["status"] == "failed":
            break
        time.sleep(0.1)

    assert result["status"] == "failed"
    assert "model exploded" in result["error"]
