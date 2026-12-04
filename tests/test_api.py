"""HTTP surface: health, model info and the /api/analyze dispatcher."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app import main as app_main
from app.detectors import audio_detector, image_detector, video_detector
from tests.conftest import image_bytes, make_image


@pytest.fixture()
def client(monkeypatch):
    """Boot the app without touching the network.

    ``warm_models`` runs on startup, so the registry loader and the audio model
    probe are both stubbed out before the TestClient enters its context.
    """
    monkeypatch.setattr(app_main.registry, "load", lambda: None)
    monkeypatch.setattr(app_main.registry, "errors", [], raising=False)
    monkeypatch.setattr(audio_detector, "audio_available", lambda: False)
    # Neutralise the real audio model so no test can reach Hugging Face.
    monkeypatch.setattr(audio_detector, "_audio_model", None, raising=False)
    monkeypatch.setattr(audio_detector, "_load_error", "stubbed out", raising=False)
    monkeypatch.setattr(audio_detector, "_ensure_model", lambda: None)

    with TestClient(app_main.app) as test_client:
        yield test_client


def _fake_result(media_type="image"):
    return {
        "media_type": media_type,
        "classification": "SUSPICIOUS",
        "is_deepfake": False,
        "fake_probability": 0.5,
        "confidence": 0.5,
        "explanation": ["stub"],
    }


# --------------------------------------------------------------------------- #
# Health and model info
# --------------------------------------------------------------------------- #


def test_index_serves_the_demo_page(client):
    response = client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]


def test_health_reports_degraded_when_models_are_not_loaded(client):
    response = client.get("/api/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "degraded"
    assert body["image_models_ready"] is False
    assert body["audio_model_ready"] is False


def test_health_lists_the_supported_extensions(client):
    body = client.get("/api/health").json()

    assert ".jpg" in body["supported"]["image"]
    assert ".mp4" in body["supported"]["video"]
    assert ".mp3" in body["supported"]["audio"]
    assert body["max_upload_mb"] >= 1


def test_models_endpoint_includes_the_audio_model(client):
    body = client.get("/api/models").json()

    assert body["audio_model"]["model"] == audio_detector.MODEL_ID
    assert body["audio_model"]["ready"] is False
    assert body["audio_model"]["window_seconds"] == audio_detector.WINDOW_SECONDS
    assert "models" in body


# --------------------------------------------------------------------------- #
# /api/analyze
# --------------------------------------------------------------------------- #


def test_analyze_routes_images_to_the_image_detector(client, monkeypatch):
    seen = {}

    def fake_analyse(content):
        seen["size"] = len(content)
        return _fake_result("image")

    monkeypatch.setattr(image_detector, "analyse_image", fake_analyse)

    response = client.post(
        "/api/analyze", files={"file": ("photo.png", image_bytes(make_image()), "image/png")}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["media_type"] == "image"
    assert body["filename"] == "photo.png"
    assert body["file_size_bytes"] == seen["size"]


def test_analyze_routes_audio_signatures_to_the_audio_detector(client, monkeypatch):
    monkeypatch.setattr(
        audio_detector, "analyse_audio", lambda path: _fake_result("audio")
    )

    response = client.post(
        "/api/analyze",
        files={"file": ("voice.mp3", b"ID3\x04\x00\x00\x00\x00\x00\x00fake", "audio/mpeg")},
    )

    assert response.status_code == 200
    assert response.json()["media_type"] == "audio"


def test_analyze_asks_ffprobe_about_ambiguous_containers(client, monkeypatch):
    monkeypatch.setattr(app_main, "resolve_container", lambda path: "video")
    monkeypatch.setattr(
        video_detector, "analyse_video", lambda path: _fake_result("video")
    )

    response = client.post(
        "/api/analyze",
        files={"file": ("clip.mp4", b"\x00\x00\x00\x20ftypisompayload", "video/mp4")},
    )

    assert response.status_code == 200
    assert response.json()["media_type"] == "video"


def test_analyze_rejects_a_file_ffprobe_cannot_read(client, monkeypatch):
    monkeypatch.setattr(app_main, "resolve_container", lambda path: "unsupported")

    response = client.post(
        "/api/analyze", files={"file": ("mystery.xyz", b"nonsense bytes", "application/octet-stream")}
    )

    assert response.status_code == 415
    assert "could not be read" in response.json()["detail"]


def test_analyze_rejects_an_empty_upload(client):
    response = client.post("/api/analyze", files={"file": ("empty.png", b"", "image/png")})

    assert response.status_code == 400
    assert response.json()["detail"] == "Uploaded file is empty"


def test_analyze_without_a_filename_is_rejected_by_validation(client):
    """The ``No file supplied`` guard is defensive only: a part with an empty
    filename never reaches the handler, because FastAPI rejects it as a form
    field rather than an upload."""
    response = client.post("/api/analyze", files={"file": ("", b"abc", "image/png")})

    assert response.status_code == 422


def test_analyze_rejects_a_file_over_the_size_limit(client, monkeypatch):
    monkeypatch.setattr(app_main, "MAX_UPLOAD_BYTES", 10)

    response = client.post(
        "/api/analyze", files={"file": ("photo.png", image_bytes(make_image()), "image/png")}
    )

    assert response.status_code == 413
    assert "larger than" in response.json()["detail"]


def test_analyze_wraps_detector_failures_in_a_clean_500(client, monkeypatch):
    def explode(content):
        raise RuntimeError("model went bang")

    monkeypatch.setattr(image_detector, "analyse_image", explode)

    response = client.post(
        "/api/analyze", files={"file": ("photo.png", image_bytes(make_image()), "image/png")}
    )

    assert response.status_code == 500
    assert response.json()["detail"] == "Analysis failed: model went bang"


def test_analyze_requires_a_file_part(client):
    response = client.post("/api/analyze")

    assert response.status_code == 422


# --------------------------------------------------------------------------- #
# /api/demo/{sample}
# --------------------------------------------------------------------------- #


def test_demo_scores_a_bundled_sample(client, monkeypatch):
    monkeypatch.setattr(image_detector, "analyse_image", lambda content: _fake_result())

    response = client.get("/api/demo/real_face_1.jpg")

    assert response.status_code == 200
    assert response.json()["classification"] == "SUSPICIOUS"


def test_demo_returns_404_for_an_unknown_sample(client):
    response = client.get("/api/demo/nope.jpg")

    assert response.status_code == 404
    assert response.json()["detail"] == "Sample not found"


def test_demo_sends_mp4_samples_to_the_audio_analyser(client, monkeypatch):
    """Known defect: unlike /api/analyze, /api/demo never calls resolve_container,
    so an mp4 is classified as ``video_or_audio`` and handed to the audio
    analyser even when it holds a video track."""
    calls = []

    monkeypatch.setattr(
        audio_detector, "analyse_audio", lambda path: calls.append(("audio", path)) or _fake_result("audio")
    )
    monkeypatch.setattr(
        video_detector, "analyse_video", lambda path: calls.append(("video", path)) or _fake_result("video")
    )

    response = client.get("/api/demo/real_clip.mp4")

    assert response.status_code == 200
    assert calls and calls[0][0] == "audio"


def test_demo_routes_audio_samples_to_the_audio_detector(client, monkeypatch):
    monkeypatch.setattr(
        audio_detector, "analyse_audio", lambda path: _fake_result("audio")
    )

    response = client.get("/api/demo/real_speech.ogg")

    assert response.status_code == 200
    assert response.json()["media_type"] == "audio"
