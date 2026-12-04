"""End-to-end image analysis with the neural ensemble faked out."""

from __future__ import annotations

import pytest

from app.detectors import forensics, image_detector
from tests.conftest import FakeModel, FakeRegistry, image_bytes, make_image


@pytest.fixture()
def fake_forensics(monkeypatch):
    """Replace the classical checks with fixed values so the maths is checkable."""

    def _install(heuristic=0.2, features=None):
        monkeypatch.setattr(forensics, "extract_all", lambda img: features or {"stub": True})
        monkeypatch.setattr(forensics, "heuristic_fake_score", lambda f: heuristic)

    return _install


def _install_registry(monkeypatch, models=None, crops=0):
    registry = FakeRegistry(models=models or [FakeModel(weight=1.0, fake_probability=0.8)],
                            crops=crops)
    monkeypatch.setattr(image_detector, "registry", registry)
    return registry


def test_analysis_blends_the_ensemble_and_the_forensics(monkeypatch, fake_forensics):
    _install_registry(
        monkeypatch,
        models=[
            FakeModel(name="a", weight=0.5, fake_probability=0.8),
            FakeModel(name="b", weight=0.5, fake_probability=0.4),
        ],
    )
    fake_forensics(heuristic=0.2)

    result = image_detector.analyse_image(image_bytes(make_image()))

    # model_score = 0.6; final = 0.85 * 0.6 + 0.15 * 0.2 = 0.54
    assert result["model_score"] == pytest.approx(0.6, abs=1e-4)
    assert result["forensic_score"] == pytest.approx(0.2, abs=1e-4)
    assert result["fake_probability"] == pytest.approx(0.54, abs=1e-4)
    assert result["classification"] == "SUSPICIOUS"
    assert result["is_deepfake"] is False


def test_weights_control_the_ensemble_score(monkeypatch, fake_forensics):
    _install_registry(
        monkeypatch,
        models=[
            FakeModel(name="a", weight=0.9, fake_probability=1.0),
            FakeModel(name="b", weight=0.1, fake_probability=0.0),
        ],
    )
    fake_forensics(heuristic=0.0)

    result = image_detector.analyse_image(image_bytes(make_image()))

    assert result["model_score"] == pytest.approx(0.9, abs=1e-4)
    assert result["fake_probability"] == pytest.approx(0.765, abs=1e-4)
    assert result["classification"] == "DEEPFAKE"


def test_a_confident_ensemble_reports_a_deepfake(monkeypatch, fake_forensics):
    _install_registry(monkeypatch, models=[FakeModel(weight=1.0, fake_probability=0.99)])
    fake_forensics(heuristic=0.99)

    result = image_detector.analyse_image(image_bytes(make_image()))

    assert result["classification"] == "DEEPFAKE"
    assert result["is_deepfake"] is True
    assert result["confidence"] == pytest.approx(result["fake_probability"], abs=1e-4)


def test_a_low_score_reports_authentic(monkeypatch, fake_forensics):
    _install_registry(monkeypatch, models=[FakeModel(weight=1.0, fake_probability=0.01)])
    fake_forensics(heuristic=0.0)

    result = image_detector.analyse_image(image_bytes(make_image()))

    assert result["classification"] == "AUTHENTIC"
    assert result["confidence"] > 0.98


@pytest.mark.parametrize(
    "model_score, heuristic, expected",
    [
        (0.60, 0.50, True),   # difference 0.10
        (0.60, 0.20, False),  # difference 0.40
        (0.60, 0.26, True),   # difference 0.34
        (0.60, 0.24, False),  # difference 0.36
    ],
)
def test_signals_agree_flag_tracks_the_gap(
    monkeypatch, fake_forensics, model_score, heuristic, expected
):
    _install_registry(
        monkeypatch, models=[FakeModel(weight=1.0, fake_probability=model_score)]
    )
    fake_forensics(heuristic=heuristic)

    result = image_detector.analyse_image(image_bytes(make_image()))

    assert result["signals_agree"] is expected


def test_face_crops_are_scored_alongside_the_full_frame(monkeypatch, fake_forensics):
    model = FakeModel(weight=1.0, fake_probability=0.5)
    _install_registry(monkeypatch, models=[model], crops=2)
    fake_forensics()

    result = image_detector.analyse_image(image_bytes(make_image()))

    assert result["faces_detected"] == 2
    assert result["analysed_crops"] == 3
    assert model.seen == [3]


def test_no_faces_means_only_the_full_frame_is_scored(monkeypatch, fake_forensics):
    model = FakeModel(weight=1.0, fake_probability=0.5)
    _install_registry(monkeypatch, models=[model], crops=0)
    fake_forensics()

    result = image_detector.analyse_image(image_bytes(make_image()))

    assert result["faces_detected"] == 0
    assert result["analysed_crops"] == 1
    assert model.seen == [1]


def test_oversized_images_are_scaled_down_to_the_working_size(
    monkeypatch, fake_forensics
):
    _install_registry(monkeypatch)
    fake_forensics()

    result = image_detector.analyse_image(
        image_bytes(make_image(width=3000, height=1500))
    )

    assert max(result["image"]["width"], result["image"]["height"]) == image_detector.MAX_SIDE
    assert result["image"]["height"] < result["image"]["width"]


def test_small_images_are_not_upscaled(monkeypatch, fake_forensics):
    _install_registry(monkeypatch)
    fake_forensics()

    result = image_detector.analyse_image(image_bytes(make_image(width=64, height=48)))

    assert result["image"] == {"width": 64, "height": 48}


def test_every_model_verdict_is_reported(monkeypatch, fake_forensics):
    _install_registry(
        monkeypatch,
        models=[
            FakeModel(name="a", weight=0.5, fake_probability=0.8),
            FakeModel(name="b", weight=0.5, fake_probability=0.1),
        ],
    )
    fake_forensics()

    result = image_detector.analyse_image(image_bytes(make_image()))

    assert [entry["model"] for entry in result["models"]] == ["a", "b"]


def test_the_response_carries_every_documented_field(monkeypatch, fake_forensics):
    _install_registry(monkeypatch)
    fake_forensics()

    result = image_detector.analyse_image(image_bytes(make_image()))

    assert {
        "media_type",
        "classification",
        "is_deepfake",
        "fake_probability",
        "confidence",
        "model_score",
        "forensic_score",
        "signals_agree",
        "faces_detected",
        "analysed_crops",
        "image",
        "models",
        "forensics",
        "explanation",
        "elapsed_seconds",
    } <= set(result)
    assert result["media_type"] == "image"
    assert result["elapsed_seconds"] >= 0


def test_the_explanation_mentions_the_face_count(monkeypatch, fake_forensics):
    _install_registry(monkeypatch, crops=2)
    fake_forensics()

    result = image_detector.analyse_image(image_bytes(make_image()))

    assert any("2 face region" in note for note in result["explanation"])


def test_the_explanation_flags_when_no_face_was_found(monkeypatch, fake_forensics):
    _install_registry(monkeypatch, crops=0)
    fake_forensics()

    result = image_detector.analyse_image(image_bytes(make_image()))

    assert any("No face was located" in note for note in result["explanation"])


def test_jpeg_and_png_uploads_both_analyse(monkeypatch, fake_forensics):
    _install_registry(monkeypatch)
    fake_forensics()

    for fmt in ("PNG", "JPEG"):
        result = image_detector.analyse_image(image_bytes(make_image(), fmt=fmt))
        assert result["media_type"] == "image"


def test_corrupt_upload_raises(monkeypatch, fake_forensics):
    _install_registry(monkeypatch)
    fake_forensics()

    with pytest.raises(Exception):
        image_detector.analyse_image(b"not an image at all")
