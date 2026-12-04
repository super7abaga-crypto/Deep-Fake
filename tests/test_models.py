"""Model registry, weight blending and the face cropper."""

from __future__ import annotations

import sys

import pytest

from app.detectors import models as models_module
from app.detectors.models import (
    ENSEMBLE,
    ModelRegistry,
    ModelVerdict,
    _fake_index,
)


# --------------------------------------------------------------------------- #
# _fake_index
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "id2label, expected_index, expected_label",
    [
        ({0: "real", 1: "fake"}, 1, "fake"),
        ({0: "deepfake", 1: "real"}, 0, "deepfake"),
        ({0: "human", 1: "ai"}, 1, "ai"),
        ({0: "authentic", 1: "manipulated"}, 1, "manipulated"),
        ({0: "synthetic", 1: "natural"}, 0, "synthetic"),
        ({0: "forged", 1: "genuine"}, 0, "forged"),
    ],
)
def test_fake_index_finds_the_manipulated_label(id2label, expected_index, expected_label):
    index, label = _fake_index(id2label)

    assert index == expected_index
    assert label == expected_label


def test_fake_index_falls_back_to_one_when_no_label_matches():
    index, label = _fake_index({0: "class_a", 1: "class_b"})

    assert index == 1
    assert label == "class_b"


def test_fake_index_scans_labels_in_numeric_order():
    index, _ = _fake_index({2: "fake", 0: "real", 1: "synthetic"})

    assert index == 1


# --------------------------------------------------------------------------- #
# ModelVerdict
# --------------------------------------------------------------------------- #


def test_model_verdict_serialises_and_rounds():
    verdict = ModelVerdict(
        name="ViT",
        repo="org/model",
        fake_probability=0.123456,
        label="deepfake",
        raw_scores={"fake": 0.123456, "real": 0.876544},
    )

    payload = verdict.as_dict()

    assert payload["model"] == "ViT"
    assert payload["repo"] == "org/model"
    assert payload["fake_probability"] == 0.1235
    assert payload["predicted_label"] == "deepfake"
    assert payload["scores"] == {"fake": 0.1235, "real": 0.8765}


def test_model_verdict_handles_missing_raw_scores():
    verdict = ModelVerdict("ViT", "org/model", 0.5, "authentic")

    assert verdict.as_dict()["scores"] == {}


# --------------------------------------------------------------------------- #
# ModelRegistry
# --------------------------------------------------------------------------- #


def test_ensemble_weights_are_normalised_on_load(monkeypatch):
    weights = iter([0.70, 0.20, 0.10])
    monkeypatch.setattr(models_module, "ImageModel", lambda **spec: _StubModel(next(weights)))

    registry = ModelRegistry()
    registry.load()

    assert sum(model.weight for model in registry.models) == pytest.approx(1.0)
    assert registry.ready is True


def test_ensemble_weights_are_renormalised_when_a_model_fails(monkeypatch):
    def fake_image_model(repo, name, weight, outputs):
        if repo == "Wvolf/ViT_Deepfake_Detection":
            raise OSError("download failed")
        return _StubModel(weight)

    monkeypatch.setattr(models_module, "ImageModel", fake_image_model)

    registry = ModelRegistry()
    registry.load()

    assert len(registry.models) == 2
    assert sum(model.weight for model in registry.models) == pytest.approx(1.0)
    assert any("Wvolf" in error for error in registry.errors)


def test_load_raises_when_every_model_fails(monkeypatch):
    def fake_image_model(**spec):
        raise OSError("offline")

    monkeypatch.setattr(models_module, "ImageModel", fake_image_model)

    registry = ModelRegistry()

    with pytest.raises(RuntimeError, match="No detection models could be loaded"):
        registry.load()

    assert registry.ready is False
    assert len(registry.errors) == len(ENSEMBLE)


def test_load_is_idempotent(monkeypatch):
    calls = []

    def fake_image_model(repo, name, weight, outputs):
        calls.append(repo)
        return _StubModel(weight)

    monkeypatch.setattr(models_module, "ImageModel", fake_image_model)

    registry = ModelRegistry()
    registry.load()
    registry.load()

    assert len(calls) == len(ENSEMBLE)


def test_registry_is_not_ready_before_loading():
    assert ModelRegistry().ready is False


def test_registry_info_describes_the_loaded_state(monkeypatch):
    monkeypatch.setattr(models_module, "ImageModel", lambda **spec: _StubModel(spec["weight"]))
    monkeypatch.setattr(models_module, "FaceCropper", lambda: _StubFace())

    registry = ModelRegistry()
    registry.load()

    info = registry.info()

    assert info["ready"] is True
    assert info["device"] == "cpu"
    assert len(info["models"]) == len(ENSEMBLE)
    assert all({"name", "repo", "weight", "outputs"} <= set(model) for model in info["models"])
    assert info["face_detector"] == "haarcascade_frontalface_default"


def test_registry_info_reports_load_errors(monkeypatch):
    monkeypatch.setattr(
        models_module,
        "ImageModel",
        lambda **spec: (_ for _ in ()).throw(OSError("nope")),
    )

    registry = ModelRegistry()
    with pytest.raises(RuntimeError):
        registry.load()

    assert len(registry.info()["load_errors"]) == len(ENSEMBLE)


def test_face_detector_is_created_lazily(monkeypatch):
    created = []

    def fake_cropper():
        created.append(True)
        return _StubFace()

    monkeypatch.setattr(models_module, "FaceCropper", fake_cropper)

    registry = ModelRegistry()
    assert created == []

    registry.face
    assert created == [True]


# --------------------------------------------------------------------------- #
# FaceCropper
# --------------------------------------------------------------------------- #


def test_face_cropper_disables_itself_when_opencv_is_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "cv2", None)

    cropper = models_module.FaceCropper()

    assert cropper.available is False
    assert cropper.detect(_dummy_image()) == []


def test_face_cropper_detects_faces_with_the_bundled_cascade():
    pytest.importorskip("cv2")
    from PIL import Image

    cropper = models_module.FaceCropper()
    assert cropper.available is True

    faces = cropper.detect(Image.new("RGB", (128, 128), (30, 30, 30)))

    assert isinstance(faces, list)


def test_face_cropper_returns_nothing_when_no_face_is_present():
    pytest.importorskip("cv2")
    from PIL import Image

    cropper = models_module.FaceCropper()

    assert cropper.detect(Image.new("RGB", (256, 256), (128, 128, 128))) == []


# --------------------------------------------------------------------------- #
# ImageModel.predict blending maths
# --------------------------------------------------------------------------- #


def test_sigmoid_model_reports_one_probability_per_crop():
    torch = pytest.importorskip("torch")
    from PIL import Image

    model = _make_image_model(sigmoid=True, fake_index=0, fake_label="deepfake")
    model.processor = _StubProcessor()
    model.model = _StubTorchModel(torch.tensor([[3.0], [-1.0]]))

    verdict = model.predict([Image.new("RGB", (8, 8)), Image.new("RGB", (8, 8))])

    expected = float(torch.sigmoid(torch.tensor([3.0, -1.0])).mean())
    assert verdict.fake_probability == pytest.approx(expected, abs=1e-5)
    assert verdict.label == "deepfake"
    assert verdict.raw_scores["fake"] == pytest.approx(expected, abs=1e-5)


def test_sigmoid_model_labels_a_low_score_authentic():
    torch = pytest.importorskip("torch")
    from PIL import Image

    model = _make_image_model(sigmoid=True, fake_index=0, fake_label="deepfake")
    model.processor = _StubProcessor()
    model.model = _StubTorchModel(torch.tensor([[-3.0], [-3.0]]))

    verdict = model.predict([Image.new("RGB", (8, 8))])

    assert verdict.label == "authentic"


def test_softmax_model_picks_the_fake_class_column():
    torch = pytest.importorskip("torch")
    from PIL import Image

    model = _make_image_model(sigmoid=False, fake_index=1, fake_label="fake")
    model.processor = _StubProcessor()
    model.model = _StubTorchModel(torch.tensor([[0.0, 5.0]]))

    verdict = model.predict([Image.new("RGB", (8, 8))])

    assert verdict.fake_probability > 0.99
    assert verdict.label == "fake"
    assert verdict.raw_scores["fake"] > 0.99


def test_softmax_model_uses_the_mean_across_crops():
    torch = pytest.importorskip("torch")
    from PIL import Image

    model = _make_image_model(sigmoid=False, fake_index=1, fake_label="fake")
    model.processor = _StubProcessor()
    model.model = _StubTorchModel(torch.tensor([[5.0, 0.0], [0.0, 5.0]]))

    verdict = model.predict([Image.new("RGB", (8, 8)), Image.new("RGB", (8, 8))])

    assert verdict.fake_probability == pytest.approx(0.5, abs=1e-4)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


class _StubModel:
    def __init__(self, weight):
        self.weight = weight
        self.name = "stub"
        self.repo = "stub/model"
        self.outputs = "sigmoid"


class _StubFace:
    available = True

    def detect(self, img, max_faces=3):
        return []


class _StubProcessor:
    def __call__(self, images, return_tensors="pt"):
        return {}


class _StubTorchModel:
    def __init__(self, logits):
        self._logits = logits

    def __call__(self, **kwargs):
        return type("Output", (), {"logits": self._logits})()


def _dummy_image():
    from PIL import Image

    return Image.new("RGB", (8, 8))


def _make_image_model(sigmoid, fake_index, fake_label):
    model = object.__new__(models_module.ImageModel)
    model.repo = "stub/model"
    model.name = "stub"
    model.weight = 1.0
    model.outputs = "sigmoid" if sigmoid else "softmax"
    model.sigmoid = sigmoid
    model.fake_idx = fake_index
    model.fake_label = fake_label
    model.id2label = {0: "real", 1: "fake"}
    return model
