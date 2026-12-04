"""Shared fixtures for the deepfake detection test suite.

The tests never download a Hugging Face model. Anything that would touch the
network is replaced with a deterministic fake, so the suite runs in a couple of
seconds on CPU.
"""

from __future__ import annotations

import io
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SAMPLES_DIR = REPO_ROOT / "samples"
TEST_MEDIA_DIR = REPO_ROOT / "test_media"

needs_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe are not installed",
)


# --------------------------------------------------------------------------- #
# Image helpers
# --------------------------------------------------------------------------- #


def make_image(width=256, height=256, colour=(120, 90, 60), mode="RGB") -> Image.Image:
    if mode in ("L", "1", "I", "F"):
        colour = 120
    return Image.new(mode, (width, height), colour)


def make_noise_image(width=256, height=256, seed=0) -> Image.Image:
    rng = np.random.default_rng(seed)
    data = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
    return Image.fromarray(data, "RGB")


def make_gradient_image(width=256, height=256) -> Image.Image:
    ramp = np.linspace(0, 255, width, dtype=np.float32)
    row = np.tile(ramp, (height, 1))
    data = np.stack([row, row, row], axis=-1).astype(np.uint8)
    return Image.fromarray(data, "RGB")


def image_bytes(image: Image.Image, fmt="PNG") -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    return buffer.getvalue()


@pytest.fixture()
def flat_png_bytes():
    return image_bytes(make_image())


@pytest.fixture()
def noise_png_bytes():
    return image_bytes(make_noise_image())


@pytest.fixture()
def sample_image_path():
    return SAMPLES_DIR / "real_face_1.jpg"


# --------------------------------------------------------------------------- #
# Audio helpers
# --------------------------------------------------------------------------- #


def tone(seconds=1.0, frequency=440.0, sample_rate=16_000, amplitude=0.3):
    t = np.linspace(0, seconds, int(seconds * sample_rate), endpoint=False)
    return (amplitude * np.sin(2 * np.pi * frequency * t)).astype(np.float32)


@pytest.fixture()
def sine_wave():
    return tone()


# --------------------------------------------------------------------------- #
# Fake detector plumbing
# --------------------------------------------------------------------------- #


class FakeVerdict:
    """Minimal stand-in for ``models.ModelVerdict``."""

    def __init__(self, name, repo, fake_probability, label=None):
        self.name = name
        self.repo = repo
        self.fake_probability = fake_probability
        self.label = label or ("deepfake" if fake_probability >= 0.5 else "authentic")

    def as_dict(self):
        return {
            "model": self.name,
            "repo": self.repo,
            "fake_probability": round(self.fake_probability, 4),
            "predicted_label": self.label,
            "scores": {},
        }


class FakeModel:
    def __init__(self, name="fake-model", weight=1.0, fake_probability=0.0, seen=None):
        self.name = name
        self.repo = f"test/{name}"
        self.weight = weight
        self.fake_probability = fake_probability
        self.seen = seen if seen is not None else []
        self.outputs = "sigmoid"

    def predict(self, images):
        images = list(images)
        self.seen.append(len(images))
        return FakeVerdict(self.name, self.repo, self.fake_probability)


class FakeFace:
    """Face detector stub that reports a fixed number of crops."""

    def __init__(self, crops=0, available=True):
        self.crops = crops
        self.available = available

    def detect(self, img, max_faces=3):
        return [img.copy() for _ in range(self.crops)]


class FakeRegistry:
    def __init__(self, models=None, crops=0, available=True):
        self.models = models if models is not None else [FakeModel()]
        self.loaded = False
        self.errors = []
        self._face = FakeFace(crops=crops, available=available)

    @property
    def face(self):
        return self._face

    def load(self):
        self.loaded = True

    @property
    def ready(self):
        return self.loaded and bool(self.models)

    def info(self):
        return {
            "ready": self.ready,
            "device": "cpu",
            "models": [
                {"name": m.name, "repo": m.repo, "weight": m.weight, "outputs": "sigmoid"}
                for m in self.models
            ],
            "face_detector": "stub",
            "load_errors": self.errors,
        }
