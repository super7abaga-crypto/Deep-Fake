"""Window sampling, acoustic descriptors and score aggregation for audio."""

from __future__ import annotations

import math
import os

import numpy as np
import pytest

from app.detectors import audio_detector
from tests.conftest import needs_ffmpeg, tone

SAMPLE_RATE = audio_detector.SAMPLE_RATE
WINDOW = int(audio_detector.WINDOW_SECONDS * SAMPLE_RATE)
HOP = int(audio_detector.HOP_SECONDS * SAMPLE_RATE)


# --------------------------------------------------------------------------- #
# _windows
# --------------------------------------------------------------------------- #


def test_a_clip_shorter_than_one_window_is_scored_as_a_single_window():
    signal = np.zeros(1000, dtype=np.float32)

    windows = audio_detector._windows(signal)

    assert len(windows) == 1
    assert len(windows[0]) == 1000


def test_a_clip_exactly_one_window_long_is_not_split():
    signal = np.zeros(WINDOW, dtype=np.float32)

    windows = audio_detector._windows(signal)

    assert len(windows) == 1
    assert len(windows[0]) == WINDOW


def test_longer_clips_are_split_into_full_windows():
    signal = np.zeros(WINDOW * 3, dtype=np.float32)

    windows = audio_detector._windows(signal)

    assert len(windows) >= 2
    assert all(len(window) == WINDOW for window in windows)


def test_consecutive_windows_advance_by_the_hop_size():
    signal = np.arange(WINDOW + 2 * HOP, dtype=np.float32)

    windows = audio_detector._windows(signal)

    assert windows[0][0] == 0
    assert windows[1][0] == HOP


def test_the_number_of_windows_is_capped():
    signal = np.zeros(WINDOW * 40, dtype=np.float32)

    windows = audio_detector._windows(signal)

    assert len(windows) <= audio_detector.MAX_WINDOWS


def test_windows_shorter_than_half_a_second_are_dropped():
    # one full window plus a 0.4s tail: the tail must not become a window
    signal = np.zeros(WINDOW + int(0.4 * SAMPLE_RATE), dtype=np.float32)

    windows = audio_detector._windows(signal)

    assert all(len(window) >= SAMPLE_RATE * 0.5 for window in windows)


# --------------------------------------------------------------------------- #
# _acoustic_features
# --------------------------------------------------------------------------- #


def test_acoustic_features_describe_a_tone():
    features = audio_detector._acoustic_features(tone(seconds=1.0, frequency=440.0))

    assert features["duration_seconds"] == pytest.approx(1.0, abs=0.01)
    assert features["spectral_centroid_hz"] == pytest.approx(440.0, rel=0.1)
    assert features["rms"] > 0.1
    assert 0.0 <= features["spectral_flatness"] <= 1.0
    assert 0.0 <= features["energy_above_8khz"] <= 1.0


def test_a_pure_tone_has_low_spectral_flatness():
    features = audio_detector._acoustic_features(tone(frequency=440.0))

    assert features["spectral_flatness"] < 0.05


def test_white_noise_has_high_spectral_flatness():
    rng = np.random.default_rng(7)
    noise = rng.normal(0, 0.1, SAMPLE_RATE).astype(np.float32)

    features = audio_detector._acoustic_features(noise)

    assert features["spectral_flatness"] > 0.3


def test_a_low_tone_leaves_no_energy_above_eight_kilohertz():
    features = audio_detector._acoustic_features(tone(frequency=300.0))

    assert features["energy_above_8khz"] < 1e-6


def test_energy_above_eight_kilohertz_is_always_zero_at_sixteen_kilohertz():
    """Known defect: the signal is sampled at 16 kHz, so Nyquist is 8 kHz and
    ``freqs > 8000`` can never select a bin. The vocoder-rolloff signal this
    feature was meant to provide is therefore inert."""
    rng = np.random.default_rng(3)
    noise = rng.normal(0, 0.2, SAMPLE_RATE).astype(np.float32)

    assert audio_detector._acoustic_features(noise)["energy_above_8khz"] == 0.0
    assert (
        audio_detector._acoustic_features(tone(frequency=4_000.0))[
            "energy_above_8khz"
        ]
        == 0.0
    )


def test_a_very_short_signal_only_reports_its_duration():
    features = audio_detector._acoustic_features(np.zeros(100, dtype=np.float32))

    assert set(features) == {"duration_seconds"}


# --------------------------------------------------------------------------- #
# _read_wav
# --------------------------------------------------------------------------- #


def test_read_wav_flattens_stereo_to_mono(tmp_path):
    sf = pytest.importorskip("soundfile")

    path = tmp_path / "stereo.wav"
    left = tone(frequency=440.0)
    right = tone(frequency=440.0)
    sf.write(path, np.stack([left, right], axis=1), SAMPLE_RATE)

    data = audio_detector._read_wav(str(path))

    assert data.ndim == 1
    assert len(data) == len(left)


def test_read_wav_resamples_to_the_expected_rate(tmp_path):
    sf = pytest.importorskip("soundfile")

    path = tmp_path / "eight_khz.wav"
    sf.write(path, tone(seconds=1.0, sample_rate=8000), 8000)

    data = audio_detector._read_wav(str(path))

    assert len(data) == pytest.approx(SAMPLE_RATE, rel=0.01)


# --------------------------------------------------------------------------- #
# decode_to_wav
# --------------------------------------------------------------------------- #


@needs_ffmpeg
def test_decode_to_wav_normalises_any_container(tmp_path):
    sf = pytest.importorskip("soundfile")

    source = tmp_path / "source_44k_stereo.wav"
    mono = tone(seconds=1.0, sample_rate=44_100)
    sf.write(source, np.stack([mono, mono], axis=1), 44_100)

    decoded = audio_detector.decode_to_wav(str(source))
    try:
        data, rate = sf.read(decoded)

        assert rate == SAMPLE_RATE
        assert data.ndim == 1
        assert len(data) == pytest.approx(SAMPLE_RATE, rel=0.05)
    finally:
        os.unlink(decoded)


@needs_ffmpeg
def test_decode_to_wav_rejects_a_file_it_cannot_read(tmp_path):
    source = tmp_path / "not_audio.txt"
    source.write_text("this is plain text, not audio")

    with pytest.raises(ValueError, match="Could not decode audio track"):
        audio_detector.decode_to_wav(str(source))


# --------------------------------------------------------------------------- #
# analyse_audio aggregation
# --------------------------------------------------------------------------- #


class _FakeConfig:
    id2label = {0: "fake", 1: "real"}


class _FakeLogits:
    def __init__(self, logits):
        import torch

        self.logits = torch.tensor([logits], dtype=torch.float32)


class _FakeAudioModel:
    """Returns a softmax probability of `probability` for the fake class."""

    def __init__(self, probabilities):
        self.config = _FakeConfig()
        self._probabilities = list(probabilities)
        self._calls = 0

    def __call__(self, **kwargs):
        probability = self._probabilities[min(self._calls, len(self._probabilities) - 1)]
        self._calls += 1
        probability = min(max(probability, 1e-6), 1 - 1e-6)
        fake_logit = math.log(probability / (1 - probability))
        return _FakeLogits([fake_logit, 0.0])


@pytest.fixture()
def stubbed_audio(monkeypatch, tmp_path):
    """Replace the model, the decoder and the file reader with fakes."""

    def _install(probabilities, windows=None):
        windows = windows or len(probabilities)
        signal = np.zeros(WINDOW * windows, dtype=np.float32)
        wav_path = tmp_path / "decoded.wav"
        wav_path.write_bytes(b"placeholder")

        model = _FakeAudioModel(probabilities)
        monkeypatch.setattr(audio_detector, "_audio_model", model, raising=False)
        monkeypatch.setattr(audio_detector, "_audio_processor", lambda *a, **k: {}, raising=False)
        monkeypatch.setattr(audio_detector, "_load_error", None, raising=False)
        monkeypatch.setattr(audio_detector, "decode_to_wav", lambda path: str(wav_path))
        monkeypatch.setattr(audio_detector, "_read_wav", lambda path: signal)
        return model

    return _install


def test_analyse_audio_blends_the_mean_and_peak_window_scores(stubbed_audio):
    stubbed_audio([0.2, 0.8])

    result = audio_detector.analyse_audio("whatever.mp3")

    # 0.6 * mean(0.5) + 0.4 * max(0.8) = 0.62
    assert result["model_score"] == pytest.approx(0.5, abs=1e-4)
    assert result["window_max_score"] == pytest.approx(0.8, abs=1e-4)
    assert result["fake_probability"] == pytest.approx(0.62, abs=1e-4)


@pytest.mark.parametrize(
    "probabilities, expected_label",
    [
        ([0.95, 0.95], "DEEPFAKE"),
        ([0.5, 0.5], "SUSPICIOUS"),
        ([0.05, 0.05], "AUTHENTIC"),
    ],
)
def test_analyse_audio_labels_follow_the_thresholds(
    stubbed_audio, probabilities, expected_label
):
    stubbed_audio(probabilities)

    result = audio_detector.analyse_audio("whatever.mp3")

    assert result["classification"] == expected_label
    assert result["is_deepfake"] is (expected_label == "DEEPFAKE")


def test_analyse_audio_counts_the_windows_that_agree(stubbed_audio):
    stubbed_audio([0.9, 0.1, 0.9, 0.9])

    result = audio_detector.analyse_audio("whatever.mp3")

    assert result["windows_scored"] == 4
    assert result["windows_flagged_fake"] == 3
    assert result["fake_window_fraction"] == pytest.approx(0.75)
    assert len(result["window_scores"]) == 4


def test_analyse_audio_reports_confidence_and_media_type(stubbed_audio):
    stubbed_audio([0.9, 0.9])

    result = audio_detector.analyse_audio("whatever.mp3")

    assert result["media_type"] == "audio"
    assert result["confidence"] == pytest.approx(result["fake_probability"], abs=1e-4)
    assert result["model"] == audio_detector.MODEL_ID


def test_analyse_audio_includes_an_explanation_and_acoustics(stubbed_audio):
    stubbed_audio([0.9, 0.1])

    result = audio_detector.analyse_audio("whatever.mp3")

    assert isinstance(result["explanation"], list)
    assert len(result["explanation"]) == 3
    assert "duration_seconds" in result["acoustics"]


def test_analyse_audio_cleans_up_the_decoded_file(stubbed_audio, tmp_path):
    stubbed_audio([0.9, 0.9])
    wav_path = tmp_path / "decoded.wav"

    audio_detector.analyse_audio("whatever.mp3")

    assert not wav_path.exists()


def test_analyse_audio_raises_when_no_model_is_available(monkeypatch):
    monkeypatch.setattr(audio_detector, "_audio_model", None, raising=False)
    monkeypatch.setattr(audio_detector, "_load_error", "model missing", raising=False)
    monkeypatch.setattr(audio_detector, "_ensure_model", lambda: None)

    with pytest.raises(RuntimeError, match="Audio model unavailable"):
        audio_detector.analyse_audio("whatever.mp3")


def test_audio_available_reports_false_when_loading_failed(monkeypatch):
    monkeypatch.setattr(audio_detector, "_audio_model", None, raising=False)
    monkeypatch.setattr(audio_detector, "_load_error", "boom", raising=False)
    monkeypatch.setattr(audio_detector, "_ensure_model", lambda: None)

    assert audio_detector.audio_available() is False
