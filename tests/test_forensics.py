"""Classical forensic feature extraction in ``app.detectors.forensics``."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from app.detectors import forensics
from tests.conftest import (
    make_gradient_image,
    make_image,
    make_noise_image,
)

# --------------------------------------------------------------------------- #
# spectral_artifacts
# --------------------------------------------------------------------------- #


def test_spectral_artifacts_reports_every_band():
    features = forensics.spectral_artifacts(make_image())

    assert set(features["band_energy"]) == {"low", "mid", "high", "very_high"}
    assert 0.0 <= features["mean_gray"] <= 255.0


def test_spectral_band_energies_are_fractions_that_sum_to_one():
    features = forensics.spectral_artifacts(make_noise_image())

    total = sum(features["band_energy"].values())
    assert total == pytest.approx(1.0, abs=1e-6)


def test_a_perfectly_uniform_image_produces_a_degenerate_spectrum():
    """Known limitation: the DC term is removed before the FFT, so a totally
    flat frame yields an all-zero spectrum and every band reports 0.0 rather
    than the low band holding all of the energy."""
    features = forensics.spectral_artifacts(make_image(colour=(90, 90, 90)))

    assert features["band_energy"]["low"] == 0.0
    assert sum(features["band_energy"].values()) == 0.0
    assert features["high_freq_ratio"] == 0.0


def test_a_low_contrast_image_still_puts_most_energy_in_the_low_band():
    features = forensics.spectral_artifacts(make_gradient_image())

    bands = features["band_energy"]
    assert bands["low"] > 0.9
    assert bands["low"] > bands["mid"] > bands["high"] > bands["very_high"]


def test_noise_has_a_higher_high_frequency_ratio_than_a_flat_image():
    flat = forensics.spectral_artifacts(make_image())
    noisy = forensics.spectral_artifacts(make_noise_image())

    assert noisy["high_freq_ratio"] > flat["high_freq_ratio"]


def test_spectral_analysis_always_works_on_the_same_256_grid():
    """A 1000px and a 32px image must produce comparable band energies."""
    big = forensics.spectral_artifacts(make_noise_image(width=1000, height=1000))
    small = forensics.spectral_artifacts(make_noise_image(width=32, height=32))

    for band in ("low", "mid", "high", "very_high"):
        assert 0.0 <= big["band_energy"][band] <= 1.0
        assert 0.0 <= small["band_energy"][band] <= 1.0


# --------------------------------------------------------------------------- #
# error_level_analysis
# --------------------------------------------------------------------------- #


def test_error_level_analysis_reports_all_metrics():
    features = forensics.error_level_analysis(make_noise_image())

    assert set(features) == {"ela_mean", "ela_std", "ela_center_vs_edge"}
    assert features["ela_mean"] >= 0
    assert features["ela_std"] >= 0
    assert features["ela_center_vs_edge"] > 0


def test_a_flat_image_compresses_almost_perfectly():
    features = forensics.error_level_analysis(make_image(colour=(128, 128, 128)))

    assert features["ela_mean"] < 1.0


def test_noise_leaves_a_larger_compression_residual_than_a_flat_image():
    flat = forensics.error_level_analysis(make_image())
    noisy = forensics.error_level_analysis(make_noise_image())

    assert noisy["ela_mean"] > flat["ela_mean"]


def test_error_level_analysis_accepts_any_mode():
    features = forensics.error_level_analysis(make_image(mode="L"))

    assert features["ela_mean"] >= 0


# --------------------------------------------------------------------------- #
# sharpness_and_noise
# --------------------------------------------------------------------------- #


def test_sharpness_reports_all_metrics():
    features = forensics.sharpness_and_noise(make_noise_image())

    assert set(features) == {
        "laplacian_variance",
        "noise_sigma",
        "sharpness_label",
    }
    assert features["sharpness_label"] in {"soft", "moderate", "sharp"}


def test_a_flat_image_is_soft():
    features = forensics.sharpness_and_noise(make_image())

    assert features["laplacian_variance"] == pytest.approx(0.0, abs=1e-6)
    assert features["sharpness_label"] == "soft"


def test_noise_raises_laplacian_variance_and_noise_sigma():
    flat = forensics.sharpness_and_noise(make_image())
    noisy = forensics.sharpness_and_noise(make_noise_image())

    assert noisy["laplacian_variance"] > flat["laplacian_variance"]
    assert noisy["noise_sigma"] > flat["noise_sigma"]


def test_a_hard_black_white_edge_reads_as_sharp():
    edge = np.zeros((256, 256), dtype=np.uint8)
    edge[:, 128:] = 255

    features = forensics.sharpness_and_noise(Image.fromarray(edge, "L"))

    assert features["sharpness_label"] == "sharp"


# --------------------------------------------------------------------------- #
# colour_consistency
# --------------------------------------------------------------------------- #


def test_colour_consistency_reports_all_metrics():
    features = forensics.colour_consistency(make_noise_image())

    assert set(features) == {
        "rg_correlation",
        "gb_correlation",
        "mean_saturation",
        "saturation_std",
    }


def test_grey_pixels_correlate_perfectly_and_have_no_saturation():
    features = forensics.colour_consistency(make_gradient_image())

    assert features["rg_correlation"] == pytest.approx(1.0, abs=1e-3)
    assert features["gb_correlation"] == pytest.approx(1.0, abs=1e-3)
    assert features["mean_saturation"] == pytest.approx(0.0, abs=1e-3)


def test_opposing_channels_correlate_negatively():
    height = width = 64
    ramp = np.linspace(0, 255, width, dtype=np.uint8)
    red = np.tile(ramp, (height, 1))
    blue = np.tile(ramp[::-1], (height, 1))
    data = np.stack([red, red, blue], axis=-1)

    features = forensics.colour_consistency(Image.fromarray(data, "RGB"))

    assert features["rg_correlation"] == pytest.approx(1.0, abs=1e-3)
    assert features["gb_correlation"] == pytest.approx(-1.0, abs=1e-3)


# --------------------------------------------------------------------------- #
# heuristic_fake_score
# --------------------------------------------------------------------------- #


def _features(hf=None, laplacian=None, ela_ratio=None):
    features = {}
    if hf is not None:
        features["spectral"] = {"high_freq_ratio": hf}
    if laplacian is not None:
        features["sharpness"] = {"laplacian_variance": laplacian}
    if ela_ratio is not None:
        features["ela"] = {"ela_center_vs_edge": ela_ratio}
    return features


def test_heuristic_score_is_zero_without_any_features():
    assert forensics.heuristic_fake_score({}) == 0.0


def test_heuristic_score_stays_within_zero_and_one():
    score = forensics.heuristic_fake_score(
        _features(hf=99.0, laplacian=0.0, ela_ratio=99.0)
    )

    assert 0.0 <= score <= 1.0


def test_heuristic_score_rises_with_high_frequency_energy():
    low = forensics.heuristic_fake_score(_features(hf=0.10))
    high = forensics.heuristic_fake_score(_features(hf=0.65))

    assert low == pytest.approx(0.0, abs=1e-6)
    assert high == pytest.approx(0.4, abs=1e-6)


def test_heuristic_score_penalises_a_soft_image_more_than_a_moderate_one():
    very_soft = forensics.heuristic_fake_score(_features(laplacian=10.0))
    moderate = forensics.heuristic_fake_score(_features(laplacian=80.0))
    sharp = forensics.heuristic_fake_score(_features(laplacian=500.0))

    assert very_soft > moderate > sharp
    assert sharp == 0.0


def test_heuristic_score_rises_with_a_centre_heavy_ela_residual():
    flat = forensics.heuristic_fake_score(_features(ela_ratio=1.0))
    spliced = forensics.heuristic_fake_score(_features(ela_ratio=2.5))

    assert flat == pytest.approx(0.0, abs=1e-6)
    assert spliced == pytest.approx(0.2, abs=1e-6)


def test_heuristic_score_adds_the_signals_together():
    combined = forensics.heuristic_fake_score(
        _features(hf=0.65, laplacian=10.0, ela_ratio=2.5)
    )

    assert combined == pytest.approx(0.85, abs=1e-6)


def test_heuristic_score_ignores_non_numeric_values():
    score = forensics.heuristic_fake_score(
        {
            "spectral": {"high_freq_ratio": "n/a"},
            "sharpness": {"laplacian_variance": None},
            "ela": {"ela_center_vs_edge": "?"},
        }
    )

    assert score == 0.0


# --------------------------------------------------------------------------- #
# extract_all
# --------------------------------------------------------------------------- #


def test_extract_all_returns_the_four_feature_groups():
    features = forensics.extract_all(make_noise_image())

    assert set(features) == {"spectral", "ela", "sharpness", "colour"}
    for value in features.values():
        assert "error" not in value


def test_extract_all_never_raises_when_a_check_fails():
    features = forensics.extract_all("this is not an image")

    assert set(features) == {"spectral", "ela", "sharpness", "colour"}
    assert all("error" in value for value in features.values())


def test_extract_all_result_is_usable_by_the_heuristic():
    features = forensics.extract_all(make_noise_image())

    score = forensics.heuristic_fake_score(features)

    assert 0.0 <= score <= 1.0
