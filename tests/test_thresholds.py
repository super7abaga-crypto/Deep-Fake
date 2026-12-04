"""Verdict thresholds for the image, video and audio analysers."""

from __future__ import annotations

import pytest

from app.detectors import image_detector, video_detector


@pytest.mark.parametrize(
    "probability, expected",
    [
        (1.0, "DEEPFAKE"),
        (0.60, "DEEPFAKE"),
        (0.5999, "SUSPICIOUS"),
        (0.45, "SUSPICIOUS"),
        (0.40, "SUSPICIOUS"),
        (0.3999, "AUTHENTIC"),
        (0.0, "AUTHENTIC"),
    ],
)
def test_image_thresholds(probability, expected):
    assert image_detector._classify(probability) == expected


@pytest.mark.parametrize(
    "probability, flagged, expected",
    [
        (0.95, 1.0, "DEEPFAKE"),
        (0.60, 0.0, "DEEPFAKE"),
        (0.50, 0.6, "DEEPFAKE"),
        (0.55, 0.59, "SUSPICIOUS"),
        (0.45, 0.9, "SUSPICIOUS"),
        (0.40, 0.0, "SUSPICIOUS"),
        (0.39, 0.9, "AUTHENTIC"),
        (0.0, 0.0, "AUTHENTIC"),
    ],
)
def test_video_thresholds_relax_when_flagging_is_consistent(
    probability, flagged, expected
):
    assert video_detector._classify(probability, flagged) == expected


def test_threshold_table_is_ordered_high_to_low():
    thresholds = [threshold for threshold, _ in image_detector.CLASS_THRESHOLDS]

    assert thresholds == sorted(thresholds, reverse=True)
