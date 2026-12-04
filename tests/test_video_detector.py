"""Frame sampling, ffprobe metadata and score aggregation for video."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from PIL import Image

from app.detectors import audio_detector, video_detector
from tests.conftest import FakeFace, FakeModel, FakeRegistry, needs_ffmpeg


def _write_frames(tmp_path: Path, count: int) -> list[tuple[float, str]]:
    paths = []
    for index in range(count):
        path = tmp_path / f"frame_{index:03d}.jpg"
        Image.new("RGB", (32, 32), (index * 10, 40, 60)).save(path)
        paths.append((round(index * 0.5, 2), str(path)))
    return paths


@pytest.fixture()
def fake_video(monkeypatch, tmp_path):
    """Stub the registry, ffprobe, frame extraction and frame scoring."""

    def _install(scores, has_audio=False, audio=None, audio_error=None):
        monkeypatch.setattr(video_detector, "registry", FakeRegistry(models=[FakeModel()]))
        monkeypatch.setattr(
            video_detector,
            "probe",
            lambda path: {
                "duration_seconds": 6.0,
                "width": 640,
                "height": 360,
                "fps": 25.0,
                "codec": "h264",
                "has_audio": has_audio,
                "audio_codec": "aac" if has_audio else None,
            },
        )
        frames = _write_frames(tmp_path, len(scores))
        monkeypatch.setattr(
            video_detector, "extract_frames", lambda path, tmpdir, n: frames
        )

        remaining = iter(scores)
        monkeypatch.setattr(
            video_detector, "_score_frame", lambda img: next(remaining)
        )

        def fake_audio(path):
            if audio_error is not None:
                raise RuntimeError(audio_error)
            return audio

        monkeypatch.setattr(audio_detector, "analyse_audio", fake_audio)
        return frames

    return _install


def test_visual_score_blends_the_mean_and_the_peak(monkeypatch, fake_video):
    fake_video([0.2, 0.4, 0.9])

    result = video_detector.analyse_video("clip.mp4", include_audio=False)

    mean = (0.2 + 0.4 + 0.9) / 3
    expected_visual = 0.75 * mean + 0.25 * 0.9

    assert result["mean_frame_score"] == pytest.approx(mean, abs=1e-3)
    assert result["max_frame_score"] == pytest.approx(0.9, abs=1e-3)
    assert result["visual_score"] == pytest.approx(expected_visual, abs=1e-3)
    assert result["fake_probability"] == pytest.approx(expected_visual, abs=1e-3)


def test_flagged_fraction_counts_frames_at_or_above_half(monkeypatch, fake_video):
    fake_video([0.9, 0.9, 0.1, 0.5])

    result = video_detector.analyse_video("clip.mp4", include_audio=False)

    assert result["flagged_frame_fraction"] == pytest.approx(0.75)
    assert result["frames_analysed"] == 4


def test_audio_pulls_the_final_score(monkeypatch, fake_video):
    fake_video(
        [0.8, 0.8],
        has_audio=True,
        audio={"fake_probability": 0.4, "classification": "SUSPICIOUS"},
    )

    result = video_detector.analyse_video("clip.mp4")

    visual = result["visual_score"]
    assert result["fake_probability"] == pytest.approx(
        0.7 * visual + 0.3 * 0.4, abs=1e-4
    )
    assert result["audio"]["classification"] == "SUSPICIOUS"


def test_audio_is_ignored_when_the_file_has_no_track(monkeypatch, fake_video):
    fake_video([0.8, 0.8], has_audio=False)

    result = video_detector.analyse_video("clip.mp4")

    assert result["audio"] is None
    assert result["fake_probability"] == pytest.approx(result["visual_score"], abs=1e-6)
    assert any("No audio track" in note for note in result["explanation"])


def test_audio_can_be_skipped_explicitly(monkeypatch, fake_video):
    fake_video(
        [0.8, 0.8], has_audio=True, audio={"fake_probability": 0.9, "classification": "DEEPFAKE"}
    )

    result = video_detector.analyse_video("clip.mp4", include_audio=False)

    assert result["audio"] is None
    assert result["fake_probability"] == pytest.approx(result["visual_score"], abs=1e-6)


def test_a_broken_audio_track_is_reported_not_fatal(monkeypatch, fake_video):
    fake_video([0.8, 0.8], has_audio=True, audio_error="codec exploded")

    result = video_detector.analyse_video("clip.mp4")

    assert result["audio"] is None
    assert any("codec exploded" in note for note in result["explanation"])
    assert result["fake_probability"] == pytest.approx(result["visual_score"], abs=1e-6)


def test_the_timeline_records_every_sampled_frame(monkeypatch, fake_video):
    frames = fake_video([0.1, 0.2, 0.3])

    result = video_detector.analyse_video("clip.mp4", include_audio=False)

    assert len(result["timeline"]) == len(frames)
    assert [entry["timestamp_seconds"] for entry in result["timeline"]] == [
        timestamp for timestamp, _ in frames
    ]
    assert [entry["fake_probability"] for entry in result["timeline"]] == [0.1, 0.2, 0.3]


def test_a_single_frame_clip_still_produces_a_verdict(monkeypatch, fake_video):
    fake_video([0.7])

    result = video_detector.analyse_video("clip.mp4", include_audio=False)

    assert result["frames_analysed"] == 1
    assert result["mean_frame_score"] == pytest.approx(0.7, abs=1e-4)
    assert result["max_frame_score"] == pytest.approx(0.7, abs=1e-4)


def test_no_extracted_frames_is_an_error(monkeypatch, fake_video):
    fake_video([0.5])
    monkeypatch.setattr(video_detector, "extract_frames", lambda path, tmpdir, n: [])

    with pytest.raises(ValueError, match="No frames could be extracted"):
        video_detector.analyse_video("clip.mp4")


def test_the_response_carries_every_documented_field(monkeypatch, fake_video):
    fake_video([0.5, 0.5])

    result = video_detector.analyse_video("clip.mp4", include_audio=False)

    assert {
        "media_type",
        "classification",
        "is_deepfake",
        "fake_probability",
        "confidence",
        "visual_score",
        "mean_frame_score",
        "max_frame_score",
        "flagged_frame_fraction",
        "frames_analysed",
        "video",
        "timeline",
        "audio",
        "explanation",
        "elapsed_seconds",
    } <= set(result)
    assert result["media_type"] == "video"


def test_sampled_frames_are_scored_through_the_face_pipeline(monkeypatch, tmp_path):
    """`_score_frame` must hand the full frame plus any face crops to the models."""
    model = FakeModel(weight=1.0, fake_probability=0.6)
    registry = FakeRegistry(models=[model])
    registry._face = FakeFace(crops=2)
    monkeypatch.setattr(video_detector, "registry", registry)

    score = video_detector._score_frame(Image.new("RGB", (64, 64)))

    assert score == pytest.approx(0.6)
    assert model.seen == [3]


# --------------------------------------------------------------------------- #
# Real ffmpeg integration
# --------------------------------------------------------------------------- #


@pytest.fixture()
def generated_clip(tmp_path):
    path = tmp_path / "clip.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc=duration=2:size=320x240:rate=10",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
            "-pix_fmt", "yuv420p", "-shortest", str(path),
        ],
        check=True,
    )
    return path


@needs_ffmpeg
def test_probe_reads_real_video_metadata(generated_clip):
    meta = video_detector.probe(str(generated_clip))

    assert meta["width"] == 320
    assert meta["height"] == 240
    assert meta["fps"] == pytest.approx(10.0, abs=0.1)
    assert meta["duration_seconds"] == pytest.approx(2.0, abs=0.2)
    assert meta["has_audio"] is True
    assert meta["audio_codec"]


@needs_ffmpeg
def test_probe_rejects_a_file_that_is_not_media(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("just text")

    with pytest.raises(ValueError, match="ffprobe failed"):
        video_detector.probe(str(path))


@needs_ffmpeg
def test_extract_frames_samples_evenly_across_the_clip(generated_clip, tmp_path):
    frames = video_detector.extract_frames(str(generated_clip), str(tmp_path), 4)

    assert len(frames) == 4
    assert all(Path(path).exists() for _, path in frames)
    assert frames == sorted(frames, key=lambda item: item[0])


@needs_ffmpeg
def test_extract_frames_caps_the_requested_count(generated_clip, tmp_path):
    frames = video_detector.extract_frames(
        str(generated_clip), str(tmp_path), video_detector.MAX_FRAMES + 10
    )

    assert len(frames) <= video_detector.MAX_FRAMES


@needs_ffmpeg
def test_extract_frames_scales_the_frames_down(generated_clip, tmp_path):
    frames = video_detector.extract_frames(str(generated_clip), str(tmp_path), 2)

    with Image.open(frames[0][1]) as frame:
        assert max(frame.size) <= video_detector.FRAME_MAX_SIDE
