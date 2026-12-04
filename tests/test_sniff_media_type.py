"""Media-type routing in ``app.main.sniff_media_type``."""

from __future__ import annotations

import pytest

from app.main import sniff_media_type


@pytest.mark.parametrize(
    "head",
    [
        b"\xff\xd8\xff\xe0\x00\x10JFIF",
        b"\x89PNG\r\n\x1a\n",
        b"GIF89a",
        b"II*\x00\x08\x00\x00\x00",
        b"MM\x00*\x00\x00\x00\x08",
    ],
)
def test_image_signatures_are_detected(head):
    assert sniff_media_type("upload", head) == "image"


@pytest.mark.parametrize(
    "head",
    [
        b"RIFF\x24\x08\x00\x00WAVEfmt ",
        b"\x00\x00\x00\x20ftypisom",
        b"\x00\x00\x00\x18ftypmp42",
    ],
)
def test_riff_and_mp4_containers_are_deferred(head):
    """RIFF and ISO-BMFF can hold audio or video, so ffprobe decides."""
    assert sniff_media_type("upload", head) == "video_or_audio"


@pytest.mark.parametrize(
    "head",
    [
        b"ID3\x04\x00\x00\x00\x00\x00\x00",
        b"OggS\x00\x02\x00\x00",
        b"fLaC\x00\x00\x00\x22",
    ],
)
def test_audio_signatures_are_detected(head):
    assert sniff_media_type("upload", head) == "audio"


@pytest.mark.parametrize(
    "filename, expected",
    [
        ("photo.jpg", "image"),
        ("photo.JPEG", "image"),
        ("photo.png", "image"),
        ("scan.tif", "image"),
        ("animation.webp", "image"),
        ("clip.mp4", "video"),
        ("clip.MOV", "video"),
        ("clip.webm", "video"),
        ("voice.mp3", "audio"),
        ("voice.flac", "audio"),
        ("voice.opus", "audio"),
        ("mystery.xyz", "unknown"),
        ("no_extension", "unknown"),
    ],
)
def test_extension_is_used_when_the_signature_is_unrecognised(filename, expected):
    assert sniff_media_type(filename, b"not a known signature") == expected


def test_bmp_files_are_routed_by_extension_not_signature():
    """Known limitation: ``head[:4]`` can never equal the 2-byte ``b"BM"``, so a
    BMP with no extension is reported as unknown rather than image."""
    bmp_head = b"BM\x36\x00\x00\x00"

    assert sniff_media_type("picture.bmp", bmp_head) == "image"
    assert sniff_media_type("picture", bmp_head) == "unknown"


def test_signature_wins_over_a_misleading_extension():
    assert sniff_media_type("clip.mp4", b"\xff\xd8\xff\xe0") == "image"


def test_empty_head_falls_back_to_the_extension():
    assert sniff_media_type("photo.png", b"") == "image"
    assert sniff_media_type("", b"") == "unknown"
