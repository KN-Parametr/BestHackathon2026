import pytest

from app.config import Settings
from app.pipeline.types import PipelineError
from app.pipeline.video_input import create_pipeline, validate_video_path


def code_of(fn, *args):
    with pytest.raises(PipelineError) as info:
        fn(*args)
    return info.value.code


def test_validate_video_path(tmp_path):
    assert code_of(validate_video_path, str(tmp_path / "missing.mp4")) == "file_not_found"
    assert code_of(validate_video_path, str(tmp_path)) == "not_a_file"
    other = tmp_path / "a.avi"
    other.write_bytes(b"x")
    assert code_of(validate_video_path, str(other)) == "unsupported_extension"
    empty = tmp_path / "empty.mp4"
    empty.write_bytes(b"")
    assert code_of(validate_video_path, str(empty)) == "empty_video"
    ok = tmp_path / "ok.mp4"
    ok.write_bytes(b"x")
    assert validate_video_path(str(ok)) == ok


def test_default_factory_validates_path_then_opens_video(tmp_path):
    assert code_of(create_pipeline, str(tmp_path / "x.mp4"), Settings()) == "file_not_found"
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video at all" * 10)
    assert code_of(create_pipeline, str(bad), Settings()) == "unreadable"
