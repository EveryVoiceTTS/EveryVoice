#!/usr/bin/env python

import logging
import re
import sys
import tempfile
from pathlib import Path
from typing import Annotated, Any

import pytest
import torch
from pep440 import is_canonical
from pydantic import BaseModel
from pydantic.functional_validators import BeforeValidator

import everyvoice.utils
from everyvoice._version import VERSION
from everyvoice.config.shared_types import _init_context_var, init_context
from everyvoice.config.validation_helpers import (
    directory_path_must_exist,
    path_is_a_directory,
    relative_to_absolute_path,
)
from everyvoice.tests.stubs import capture_logs, patch_logger
from everyvoice.utils import (
    BASENAME_MAX_LENGTH,
    resolve_chunked_basename,
    slugify,
    truncate_basename,
    write_filelist,
)
from everyvoice.utils.heavy import get_device_from_accelerator


class TestVersion:
    def test_version_is_pep440_compliant(self):
        assert is_canonical(VERSION)


class TestUtils:
    def test_write_filelist(self):
        """Filelist should write files with headers in order"""
        basic_files = [
            {
                "basename": "test",
                "phones": "foo",
                "characters": "bar",
                "language": "test",
                "extra": "test",
            }
        ]
        with tempfile.TemporaryDirectory() as tempdir:
            tempdir = Path(tempdir)
            basic_path = tempdir / "test.psv"
            write_filelist(basic_files, basic_path)
            with open(basic_path, encoding="utf8") as f:
                headers = f.readline().strip().split("|")
            assert len(headers) == 5
            assert headers[0] == "basename"
            assert headers[1] == "language"
            assert headers[2] == "characters"
            assert headers[3] == "phones"
            assert headers[4] == "extra"


class TestFindAudioFile:
    def test_nested_and_formats(self):
        from everyvoice.utils import find_audio_file

        with tempfile.TemporaryDirectory() as tmpdir:
            d = Path(tmpdir)
            (d / "scripted").mkdir()
            for name in (
                "scripted/a.flac",
                "b.wav",
                "c.mp3",
                "d.FLAC",
                "e.wav",
                "e.flac",
            ):
                (d / name).touch()
            assert find_audio_file(d, "scripted/a") == d / "scripted/a.flac"
            assert find_audio_file(d, "scripted/a.flac") == d / "scripted/a.flac"
            assert find_audio_file(d, "b") == d / "b.wav"
            assert find_audio_file(d, "b.wav") == d / "b.wav"
            assert find_audio_file(d, "c") == d / "c.mp3"
            assert find_audio_file(d, "d") == d / "d.FLAC"
            # .wav is preferred when several formats exist
            assert find_audio_file(d, "e") == d / "e.wav"
            assert find_audio_file(d, "a") is None
            assert find_audio_file(d, "missing") is None


class TestTruncateBasename:
    """Testing truncate_basename() (moved here from the FastSpeech2 submodule)."""

    def test_short_name(self):
        """Short utterances produce file names that are not truncated."""
        assert truncate_basename("Short utterance") == "Short-utterance"

    def test_long_name(self):
        """Utterances longer than BASENAME_MAX_LENGTH get truncated and gain a
        sha1 suffix in case two utterances share a prefix."""
        output = truncate_basename("A utterance that is too long")
        assert len(output) == BASENAME_MAX_LENGTH + 1 + 8
        assert output == "A-utterance-that-is--d607fba8"

    def test_limit(self):
        """Utterances exactly BASENAME_MAX_LENGTH long are not truncated."""
        input = "A" * BASENAME_MAX_LENGTH
        assert truncate_basename(input) == input

    def test_limit_plus_one(self):
        """One character over the limit triggers truncation."""
        output = truncate_basename("A" * (BASENAME_MAX_LENGTH + 1))
        assert len(output) == BASENAME_MAX_LENGTH + 1 + 8

    def test_same_prefix_different_names(self):
        """Two long utterances with the same prefix yield different file names."""
        prefix = "A" * BASENAME_MAX_LENGTH
        output1 = truncate_basename(prefix + "1")
        output2 = truncate_basename(prefix + "2")
        assert output1 != output2
        pattern = re.compile(prefix + r"-[0-9A-Fa-f]{8}")
        assert pattern.search(output1), f"{output1} does not match {pattern}"
        assert pattern.search(output2), f"{output2} does not match {pattern}"


class TestResolveChunkedBasename:
    def test_all_chunks_agree_returns_shared_basename(self):
        """A filelist basename is duplicated across chunks: use it verbatim,
        however long, so synthesized files line up with dataloader filenames."""
        long_name = "a-real-filelist-basename-that-is-quite-long"
        assert (
            resolve_chunked_basename([long_name, long_name, long_name], "some text")
            == long_name
        )

    def test_mixed_chunks_fall_back_to_truncated_slug(self):
        """Auto-generated per-chunk slugs disagree, so fall back to a
        truncated slug of the reassembled text."""
        full_text = "Hello world"
        assert resolve_chunked_basename(["chunk-a", "chunk-b"], full_text) == (
            truncate_basename(slugify(full_text))
        )


class ContextableBaseModel(BaseModel):
    """
    Enable using
       with init_context({"k":v}):
          pass
    which enable passing a context down to a pydantic BaseModel.
    """

    # [Using validation context with BaseModel initialization](https://docs.pydantic.dev/2.3/usage/validators/#using-validation-context-with-basemodel-initialization)
    def __init__(__pydantic_self__, **data: Any) -> None:
        __pydantic_self__.__pydantic_validator__.validate_python(
            data,
            self_instance=__pydantic_self__,
            context=_init_context_var.get(),
        )


class PathIsADirectory(ContextableBaseModel):
    """Dummy Class for TestPathIsADirectory"""

    path: Annotated[Path, BeforeValidator(path_is_a_directory)]


class TestPathIsADirectory:
    """Testing when we Annotated with path_is_a_directory"""

    def test_using_a_directory_with_context(self):
        """
        Verifies that PathIsADirectory detects that the argument is a directory
        when using a context.
        """
        try:
            root_dir = Path(__file__).parent / "data"
            root_dir = root_dir.resolve()
            directory = Path("hierarchy")
            assert (root_dir / directory).exists()
            with init_context({"writing_config": root_dir}):
                PathIsADirectory(path=directory)
        except ValueError:
            pytest.fail("Failed to detect that the argument is a directory")

    def test_using_a_file_with_context(self):
        """
        Verifies that PathIsADirectory detects that the argument is a file when
        using a context.
        """
        file = Path(__file__)
        with pytest.raises(
            ValueError,
            match=re.escape(f"{file.name} is not a directory"),
        ):
            with init_context({"writing_config": file.parent.resolve()}):
                PathIsADirectory(path=file.name)

    def test_invalid_type(self):
        """The argument to PathIsADirectory must be of type Path"""
        with pytest.raises(
            ValueError,
            match=r".*Value error,  \[type=value_error, input_value=4, input_type=int\].*",
        ):
            PathIsADirectory(path=4)

    def test_using_a_directory(self):
        """
        Verifies that PathIsADirectory detects that the argument is a directory.
        """
        try:
            root_dir = Path(__file__).parent / "data"
            root_dir = root_dir.resolve()
            directory = Path("hierarchy")
            assert (root_dir / directory).exists()
            PathIsADirectory(path=root_dir / directory)
        except ValueError:
            pytest.fail("Failed to detect that the argument is a directory")

    def test_using_a_file(self):
        """
        Verifies that PathIsADirectory detects that the argument is a file.
        """
        path = Path(__file__)
        with pytest.raises(
            ValueError,
            match=re.escape(f"{path} is not a directory"),
        ):
            PathIsADirectory(path=path)


class RelativePathToAbsolute(ContextableBaseModel):
    """Dummy Class for TestRelativePathToAbsolute"""

    path: Annotated[Path | None, BeforeValidator(relative_to_absolute_path)]


class TestRelativePathToAbsolute:
    """Testing when we Annotated with relative_to_absolute_path"""

    def test_None(self):
        """A special case, if path is None, it should stay None"""
        dir = RelativePathToAbsolute(path=None)
        assert dir.path is None

    def test_invalid_type(self):
        """
        If the provided type cannot be a path, it should fail.
        """
        with pytest.raises(
            ValueError,
            match=r".*Value error,  \[type=value_error, input_value=4, input_type=int\].*",
        ):
            RelativePathToAbsolute(path=4)

    def test_already_absolute(self):
        """Under a init_context, an absolute path must stay the same"""
        path = Path(__file__).absolute()
        with init_context({"config_path": path.parent / "data"}):
            dir = RelativePathToAbsolute(path=path)
            assert dir.path == path

    def test_should_not_change(self):
        """
        Without context, the path should stay the same.
        """
        path = Path("data")
        test = RelativePathToAbsolute(path=path)
        assert test.path == path

    def test_with_context(self):
        """
        When provided with a context, the path should be absolute.
        """
        root_dir = Path(__file__).parent.resolve()
        path = Path("data")
        with init_context({"config_path": root_dir}):
            dir = RelativePathToAbsolute(path=path)
            assert dir.path.is_absolute()


class DirectoryPathMustExist(ContextableBaseModel):
    """Dummy Class for TestDirectoryPathMustExist"""

    path: Annotated[Path, BeforeValidator(directory_path_must_exist)]


class TestDirectoryPathMustExist:
    """
    Testing when we Annotated with directory_path_must_exist.
    It should create a directory if it doesn't exist.
    """

    def test_argument_is_Path(self):
        """directory_path_must_exist() expects a Path"""
        with pytest.raises(
            ValueError,
            match=r".*Assertion failed,  \[type=assertion_error, input_value='invalid_not_a_Path', input_type=str\].*",
        ):
            DirectoryPathMustExist(path="invalid_not_a_Path")

    def test_using_a_directory_with_context(self):
        """
        Verifies that directory_path_must_exist(), when using a context,
        creates the directory if it doesn't exist.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            root_dir = Path(tmpdir)
            directory = Path("test_using_a_directory_with_context")
            assert not (root_dir / directory).exists()
            with init_context({"writing_config": root_dir.resolve()}):
                dir = DirectoryPathMustExist(path=directory)
            # Note: dir.path shouldn't not change to an absolute value.
            assert dir.path == directory
            assert (root_dir / directory).exists()
            # Note: since dir.path is NOT replaced with an absolute it
            # shouldn't exist because it was created relative to the context's
            # path.
            assert not dir.path.exists(), (
                f"Directory {dir.path} should not have been created in the current directory. "
                + "If it still exists, please delete it before re-running the tests."
            )

    def test_path_already_exists(self):
        path = Path(__file__).parent / "data"
        with capture_logs() as output:
            dir = DirectoryPathMustExist(path=path)
            # There should be no info logged.
            assert output == []
        assert dir.path.exists()

    def test_using_a_directory(self, caplog):
        """
        Automatically create a directory.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test_using_a_directory"
            assert not path.exists()
            with (
                patch_logger(everyvoice.config.validation_helpers),
                caplog.at_level(logging.INFO, logger="UnitTesting"),
            ):
                dir = DirectoryPathMustExist(path=path)
            assert dir.path == path
            assert f"Directory at {path} does not exist. Creating..." in caplog.text
            assert path.exists()
            assert dir.path.exists()


class TestGetDeviceFromAccelerator:
    def test_auto(self):
        assert get_device_from_accelerator("auto") == torch.device(
            "cuda:0" if torch.cuda.is_available() else "cpu"
        )

    def test_cpu(self):
        assert get_device_from_accelerator("cpu") == torch.device("cpu")

    def test_gpu(self):
        assert get_device_from_accelerator("gpu") == torch.device("cuda:0")

    def test_mps(self):
        assert get_device_from_accelerator("mps") == torch.device("mps")

    def test_unknown_accelerator(self):
        assert get_device_from_accelerator("unknown") == torch.device("cpu")


if __name__ == "__main__":
    pytest.main(sys.argv)
