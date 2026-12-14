"""Tests for the fork default: finalisation produces only the (With Vocals).mp4 video."""

import argparse
import logging
import os
from unittest.mock import MagicMock, patch

import pytest

from karaoke_gen.karaoke_finalise.karaoke_finalise import KaraokeFinalise


@pytest.fixture
def in_tmp(tmp_path):
    original = os.getcwd()
    os.chdir(tmp_path)
    yield tmp_path
    os.chdir(original)


def make_finalise(**kwargs):
    defaults = dict(logger=MagicMock(spec=logging.Logger), non_interactive=True, with_vocals_only=True)
    defaults.update(kwargs)
    return KaraokeFinalise(**defaults)


def fake_convert(input_file, output_file):
    open(output_file, "w").close()


class TestProcessWithVocalsOnly:
    def test_converts_mkv_and_skips_instrumental_videos(self, in_tmp):
        (in_tmp / "Artist - Title (With Vocals).mkv").write_text("video")
        kf = make_finalise()
        with patch.object(kf, "convert_mov_to_mp4", side_effect=fake_convert) as convert, \
             patch.object(kf, "remux_and_encode_output_video_files") as full_encode, \
             patch.object(kf, "choose_instrumental_audio_file") as choose_instrumental:
            result = kf.process()

        convert.assert_called_once_with("Artist - Title (With Vocals).mkv", "Artist - Title (With Vocals).mp4")
        full_encode.assert_not_called()
        choose_instrumental.assert_not_called()
        assert result == {
            "artist": "Artist",
            "title": "Title",
            "video_with_vocals": "Artist - Title (With Vocals).mp4",
            "with_vocals_only": True,
        }
        assert (in_tmp / "Artist - Title (With Vocals).mp4").exists()
        assert not (in_tmp / "Artist - Title (With Vocals).mkv").exists()

    def test_fresh_mkv_wins_over_old_mp4(self, in_tmp):
        """A re-render leaves a new .mkv next to last run's .mp4; the new one must be used."""
        (in_tmp / "Artist - Title (With Vocals).mp4").write_text("old")
        (in_tmp / "Artist - Title (With Vocals).mkv").write_text("new")
        kf = make_finalise()
        with patch.object(kf, "convert_mov_to_mp4", side_effect=fake_convert) as convert:
            kf.process()
        convert.assert_called_once_with("Artist - Title (With Vocals).mkv", "Artist - Title (With Vocals).mp4")

    def test_existing_mp4_is_used_as_is(self, in_tmp):
        (in_tmp / "Artist - Title (With Vocals).mp4").write_text("video")
        kf = make_finalise()
        with patch.object(kf, "convert_mov_to_mp4") as convert:
            result = kf.process()
        convert.assert_not_called()
        assert result["video_with_vocals"] == "Artist - Title (With Vocals).mp4"

    def test_source_kept_when_conversion_produced_nothing(self, in_tmp):
        (in_tmp / "Artist - Title (With Vocals).mkv").write_text("video")
        kf = make_finalise()
        with patch.object(kf, "convert_mov_to_mp4"):
            kf.process()
        assert (in_tmp / "Artist - Title (With Vocals).mkv").exists()

    def test_missing_video_raises_helpful_error(self, in_tmp):
        kf = make_finalise()
        with pytest.raises(Exception, match="No suitable files found"):
            kf.process()

    def test_disabled_runs_full_finalisation(self, in_tmp):
        kf = make_finalise(with_vocals_only=False)
        with patch.object(kf, "process_with_vocals_only") as short_path, \
             patch.object(kf, "find_with_vocals_file", side_effect=RuntimeError("full path")):
            with pytest.raises(RuntimeError, match="full path"):
                kf.process()
        short_path.assert_not_called()

    def test_no_video_mode_is_not_affected(self, in_tmp):
        kf = make_finalise(no_video=True)
        with patch.object(kf, "process_with_vocals_only") as short_path:
            with pytest.raises(Exception):
                kf.process()  # tmp dir name has no " - ", so the no-video path raises
        short_path.assert_not_called()

    def test_default_constructor_keeps_upstream_behaviour(self):
        assert KaraokeFinalise(logger=MagicMock(spec=logging.Logger)).with_vocals_only is False


class TestCli:
    def test_with_vocals_only_is_the_default(self):
        from karaoke_gen.utils.cli_args import create_parser

        args = create_parser().parse_args(["Artist", "Title"])
        assert args.all_videos is False

    def test_all_videos_flag(self):
        from karaoke_gen.utils.cli_args import create_parser

        args = create_parser().parse_args(["Artist", "Title", "--all_videos"])
        assert args.all_videos is True

    def test_summary_names_the_video(self):
        from karaoke_gen.utils.gen_cli import _log_with_vocals_only_summary

        logger = MagicMock()
        _log_with_vocals_only_summary(
            logger, {"artist": "A", "title": "T", "video_with_vocals": "A - T (With Vocals).mp4"}
        )
        logged = " ".join(str(c.args[0]) for c in logger.info.call_args_list)
        assert "A - T (With Vocals).mp4" in logged
        assert "--all_videos" in logged
