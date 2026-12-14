"""Tests for transcribing from the separated (and de-reverbed) vocal stem.

Covers:
- AudioProcessor.dereverb_vocals: picking the dry stem, caching, fallbacks
- KaraokePrep._prepare_transcription_audio: choosing which audio the transcriber hears
- KaraokePrep.prep_single_track: wiring the chosen audio into transcribe_lyrics
- LyricsTranscriber.transcribe: feeding transcription_audio_filepath to transcribers
- CLI flags
"""
import os
import asyncio
from unittest.mock import MagicMock, patch

import pytest

from karaoke_gen.audio_processor import AudioProcessor
from karaoke_gen.karaoke_gen import KaraokePrep

DEREVERB_MODEL = "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt"


def _touch(path, content=b"audio"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(content)
    return path


def _fake_separator_cls(stem_names, calls=None):
    """Build a fake audio_separator Separator class.

    It writes one file per stem name into output_dir, named the way
    audio-separator names them, and returns bare filenames like the real one.
    """

    class FakeSeparator:
        def __init__(self, output_dir=None, **kwargs):
            self.output_dir = output_dir
            if calls is not None:
                calls.append(kwargs)

        def load_model(self, model_filename=None):
            self.model_filename = model_filename

        def separate(self, audio_file):
            base = os.path.splitext(os.path.basename(audio_file))[0]
            model = os.path.splitext(self.model_filename)[0]
            names = []
            for stem in stem_names:
                name = f"{base}_({stem})_{model}.flac"
                _touch(os.path.join(self.output_dir, name), stem.encode())
                names.append(name)
            return names

    return FakeSeparator


@pytest.fixture
def audio_processor(mock_logger):
    return AudioProcessor(
        logger=mock_logger,
        log_level=10,
        log_formatter=None,
        model_file_dir="/tmp/models",
        lossless_output_format="FLAC",
        clean_instrumental_model="model.ckpt",
        backing_vocals_models=[],
        other_stems_models=[],
        ffmpeg_base_command="ffmpeg",
    )


class TestStemTag:
    @pytest.mark.parametrize(
        "filename,expected",
        [
            ("Song (Vocals model)_(Noreverb)_dereverb.flac", "noreverb"),
            ("Song_(No Reverb)_UVR-DeEcho-DeReverb.flac", "noreverb"),
            ("Song_(Dry)_model.flac", "dry"),
            ("Song_(Reverb)_model.flac", "reverb"),
            ("no_stem_tag.flac", ""),
        ],
    )
    def test_stem_tag(self, filename, expected):
        assert AudioProcessor._stem_tag(filename) == expected


class TestDereverbVocals:
    def test_picks_noreverb_stem_and_moves_it_to_stems_dir(self, audio_processor, temp_dir):
        vocals = _touch(os.path.join(temp_dir, "stems", "A - B (Vocals model.ckpt).flac"))
        fake = _fake_separator_cls(["Noreverb", "Reverb"])
        with patch("karaoke_gen.audio_processor._separator_available", return_value=True), \
             patch("karaoke_gen.audio_processor._separator_cls", return_value=fake):
            result = audio_processor.dereverb_vocals(vocals, DEREVERB_MODEL, "A - B", temp_dir)

        assert result == os.path.join(temp_dir, "stems", f"A - B (Vocals Dereverb {DEREVERB_MODEL}).flac")
        with open(result, "rb") as f:
            assert f.read() == b"Noreverb"
        # Temp work dir is cleaned up; only the vocals and the dry result remain
        assert sorted(os.listdir(os.path.join(temp_dir, "stems"))) == sorted(
            [os.path.basename(vocals), os.path.basename(result)]
        )

    @pytest.mark.parametrize("dry_name", ["No Reverb", "Dry", "No Echo"])
    def test_recognizes_other_dry_stem_names(self, audio_processor, temp_dir, dry_name):
        vocals = _touch(os.path.join(temp_dir, "vocals.flac"))
        fake = _fake_separator_cls(["Reverb", dry_name])
        with patch("karaoke_gen.audio_processor._separator_available", return_value=True), \
             patch("karaoke_gen.audio_processor._separator_cls", return_value=fake):
            result = audio_processor.dereverb_vocals(vocals, DEREVERB_MODEL, "A - B", temp_dir)
        with open(result, "rb") as f:
            assert f.read() == dry_name.encode()

    def test_unknown_dry_name_falls_back_to_non_wet_stem(self, audio_processor, temp_dir):
        vocals = _touch(os.path.join(temp_dir, "vocals.flac"))
        fake = _fake_separator_cls(["Reverb", "Clean"])
        with patch("karaoke_gen.audio_processor._separator_available", return_value=True), \
             patch("karaoke_gen.audio_processor._separator_cls", return_value=fake):
            result = audio_processor.dereverb_vocals(vocals, DEREVERB_MODEL, "A - B", temp_dir)
        with open(result, "rb") as f:
            assert f.read() == b"Clean"

    def test_returns_none_when_dry_stem_is_ambiguous(self, audio_processor, temp_dir):
        vocals = _touch(os.path.join(temp_dir, "vocals.flac"))
        fake = _fake_separator_cls(["Foo", "Bar"])
        with patch("karaoke_gen.audio_processor._separator_available", return_value=True), \
             patch("karaoke_gen.audio_processor._separator_cls", return_value=fake):
            assert audio_processor.dereverb_vocals(vocals, DEREVERB_MODEL, "A - B", temp_dir) is None

    def test_uses_cached_result_without_running_model(self, audio_processor, temp_dir):
        vocals = _touch(os.path.join(temp_dir, "vocals.flac"))
        cached = _touch(os.path.join(temp_dir, "stems", f"A - B (Vocals Dereverb {DEREVERB_MODEL}).flac"))
        separator_cls = MagicMock()
        with patch("karaoke_gen.audio_processor._separator_cls", return_value=separator_cls):
            assert audio_processor.dereverb_vocals(vocals, DEREVERB_MODEL, "A - B", temp_dir) == cached
        separator_cls.assert_not_called()

    def test_missing_vocals_raises(self, audio_processor, temp_dir):
        with pytest.raises(ValueError):
            audio_processor.dereverb_vocals(os.path.join(temp_dir, "nope.flac"), DEREVERB_MODEL, "A - B", temp_dir)


def _done_future(result=None, exception=None):
    fut = asyncio.get_running_loop().create_future()
    if exception is not None:
        fut.set_exception(exception)
    else:
        fut.set_result(result)
    return fut


class TestPrepareTranscriptionAudio:
    async def test_returns_dereverbed_vocals(self, basic_karaoke_gen, temp_dir):
        vocals = _touch(os.path.join(temp_dir, "vocals.flac"))
        dry = os.path.join(temp_dir, "dry.flac")
        sep = _done_future({"clean_instrumental": {"vocals": vocals}})
        with patch.object(basic_karaoke_gen.audio_processor, "dereverb_vocals", return_value=dry) as mock_dereverb:
            result = await basic_karaoke_gen._prepare_transcription_audio(sep, "A - B", temp_dir)
        assert result == dry
        mock_dereverb.assert_called_once_with(vocals, DEREVERB_MODEL, "A - B", temp_dir)

    async def test_dereverb_disabled_returns_raw_vocals(self, basic_karaoke_gen, temp_dir):
        basic_karaoke_gen.transcription_dereverb_model = None
        vocals = _touch(os.path.join(temp_dir, "vocals.flac"))
        sep = _done_future({"clean_instrumental": {"vocals": vocals}})
        with patch.object(basic_karaoke_gen.audio_processor, "dereverb_vocals") as mock_dereverb:
            assert await basic_karaoke_gen._prepare_transcription_audio(sep, "A - B", temp_dir) == vocals
        mock_dereverb.assert_not_called()

    async def test_dereverb_error_falls_back_to_raw_vocals(self, basic_karaoke_gen, temp_dir):
        vocals = _touch(os.path.join(temp_dir, "vocals.flac"))
        sep = _done_future({"clean_instrumental": {"vocals": vocals}})
        with patch.object(basic_karaoke_gen.audio_processor, "dereverb_vocals", side_effect=RuntimeError("boom")):
            assert await basic_karaoke_gen._prepare_transcription_audio(sep, "A - B", temp_dir) == vocals

    async def test_dereverb_no_dry_stem_falls_back_to_raw_vocals(self, basic_karaoke_gen, temp_dir):
        vocals = _touch(os.path.join(temp_dir, "vocals.flac"))
        sep = _done_future({"clean_instrumental": {"vocals": vocals}})
        with patch.object(basic_karaoke_gen.audio_processor, "dereverb_vocals", return_value=None):
            assert await basic_karaoke_gen._prepare_transcription_audio(sep, "A - B", temp_dir) == vocals

    async def test_separation_failure_falls_back_to_mix(self, basic_karaoke_gen, temp_dir):
        sep = _done_future(exception=RuntimeError("separation broke"))
        assert await basic_karaoke_gen._prepare_transcription_audio(sep, "A - B", temp_dir) is None

    @pytest.mark.parametrize(
        "separation_result",
        [
            {"clean_instrumental": {}},
            {"clean_instrumental": {"vocals": "/does/not/exist.flac"}},
            None,
        ],
    )
    async def test_missing_vocals_falls_back_to_mix(self, basic_karaoke_gen, temp_dir, separation_result):
        sep = _done_future(separation_result)
        assert await basic_karaoke_gen._prepare_transcription_audio(sep, "A - B", temp_dir) is None


class TestTranscribeFromOption:
    def test_defaults(self, mock_logger):
        kp = KaraokePrep(logger=mock_logger)
        assert kp.transcribe_from == "vocals"
        assert kp.transcription_dereverb_model == DEREVERB_MODEL

    def test_none_disables_dereverb(self, mock_logger):
        kp = KaraokePrep(logger=mock_logger, transcription_dereverb_model="None")
        assert kp.transcription_dereverb_model is None

    def test_invalid_transcribe_from_raises(self, mock_logger):
        with pytest.raises(ValueError):
            KaraokePrep(logger=mock_logger, transcribe_from="drums")

    def test_cli_args(self):
        from karaoke_gen.utils.cli_args import create_parser

        args = create_parser().parse_args(["Artist", "Title"])
        assert args.transcribe_from == "vocals"
        assert args.transcription_dereverb_model == DEREVERB_MODEL

        args = create_parser().parse_args(
            ["--transcribe_from", "mix", "--transcription_dereverb_model", "none", "Artist", "Title"]
        )
        assert args.transcribe_from == "mix"
        assert args.transcription_dereverb_model == "none"


class TestPrepSingleTrackWiring:
    async def _run(self, kp, temp_dir, separation_return):
        kp.input_media = _touch(os.path.join(temp_dir, "input.mp4"))
        kp.output_dir = temp_dir
        with patch.object(kp.file_handler, "setup_output_paths", return_value=(temp_dir, "Test Artist - Test Title")), \
             patch.object(kp.file_handler, "copy_input_media", return_value=os.path.join(temp_dir, "copied.mp4")), \
             patch.object(kp.file_handler, "convert_to_wav", return_value=os.path.join(temp_dir, "converted.wav")), \
             patch.object(kp.file_handler, "_file_exists", return_value=False), \
             patch.object(kp.lyrics_processor, "transcribe_lyrics", return_value={}) as mock_transcribe, \
             patch.object(kp.audio_processor, "process_audio_separation", return_value=separation_return) as mock_separation, \
             patch.object(kp.audio_processor, "dereverb_vocals", return_value=os.path.join(temp_dir, "dry.flac")) as mock_dereverb, \
             patch.object(kp.video_generator, "create_title_video"), \
             patch.object(kp.video_generator, "create_end_video"):
            result = await kp.prep_single_track()
        return result, mock_transcribe, mock_separation, mock_dereverb

    async def test_vocals_mode_transcribes_dereverbed_stem(self, basic_karaoke_gen, temp_dir):
        vocals = _touch(os.path.join(temp_dir, "stems", "vocals.flac"))
        separation = {"clean_instrumental": {"vocals": vocals}}
        result, mock_transcribe, mock_separation, mock_dereverb = await self._run(
            basic_karaoke_gen, temp_dir, separation
        )
        mock_separation.assert_called_once()
        mock_dereverb.assert_called_once()
        mock_transcribe.assert_called_once()
        # Full mix is still the main audio; the dry vocals go only to the transcriber
        assert mock_transcribe.call_args.args[0] == os.path.join(temp_dir, "converted.wav")
        assert mock_transcribe.call_args.kwargs["transcription_audio_wav"] == os.path.join(temp_dir, "dry.flac")
        assert result["separated_audio"] == separation

    async def test_mix_mode_transcribes_full_mix(self, basic_karaoke_gen, temp_dir):
        basic_karaoke_gen.transcribe_from = "mix"
        vocals = _touch(os.path.join(temp_dir, "stems", "vocals.flac"))
        _, mock_transcribe, mock_separation, mock_dereverb = await self._run(
            basic_karaoke_gen, temp_dir, {"clean_instrumental": {"vocals": vocals}}
        )
        mock_separation.assert_called_once()
        mock_dereverb.assert_not_called()
        assert mock_transcribe.call_args.kwargs["transcription_audio_wav"] is None

    async def test_vocals_mode_with_skip_separation_transcribes_full_mix(self, basic_karaoke_gen, temp_dir):
        basic_karaoke_gen.skip_separation = True
        _, mock_transcribe, mock_separation, mock_dereverb = await self._run(basic_karaoke_gen, temp_dir, {})
        mock_separation.assert_not_called()
        mock_dereverb.assert_not_called()
        assert mock_transcribe.call_args.kwargs["transcription_audio_wav"] is None


class TestControllerTranscriptionAudio:
    def _make(self, temp_dir, transcription_audio_filepath):
        from karaoke_gen.lyrics_transcriber.core.controller import LyricsTranscriber
        from karaoke_gen.lyrics_transcriber.core.config import OutputConfig

        transcriber = MagicMock()
        transcriber.transcribe.return_value = MagicMock()
        lt = LyricsTranscriber(
            audio_filepath=os.path.join(temp_dir, "mix.wav"),
            transcription_audio_filepath=transcription_audio_filepath,
            artist="A",
            title="B",
            output_config=OutputConfig(
                output_styles_json=None, output_dir=temp_dir, cache_dir=os.path.join(temp_dir, "cache")
            ),
            transcribers={"fake": {"instance": transcriber, "priority": 1}},
            lyrics_providers={},
            corrector=MagicMock(),
            output_generator=MagicMock(),
            logger=MagicMock(),
        )
        return lt, transcriber

    def test_transcribers_get_vocal_stem(self, temp_dir):
        vocals = os.path.join(temp_dir, "vocals.flac")
        lt, transcriber = self._make(temp_dir, vocals)
        lt.transcribe()
        transcriber.transcribe.assert_called_once_with(vocals)
        assert lt.audio_filepath == os.path.join(temp_dir, "mix.wav")

    def test_defaults_to_audio_filepath(self, temp_dir):
        lt, transcriber = self._make(temp_dir, None)
        lt.transcribe()
        transcriber.transcribe.assert_called_once_with(os.path.join(temp_dir, "mix.wav"))


class TestSeparatorImportErrorMessage:
    def _message_for(self, error):
        import karaoke_gen.audio_processor as ap

        with patch.object(ap, "_separator_import_error", error):
            return ap._separator_unavailable_message()

    def test_missing_transitive_dependency_is_named(self):
        err = ModuleNotFoundError("No module named 'audioread'", name="audioread")
        msg = self._message_for(err)
        assert "audio-separator is installed but failed to import" in msg
        assert "pip install audioread" in msg

    def test_audio_separator_itself_missing(self):
        err = ModuleNotFoundError("No module named 'audio_separator'", name="audio_separator")
        msg = self._message_for(err)
        assert "pip install audio-separator[gpu]" in msg
        assert "installed but" not in msg

    def test_import_failure_is_recorded(self):
        import builtins
        import karaoke_gen.audio_processor as ap

        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name == "audio_separator.separator":
                raise ModuleNotFoundError("No module named 'audioread'", name="audioread")
            return real_import(name, *args, **kwargs)

        with patch.object(ap, "_separator_import_error", None), \
             patch("builtins.__import__", side_effect=fake_import):
            assert ap._import_separator_cls() is None
            assert "pip install audioread" in ap._separator_unavailable_message()

    def test_process_audio_separation_raises_real_reason(self, audio_processor, temp_dir):
        import karaoke_gen.audio_processor as ap

        err = ModuleNotFoundError("No module named 'audioread'", name="audioread")
        with patch.dict(os.environ, {}, clear=False), \
             patch.object(ap, "_separator_available", return_value=False), \
             patch.object(ap, "_separator_import_error", err):
            os.environ.pop("AUDIO_SEPARATOR_API_URL", None)
            with pytest.raises(ImportError, match="pip install audioread"):
                audio_processor.process_audio_separation(os.path.join(temp_dir, "a.wav"), "A - B", temp_dir)


class TestCorrectionDefault:
    def _run_correction_setting(self, temp_dir, env):
        """Run transcribe_lyrics far enough to see the OutputConfig it builds."""
        from karaoke_gen.lyrics_processor import LyricsProcessor

        lp = LyricsProcessor(
            logger=MagicMock(),
            style_params_json=None,
            lyrics_file=None,
            skip_transcription=True,
            skip_transcription_review=True,
            render_video=False,
            subtitle_offset_ms=0,
        )
        captured = {}

        class StopHere(Exception):
            pass

        def fake_transcriber(**kwargs):
            captured["output_config"] = kwargs["output_config"]
            raise StopHere()

        with patch.dict(os.environ, env, clear=False), \
             patch("karaoke_gen.lyrics_processor.load_dotenv"), \
             patch("karaoke_gen.lyrics_processor.LyricsTranscriber", side_effect=fake_transcriber):
            if "SKIP_CORRECTION" not in env:
                os.environ.pop("SKIP_CORRECTION", None)
            with pytest.raises(StopHere):
                lp.transcribe_lyrics(os.path.join(temp_dir, "a.wav"), "A", "B", temp_dir)
        return captured["output_config"].run_correction

    def test_correction_enabled_by_default(self, temp_dir):
        assert self._run_correction_setting(temp_dir, {}) is True

    def test_skip_correction_env_still_disables(self, temp_dir):
        assert self._run_correction_setting(temp_dir, {"SKIP_CORRECTION": "true"}) is False
