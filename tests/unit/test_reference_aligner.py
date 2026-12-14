"""Tests for aligning synced reference lyrics to the vocals instead of transcribing them."""

import os
from collections import namedtuple
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from karaoke_gen.lyrics_transcriber.core.config import OutputConfig, TranscriberConfig
from karaoke_gen.lyrics_transcriber.core.controller import LyricsTranscriber
from karaoke_gen.lyrics_transcriber.transcribers import reference_aligner as ra
from karaoke_gen.lyrics_transcriber.transcribers.local_whisper import LocalWhisperConfig
from karaoke_gen.lyrics_transcriber.transcribers.reference_aligner import LineWindow, ReferenceAligner
from karaoke_gen.lyrics_transcriber.types import (
    LyricsData,
    LyricsMetadata,
    LyricsSegment,
    TranscriptionData,
    TranscriptionResult,
    Word,
)

Timing = namedtuple("Timing", "word start end probability")


def make_lyrics(lines, synced=True, source="lrclib"):
    """lines: list of (start_time, text)."""
    segments = []
    for i, (start, text) in enumerate(lines):
        words = [Word(id=f"w{i}_{j}", text=t, start_time=start, end_time=start + 1) for j, t in enumerate(text.split())]
        end = lines[i + 1][0] if i + 1 < len(lines) else start + 3
        segments.append(LyricsSegment(id=f"s{i}", text=text, words=words, start_time=start, end_time=end))
    metadata = LyricsMetadata(source=source, track_name="T", artist_names="A", is_synced=synced)
    return LyricsData(segments=segments, metadata=metadata, source=source)


@pytest.fixture
def aligner(tmp_path):
    return ReferenceAligner(
        cache_dir=tmp_path / "cache",
        config=LocalWhisperConfig(model_size="tiny", device="cpu", language="en"),
        logger=MagicMock(),
    )


def voiced_mask(duration, voiced_ranges):
    """Frame-level vocal activity mask with the given (start, end) seconds voiced."""
    mask = np.zeros(int(duration / ra.VAD_FRAME_SECONDS), dtype=bool)
    for start, end in voiced_ranges:
        mask[int(start / ra.VAD_FRAME_SECONDS) : int(end / ra.VAD_FRAME_SECONDS)] = True
    return mask


class TestHasLineTimings:
    def test_synced_lyrics(self):
        assert ReferenceAligner.has_line_timings(make_lyrics([(10.0, "a b"), (12.0, "c")]))

    def test_unsynced_lyrics(self):
        assert not ReferenceAligner.has_line_timings(make_lyrics([(10.0, "a b")], synced=False))

    def test_missing_start_times(self):
        lyrics = make_lyrics([(10.0, "a b")])
        lyrics.segments[0].start_time = None
        assert not ReferenceAligner.has_line_timings(lyrics)

    def test_all_zero_times(self):
        """Synced flag but no real timestamps (e.g. re-split plain text) can't be aligned."""
        assert not ReferenceAligner.has_line_timings(make_lyrics([(0.0, "a"), (0.0, "b")]))

    def test_none_and_empty(self):
        assert not ReferenceAligner.has_line_timings(None)
        assert not ReferenceAligner.has_line_timings(make_lyrics([]))


class TestMapTimingsToWords:
    def test_one_to_one(self):
        timings = [Timing(" Fifty", 0.0, 0.5, 0.9), Timing(" sack", 0.5, 0.8, 0.7)]
        assert ReferenceAligner._map_timings_to_words(["Fifty", "sack"], timings) == [
            (0.0, 0.5, 0.9),
            (0.5, 0.8, 0.7),
        ]

    def test_punctuation_split_by_whisper_is_merged_back(self):
        timings = [Timing(" sock", 1.0, 1.4, 0.8), Timing(",", 1.4, 1.5, 0.4), Timing(" I", 1.6, 1.7, 1.0)]
        result = ReferenceAligner._map_timings_to_words(["sock,", "I"], timings)
        assert result[0] == (1.0, 1.5, pytest.approx(0.6))
        assert result[1] == (1.6, 1.7, 1.0)

    def test_polish_word(self):
        timings = [Timing(" żółć", 0.0, 0.4, 0.5), Timing(" się!", 0.4, 0.9, 0.5)]
        assert len(ReferenceAligner._map_timings_to_words(["żółć", "się!"], timings)) == 2

    def test_text_mismatch_returns_none(self):
        assert ReferenceAligner._map_timings_to_words(["Fifty", "sack"], [Timing(" Fifty", 0, 1, 1)]) is None

    def test_no_timings(self):
        assert ReferenceAligner._map_timings_to_words(["a"], []) is None


class TestLineWindows:
    def test_window_runs_to_next_line_and_is_trimmed_to_vocals(self, aligner):
        lyrics = make_lyrics([(10.0, "a b"), (20.0, "c d")])
        voiced = voiced_mask(40, [(10.0, 13.0), (20.0, 24.0)])
        windows = aligner._line_windows(lyrics.segments, 40.0, voiced)

        assert [w.words for w in windows] == [["a", "b"], ["c", "d"]]
        assert windows[0].window_start == pytest.approx(10.0 - ra.PRE_PAD_SECONDS)
        # vocals stop at 13s, so the window doesn't stretch over the 7s gap before the next line
        assert windows[0].window_end == pytest.approx(13.0 + ra.POST_PAD_SECONDS)
        assert windows[1].window_end == pytest.approx(24.0 + ra.POST_PAD_SECONDS)

    def test_window_never_exceeds_whisper_context(self, aligner):
        lyrics = make_lyrics([(0.0, "a"), (100.0, "b")])
        lyrics.segments[0].start_time = 1.0
        windows = aligner._line_windows(lyrics.segments, 200.0, voiced_mask(200, [(0, 200)]))
        assert windows[0].window_end - windows[0].window_start <= ra.MAX_WINDOW_SECONDS

    def test_duplicate_timestamps_get_a_usable_window(self, aligner):
        lyrics = make_lyrics([(10.0, "a"), (10.0, "b"), (15.0, "c")])
        windows = aligner._line_windows(lyrics.segments, 30.0, voiced_mask(30, [(0, 30)]))
        assert len(windows) == 3
        assert windows[0].window_end > windows[0].window_start + 1.0

    def test_line_past_end_of_audio_is_skipped(self, aligner):
        lyrics = make_lyrics([(5.0, "a"), (50.0, "b")])
        windows = aligner._line_windows(lyrics.segments, 20.0, voiced_mask(20, [(5, 8)]))
        assert [w.words for w in windows] == [["a"]]


class TestBuildWords:
    def window(self, words, start=10.0, end=14.0):
        return LineWindow(segment=None, words=words, line_start=start + 0.5, window_start=start, window_end=end)

    def test_offsets_into_song_time_and_keeps_reference_text(self, aligner):
        voiced = voiced_mask(30, [(10.0, 14.0)])
        words = aligner._build_words(
            self.window(["Fifty", "sack"]), [(0.0, 0.6, 0.9), (0.6, 1.0, 0.8)], 0.0, voiced
        )
        assert [w.text for w in words] == ["Fifty", "sack"]
        assert words[0].start_time == pytest.approx(10.0)
        assert words[1].end_time == pytest.approx(11.0)
        assert words[0].confidence == pytest.approx(0.9)

    def test_does_not_overlap_previous_line(self, aligner):
        voiced = voiced_mask(30, [(9.0, 14.0)])
        words = aligner._build_words(self.window(["a", "b"]), [(0.0, 0.8, 1), (0.8, 1.2, 1)], 10.4, voiced)
        assert words[0].start_time >= 10.4

    def test_first_word_snaps_to_vocal_onset_and_is_capped(self, aligner):
        voiced = voiced_mask(30, [(12.0, 14.0)])
        # DTW stretched the first word from the window start to 12.8s
        words = aligner._build_words(self.window(["a", "b"]), [(0.0, 2.8, 1), (2.8, 3.2, 1)], 0.0, voiced)
        assert words[0].start_time == pytest.approx(12.0)
        assert words[0].end_time - words[0].start_time <= ra.MAX_FIRST_WORD_SECONDS + 1e-6

    def test_last_word_is_capped(self, aligner):
        voiced = voiced_mask(30, [(10.0, 14.0)])
        words = aligner._build_words(self.window(["a", "b"]), [(0.0, 0.5, 1), (0.5, 3.9, 1)], 0.0, voiced)
        assert words[-1].end_time - words[-1].start_time <= ra.MAX_LAST_WORD_SECONDS + 1e-6

    def test_even_timing_fallback_when_alignment_unmappable(self, aligner):
        voiced = voiced_mask(30, [(10.0, 13.0)])
        words = aligner._build_words(self.window(["a", "b", "c"]), None, 0.0, voiced)
        assert [w.text for w in words] == ["a", "b", "c"]
        assert all(w.end_time > w.start_time for w in words)
        assert words[-1].end_time <= 13.0 + 1e-6
        assert all(a.end_time <= b.start_time + 1e-6 for a, b in zip(words, words[1:]))


class TestAlign:
    def fake_result(self):
        word = Word(id="x", text="a", start_time=1.0, end_time=1.5, confidence=0.5)
        segment = LyricsSegment(id="s", text="a", words=[word], start_time=1.0, end_time=1.5)
        return TranscriptionData(
            segments=[segment], words=[word], text="a", source="ReferenceAligner", metadata={"mean_probability": 0.5}
        )

    def test_unsynced_lyrics_return_none_without_loading_model(self, aligner):
        with patch.object(aligner, "_load_model") as load:
            assert aligner.align("missing.wav", make_lyrics([(1.0, "a")], synced=False)) is None
        load.assert_not_called()

    def test_result_is_cached(self, aligner, tmp_path):
        audio = tmp_path / "vocals.flac"
        audio.write_bytes(b"audio")
        lyrics = make_lyrics([(1.0, "a")])
        with patch.object(aligner, "_perform_alignment", return_value=self.fake_result()) as perform:
            first = aligner.align(str(audio), lyrics)
            second = aligner.align(str(audio), lyrics)
        assert perform.call_count == 1
        assert second.text == first.text == "a"

    def test_cache_key_changes_with_lyrics(self, aligner, tmp_path):
        audio = tmp_path / "vocals.flac"
        audio.write_bytes(b"audio")
        a = aligner._alignment_cache_key(str(audio), make_lyrics([(1.0, "a")]))
        b = aligner._alignment_cache_key(str(audio), make_lyrics([(1.0, "b")]))
        c = aligner._alignment_cache_key(str(audio), make_lyrics([(2.0, "a")]))
        assert len({a, b, c}) == 3


class TestControllerIntegration:
    @pytest.fixture
    def make_controller(self, tmp_path):
        def make(align=True, transcriber=None):
            transcriber = transcriber or MagicMock()
            return LyricsTranscriber(
                audio_filepath=str(tmp_path / "mix.wav"),
                transcription_audio_filepath=str(tmp_path / "vocals.flac"),
                artist="A",
                title="T",
                transcriber_config=TranscriberConfig(align_reference_lyrics=align),
                output_config=OutputConfig(
                    output_styles_json=None, output_dir=str(tmp_path), cache_dir=str(tmp_path / "cache")
                ),
                transcribers={"local_whisper": {"instance": transcriber, "priority": 3}},
                lyrics_providers={},
                corrector=MagicMock(),
                logger=MagicMock(),
            )

        return make

    def aligned(self):
        return TestAlign().fake_result()

    def test_aligned_reference_replaces_transcription(self, make_controller, tmp_path):
        transcriber = MagicMock()
        lt = make_controller(transcriber=transcriber)
        lt.results.lyrics_results = {"lrclib": make_lyrics([(1.0, "a")])}
        with patch.object(ReferenceAligner, "align", return_value=self.aligned()) as align:
            lt.transcribe()

        align.assert_called_once()
        assert align.call_args[0][0] == str(tmp_path / "vocals.flac")  # aligned to the vocal stem
        transcriber.transcribe.assert_not_called()
        [result] = lt.results.transcription_results
        assert result.name == "reference_aligned"
        assert result.priority == 0

    def test_disabled_uses_transcription(self, make_controller):
        transcriber = MagicMock()
        lt = make_controller(align=False, transcriber=transcriber)
        lt.results.lyrics_results = {"lrclib": make_lyrics([(1.0, "a")])}
        with patch.object(ReferenceAligner, "align") as align:
            lt.transcribe()
        align.assert_not_called()
        transcriber.transcribe.assert_called_once()

    def test_unsynced_reference_uses_transcription(self, make_controller):
        transcriber = MagicMock()
        lt = make_controller(transcriber=transcriber)
        lt.results.lyrics_results = {"genius": make_lyrics([(1.0, "a")], synced=False, source="genius")}
        with patch.object(ReferenceAligner, "align") as align:
            lt.transcribe()
        align.assert_not_called()
        transcriber.transcribe.assert_called_once()

    def test_alignment_error_falls_back_to_transcription(self, make_controller):
        transcriber = MagicMock()
        lt = make_controller(transcriber=transcriber)
        lt.results.lyrics_results = {"lrclib": make_lyrics([(1.0, "a")])}
        with patch.object(ReferenceAligner, "align", side_effect=RuntimeError("boom")):
            lt.transcribe()
        transcriber.transcribe.assert_called_once()
        assert [r.name for r in lt.results.transcription_results] == ["local_whisper"]

    def test_prefers_user_lyrics_file_over_lrclib(self, make_controller):
        lt = make_controller()
        lt.results.lyrics_results = {
            "lrclib": make_lyrics([(1.0, "from lrclib")]),
            "file": make_lyrics([(1.0, "from file")], source="file"),
        }
        assert lt._select_alignment_reference().source == "file"

    def test_skips_unsynced_preferred_source(self, make_controller):
        lt = make_controller()
        lt.results.lyrics_results = {
            "musixmatch": make_lyrics([(1.0, "x")], synced=False, source="musixmatch"),
            "lrclib": make_lyrics([(1.0, "y")]),
        }
        assert lt._select_alignment_reference().source == "lrclib"


class TestConfigDefault:
    def test_enabled_by_default(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ALIGN_REFERENCE_LYRICS", None)
            assert TranscriberConfig().align_reference_lyrics is True

    @pytest.mark.parametrize("value", ["false", "0", "no"])
    def test_env_disables(self, value):
        with patch.dict(os.environ, {"ALIGN_REFERENCE_LYRICS": value}):
            assert TranscriberConfig().align_reference_lyrics is False
