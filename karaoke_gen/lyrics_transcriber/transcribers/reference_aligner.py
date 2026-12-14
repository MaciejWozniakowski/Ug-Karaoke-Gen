"""Align reference lyrics to the vocals instead of transcribing them.

Whisper transcribes underground rap badly: it collapses repeated chorus lines into one,
mishears slurred words ("fifty" -> "with") and the correction step can only patch words
it has a transcription for. When the reference lyrics come with line timestamps (synced
LRC from LRCLIB etc.), we can skip guessing entirely: the text is taken verbatim from the
reference and Whisper is only used to place each word in time (cross-attention DTW forced
alignment, the same mechanism Whisper uses for its own word timestamps).

Each line is aligned within its own window, [line start, next line start], so a line can
never drift into another line's audio, and every repeat of a chorus gets its own timing.
"""

import hashlib
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np

from karaoke_gen.lyrics_transcriber.transcribers.base_transcriber import TranscriptionError
from karaoke_gen.lyrics_transcriber.transcribers.local_whisper import LocalWhisperConfig, LocalWhisperTranscriber
from karaoke_gen.lyrics_transcriber.types import LyricsData, LyricsSegment, TranscriptionData, Word
from karaoke_gen.lyrics_transcriber.utils.word_utils import WordUtils

SAMPLE_RATE = 16000  # whisper.audio.SAMPLE_RATE
HOP_LENGTH = 160  # whisper.audio.HOP_LENGTH

# Vocal activity detection on the (isolated) vocal stem
VAD_FRAME_SECONDS = 0.02
VAD_THRESHOLD_DB = -30.0  # relative to the loud end (99th percentile) of the stem

PRE_PAD_SECONDS = 0.5  # LRC line times are often a little late
POST_PAD_SECONDS = 0.3
MAX_WINDOW_SECONDS = 30.0  # Whisper's context
LAST_LINE_MAX_SECONDS = 15.0
MAX_FIRST_WORD_SECONDS = 1.0  # DTW tends to stretch the first word back to the window start
MAX_LAST_WORD_SECONDS = 1.5  # ...and the last one into the silence after the line

ALIGNER_VERSION = 2  # bump to invalidate cached alignments when the algorithm changes


@dataclass
class LineWindow:
    segment: LyricsSegment
    words: List[str]
    line_start: float  # from the reference
    window_start: float
    window_end: float


class ReferenceAligner(LocalWhisperTranscriber):
    """Produces a TranscriptionData whose words are exactly the reference lyrics, timed to the audio.

    Reuses LocalWhisperTranscriber for model loading (device auto-detection, CPU fallback
    when the GPU is out of memory). Configure with the same WHISPER_* environment variables.
    """

    def __init__(
        self,
        cache_dir: Union[str, Path],
        config: Optional[LocalWhisperConfig] = None,
        logger: Optional[logging.Logger] = None,
    ):
        super().__init__(cache_dir=cache_dir, config=config, logger=logger)

    def get_name(self) -> str:
        return "ReferenceAligner"

    # ------------------------------------------------------------------ public API

    @staticmethod
    def has_line_timings(lyrics: Optional[LyricsData]) -> bool:
        """True if the lyrics are synced, i.e. every line has a start time we can use as a window."""
        if lyrics is None or not lyrics.metadata.is_synced:
            return False
        segments = [s for s in lyrics.segments if s.words]
        if not segments:
            return False
        if any(not isinstance(s.start_time, (int, float)) for s in segments):
            return False
        return any(s.start_time > 0 for s in segments)

    def align(self, audio_filepath: str, lyrics: LyricsData) -> Optional[TranscriptionData]:
        """Align the reference lyrics to the audio.

        Returns None if the lyrics have no line timings (caller should fall back to
        normal transcription). Raises TranscriptionError if
        the model can't be loaded.
        """
        if not self.has_line_timings(lyrics):
            self.logger.info(f"Reference lyrics from {lyrics.source} are not synced; cannot align them")
            return None

        self._validate_audio_file(audio_filepath)
        cache_path = self._get_cache_path(self._alignment_cache_key(audio_filepath, lyrics), "aligned")
        cached = self._load_from_cache(cache_path)
        if cached:
            self.logger.info(f"Using cached reference alignment: {cache_path}")
            result = TranscriptionData.from_dict(cached)
        else:
            result = self._perform_alignment(audio_filepath, lyrics)
            self._save_to_cache(cache_path, result.to_dict())
        # No automatic "does the reference match the audio" gate: Whisper's word probabilities
        # are language dependent (correctly timed Polish scored lower than deliberately
        # mis-timed English in testing), so any fixed threshold rejects good non-English
        # alignments. LRCLIB already matches on track duration; use ALIGN_REFERENCE_LYRICS=false
        # to fall back to transcription for a song whose reference is wrong.
        return result

    # ------------------------------------------------------------------ internals

    def _alignment_cache_key(self, audio_filepath: str, lyrics: LyricsData) -> str:
        lines = [(round(s.start_time, 3), [w.text for w in s.words]) for s in lyrics.segments if s.words]
        payload = json.dumps(
            {
                "audio": self._get_file_hash(audio_filepath),
                "lines": lines,
                "model": self.config.model_size,
                "language": self.config.language,
                "version": ALIGNER_VERSION,
            },
            sort_keys=True,
        )
        return hashlib.md5(payload.encode("utf-8")).hexdigest()

    def _perform_alignment(self, audio_filepath: str, lyrics: LyricsData) -> TranscriptionData:
        import whisper

        model = self._load_model()
        self.logger.info(f"Aligning {len(lyrics.segments)} reference lines from {lyrics.source} to {audio_filepath}")

        audio = whisper.load_audio(audio_filepath)
        duration = len(audio) / SAMPLE_RATE
        voiced = self._voiced_frames(audio)
        windows = self._line_windows(lyrics.segments, duration, voiced)
        if not windows:
            raise TranscriptionError("Reference lyrics have no lines to align")

        tokenizer = self._get_tokenizer(model, audio, windows)

        segments: List[LyricsSegment] = []
        all_words: List[Word] = []
        probabilities: List[float] = []
        previous_end = 0.0
        for window in windows:
            timings = self._align_window(model, tokenizer, audio, window)
            words = self._build_words(window, timings, previous_end, voiced)
            if not words:
                continue
            previous_end = words[-1].end_time
            probabilities.extend(w.confidence for w in words if w.confidence is not None)
            segments.append(
                LyricsSegment(
                    id=WordUtils.generate_id(),
                    text=" ".join(w.text for w in words),
                    words=words,
                    start_time=words[0].start_time,
                    end_time=words[-1].end_time,
                )
            )
            all_words.extend(words)

        mean_probability = float(np.mean(probabilities)) if probabilities else 0.0
        self.logger.info(
            f"Aligned {len(all_words)} reference words in {len(segments)} lines "
            f"(mean word probability {mean_probability:.2f})"
        )
        return TranscriptionData(
            segments=segments,
            words=all_words,
            text=" ".join(s.text for s in segments),
            source=self.get_name(),
            metadata={
                "model": self.config.model_size,
                "language": getattr(tokenizer, "language", None),
                "reference_source": lyrics.source,
                "mean_probability": mean_probability,
                "aligned_from_reference": True,
            },
        )

    @staticmethod
    def _voiced_frames(audio: np.ndarray) -> np.ndarray:
        frame = int(VAD_FRAME_SECONDS * SAMPLE_RATE)
        n = len(audio) // frame
        if n == 0:
            return np.zeros(0, dtype=bool)
        rms = np.sqrt((audio[: n * frame].reshape(n, frame) ** 2).mean(axis=1) + 1e-12)
        threshold = np.percentile(rms, 99) * 10 ** (VAD_THRESHOLD_DB / 20)
        return rms > threshold

    @staticmethod
    def _first_voiced(voiced: np.ndarray, start: float, end: float) -> Optional[float]:
        a, b = int(start / VAD_FRAME_SECONDS), int(end / VAD_FRAME_SECONDS)
        idx = np.nonzero(voiced[max(a, 0) : max(b, 0)])[0]
        return (a + idx[0]) * VAD_FRAME_SECONDS if len(idx) else None

    @staticmethod
    def _last_voiced(voiced: np.ndarray, start: float, end: float) -> Optional[float]:
        a, b = int(start / VAD_FRAME_SECONDS), int(end / VAD_FRAME_SECONDS)
        idx = np.nonzero(voiced[max(a, 0) : max(b, 0)])[0]
        return (a + idx[-1] + 1) * VAD_FRAME_SECONDS if len(idx) else None

    def _line_windows(self, segments: Sequence[LyricsSegment], duration: float, voiced: np.ndarray) -> List[LineWindow]:
        lines = [s for s in segments if s.words]
        windows = []
        for i, segment in enumerate(lines):
            start = float(segment.start_time)
            if i + 1 < len(lines):
                next_start = float(lines[i + 1].start_time)
                # duplicate/out-of-order timestamps: give the line at least a couple of seconds
                end = next_start if next_start > start + 0.5 else start + 2.0
            else:
                end = min(start + LAST_LINE_MAX_SECONDS, duration)

            window_start = max(0.0, start - PRE_PAD_SECONDS)
            window_end = min(end + POST_PAD_SECONDS, window_start + MAX_WINDOW_SECONDS, duration)
            # Don't let the window run into an instrumental gap: DTW would stretch the
            # last word to fill it. Only look up to the next line's start, not into the
            # padding that overlaps it.
            last = self._last_voiced(voiced, start, min(end, window_end))
            if last is not None:
                window_end = min(window_end, last + POST_PAD_SECONDS)
            if window_end - window_start < 0.3:
                self.logger.debug(f"Skipping line outside the audio: {segment.text!r} @ {start:.2f}")
                continue
            windows.append(
                LineWindow(
                    segment=segment,
                    words=[w.text for w in segment.words],
                    line_start=start,
                    window_start=window_start,
                    window_end=window_end,
                )
            )
        return windows

    def _get_tokenizer(self, model, audio: np.ndarray, windows: List[LineWindow]):
        import whisper
        from whisper.tokenizer import get_tokenizer

        language = self.config.language
        if not language and model.is_multilingual:
            # Detect from the middle of the song's lyrics rather than the (often instrumental) intro
            window = windows[len(windows) // 2]
            chunk = audio[int(window.window_start * SAMPLE_RATE) : int((window.window_start + 30) * SAMPLE_RATE)]
            mel = whisper.log_mel_spectrogram(whisper.pad_or_trim(chunk), model.dims.n_mels).to(model.device)
            _, probs = model.detect_language(mel)
            language = max(probs, key=probs.get)
            self.logger.info(f"Detected language for alignment: {language} (set WHISPER_LANGUAGE to override)")
        return get_tokenizer(
            model.is_multilingual,
            num_languages=model.num_languages,
            language=language or "en",
            task="transcribe",
        )

    def _align_window(self, model, tokenizer, audio: np.ndarray, window: LineWindow):
        import whisper
        from whisper.timing import find_alignment

        chunk = audio[int(window.window_start * SAMPLE_RATE) : int(window.window_end * SAMPLE_RATE)]
        text = " " + " ".join(window.words)
        tokens = tokenizer.encode(text)

        def run():
            mel = whisper.log_mel_spectrogram(whisper.pad_or_trim(chunk), model.dims.n_mels).to(model.device)
            return find_alignment(model, tokenizer, tokens, mel, len(chunk) // HOP_LENGTH)

        try:
            timings = run()
        except RuntimeError as e:
            if not (self._is_out_of_memory(e) and self._can_fall_back_to_cpu(self._model_device or "")):
                raise
            self.logger.warning("GPU ran out of memory during alignment; moving the Whisper model to CPU")
            model.to("cpu")
            self._model_device = "cpu"
            self._free_cuda_memory()
            timings = run()
        return self._map_timings_to_words(window.words, timings)

    @staticmethod
    def _map_timings_to_words(words: List[str], timings) -> Optional[List[Tuple[float, float, float]]]:
        """Map Whisper's word timings (its own word split) back onto the reference words.

        Whisper's split of the decoded text concatenates back to exactly " " + " ".join(words),
        so we match by character offsets. Returns (start, end, probability) per reference
        word relative to the window, or None if the texts don't line up.
        """
        if not timings:
            return None
        spans = []
        pos = 0
        for w in words:
            pos += 1  # the space before each word
            spans.append((pos, pos + len(w)))
            pos += len(w)

        timing_spans = []
        pos = 0
        for t in timings:
            timing_spans.append((pos, pos + len(t.word), t))
            pos += len(t.word)
        if pos != spans[-1][1]:
            return None

        result = []
        for s, e in spans:
            overlapping = [t for ts, te, t in timing_spans if ts < e and te > s]
            if not overlapping:
                return None
            result.append(
                (
                    float(overlapping[0].start),
                    float(overlapping[-1].end),
                    float(np.mean([t.probability for t in overlapping])),
                )
            )
        return result

    def _build_words(self, window: LineWindow, timings, previous_end: float, voiced: np.ndarray) -> List[Word]:
        n = len(window.words)
        if timings is None:
            # Couldn't map Whisper's output to the words; spread them evenly over the voiced part of the line
            self.logger.debug(f"Falling back to even word timing for line: {' '.join(window.words)!r}")
            start = max(window.window_start, previous_end)
            end = self._last_voiced(voiced, start, window.window_end) or window.window_end
            step = max(end - start, 0.1 * n) / n
            timings = [(start - window.window_start + i * step, start - window.window_start + (i + 1) * step, 0.0) for i in range(n)]

        starts = [window.window_start + t[0] for t in timings]
        ends = [window.window_start + t[1] for t in timings]

        # Keep lines from overlapping, and pull the first word's start onto the actual vocal onset
        floor = max(previous_end, window.window_start)
        onset = self._first_voiced(voiced, floor, ends[0])
        starts[0] = max(starts[0], floor, onset if onset is not None else floor)
        starts[0] = max(starts[0], ends[0] - MAX_FIRST_WORD_SECONDS)
        ends[-1] = min(ends[-1], starts[-1] + MAX_LAST_WORD_SECONDS)

        words = []
        last_end = floor
        for text, start, end, (_, _, probability) in zip(window.words, starts, ends, timings):
            start = max(start, last_end)
            end = max(end, start + 0.05)
            words.append(
                Word(
                    id=WordUtils.generate_id(),
                    text=text,
                    start_time=round(start, 3),
                    end_time=round(end, 3),
                    confidence=round(probability, 3),
                )
            )
            last_end = end
        return words
