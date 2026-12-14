"""Tests for LocalWhisperTranscriber falling back to CPU when the GPU runs out of memory."""
import sys
import types
from unittest.mock import MagicMock, patch

import pytest

from karaoke_gen.lyrics_transcriber.transcribers.base_transcriber import TranscriptionError
from karaoke_gen.lyrics_transcriber.transcribers.local_whisper import (
    LocalWhisperConfig,
    LocalWhisperTranscriber,
)


class FakeOOM(RuntimeError):
    """Stands in for torch.OutOfMemoryError, which subclasses RuntimeError."""

    def __init__(self):
        super().__init__("CUDA out of memory. Tried to allocate 20.00 MiB.")


def _fake_whisper(load_model, transcribe=None):
    module = types.ModuleType("whisper_timestamped")
    module.load_model = load_model
    module.transcribe_timestamped = transcribe or MagicMock(return_value={"text": "ok", "segments": []})
    return module


def _make(temp_dir, device=None, auto_device="cuda"):
    t = LocalWhisperTranscriber(
        cache_dir=temp_dir,
        config=LocalWhisperConfig(model_size="medium", device=device),
        logger=MagicMock(),
    )
    t._get_device = MagicMock(return_value=device or auto_device)
    return t


class TestLoadModelFallback:
    def test_loads_on_gpu_when_it_fits(self, temp_dir):
        gpu_model = MagicMock()
        load_model = MagicMock(return_value=gpu_model)
        t = _make(temp_dir)
        with patch.dict(sys.modules, {"whisper_timestamped": _fake_whisper(load_model)}):
            assert t._load_model() is gpu_model
        assert t._model_device == "cuda"
        load_model.assert_called_once()
        assert load_model.call_args.kwargs["device"] == "cuda"

    def test_falls_back_to_cpu_on_gpu_oom(self, temp_dir):
        cpu_model = MagicMock()

        def load_model(size, device, download_root):
            if device == "cuda":
                raise FakeOOM()
            return cpu_model

        t = _make(temp_dir)
        with patch.dict(sys.modules, {"whisper_timestamped": _fake_whisper(load_model)}):
            assert t._load_model() is cpu_model
        assert t._model_device == "cpu"
        t.logger.warning.assert_called()

    def test_no_fallback_when_user_forced_cuda(self, temp_dir):
        load_model = MagicMock(side_effect=FakeOOM())
        t = _make(temp_dir, device="cuda")
        with patch.dict(sys.modules, {"whisper_timestamped": _fake_whisper(load_model)}):
            with pytest.raises(TranscriptionError, match="GPU out of memory"):
                t._load_model()
        load_model.assert_called_once()

    def test_non_oom_cuda_error_is_not_reported_as_oom(self, temp_dir):
        load_model = MagicMock(side_effect=RuntimeError("CUDA error: no kernel image is available"))
        t = _make(temp_dir)
        with patch.dict(sys.modules, {"whisper_timestamped": _fake_whisper(load_model)}):
            with pytest.raises(TranscriptionError) as exc_info:
                t._load_model()
        assert "out of memory" not in str(exc_info.value).lower()
        assert "no kernel image" in str(exc_info.value)
        load_model.assert_called_once()

    def test_cpu_fallback_failure_raises(self, temp_dir):
        def load_model(size, device, download_root):
            if device == "cuda":
                raise FakeOOM()
            raise RuntimeError("disk full")

        t = _make(temp_dir)
        with patch.dict(sys.modules, {"whisper_timestamped": _fake_whisper(load_model)}):
            with pytest.raises(TranscriptionError, match="on CPU: disk full"):
                t._load_model()


class TestTranscriptionFallback:
    def test_moves_model_to_cpu_on_oom_during_transcription(self, temp_dir):
        gpu_model = MagicMock()
        cpu_model = MagicMock()
        gpu_model.to.return_value = cpu_model

        def transcribe(model, audio, **kwargs):
            if model is gpu_model:
                raise FakeOOM()
            return {"text": "ok", "segments": []}

        t = _make(temp_dir)
        fake = _fake_whisper(MagicMock(return_value=gpu_model), MagicMock(side_effect=transcribe))
        with patch.dict(sys.modules, {"whisper_timestamped": fake}):
            result = t._perform_transcription("vocals.flac")

        assert result == {"text": "ok", "segments": []}
        gpu_model.to.assert_called_once_with("cpu")
        assert t._model is cpu_model
        assert t._model_device == "cpu"
        assert fake.transcribe_timestamped.call_count == 2

    def test_oom_during_transcription_with_forced_cuda_raises(self, temp_dir):
        gpu_model = MagicMock()
        t = _make(temp_dir, device="cuda")
        fake = _fake_whisper(MagicMock(return_value=gpu_model), MagicMock(side_effect=FakeOOM()))
        with patch.dict(sys.modules, {"whisper_timestamped": fake}):
            with pytest.raises(TranscriptionError, match="GPU out of memory during transcription"):
                t._perform_transcription("vocals.flac")
        gpu_model.to.assert_not_called()

    def test_other_errors_are_not_retried(self, temp_dir):
        t = _make(temp_dir)
        fake = _fake_whisper(MagicMock(), MagicMock(side_effect=ValueError("bad audio")))
        with patch.dict(sys.modules, {"whisper_timestamped": fake}):
            with pytest.raises(TranscriptionError, match="bad audio"):
                t._perform_transcription("vocals.flac")
        assert fake.transcribe_timestamped.call_count == 1
