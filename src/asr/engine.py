"""Wrapper Local ASR Engine (100% offline CPU inference).

Mendukung dua backend lokal tanpa External Speech Recognition API (Section 11 & NFR-01):
1. `WhisperCppEngine` (`pywhispercpp` / GGML `q8_0`) untuk model fine-tuned Bahasa Indonesia
   seperti `base-id` (`maleo-ai/whisper-base-id`, WER ~15%, latensi < 1 detik di CPU).
2. `FasterWhisperEngine` (`faster-whisper` / CTranslate2 `int8`) untuk model multilingual
   standar (`base`, `small`) yang juga digunakan sebagai pembanding eksperimen LO-2.

Kelas fasad `LocalASREngine` otomatis memilih backend yang sesuai berdasarkan `model_size`.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import time

import numpy as np

from src.config import (
    ASR_BEAM_SIZE,
    ASR_COMPUTE_TYPE,
    ASR_CPU_THREADS,
    ASR_DEVICE,
    ASR_INITIAL_PROMPT,
    ASR_LANGUAGE,
    DEFAULT_MODEL_SIZE,
    GGML_MODELS,
    HALLUCINATION_PHRASES,
    MODELS_DIR,
    SAMPLE_RATE,
)


@dataclass(frozen=True)
class WordToken:
    """Representasi satu kata hasil transkripsi beserta timestamp (detik)."""

    text: str
    start: float
    end: float
    probability: float = 1.0


@dataclass(frozen=True)
class TranscriptionResult:
    """Hasil satu siklus inferensi ASR lokal."""

    text: str
    words: list[WordToken]
    inference_time_sec: float
    audio_duration_sec: float
    rtf: float
    language: str


_PUNCT_RE = re.compile(r"[^\w\s]+", flags=re.UNICODE)
_BRACKET_MARKER_RE = re.compile(r"\[[^\]]*\]|\([^)]*\)")


def normalize_for_check(text: str) -> str:
    """Normalisasi ringan (huruf kecil + tanpa tanda baca) untuk pengecekan frasa."""
    cleaned = _PUNCT_RE.sub(" ", text.lower())
    return " ".join(cleaned.split())


def clean_whisper_markers(text: str) -> str:
    """Menghapus tag non-ucapan bawaan Whisper seperti `[BLANK_AUDIO]` atau `(musik)`."""
    cleaned = _BRACKET_MARKER_RE.sub(" ", text)
    return " ".join(cleaned.split()).strip()


def is_hallucination(text: str) -> bool:
    """Deteksi frasa halusinasi khas Whisper saat audio hening/noise pelan."""
    norm = normalize_for_check(text)
    if not norm:
        return True
    for phrase in HALLUCINATION_PHRASES:
        if norm == phrase or (len(norm) <= len(phrase) + 8 and phrase in norm):
            return True
    return False


def _has_speech_silero(audio_1d: np.ndarray) -> bool:
    """Pengecekan Silero VAD lokal (ONNX) untuk menghindari halusinasi saat audio hening."""
    try:
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        speech_chunks = get_speech_timestamps(
            audio_1d,
            vad_options=VadOptions(
                min_silence_duration_ms=400,
                speech_pad_ms=150,
            ),
            sampling_rate=SAMPLE_RATE,
        )
        return len(speech_chunks) > 0
    except Exception:
        # Jika Silero VAD tidak tersedia karena alasan tertentu, tetap lanjutkan inferensi
        return True


def _tokens_from_segment(
    text: str,
    start_sec: float,
    end_sec: float,
    probability: float = 1.0,
) -> list[WordToken]:
    """Membagi teks segmen menjadi daftar WordToken dengan timestamp proporsional."""
    tokens = text.split()
    if not tokens:
        return []
    span = max(0.05, end_sec - start_sec)
    step = span / len(tokens)
    return [
        WordToken(
            text=tok,
            start=start_sec + i * step,
            end=start_sec + (i + 1) * step,
            probability=probability,
        )
        for i, tok in enumerate(tokens)
    ]


class FasterWhisperEngine:
    """Backend lokal menggunakan `faster-whisper` (CTranslate2 `int8` di CPU)."""

    backend_name = "faster-whisper (CTranslate2 int8)"

    def __init__(
        self,
        model_size: str,
        device: str = ASR_DEVICE,
        compute_type: str = ASR_COMPUTE_TYPE,
        cpu_threads: int = ASR_CPU_THREADS,
        language: str = ASR_LANGUAGE,
        beam_size: int = ASR_BEAM_SIZE,
        local_files_only: bool = False,
        default_initial_prompt: str | None = ASR_INITIAL_PROMPT,
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.cpu_threads = cpu_threads
        self.language = language
        self.beam_size = beam_size
        self.local_files_only = local_files_only
        self.default_initial_prompt = default_initial_prompt

        self._model = None
        self._load_time_sec: float = 0.0

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def load_time_sec(self) -> float:
        return self._load_time_sec

    def load(self) -> float:
        """Memuat bobot CTranslate2 dari cache lokal `models/` (tanpa jaringan bila tersedia)."""
        from faster_whisper import WhisperModel

        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()

        try:
            self._model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type,
                cpu_threads=self.cpu_threads,
                download_root=str(MODELS_DIR),
                local_files_only=True,
            )
        except Exception:
            if self.local_files_only:
                raise
            self._model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type,
                cpu_threads=self.cpu_threads,
                download_root=str(MODELS_DIR),
                local_files_only=False,
            )

        self._load_time_sec = time.perf_counter() - t0
        return self._load_time_sec

    def unload(self) -> None:
        self._model = None

    def transcribe(
        self,
        audio: np.ndarray,
        *,
        vad_filter: bool = True,
        word_timestamps: bool = True,
        initial_prompt: str | None = None,
    ) -> TranscriptionResult:
        if self._model is None:
            self.load()

        audio_1d = np.ascontiguousarray(audio, dtype=np.float32).reshape(-1)
        audio_duration = len(audio_1d) / float(SAMPLE_RATE)
        if audio_duration <= 0.0:
            return TranscriptionResult("", [], 0.0, 0.0, 0.0, self.language)

        prompt = initial_prompt if initial_prompt is not None else self.default_initial_prompt

        t0 = time.perf_counter()
        segments, info = self._model.transcribe(
            audio_1d,
            language=self.language,
            beam_size=self.beam_size,
            vad_filter=vad_filter,
            vad_parameters={
                "min_silence_duration_ms": 400,
                "speech_pad_ms": 150,
            },
            word_timestamps=word_timestamps,
            condition_on_previous_text=False,
            initial_prompt=prompt,
        )

        words: list[WordToken] = []
        text_parts: list[str] = []

        for seg in segments:
            seg_text = clean_whisper_markers(seg.text)
            if not seg_text or is_hallucination(seg_text):
                continue
            text_parts.append(seg_text)

            if word_timestamps and seg.words:
                for w in seg.words:
                    token_text = clean_whisper_markers(w.word)
                    if not token_text:
                        continue
                    words.append(
                        WordToken(
                            text=token_text,
                            start=float(w.start),
                            end=float(w.end),
                            probability=float(getattr(w, "probability", 1.0)),
                        )
                    )
            else:
                words.extend(_tokens_from_segment(seg_text, float(seg.start), float(seg.end)))

        inference_time = time.perf_counter() - t0
        full_text = " ".join(text_parts).strip()
        if is_hallucination(full_text):
            full_text = ""
            words = []

        rtf = inference_time / audio_duration if audio_duration > 0.0 else 0.0
        detected_lang = getattr(info, "language", self.language) or self.language

        return TranscriptionResult(
            text=full_text,
            words=words,
            inference_time_sec=inference_time,
            audio_duration_sec=audio_duration,
            rtf=rtf,
            language=detected_lang,
        )


class WhisperCppEngine:
    """Backend lokal menggunakan `whisper.cpp` (`pywhispercpp` GGML `q8_0` di CPU)."""

    backend_name = "whisper.cpp (GGML q8_0)"

    def __init__(
        self,
        model_size: str,
        cpu_threads: int = ASR_CPU_THREADS,
        language: str = ASR_LANGUAGE,
        local_files_only: bool = False,
        default_initial_prompt: str | None = None,
    ) -> None:
        if model_size not in GGML_MODELS:
            raise ValueError(f"Model GGML tidak dikenal: {model_size}")
        self.model_size = model_size
        self.repo_id = GGML_MODELS[model_size]["repo_id"]
        self.filename = GGML_MODELS[model_size]["filename"]
        self.cpu_threads = cpu_threads
        self.language = language
        self.local_files_only = local_files_only
        self.default_initial_prompt = default_initial_prompt

        self._model = None
        self._load_time_sec: float = 0.0

    @property
    def model_path(self) -> Path:
        return MODELS_DIR / self.filename

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def load_time_sec(self) -> float:
        return self._load_time_sec

    def _ensure_weights_local(self) -> Path:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        if self.model_path.exists() and self.model_path.stat().st_size > 0:
            return self.model_path
        if self.local_files_only:
            raise FileNotFoundError(
                f"Bobot model lokal tidak ditemukan di {self.model_path} (mode offline aktif)."
            )
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            repo_id=self.repo_id,
            filename=self.filename,
            local_dir=str(MODELS_DIR),
        )
        return Path(downloaded)

    def load(self) -> float:
        """Memuat bobot GGML lokal ke `pywhispercpp.Model` tanpa log stderr berlebihan."""
        from pywhispercpp.model import Model

        t0 = time.perf_counter()
        weight_path = self._ensure_weights_local()

        self._model = Model(
            str(weight_path),
            redirect_whispercpp_logs_to=os.devnull,
            n_threads=self.cpu_threads,
            language=self.language,
            no_context=True,
            suppress_blank=True,
            suppress_nst=True,
            print_progress=False,
            print_realtime=False,
            print_timestamps=False,
            single_segment=False,
        )
        self._load_time_sec = time.perf_counter() - t0
        return self._load_time_sec

    def unload(self) -> None:
        self._model = None

    def transcribe(
        self,
        audio: np.ndarray,
        *,
        vad_filter: bool = True,
        word_timestamps: bool = True,
        initial_prompt: str | None = None,
    ) -> TranscriptionResult:
        del word_timestamps  # whisper.cpp menghasilkan timestamp segmen -> dibagi proporsional per kata
        if self._model is None:
            self.load()

        audio_1d = np.ascontiguousarray(audio, dtype=np.float32).reshape(-1)
        audio_duration = len(audio_1d) / float(SAMPLE_RATE)
        if audio_duration <= 0.0:
            return TranscriptionResult("", [], 0.0, 0.0, 0.0, self.language)

        t0 = time.perf_counter()

        # Silero VAD gate lokal (ONNX) untuk mencegah halusinasi saat segmen hanya berisi noise/hening
        if vad_filter and not _has_speech_silero(audio_1d):
            elapsed = time.perf_counter() - t0
            return TranscriptionResult(
                text="",
                words=[],
                inference_time_sec=elapsed,
                audio_duration_sec=audio_duration,
                rtf=elapsed / audio_duration,
                language=self.language,
            )

        prompt = initial_prompt if initial_prompt is not None else self.default_initial_prompt
        kwargs: dict[str, object] = {
            "n_threads": self.cpu_threads,
            "language": self.language,
            "no_context": True,
            "suppress_blank": True,
            "suppress_nst": True,
            "print_progress": False,
            "print_realtime": False,
            "print_timestamps": False,
        }
        if prompt:
            kwargs["initial_prompt"] = prompt
            kwargs["carry_initial_prompt"] = True

        segments = self._model.transcribe(audio_1d, **kwargs)

        words: list[WordToken] = []
        text_parts: list[str] = []

        for seg in segments:
            seg_text = clean_whisper_markers(seg.text)
            if not seg_text or is_hallucination(seg_text):
                continue
            text_parts.append(seg_text)
            # pywhispercpp menyimpan t0/t1 dalam satuan centisecond (10 ms)
            start_sec = max(0.0, min(audio_duration, float(seg.t0) / 100.0))
            end_sec = max(start_sec + 0.05, min(audio_duration, float(seg.t1) / 100.0))
            prob = float(seg.probability) if not np.isnan(seg.probability) else 1.0
            words.extend(_tokens_from_segment(seg_text, start_sec, end_sec, probability=prob))

        inference_time = time.perf_counter() - t0
        full_text = " ".join(text_parts).strip()
        if is_hallucination(full_text):
            full_text = ""
            words = []

        rtf = inference_time / audio_duration if audio_duration > 0.0 else 0.0
        return TranscriptionResult(
            text=full_text,
            words=words,
            inference_time_sec=inference_time,
            audio_duration_sec=audio_duration,
            rtf=rtf,
            language=self.language,
        )


class LocalASREngine:
    """Fasad seragam untuk seluruh model lokal (`base-id`, `base`, `small`)."""

    def __init__(
        self,
        model_size: str = DEFAULT_MODEL_SIZE,
        device: str = ASR_DEVICE,
        compute_type: str = ASR_COMPUTE_TYPE,
        cpu_threads: int = ASR_CPU_THREADS,
        language: str = ASR_LANGUAGE,
        beam_size: int = ASR_BEAM_SIZE,
        local_files_only: bool = False,
        initial_prompt: str | None = None,
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.cpu_threads = cpu_threads
        self.language = language
        self.beam_size = beam_size
        self.local_files_only = local_files_only

        if model_size in GGML_MODELS:
            self._backend: WhisperCppEngine | FasterWhisperEngine = WhisperCppEngine(
                model_size=model_size,
                cpu_threads=cpu_threads,
                language=language,
                local_files_only=local_files_only,
                default_initial_prompt=initial_prompt,
            )
        else:
            self._backend = FasterWhisperEngine(
                model_size=model_size,
                device=device,
                compute_type=compute_type,
                cpu_threads=cpu_threads,
                language=language,
                beam_size=beam_size,
                local_files_only=local_files_only,
                default_initial_prompt=(
                    initial_prompt if initial_prompt is not None else ASR_INITIAL_PROMPT
                ),
            )

    @property
    def backend_name(self) -> str:
        return self._backend.backend_name

    @property
    def is_loaded(self) -> bool:
        return self._backend.is_loaded

    @property
    def load_time_sec(self) -> float:
        return self._backend.load_time_sec

    def load(self) -> float:
        return self._backend.load()

    def unload(self) -> None:
        self._backend.unload()

    def transcribe(
        self,
        audio: np.ndarray,
        *,
        vad_filter: bool = True,
        word_timestamps: bool = True,
        initial_prompt: str | None = None,
    ) -> TranscriptionResult:
        return self._backend.transcribe(
            audio,
            vad_filter=vad_filter,
            word_timestamps=word_timestamps,
            initial_prompt=initial_prompt,
        )
