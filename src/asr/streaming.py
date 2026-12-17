"""Pipeline Real-Time Streaming ASR dengan Energy Gate, LocalAgreement, dan Sliding Window.

Desain sengaja dipisahkan menjadi dua lapis:
1. `StreamingASRProcessor` — murni & deterministik (tanpa thread), dipakai bersama oleh
   aplikasi desktop live maupun skrip evaluasi teknis (`eval/evaluate_asr.py`).
2. `ASRWorker` — background thread yang mengonsumsi `audio_queue`, menguras chunk
   terbaru agar antrean tidak menumpuk, dan mengirim `StreamingUpdate` ke `ui_queue`.
"""

from __future__ import annotations

from dataclasses import dataclass
import queue
import re
import threading
import time
from typing import Callable, Protocol

import numpy as np

from src.asr.engine import TranscriptionResult, WordToken
from src.audio.stream import AudioChunk
from src.config import (
    INFERENCE_INTERVAL_SEC,
    MAX_BUFFER_SEC,
    MIN_AUDIO_SEC,
    RMS_SPEECH_THRESHOLD,
    SAMPLE_RATE,
    SILENCE_COMMIT_SEC,
    TRIM_KEEP_TAIL_SEC,
)

_TOKEN_CLEAN_RE = re.compile(r"[^\w]+", flags=re.UNICODE)


class ASREngineProtocol(Protocol):
    """Kontrak minimal engine ASR lokal (memudahkan pengujian dengan mock engine)."""

    def transcribe(
        self,
        audio: np.ndarray,
        *,
        vad_filter: bool = True,
        word_timestamps: bool = True,
        initial_prompt: str | None = None,
    ) -> TranscriptionResult: ...


@dataclass(frozen=True)
class StreamingUpdate:
    """Hasil pembaruan transkrip & telemetri yang dikirim ke UI atau evaluator."""

    final_text: str
    newly_final_text: str
    partial_text: str
    full_text: str
    committed_words: list[WordToken]
    partial_words: list[WordToken]
    inference_latency_sec: float
    e2e_latency_sec: float
    rtf: float
    audio_duration_sec: float
    session_audio_sec: float
    speech_active_sec: float
    buffer_duration_sec: float
    event_type: str  # "partial" | "silence_commit" | "buffer_trim" | "flush"


def normalize_token(text: str) -> str:
    """Normalisasi token untuk pencocokan prefix LocalAgreement."""
    return _TOKEN_CLEAN_RE.sub("", text.lower()).strip()


def join_words(words: list[WordToken]) -> str:
    """Menggabungkan daftar WordToken menjadi string transkrip rapi."""
    return " ".join(w.text.strip() for w in words if w.text.strip()).strip()


def longest_common_prefix_len(prev_words: list[WordToken], curr_words: list[WordToken]) -> int:
    """Menghitung panjang prefix kata yang konsisten pada 2 siklus inferensi berturut-turut."""
    limit = min(len(prev_words), len(curr_words))
    matched = 0
    for i in range(limit):
        p_norm = normalize_token(prev_words[i].text)
        c_norm = normalize_token(curr_words[i].text)
        if not p_norm or p_norm != c_norm:
            break
        matched += 1
    return matched


class StreamingASRProcessor:
    """Mesin streaming lokal berbasis Rolling Buffer + LocalAgreement-2 + Sliding Window."""

    def __init__(
        self,
        engine: ASREngineProtocol,
        *,
        sample_rate: int = SAMPLE_RATE,
        inference_interval_sec: float = INFERENCE_INTERVAL_SEC,
        min_audio_sec: float = MIN_AUDIO_SEC,
        silence_commit_sec: float = SILENCE_COMMIT_SEC,
        max_buffer_sec: float = MAX_BUFFER_SEC,
        trim_keep_tail_sec: float = TRIM_KEEP_TAIL_SEC,
        rms_threshold: float = RMS_SPEECH_THRESHOLD,
        pre_roll_sec: float = 0.3,
        use_silero_vad: bool = True,
    ) -> None:
        self.engine = engine
        self.sample_rate = sample_rate
        self.inference_interval_sec = inference_interval_sec
        self.min_audio_sec = min_audio_sec
        self.silence_commit_sec = silence_commit_sec
        self.max_buffer_sec = max_buffer_sec
        self.trim_keep_tail_sec = trim_keep_tail_sec
        self.rms_threshold = rms_threshold
        self.pre_roll_sec = pre_roll_sec
        self.use_silero_vad = use_silero_vad

        self.reset()

    def reset(self) -> None:
        """Mengatur ulang seluruh state sesi streaming."""
        self._buffer: np.ndarray = np.zeros(0, dtype=np.float32)
        self._buffer_start_sec: float = 0.0
        self._session_audio_sec: float = 0.0
        self._speech_active_sec: float = 0.0

        self._committed_words: list[WordToken] = []
        self._committed_in_buffer: list[WordToken] = []
        self._committed_until_sec: float = 0.0
        self._prev_hypothesis: list[WordToken] = []
        self._partial_words: list[WordToken] = []

        self._silence_duration_sec: float = 0.0
        self._has_unprocessed_speech: bool = False
        self._has_speech_since_last_infer: bool = False
        self._time_since_last_infer_sec: float = 0.0
        self._last_chunk_wall_time: float = time.perf_counter()
        self._total_inferences: int = 0

    @property
    def buffer_duration_sec(self) -> float:
        return len(self._buffer) / float(self.sample_rate)

    @property
    def session_audio_sec(self) -> float:
        return self._session_audio_sec

    @property
    def speech_active_sec(self) -> float:
        return self._speech_active_sec

    @property
    def total_inferences(self) -> int:
        return self._total_inferences

    @property
    def committed_words(self) -> list[WordToken]:
        return list(self._committed_words)

    @property
    def partial_words(self) -> list[WordToken]:
        return list(self._partial_words)

    def append_chunk(self, chunk: AudioChunk) -> None:
        """Memasukkan satu chunk audio ke rolling buffer dan memperbarui state VAD/Energy Gate."""
        samples = np.asarray(chunk.samples, dtype=np.float32).reshape(-1)
        if samples.size == 0:
            return

        if self._buffer.size == 0:
            self._buffer = samples.copy()
        else:
            self._buffer = np.concatenate((self._buffer, samples))

        chunk_dur = samples.size / float(self.sample_rate)
        self._session_audio_sec += chunk_dur
        self._last_chunk_wall_time = chunk.wall_time

        if chunk.rms >= self.rms_threshold:
            self._silence_duration_sec = 0.0
            self._has_unprocessed_speech = True
            self._has_speech_since_last_infer = True
            self._speech_active_sec += chunk_dur
        else:
            self._silence_duration_sec += chunk_dur
            if not self._has_unprocessed_speech:
                # Jaga pre-roll singkat saat menunggu suara mulai agar inferensi pertama tetap cepat
                max_preroll_samples = int(round(self.pre_roll_sec * self.sample_rate))
                if self._buffer.size > max_preroll_samples:
                    drop_samples = self._buffer.size - max_preroll_samples
                    self._buffer = self._buffer[drop_samples:]
                    self._buffer_start_sec += drop_samples / float(self.sample_rate)
                return

        self._time_since_last_infer_sec += chunk_dur

    def will_infer(self) -> bool:
        """Mengembalikan True jika `step()` akan memicu inferensi atau silence commit."""
        if not self._has_unprocessed_speech:
            return False
        eps = 1e-6
        if self._silence_duration_sec + eps >= self.silence_commit_sec:
            return True
        if not self._has_speech_since_last_infer:
            return False
        if self._silence_duration_sec + eps >= self.silence_commit_sec * 0.5:
            return False
        return (
            self.buffer_duration_sec + eps >= self.min_audio_sec
            and self._time_since_last_infer_sec + eps >= self.inference_interval_sec
        )

    def step(self) -> StreamingUpdate | None:
        """Mengevaluasi apakah saatnya menjalankan inferensi atau silence commit."""
        if not self._has_unprocessed_speech:
            return None

        eps = 1e-6
        # 1. Silence commit: pembicara berhenti sejenak >= SILENCE_COMMIT_SEC
        if self._silence_duration_sec + eps >= self.silence_commit_sec:
            return self._commit_on_silence()

        # 2. Periodic streaming inference selama masih ada ucapan baru
        if (
            self._has_speech_since_last_infer
            and self._silence_duration_sec + eps < self.silence_commit_sec * 0.5
            and self.buffer_duration_sec + eps >= self.min_audio_sec
            and self._time_since_last_infer_sec + eps >= self.inference_interval_sec
        ):
            return self._run_streaming_inference()

        return None

    def process_chunk(self, chunk: AudioChunk) -> StreamingUpdate | None:
        """Convenience method (append + step) untuk simulasi streaming deterministik."""
        self.append_chunk(chunk)
        return self.step()

    def flush(self) -> StreamingUpdate | None:
        """Mengunci seluruh sisa audio/partial ketika sesi dihentikan."""
        if not self._has_unprocessed_speech and not self._partial_words:
            return None

        inference_time = 0.0
        audio_dur = self.buffer_duration_sec
        rtf = 0.0
        newly_final: list[WordToken] = []

        if self._has_unprocessed_speech and audio_dur >= 0.15:
            res = self.engine.transcribe(
                self._buffer,
                vad_filter=self.use_silero_vad,
                word_timestamps=True,
            )
            self._total_inferences += 1
            inference_time = res.inference_time_sec
            rtf = res.rtf
            curr_words = self._extract_new_words(res.words)
            newly_final = curr_words
        elif self._partial_words:
            newly_final = list(self._partial_words)

        if newly_final:
            self._committed_words.extend(newly_final)
            self._committed_in_buffer.extend(newly_final)
            self._committed_until_sec = max(self._committed_until_sec, newly_final[-1].end)

        self._clear_active_buffer()
        e2e = max(inference_time, time.perf_counter() - self._last_chunk_wall_time)
        return self._build_update(
            newly_final=newly_final,
            inference_latency_sec=inference_time,
            e2e_latency_sec=e2e,
            rtf=rtf,
            audio_duration_sec=audio_dur,
            event_type="flush",
        )

    def _extract_new_words(self, raw_words: list[WordToken]) -> list[WordToken]:
        """Mengonversi timestamp ke waktu absolut sesi dan menyaring kata yang sudah dikunci.

        Menggunakan penyelarasan prefix teks terhadap `_committed_in_buffer` terlebih dahulu
        (tahan terhadap pergeseran timestamp proporsional pada segmen whisper.cpp), lalu
        fallback ke penyaringan berbasis timestamp sesudah buffer dipotong (trimmed).
        """
        abs_words = [
            WordToken(
                text=w.text,
                start=self._buffer_start_sec + w.start,
                end=self._buffer_start_sec + w.end,
                probability=w.probability,
            )
            for w in raw_words
            if w.text.strip()
        ]
        if not abs_words:
            return []

        if self._committed_in_buffer:
            committed_norms = [normalize_token(w.text) for w in self._committed_in_buffer]
            abs_norms = [normalize_token(w.text) for w in abs_words]
            n_comm = len(committed_norms)

            # Strategi 1: kecocokan penuh prefix kata yang sudah dikunci di buffer saat ini
            if len(abs_norms) >= n_comm and abs_norms[:n_comm] == committed_norms:
                return abs_words[n_comm:]

            # Strategi 2: jangkar 2-kata (atau 1-kata) terakhir di sekitar indeks n_comm
            search_lo = max(0, n_comm - 3)
            search_hi = min(len(abs_norms), n_comm + 3)
            if n_comm >= 2:
                anchor2 = committed_norms[-2:]
                for end_idx in range(search_hi - 1, max(1, search_lo) - 1, -1):
                    if abs_norms[end_idx - 1 : end_idx + 1] == anchor2:
                        return abs_words[end_idx + 1 :]
            anchor1 = committed_norms[-1]
            for end_idx in range(search_hi - 1, search_lo - 1, -1):
                if (
                    abs_norms[end_idx] == anchor1
                    and abs_words[end_idx].start <= self._committed_until_sec + 0.5
                ):
                    return abs_words[end_idx + 1 :]

        # Strategi 3 (fallback / pasca-trim): filter berdasarkan timestamp + dedup sambungan
        filtered: list[WordToken] = []
        last_committed_norm = (
            normalize_token(self._committed_words[-1].text) if self._committed_words else ""
        )

        for w in abs_words:
            midpoint = 0.5 * (w.start + w.end)
            if midpoint <= self._committed_until_sec + 0.02:
                continue
            if (
                not filtered
                and last_committed_norm
                and normalize_token(w.text) == last_committed_norm
                and w.start < self._committed_until_sec + 0.15
            ):
                continue
            filtered.append(w)

        return filtered

    def _trim_buffer_to(self, target_start_sec: float) -> None:
        """Memotong bagian depan rolling buffer hingga `target_start_sec`."""
        if target_start_sec <= self._buffer_start_sec:
            return
        drop_sec = target_start_sec - self._buffer_start_sec
        drop_samples = min(self._buffer.size, int(round(drop_sec * self.sample_rate)))
        if drop_samples <= 0:
            return
        self._buffer = self._buffer[drop_samples:]
        self._buffer_start_sec += drop_samples / float(self.sample_rate)
        self._committed_in_buffer = [
            w for w in self._committed_in_buffer if w.end > self._buffer_start_sec + 0.05
        ]

    def _clear_active_buffer(self) -> None:
        self._buffer = np.zeros(0, dtype=np.float32)
        self._buffer_start_sec = self._session_audio_sec
        self._committed_in_buffer = []
        self._prev_hypothesis = []
        self._partial_words = []
        self._has_unprocessed_speech = False
        self._has_speech_since_last_infer = False
        self._time_since_last_infer_sec = 0.0

    def _commit_on_silence(self) -> StreamingUpdate | None:
        """Menjalankan inferensi penutup bila perlu lalu mengunci semua kata tersisa."""
        inference_time = 0.0
        audio_dur = self.buffer_duration_sec
        rtf = 0.0
        newly_final: list[WordToken] = []

        if self._has_speech_since_last_infer and audio_dur + 1e-6 >= self.min_audio_sec:
            res = self.engine.transcribe(
                self._buffer,
                vad_filter=self.use_silero_vad,
                word_timestamps=True,
            )
            self._total_inferences += 1
            inference_time = res.inference_time_sec
            rtf = res.rtf
            newly_final = self._extract_new_words(res.words)
        elif self._partial_words:
            newly_final = list(self._partial_words)

        if newly_final:
            self._committed_words.extend(newly_final)
            self._committed_in_buffer.extend(newly_final)
            self._committed_until_sec = max(self._committed_until_sec, newly_final[-1].end)

        self._clear_active_buffer()
        if not newly_final and inference_time == 0.0:
            return None

        e2e = max(inference_time, time.perf_counter() - self._last_chunk_wall_time)
        return self._build_update(
            newly_final=newly_final,
            inference_latency_sec=inference_time,
            e2e_latency_sec=e2e,
            rtf=rtf,
            audio_duration_sec=audio_dur,
            event_type="silence_commit",
        )

    def _run_streaming_inference(self) -> StreamingUpdate:
        """Satu siklus inferensi streaming + LocalAgreement + bounded sliding window."""
        audio_dur = self.buffer_duration_sec
        res = self.engine.transcribe(
            self._buffer,
            vad_filter=self.use_silero_vad,
            word_timestamps=True,
        )
        self._total_inferences += 1
        self._time_since_last_infer_sec = 0.0
        self._has_speech_since_last_infer = False

        curr_words = self._extract_new_words(res.words)
        lcp = longest_common_prefix_len(self._prev_hypothesis, curr_words)

        commit_count = 0
        if lcp > 0:
            # Tahan kata terakhir saat pembicara masih berlangsung kecuali jeda sudah cukup aman
            if curr_words[lcp - 1].end <= self._session_audio_sec - 0.6:
                commit_count = lcp
            else:
                commit_count = min(lcp, max(0, len(curr_words) - 1))

        newly_final = list(curr_words[:commit_count])
        remaining = list(curr_words[commit_count:])

        if newly_final:
            self._committed_words.extend(newly_final)
            self._committed_in_buffer.extend(newly_final)
            self._committed_until_sec = max(self._committed_until_sec, newly_final[-1].end)

        event_type = "partial"

        # Trim oportunistik ketika prefix yang sudah dikunci cukup panjang
        if newly_final and (self._committed_until_sec - self._buffer_start_sec) >= 3.5:
            trim_target = max(self._buffer_start_sec, self._committed_until_sec - 0.15)
            self._trim_buffer_to(trim_target)
            event_type = "buffer_trim"

        # Hard cap (NFR-04): cegah buffer melebihi MAX_BUFFER_SEC saat bicara nonstop lama
        if self.buffer_duration_sec >= self.max_buffer_sec:
            cutoff_sec = self._session_audio_sec - self.trim_keep_tail_sec
            force_commit = [w for w in remaining if w.end <= cutoff_sec]
            remaining = [w for w in remaining if w.end > cutoff_sec]
            if force_commit:
                self._committed_words.extend(force_commit)
                self._committed_in_buffer.extend(force_commit)
                newly_final.extend(force_commit)
                self._committed_until_sec = max(self._committed_until_sec, force_commit[-1].end)

            trim_target = max(
                self._buffer_start_sec,
                min(cutoff_sec, self._committed_until_sec) if force_commit else cutoff_sec,
            )
            self._trim_buffer_to(trim_target)
            self._committed_until_sec = max(self._committed_until_sec, self._buffer_start_sec)
            event_type = "buffer_trim"

        self._prev_hypothesis = remaining
        self._partial_words = remaining

        e2e = max(res.inference_time_sec, time.perf_counter() - self._last_chunk_wall_time)
        return self._build_update(
            newly_final=newly_final,
            inference_latency_sec=res.inference_time_sec,
            e2e_latency_sec=e2e,
            rtf=res.rtf,
            audio_duration_sec=audio_dur,
            event_type=event_type,
        )

    def _build_update(
        self,
        *,
        newly_final: list[WordToken],
        inference_latency_sec: float,
        e2e_latency_sec: float,
        rtf: float,
        audio_duration_sec: float,
        event_type: str,
    ) -> StreamingUpdate:
        final_text = join_words(self._committed_words)
        newly_final_text = join_words(newly_final)
        partial_text = join_words(self._partial_words)
        full_text = " ".join(part for part in (final_text, partial_text) if part).strip()

        return StreamingUpdate(
            final_text=final_text,
            newly_final_text=newly_final_text,
            partial_text=partial_text,
            full_text=full_text,
            committed_words=list(self._committed_words),
            partial_words=list(self._partial_words),
            inference_latency_sec=inference_latency_sec,
            e2e_latency_sec=e2e_latency_sec,
            rtf=rtf,
            audio_duration_sec=audio_duration_sec,
            session_audio_sec=self._session_audio_sec,
            speech_active_sec=self._speech_active_sec,
            buffer_duration_sec=self.buffer_duration_sec,
            event_type=event_type,
        )


class ASRWorker(threading.Thread):
    """Background worker thread untuk inferensi streaming lokal tanpa membekukan UI."""

    def __init__(
        self,
        processor: StreamingASRProcessor,
        audio_queue: queue.Queue[AudioChunk],
        output_queue: queue.Queue[StreamingUpdate],
        on_status: Callable[[str], None] | None = None,
        on_error: Callable[[Exception], None] | None = None,
    ) -> None:
        super().__init__(name="ASRWorkerThread", daemon=True)
        self.processor = processor
        self.audio_queue = audio_queue
        self.output_queue = output_queue
        self.on_status = on_status
        self.on_error = on_error
        self._stop_event = threading.Event()

    def stop(self) -> None:
        """Meminta worker berhenti secara tertib dan melakukan flush akhir."""
        self._stop_event.set()

    def _emit_status(self, status: str) -> None:
        if self.on_status is not None:
            try:
                self.on_status(status)
            except Exception:
                pass

    def run(self) -> None:
        self._emit_status("Mendengarkan (Listening)")
        try:
            while not self._stop_event.is_set():
                try:
                    first_chunk = self.audio_queue.get(timeout=0.1)
                except queue.Empty:
                    continue

                # Kuras seluruh chunk yang sudah menunggu agar worker selalu mengejar real-time
                self.processor.append_chunk(first_chunk)
                while True:
                    try:
                        extra_chunk = self.audio_queue.get_nowait()
                    except queue.Empty:
                        break
                    self.processor.append_chunk(extra_chunk)

                if self.processor.will_infer():
                    self._emit_status("Memproses...")
                    update = self.processor.step()
                    if update is not None:
                        self.output_queue.put(update)
                    self._emit_status("Mendengarkan (Listening)")

            # Sisa chunk setelah stop diminta
            while True:
                try:
                    tail_chunk = self.audio_queue.get_nowait()
                except queue.Empty:
                    break
                self.processor.append_chunk(tail_chunk)

            final_update = self.processor.flush()
            if final_update is not None:
                self.output_queue.put(final_update)
            self._emit_status("Selesai")
        except Exception as exc:
            if self.on_error is not None:
                self.on_error(exc)
            else:
                raise
