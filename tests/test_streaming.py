"""Unit test untuk pipeline StreamingASRProcessor (LocalAgreement, VAD gate, buffer cap)."""

from __future__ import annotations

import time
import unittest

import numpy as np

from src.asr.engine import TranscriptionResult, WordToken, clean_whisper_markers, is_hallucination
from src.asr.streaming import StreamingASRProcessor
from src.audio.stream import AudioChunk
from src.config import SAMPLE_RATE


class FakeASREngine:
    """Mock ASR engine deterministik untuk menguji logika streaming tanpa model berat."""

    def __init__(self, responses: list[list[WordToken]]) -> None:
        self._responses = list(responses)
        self.call_count = 0
        self.last_audio_durations: list[float] = []

    def transcribe(
        self,
        audio: np.ndarray,
        *,
        vad_filter: bool = True,
        word_timestamps: bool = True,
        initial_prompt: str | None = None,
    ) -> TranscriptionResult:
        del vad_filter, word_timestamps, initial_prompt
        dur = len(audio) / float(SAMPLE_RATE)
        self.last_audio_durations.append(dur)
        words = self._responses[min(self.call_count, len(self._responses) - 1)]
        self.call_count += 1
        text = " ".join(w.text for w in words)
        return TranscriptionResult(
            text=text,
            words=list(words),
            inference_time_sec=0.05,
            audio_duration_sec=dur,
            rtf=0.05 / max(dur, 1e-6),
            language="id",
        )


def make_chunk(duration_sec: float = 0.1, rms: float = 0.05) -> AudioChunk:
    n = int(round(SAMPLE_RATE * duration_sec))
    samples = np.full(n, rms, dtype=np.float32)
    return AudioChunk(
        samples=samples,
        rms=rms,
        wall_time=time.perf_counter(),
        duration_sec=duration_sec,
    )


class TestStreamingASRProcessor(unittest.TestCase):
    def test_hallucination_and_marker_cleanup(self) -> None:
        self.assertTrue(is_hallucination("Terima kasih telah menonton."))
        self.assertTrue(is_hallucination("  "))
        self.assertFalse(is_hallucination("Selamat pagi semuanya hari ini kita presentasi"))
        self.assertEqual(clean_whisper_markers("[BLANK_AUDIO] halo (musik) dunia"), "halo dunia")

    def test_pre_roll_prevents_silence_buffer_bloat(self) -> None:
        engine = FakeASREngine([[]])
        proc = StreamingASRProcessor(engine, pre_roll_sec=0.3, rms_threshold=0.01)
        for _ in range(50):  # 5 detik hening
            upd = proc.process_chunk(make_chunk(0.1, rms=0.001))
            self.assertIsNone(upd)
        self.assertEqual(engine.call_count, 0)
        self.assertLessEqual(proc.buffer_duration_sec, 0.35)

    def test_local_agreement_commits_stable_prefix_then_silence_commits_rest(self) -> None:
        engine = FakeASREngine(
            [
                # Siklus 1 (0.7s): belum ada prefix sebelumnya -> semua masih partial
                [
                    WordToken("Selamat", 0.1, 0.4),
                    WordToken("pagi", 0.4, 0.7),
                ],
                # Siklus 2 (1.4s): "Selamat pagi" konsisten -> dikunci jadi Final, "semuanya" partial
                [
                    WordToken("Selamat", 0.1, 0.4),
                    WordToken("pagi", 0.4, 0.7),
                    WordToken("semuanya", 0.75, 1.3),
                ],
                # Siklus 3 (silence commit): seluruh kata tersisa dikunci
                [
                    WordToken("Selamat", 0.1, 0.4),
                    WordToken("pagi", 0.4, 0.7),
                    WordToken("semuanya", 0.75, 1.3),
                ],
            ]
        )
        proc = StreamingASRProcessor(
            engine,
            inference_interval_sec=0.7,
            silence_commit_sec=0.8,
            min_audio_sec=0.4,
            rms_threshold=0.01,
        )

        updates = []
        # 1.4 detik bicara aktif (14 chunk @ 0.1s)
        for _ in range(14):
            upd = proc.process_chunk(make_chunk(0.1, rms=0.05))
            if upd is not None:
                updates.append(upd)

        self.assertEqual(len(updates), 2)
        self.assertEqual(updates[0].final_text, "")
        self.assertEqual(updates[0].partial_text, "Selamat pagi")

        self.assertEqual(updates[1].final_text, "Selamat pagi")
        self.assertEqual(updates[1].partial_text, "semuanya")

        # 0.8 detik hening -> silence commit
        for _ in range(8):
            upd = proc.process_chunk(make_chunk(0.1, rms=0.001))
            if upd is not None:
                updates.append(upd)

        self.assertEqual(updates[-1].event_type, "silence_commit")
        self.assertEqual(updates[-1].final_text, "Selamat pagi semuanya")
        self.assertEqual(updates[-1].partial_text, "")
        self.assertEqual(proc.buffer_duration_sec, 0.0)

    def test_buffer_stays_bounded_during_long_continuous_speech(self) -> None:
        # Engine selalu mengeluarkan kata baru dengan timestamp akhir buffer
        class ContinuousFakeEngine:
            def transcribe(self, audio: np.ndarray, **kwargs: object) -> TranscriptionResult:
                del kwargs
                dur = len(audio) / float(SAMPLE_RATE)
                words = [WordToken("kata", max(0.0, dur - 0.5), max(0.1, dur - 0.1))]
                return TranscriptionResult(
                    text="kata",
                    words=words,
                    inference_time_sec=0.05,
                    audio_duration_sec=dur,
                    rtf=0.05 / max(dur, 1e-6),
                    language="id",
                )

        proc = StreamingASRProcessor(
            ContinuousFakeEngine(),
            inference_interval_sec=0.7,
            max_buffer_sec=4.0,
            trim_keep_tail_sec=1.0,
            rms_threshold=0.01,
        )

        # Simulasikan 20 detik bicara nonstop tanpa jeda
        max_seen_buffer = 0.0
        for _ in range(200):
            proc.process_chunk(make_chunk(0.1, rms=0.05))
            max_seen_buffer = max(max_seen_buffer, proc.buffer_duration_sec)

        # Buffer tidak boleh membengkak jauh melampaui max_buffer_sec (NFR-04)
        self.assertLessEqual(max_seen_buffer, 4.75)

    def test_prefix_alignment_prevents_word_drop_on_proportional_timestamp_shift(self) -> None:
        # Mensimulasikan whisper.cpp di mana timestamp kata dibagi proporsional dalam 1 segmen
        engine = FakeASREngine(
            [
                # 0.7s: "selamat pagi" -> [0.0..0.35], [0.35..0.7]
                [WordToken("selamat", 0.0, 0.35), WordToken("pagi", 0.35, 0.70)],
                # 1.4s: "selamat pagi semuanya" -> pagi ends at 0.93 (committed_until=0.93)
                [
                    WordToken("selamat", 0.0, 0.47),
                    WordToken("pagi", 0.47, 0.93),
                    WordToken("semuanya", 0.93, 1.40),
                ],
                # 2.1s: 5 kata proporsional -> midpoint "semuanya" bergeser ke 0.84 <= 0.93!
                # Dengan penyelarasan prefix teks, "semuanya" TIDAK boleh terbuang.
                [
                    WordToken("selamat", 0.0, 0.42),
                    WordToken("pagi", 0.42, 0.84),
                    WordToken("semuanya", 0.84, 1.26),
                    WordToken("hari", 1.26, 1.68),
                    WordToken("ini", 1.68, 2.10),
                ],
            ]
        )
        proc = StreamingASRProcessor(
            engine,
            inference_interval_sec=0.7,
            silence_commit_sec=0.8,
            min_audio_sec=0.4,
            rms_threshold=0.01,
        )
        updates = []
        for _ in range(21):
            upd = proc.process_chunk(make_chunk(0.1, rms=0.05))
            if upd is not None:
                updates.append(upd)

        self.assertEqual(updates[-1].full_text, "selamat pagi semuanya hari ini")


if __name__ == "__main__":
    unittest.main()
