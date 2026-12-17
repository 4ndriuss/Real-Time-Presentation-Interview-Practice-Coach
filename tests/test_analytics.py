"""Unit test untuk modul analitik (filler words, WPM/telemetri) dan exporter (.txt/.json)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from src.analytics.fillers import IndonesianFillerDetector
from src.analytics.metrics import (
    PACE_FAST,
    PACE_IDEAL,
    PACE_INSUFFICIENT,
    PACE_SLOW,
    SessionMetricsTracker,
    classify_pace,
)
from src.asr.engine import WordToken
from src.asr.streaming import StreamingUpdate
from src.utils.exporter import SessionExportData, export_session_json, export_session_txt


class TestIndonesianFillerDetector(unittest.TestCase):
    def test_word_boundary_prevents_false_substring_matches(self) -> None:
        detector = IndonesianFillerDetector()
        text = "Saya bukan sedang menjadi pembicara yang melakukan penelitian."
        report = detector.analyze(text)
        # "bukan" tidak boleh cocok "kan", "menjadi" tidak boleh cocok "jadi"
        self.assertEqual(report.total_count, 0)
        self.assertEqual(report.counts, {})

    def test_multiword_phrase_takes_priority_without_double_counting(self) -> None:
        detector = IndonesianFillerDetector()
        text = "Masalahnya itu kayak gitu, apa namanya, ya kan, kayak sulit."
        report = detector.analyze(text)

        self.assertEqual(report.counts.get("kayak gitu"), 1)
        self.assertEqual(report.counts.get("apa namanya"), 1)
        self.assertEqual(report.counts.get("ya kan"), 1)
        self.assertEqual(report.counts.get("kayak"), 1)
        self.assertNotIn("gitu", report.counts)
        self.assertNotIn("kan", report.counts)
        self.assertEqual(report.total_count, 4)

        # Pastikan posisi span sesuai potongan teks asli untuk UI highlighting
        for m in report.matches:
            self.assertEqual(text[m.start : m.end].lower(), m.matched_text.lower())

    def test_custom_filler_terms_update(self) -> None:
        detector = IndonesianFillerDetector(["oke", "nah kan"])
        report = detector.analyze("Oke, nah kan hasilnya muncul oke.")
        self.assertEqual(report.total_count, 3)
        self.assertEqual(report.counts["oke"], 2)
        self.assertEqual(report.counts["nah kan"], 1)


class TestSessionMetricsAndExport(unittest.TestCase):
    def test_pace_classification_zones(self) -> None:
        self.assertEqual(classify_pace(130.0, total_words=2, elapsed_sec=1.0), PACE_INSUFFICIENT)
        self.assertEqual(classify_pace(95.0, total_words=20, elapsed_sec=12.0), PACE_SLOW)
        self.assertEqual(classify_pace(132.0, total_words=25, elapsed_sec=12.0), PACE_IDEAL)
        self.assertEqual(classify_pace(168.0, total_words=35, elapsed_sec=12.0), PACE_FAST)

    def test_tracker_rolling_wpm_and_telemetry_export(self) -> None:
        tracker = SessionMetricsTracker(rolling_window_sec=20.0)
        # 26 kata dalam 12 detik -> ~130 WPM (Ideal)
        words = [
            WordToken(f"kata{i}", i * 0.45, (i + 1) * 0.45)
            for i in range(26)
        ]
        upd = StreamingUpdate(
            final_text=" ".join(w.text for w in words),
            newly_final_text="",
            partial_text="",
            full_text=" ".join(w.text for w in words),
            committed_words=words,
            partial_words=[],
            inference_latency_sec=0.72,
            e2e_latency_sec=0.81,
            rtf=0.24,
            audio_duration_sec=3.0,
            session_audio_sec=12.0,
            speech_active_sec=10.5,
            buffer_duration_sec=0.0,
            event_type="silence_commit",
        )
        snap = tracker.record_update(upd)

        self.assertEqual(snap.total_words, 26)
        self.assertAlmostEqual(snap.rolling_wpm, 130.0, delta=1.0)
        self.assertEqual(snap.pace_zone, PACE_IDEAL)
        self.assertAlmostEqual(snap.avg_inference_latency_sec, 0.72, places=3)
        self.assertAlmostEqual(snap.avg_rtf, 0.24, places=3)

        # Uji ekspor TXT dan JSON ke direktori sementara
        detector = IndonesianFillerDetector()
        fillers = detector.analyze("Jadi kayaknya sistem ini kayak cepat banget.")
        export_data = SessionExportData(
            timestamp_iso="2026-12-14T10:30:00",
            practice_mode="Presentasi",
            prompt_text="Jelaskan arsitektur proyek Anda.",
            model_size="base-id",
            backend_name="whisper.cpp (GGML q8_0)",
            cpu_threads=8,
            transcript="Jadi kayaknya sistem ini kayak cepat banget.",
            metrics=snap,
            fillers=fillers,
            filler_terms_used=detector.terms,
            inference_logs=tracker.inference_logs,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            txt_path = export_session_txt(export_data, Path(tmpdir) / "sesi.txt")
            json_path = export_session_json(export_data, Path(tmpdir) / "sesi.json")

            txt_content = txt_path.read_text(encoding="utf-8")
            self.assertIn("LATIHBICARA", txt_content)
            self.assertIn("base-id", txt_content)
            self.assertIn("130.0 WPM", txt_content)

            payload = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["metadata"]["model_size"], "base-id")
            self.assertEqual(payload["transcript"]["word_count"], 26)
            self.assertEqual(len(payload["telemetry"]["logs"]), 1)


if __name__ == "__main__":
    unittest.main()
