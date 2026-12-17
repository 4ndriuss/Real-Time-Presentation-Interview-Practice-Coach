"""Integration test untuk Web App LatihBicara (FastAPI REST, WebSocket PCM streaming, Export & Feedback)."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from fastapi.testclient import TestClient
import numpy as np

from src.asr.engine import TranscriptionResult, WordToken
from src.config import CHUNK_SAMPLES, SAMPLE_RATE
from src.web.server import create_app


class _FakeWebASREngine:
    """Engine ASR tiruan deterministik untuk menguji pipeline WebSocket tanpa bobot berat."""

    backend_name = "mock-local-cpu"

    def load(self) -> float:
        return 0.01

    def unload(self) -> None:
        pass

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
        text = "selamat pagi jadi kayak gitu sistem lokal"
        tokens = text.split()
        step = max(0.05, dur / len(tokens))
        words = [WordToken(tok, i * step, (i + 1) * step, 1.0) for i, tok in enumerate(tokens)]
        return TranscriptionResult(
            text=text,
            words=words,
            inference_time_sec=0.05,
            audio_duration_sec=dur,
            rtf=0.05 / max(dur, 1e-6),
            language="id",
        )


class TestLatihBicaraWebApp(unittest.TestCase):
    def test_static_pages_and_config_endpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            app = create_app(
                preload_model=False,
                engine_factory=lambda _m: _FakeWebASREngine(),
                feedback_csv_path=tmp / "ut.csv",
                feedback_summary_path=tmp / "summary.md",
            )
            with TestClient(app) as client:
                r_home = client.get("/")
                self.assertEqual(r_home.status_code, 200)
                self.assertIn("LatihBicara", r_home.text)

                r_worklet = client.get("/static/pcm-worklet.js")
                self.assertEqual(r_worklet.status_code, 200)
                self.assertIn("pcm-16k-processor", r_worklet.text)

                r_cfg = client.get("/api/config")
                self.assertEqual(r_cfg.status_code, 200)
                cfg = r_cfg.json()
                self.assertEqual(cfg["default_model"], "base-id")
                self.assertEqual(cfg["feedback_count"], 0)
                self.assertIn("Presentasi", cfg["prompts"])
                self.assertIn("Wawancara", cfg["prompts"])

    def test_websocket_streaming_and_session_exports(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            app = create_app(
                preload_model=False,
                engine_factory=lambda _m: _FakeWebASREngine(),
                feedback_csv_path=tmp / "ut.csv",
                feedback_summary_path=tmp / "summary.md",
            )
            with TestClient(app) as client:
                with client.websocket_connect("/ws/stream") as ws:
                    ws.send_json(
                        {
                            "type": "start",
                            "model_size": "base-id",
                            "practice_mode": "Presentasi",
                            "prompt_text": "Jelaskan arsitektur sistem.",
                            "rms_threshold": 0.01,
                        }
                    )

                    # Tunggu event ready
                    session_id = None
                    for _ in range(5):
                        msg = ws.receive_json()
                        if msg.get("type") == "ready":
                            session_id = msg["session_id"]
                            break
                    self.assertIsNotNone(session_id)

                    # Kirim 12 chunk bicara aktif (1.2 dtk) sebagai binary Float32 PCM
                    speech_chunk = np.full(CHUNK_SAMPLES, 0.08, dtype="<f4").tobytes()
                    for _ in range(12):
                        ws.send_bytes(speech_chunk)

                    # Hentikan sesi dan baca hingga summary diterima
                    ws.send_json({"type": "stop"})
                    summary_msg = None
                    for _ in range(25):
                        msg = ws.receive_json()
                        if msg.get("type") == "summary":
                            summary_msg = msg
                            break

                    self.assertIsNotNone(summary_msg)
                    assert summary_msg is not None
                    self.assertIn("selamat pagi", summary_msg["transcript"])
                    # Deteksi filler "jadi" & frasa "kayak gitu" (bukan duplikat)
                    self.assertEqual(summary_msg["fillers"]["counts"].get("jadi"), 1)
                    self.assertEqual(summary_msg["fillers"]["counts"].get("kayak gitu"), 1)

                # Verifikasi unduhan ekspor .txt dan .json dari server
                r_txt = client.get(f"/api/sessions/{session_id}/export.txt")
                self.assertEqual(r_txt.status_code, 200)
                self.assertIn("LATIHBICARA", r_txt.text)

                r_json = client.get(f"/api/sessions/{session_id}/export.json")
                self.assertEqual(r_json.status_code, 200)
                payload = r_json.json()
                self.assertEqual(payload["metadata"]["model_size"], "base-id")
                self.assertGreater(payload["transcript"]["word_count"], 0)

    def test_integrated_feedback_submission_writes_csv_and_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            csv_path = tmp / "user_testing_results.csv"
            md_path = tmp / "user_testing_summary.md"

            app = create_app(
                preload_model=False,
                engine_factory=lambda _m: _FakeWebASREngine(),
                feedback_csv_path=csv_path,
                feedback_summary_path=md_path,
            )
            with TestClient(app) as client:
                r = client.post(
                    "/api/feedback",
                    json={
                        "major": "Computer Science",
                        "semester": "5",
                        "environment": "Ruangan Tenang",
                        "ease_of_use": 5,
                        "responsiveness": 4,
                        "transcription_quality": 4,
                        "usefulness": 5,
                        "overall_satisfaction": 5,
                        "useful_features": "Indikator WPM dan sorotan filler words langsung",
                        "recognition_problems": "Istilah bahasa Inggris kadang meleset",
                        "latency_problems": "Cukup responsif",
                        "usability_issues": "-",
                        "missing_features_and_suggestions": "Riwayat sesi sebelumnya",
                    },
                )
                self.assertEqual(r.status_code, 200)
                data = r.json()
                self.assertEqual(data["user_id"], "U1")
                self.assertEqual(data["total_responses"], 1)
                self.assertTrue(csv_path.exists())
                self.assertTrue(md_path.exists())
                self.assertIn("| U1 | 5/5 | 4/5 | 4/5 | 5/5 | 5/5 |", md_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
