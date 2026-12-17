"""Unit test untuk toolkit evaluasi teknis LO-2 (`eval/evaluate_asr.py` & `eval/record_dataset.py`)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from eval.evaluate_asr import (
    compute_text_metrics,
    load_wav_16k_mono,
    normalize_eval_text,
    run_evaluation,
)
from eval.record_dataset import save_wav_16k_int16
from scripts.analyze_user_testing import generate_summary
from src.asr.engine import TranscriptionResult, WordToken
from src.config import SAMPLE_RATE


class _DeterministicEvalEngine:
    """Engine ASR tiruan deterministik untuk memverifikasi alur streaming evaluator."""

    backend_name = "mock-local-engine"

    def __init__(self, output_text: str) -> None:
        self._output_text = output_text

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
        tokens = self._output_text.split()
        step = max(0.05, dur / max(1, len(tokens)))
        words = [
            WordToken(tok, i * step, (i + 1) * step, 1.0) for i, tok in enumerate(tokens)
        ]
        return TranscriptionResult(
            text=self._output_text,
            words=words,
            inference_time_sec=0.12,
            audio_duration_sec=dur,
            rtf=0.12 / max(dur, 1e-6),
            language="id",
        )


class TestEvaluationToolkit(unittest.TestCase):
    def test_normalization_and_section14_error_types(self) -> None:
        self.assertEqual(
            normalize_eval_text("Selamat Pagi, Semuanya!"),
            "selamat pagi semuanya",
        )

        # Sesuai contoh tabel Section 14 dokumen Word COMP6822001
        _, _, wer, _, n_ref, hits, subs, dels, ins, errs = compute_text_metrics(
            "artificial intelligence natural language processing",
            "artificial intelligent natural processing",
        )
        self.assertEqual(n_ref, 5)
        self.assertEqual(hits, 3)
        self.assertEqual(subs, 1)
        self.assertEqual(dels, 1)
        self.assertEqual(ins, 0)
        self.assertAlmostEqual(wer, 0.4, places=4)

        err_map = {(r, h): t for r, h, t in errs}
        self.assertEqual(err_map[("intelligence", "intelligent")], "Substitution")
        self.assertEqual(err_map[("language", "∅")], "Deletion")

    def test_empty_hypothesis_handled_cleanly(self) -> None:
        _, _, wer, cer, n_ref, hits, subs, dels, ins, errs = compute_text_metrics(
            "selamat pagi dunia",
            "",
        )
        self.assertEqual(n_ref, 3)
        self.assertEqual((hits, subs, dels, ins), (0, 0, 3, 0))
        self.assertEqual(wer, 1.0)
        self.assertEqual(cer, 1.0)
        self.assertEqual(len(errs), 3)

    def test_end_to_end_streaming_evaluation_generates_csv_json_md(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            wav1 = tmp / "sample_1.wav"
            wav2 = tmp / "sample_2.wav"

            # Buat 2 file audio 16 kHz (1.5 detik nada aktif + 0.9 detik hening)
            t = np.linspace(0.0, 1.5, int(1.5 * SAMPLE_RATE), endpoint=False, dtype=np.float32)
            active = (0.15 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
            silence = np.zeros(int(0.9 * SAMPLE_RATE), dtype=np.float32)
            clip = np.concatenate([active, silence])

            save_wav_16k_int16(clip, wav1)
            save_wav_16k_int16(clip, wav2)

            reloaded = load_wav_16k_mono(wav1)
            self.assertEqual(reloaded.dtype, np.float32)
            self.assertAlmostEqual(len(reloaded) / SAMPLE_RATE, 2.4, places=2)

            manifest = tmp / "manifest.csv"
            with manifest.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(
                    f, fieldnames=["sample_id", "audio_path", "condition", "reference"]
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "sample_id": "base_01",
                        "audio_path": str(wav1),
                        "condition": "Baseline",
                        "reference": "selamat pagi semuanya",
                    }
                )
                writer.writerow(
                    {
                        "sample_id": "e3_01",
                        "audio_path": str(wav2),
                        "condition": "E3_CodeSwitching",
                        "reference": "selamat pagi latency",
                    }
                )

            out_dir = tmp / "out"
            csv_path, json_path, md_path = run_evaluation(
                manifest_path=manifest,
                models=["base-id"],
                eval_mode="streaming",
                output_dir=out_dir,
                engine_factory=lambda _m: _DeterministicEvalEngine("selamat pagi semuanya"),
            )

            self.assertTrue(csv_path.exists())
            self.assertTrue(json_path.exists())
            self.assertTrue(md_path.exists())

            summary = json.loads(json_path.read_text(encoding="utf-8"))
            overall = summary["overall_by_model"]["base-id"]
            # Total 6 kata: 5 benar + 1 substitusi ("latency" -> "semuanya") => WER = 1/6 = 16.67%
            self.assertEqual(overall["ref_words"], 6)
            self.assertEqual(overall["substitutions"], 1)
            self.assertAlmostEqual(overall["wer"], 1 / 6, places=3)

            md_text = md_path.read_text(encoding="utf-8")
            self.assertIn("Tabel Error Analysis", md_text)
            self.assertIn("Substitution", md_text)

    def test_user_testing_summary_generator(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            csv_in = tmp / "ut.csv"
            md_out = tmp / "summary.md"
            fieldnames = [
                "user_id",
                "major",
                "semester",
                "environment",
                "ease_of_use",
                "responsiveness",
                "transcription_quality",
                "usefulness",
                "overall_satisfaction",
                "useful_features",
                "recognition_problems",
                "latency_problems",
                "usability_issues",
                "missing_features_and_suggestions",
            ]
            with csv_in.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for i in range(1, 6):
                    writer.writerow(
                        {
                            "user_id": f"U{i}",
                            "major": "Computer Science",
                            "semester": "5",
                            "environment": "Tenang",
                            "ease_of_use": "5",
                            "responsiveness": "4",
                            "transcription_quality": "4",
                            "usefulness": "5",
                            "overall_satisfaction": "4",
                            "useful_features": "Indikator WPM dan sorotan filler",
                            "recognition_problems": "Istilah bahasa Inggris kadang meleset",
                            "latency_problems": "Tidak terasa mengganggu",
                            "usability_issues": "Tidak ada",
                            "missing_features_and_suggestions": "Tambah riwayat grafik WPM",
                        }
                    )

            count, out_path = generate_summary(csv_in, md_out)
            self.assertEqual(count, 5)
            content = out_path.read_text(encoding="utf-8")
            self.assertIn("5.00/5", content)
            self.assertIn("4.00/5", content)
            self.assertIn("memenuhi syarat minimal ≥5 partisipan", content)


if __name__ == "__main__":
    unittest.main()
