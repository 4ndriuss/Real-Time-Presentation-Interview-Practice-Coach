"""Konfigurasi terpusat untuk aplikasi LatihBicara."""

from __future__ import annotations

import os
from pathlib import Path

# --- Paths ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
EXPORTS_DIR = PROJECT_ROOT / "exports"
EVAL_DIR = PROJECT_ROOT / "eval"

# --- Audio Streaming (FR-01) ---
SAMPLE_RATE = 16_000
CHANNELS = 1
DTYPE = "float32"
CHUNK_DURATION_MS = 100
CHUNK_SAMPLES = int(SAMPLE_RATE * CHUNK_DURATION_MS / 1000)  # 1600 samples

# --- Local ASR Engine (FR-02) ---
AVAILABLE_MODELS: tuple[str, ...] = ("base-id", "base", "small")
DEFAULT_MODEL_SIZE = "base-id"

MODEL_LABELS: dict[str, str] = {
    "base-id": "base-id (Indonesian Fine-Tuned, Cepat)",
    "base": "base (Multilingual Baseline)",
    "small": "small (Multilingual Akurasi Menengah)",
}

# Model GGML lokal untuk backend whisper.cpp (pywhispercpp)
GGML_MODELS: dict[str, dict[str, str]] = {
    "base-id": {
        "repo_id": "maleo-ai/whisper-base-id",
        "filename": "ggml-base-id-q8_0.bin",
    },
}

ASR_DEVICE = "cpu"
ASR_COMPUTE_TYPE = "int8"
ASR_LANGUAGE = "id"
ASR_BEAM_SIZE = 2
ASR_CPU_THREADS = max(1, min(8, os.cpu_count() or 4))

# Initial prompt Bahasa Indonesia + istilah teknis umum CS/IT (membantu model multilingual)
ASR_INITIAL_PROMPT = (
    "Selamat pagi, hari ini saya akan mempresentasikan proyek akhir mengenai "
    "aplikasi, arsitektur sistem, database, framework, latency, dan machine learning."
)

# --- Real-Time Streaming & Stabilization (FR-02, NFR-04) ---
INFERENCE_INTERVAL_SEC = 0.7      # Target siklus inferensi berkala
MIN_AUDIO_SEC = 0.4               # Durasi minimum audio di buffer sebelum inferensi
SILENCE_COMMIT_SEC = 0.8          # Jeda hening untuk mengunci teks partial -> final
MAX_BUFFER_SEC = 9.0              # Batas atas rolling buffer (PRD: 8–10 detik)
TRIM_KEEP_TAIL_SEC = 1.5          # Konteks ekor yang disisakan saat buffer di-trim
RMS_SPEECH_THRESHOLD = 0.016      # Dikalibrasi di atas noise floor mic lokal (~0.013)

# Frasa halusinasi umum Whisper saat ruangan hening / noise pelan
HALLUCINATION_PHRASES: tuple[str, ...] = (
    "terima kasih telah menonton",
    "terima kasih sudah menonton",
    "terima kasih banyak",
    "jangan lupa subscribe",
    "like dan subscribe",
    "sampai jumpa di video selanjutnya",
    "subtitles by",
    "amara.org",
    "mbc",
)

# --- Live Speaking Pace / WPM Zones (FR-03) ---
WPM_ROLLING_WINDOW_SEC = 20.0
WPM_SLOW_MAX = 110.0              # < 110 WPM  -> Terlalu Lambat
WPM_IDEAL_MAX = 150.0             # 110–150    -> Ideal; > 150 -> Terlalu Cepat

# --- Default Indonesian Filler Words (FR-04) ---
DEFAULT_FILLER_PHRASES: tuple[str, ...] = (
    "apa namanya",
    "ya kan",
    "jadi gini",
    "kayak gitu",
)

DEFAULT_FILLER_WORDS: tuple[str, ...] = (
    "kayak",
    "gitu",
    "sebenernya",
    "sebenarnya",
    "maksudnya",
    "terus",
    "jadi",
    "anu",
    "ehm",
    "emm",
    "eee",
    "kan",
)

# --- Practice Mode Prompts (FR-06) ---
PRESENTATION_PROMPTS: tuple[str, ...] = (
    "Jelaskan latar belakang masalah dan tujuan proyek akhir Anda dalam 2 menit.",
    "Presentasikan arsitektur sistem serta alasan pemilihan teknologi pada proyek Anda.",
    "Paparkan hasil eksperimen utama, kelemahan sistem, dan rencana perbaikannya.",
)

INTERVIEW_PROMPTS: tuple[str, ...] = (
    "Ceritakan tentang diri Anda dan latar belakang pendidikan Anda.",
    "Jelaskan proyek tersulit yang pernah Anda kerjakan dan peran Anda di dalamnya.",
    "Apa kelebihan dan kekurangan utama Anda saat bekerja dalam tim?",
    "Mengapa Anda tertarik melamar posisi ini dan apa kontribusi yang dapat Anda berikan?",
    "Ceritakan pengalaman ketika Anda menghadapi bug atau tenggat waktu yang ketat.",
)
