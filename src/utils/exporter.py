"""Utilitas ekspor hasil sesi latihan ke format `.txt` dan `.json` (FR-07)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import platform

from src.analytics.fillers import FillerReport
from src.analytics.metrics import MetricsSnapshot, build_coaching_feedback, classify_pace
from src.config import EXPORTS_DIR


@dataclass(frozen=True)
class SessionExportData:
    """Kumpulan data lengkap satu sesi latihan untuk diekspor ke `.txt` atau `.json`."""

    timestamp_iso: str
    practice_mode: str
    prompt_text: str
    model_size: str
    backend_name: str
    cpu_threads: int
    transcript: str
    metrics: MetricsSnapshot
    fillers: FillerReport
    filler_terms_used: list[str]
    inference_logs: list[dict[str, object]]


def format_duration_mmss(seconds: float) -> str:
    """Memformat durasi detik menjadi `MM:SS`."""
    total = max(0, int(round(seconds)))
    minutes, secs = divmod(total, 60)
    return f"{minutes:02d}:{secs:02d}"


def default_export_path(extension: str, timestamp: datetime | None = None) -> Path:
    """Menghasilkan path default di folder `exports/` (otomatis dibuat jika belum ada)."""
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = (timestamp or datetime.now()).strftime("%Y%m%d_%H%M%S")
    ext = extension.lstrip(".")
    return EXPORTS_DIR / f"latihbicara_sesi_{ts}.{ext}"


def render_txt_report(data: SessionExportData) -> str:
    """Menyusun laporan teks `.txt` yang rapi dan mudah dibaca untuk refleksi latihan."""
    session_zone = classify_pace(
        data.metrics.session_wpm,
        total_words=data.metrics.total_words,
        elapsed_sec=data.metrics.elapsed_sec,
    )
    coaching = build_coaching_feedback(
        data.metrics,
        data.fillers.total_count,
        data.fillers.percentage,
        data.fillers.top_fillers,
    )

    lines = [
        "=" * 72,
        "LATIHBICARA — LAPORAN SESI LATIHAN BICARA REAL-TIME",
        "=" * 72,
        f"Waktu Sesi       : {data.timestamp_iso}",
        f"Mode Latihan     : {data.practice_mode}",
        f"Prompt           : {data.prompt_text or '-'}",
        f"Model ASR Lokal  : {data.model_size} [{data.backend_name}, {data.cpu_threads} threads]",
        f"Perangkat        : {platform.system()} {platform.release()} ({os.cpu_count()} logical CPUs)",
        "",
        "-" * 72,
        "RINGKASAN ANALITIK BICARA",
        "-" * 72,
        f"Total Kata             : {data.metrics.total_words} kata",
        f"Durasi Sesi            : {format_duration_mmss(data.metrics.elapsed_sec)} ({data.metrics.elapsed_sec:.1f} dtk)",
        f"Durasi Bicara Efektif  : {format_duration_mmss(data.metrics.speech_active_sec)} ({data.metrics.speech_active_sec:.1f} dtk)",
        f"Kecepatan Rata-rata    : {data.metrics.session_wpm:.1f} WPM [{session_zone.label}]",
        f"Kecepatan Bicara Aktif : {data.metrics.effective_wpm:.1f} WPM",
        f"Total Filler Words     : {data.fillers.total_count} kali ({data.fillers.percentage:.1f}% dari total kata)",
    ]

    if data.fillers.counts:
        lines.append("Rincian Filler Words   :")
        for term, count in data.fillers.counts.items():
            lines.append(f"  - {term:<20} : {count}x")
    else:
        lines.append("Rincian Filler Words   : Tidak ada yang terdeteksi")

    lines.extend(
        [
            "",
            "Saran Latihan:",
            f"  {coaching}",
            "",
            "-" * 72,
            "TELEMETRI SISTEM REAL-TIME (100% LOCAL INFERENCE)",
            "-" * 72,
            f"Total Siklus Inferensi : {data.metrics.total_inferences}",
            f"Avg Inference Latency  : {data.metrics.avg_inference_latency_sec * 1000:.0f} ms ({data.metrics.avg_inference_latency_sec:.3f} dtk)",
            f"P95 Inference Latency  : {data.metrics.p95_inference_latency_sec * 1000:.0f} ms ({data.metrics.p95_inference_latency_sec:.3f} dtk)",
            f"Avg End-to-End Latency : {data.metrics.avg_e2e_latency_sec * 1000:.0f} ms ({data.metrics.avg_e2e_latency_sec:.3f} dtk)",
            f"Avg Real-Time Factor   : {data.metrics.avg_rtf:.3f}x",
            "",
            "-" * 72,
            "TRANSKRIP LENGKAP",
            "-" * 72,
            data.transcript.strip() or "(Transkrip kosong)",
            "",
        ]
    )
    return "\n".join(lines)


def build_json_payload(data: SessionExportData) -> dict[str, object]:
    """Menyusun struktur JSON terstandar untuk arsip & bukti empiris Technical Report."""
    session_zone = classify_pace(
        data.metrics.session_wpm,
        total_words=data.metrics.total_words,
        elapsed_sec=data.metrics.elapsed_sec,
    )
    coaching = build_coaching_feedback(
        data.metrics,
        data.fillers.total_count,
        data.fillers.percentage,
        data.fillers.top_fillers,
    )

    return {
        "metadata": {
            "app": "LatihBicara",
            "course": "COMP6822001 — Speech Recognition",
            "timestamp": data.timestamp_iso,
            "practice_mode": data.practice_mode,
            "prompt": data.prompt_text,
            "model_size": data.model_size,
            "backend": data.backend_name,
            "cpu_threads": data.cpu_threads,
            "hardware": {
                "os": f"{platform.system()} {platform.release()}",
                "machine": platform.machine(),
                "processor": platform.processor(),
                "logical_cpus": os.cpu_count(),
            },
        },
        "transcript": {
            "text": data.transcript.strip(),
            "word_count": data.metrics.total_words,
        },
        "speaking_pace": {
            "session_wpm": round(data.metrics.session_wpm, 2),
            "effective_wpm": round(data.metrics.effective_wpm, 2),
            "rolling_wpm_last": round(data.metrics.rolling_wpm, 2),
            "zone": session_zone.label,
            "elapsed_sec": round(data.metrics.elapsed_sec, 2),
            "speech_active_sec": round(data.metrics.speech_active_sec, 2),
            "coaching_feedback": coaching,
        },
        "fillers": {
            "total_count": data.fillers.total_count,
            "percentage": round(data.fillers.percentage, 2),
            "top_fillers": [
                {"term": term, "count": count} for term, count in data.fillers.top_fillers
            ],
            "breakdown": data.fillers.counts,
            "configured_terms": data.filler_terms_used,
        },
        "telemetry": {
            "total_inferences": data.metrics.total_inferences,
            "avg_inference_latency_sec": round(data.metrics.avg_inference_latency_sec, 4),
            "p95_inference_latency_sec": round(data.metrics.p95_inference_latency_sec, 4),
            "avg_e2e_latency_sec": round(data.metrics.avg_e2e_latency_sec, 4),
            "avg_rtf": round(data.metrics.avg_rtf, 4),
            "logs": data.inference_logs,
        },
    }


def export_session_txt(data: SessionExportData, output_path: Path | None = None) -> Path:
    """Menyimpan laporan sesi ke file `.txt` (UTF-8) dan mengembalikan path file."""
    target = output_path or default_export_path("txt")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render_txt_report(data), encoding="utf-8")
    return target


def export_session_json(data: SessionExportData, output_path: Path | None = None) -> Path:
    """Menyimpan data sesi & log latensi ke file `.json` (UTF-8) dan mengembalikan path file."""
    target = output_path or default_export_path("json")
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = build_json_payload(data)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return target
