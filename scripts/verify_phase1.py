"""Utilitas verifikasi Fase 1: cek mikrofon, benchmark CPU (`base` vs `small`), & demo CLI live.

Penggunaan:
    python scripts/verify_phase1.py --check-mic
    python scripts/verify_phase1.py --benchmark
    python scripts/verify_phase1.py --live --model base --seconds 20
"""

from __future__ import annotations

import argparse
from pathlib import Path
import queue
import sys
import time

import numpy as np

# Pastikan root proyek berada di sys.path saat dijalankan langsung
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.asr.engine import LocalASREngine
from src.asr.streaming import ASRWorker, StreamingASRProcessor, StreamingUpdate
from src.audio.stream import AudioStreamer, list_input_devices
from src.config import AVAILABLE_MODELS, ASR_CPU_THREADS, DEFAULT_MODEL_SIZE, SAMPLE_RATE


def check_microphones(probe_seconds: float = 2.0) -> None:
    """Menampilkan daftar mikrofon dan menguji stream 16 kHz / fallback resampling."""
    print("=== Daftar Perangkat Mikrofon Input ===")
    devices = list_input_devices()
    if not devices:
        print("Tidak ada perangkat mikrofon input terdeteksi.")
        return
    for dev in devices:
        print(f"  [{dev.index:>2}] {dev.label} (channels={dev.max_input_channels})")

    print(f"\nMenguji tangkapan audio mikrofon default selama {probe_seconds:.1f} detik...")
    peak_rms = 0.0
    chunk_count = 0
    with AudioStreamer() as streamer:
        print(
            f"  Capture rate : {streamer.capture_sample_rate} Hz "
            f"-> Target rate: {streamer.target_sample_rate} Hz"
        )
        t_end = time.perf_counter() + probe_seconds
        while time.perf_counter() < t_end:
            try:
                chunk = streamer.audio_queue.get(timeout=0.2)
                chunk_count += 1
                peak_rms = max(peak_rms, chunk.rms)
            except queue.Empty:
                continue

    print(f"  Chunk diterima : {chunk_count} (~{chunk_count * 0.1:.1f} dtk)")
    print(f"  Peak RMS level : {peak_rms:.5f}")
    if chunk_count == 0:
        print("  PERINGATAN: Tidak ada chunk audio diterima. Cek izin mikrofon Windows.")
    else:
        print("  STATUS: Audio streaming berjalan normal.")


def benchmark_models(
    models: tuple[str, ...],
    audio_path: str | None = None,
    offline: bool = False,
) -> None:
    """Mengunduh (jika belum ter-cache) dan mengukur kecepatan inferensi CPU int8."""
    print(f"=== Benchmark CPU Local ASR (threads={ASR_CPU_THREADS}) ===")

    if audio_path:
        from scipy.io import wavfile

        sr, data = wavfile.read(audio_path)
        if data.ndim > 1:
            data = data.mean(axis=1)
        if np.issubdtype(data.dtype, np.integer):
            max_val = float(np.iinfo(data.dtype).max)
            audio_full = data.astype(np.float32) / max_val
        else:
            audio_full = data.astype(np.float32)
        if sr != SAMPLE_RATE:
            from src.audio.stream import resample_to_target

            audio_full = resample_to_target(audio_full, sr, SAMPLE_RATE)
        print(f"Menggunakan file uji: {audio_path} ({len(audio_full)/SAMPLE_RATE:.2f} dtk)")
        test_clips = [(f"file ({len(audio_full)/SAMPLE_RATE:.1f}s)", audio_full)]
    else:
        # Sinyal uji deterministik 3s & 6s (uji beban encoder+decoder CPU dengan vad_filter=False
        # agar workload Whisper penuh terukur secara konsisten tanpa tergantung mikrofon)
        rng = np.random.default_rng(42)
        t3 = np.linspace(0.0, 3.0, 3 * SAMPLE_RATE, endpoint=False, dtype=np.float32)
        clip_3s = (0.08 * np.sin(2 * np.pi * 220 * t3) + 0.02 * rng.standard_normal(t3.size)).astype(np.float32)
        t6 = np.linspace(0.0, 6.0, 6 * SAMPLE_RATE, endpoint=False, dtype=np.float32)
        clip_6s = (0.08 * np.sin(2 * np.pi * 220 * t6) + 0.02 * rng.standard_normal(t6.size)).astype(np.float32)
        test_clips = [("window 3.0s", clip_3s), ("window 6.0s", clip_6s)]
        print("Menggunakan sinyal uji sintetis 3s & 6s (vad_filter=False untuk stress-test CPU penuh).")

    print()
    print(f"{'Model':<10} | {'Backend':<28} | {'Load (s)':>8} | {'Clip':<12} | {'Infer (s)':>9} | {'RTF':>6} | {'Status'}")
    print("-" * 98)

    for model_name in models:
        engine = LocalASREngine(model_size=model_name, local_files_only=offline)
        load_sec = engine.load()

        # Warmup 1 detik
        engine.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32), vad_filter=False)

        for label, clip in test_clips:
            res = engine.transcribe(clip, vad_filter=bool(audio_path), word_timestamps=True)
            status = "REAL-TIME OK" if res.rtf < 1.0 else "LAMBAT (RTF>=1)"
            print(
                f"{model_name:<10} | {engine.backend_name:<28} | {load_sec:>8.2f} | {label:<12} | "
                f"{res.inference_time_sec:>9.3f} | {res.rtf:>5.2f}x | {status}"
            )
            if audio_path and res.text:
                print(f"         Transkrip: {res.text}")

        engine.unload()


def run_live_cli(model_size: str, duration_sec: float, device_index: int | None) -> None:
    """Demo transkripsi real-time langsung di terminal menggunakan mikrofon."""
    engine = LocalASREngine(model_size=model_size)
    print(f"Memuat model lokal {model_size} [{engine.backend_name}, {engine.cpu_threads} threads]...")
    load_time = engine.load()
    print(f"Model siap dalam {load_time:.2f} detik. Mulai berbicara dalam Bahasa Indonesia!")
    print(f"Sesi berjalan selama {duration_sec:.0f} detik (tekan Ctrl+C untuk berhenti lebih awal).\n")

    processor = StreamingASRProcessor(engine=engine)
    ui_queue: queue.Queue[StreamingUpdate] = queue.Queue()

    streamer = AudioStreamer(device_index=device_index)
    worker = ASRWorker(processor=processor, audio_queue=streamer.audio_queue, output_queue=ui_queue)

    streamer.start()
    worker.start()

    start_wall = time.perf_counter()
    try:
        while time.perf_counter() - start_wall < duration_sec:
            try:
                upd = ui_queue.get(timeout=0.1)
                print(
                    f"[{upd.event_type:<14}] "
                    f"infer={upd.inference_latency_sec:.2f}s | "
                    f"e2e={upd.e2e_latency_sec:.2f}s | "
                    f"RTF={upd.rtf:.2f}x | buf={upd.buffer_duration_sec:.1f}s"
                )
                if upd.final_text:
                    print(f"  FINAL  : {upd.final_text}")
                if upd.partial_text:
                    print(f"  PARTIAL: {upd.partial_text}")
                print()
            except queue.Empty:
                continue
    except KeyboardInterrupt:
        print("\nDihentikan oleh pengguna...")
    finally:
        streamer.stop()
        worker.stop()
        worker.join(timeout=5.0)
        while not ui_queue.empty():
            upd = ui_queue.get_nowait()
            print(f"[FINAL FLUSH] {upd.final_text}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verifikasi Fase 1 LatihBicara")
    parser.add_argument("--check-mic", action="store_true", help="Cek perangkat mikrofon & stream audio")
    parser.add_argument("--benchmark", action="store_true", help="Benchmark kecepatan model base & small di CPU")
    parser.add_argument("--offline", action="store_true", help="Paksa local_files_only=True (uji mode offline NFR-01)")
    parser.add_argument("--audio", type=str, default=None, help="Opsional: file .wav untuk benchmark nyata")
    parser.add_argument("--live", action="store_true", help="Uji transkripsi real-time via mikrofon di terminal")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_SIZE, choices=list(AVAILABLE_MODELS), help="Model untuk --live")
    parser.add_argument("--seconds", type=float, default=20.0, help="Durasi uji --live (detik)")
    parser.add_argument("--device", type=int, default=None, help="Indeks perangkat mikrofon untuk --live")
    args = parser.parse_args()

    if not (args.check_mic or args.benchmark or args.live):
        parser.print_help()
        return

    if args.check_mic:
        check_microphones()
    if args.benchmark:
        benchmark_models(AVAILABLE_MODELS, audio_path=args.audio, offline=args.offline)
    if args.live:
        run_live_cli(args.model, args.seconds, args.device)


if __name__ == "__main__":
    main()
