"""Modul penangkapan aliran audio mikrofon secara kontinu (FR-01).

Menangkap audio 16 kHz mono float32 dalam potongan 100 ms secara non-blocking
menggunakan `sounddevice.InputStream`, dengan fallback resampling otomatis jika
perangkat mikrofon Windows tidak mendukung 16 kHz secara native.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import queue
import time
from typing import Callable

import numpy as np
from scipy.signal import resample_poly
import sounddevice as sd

from src.config import CHANNELS, CHUNK_DURATION_MS, DTYPE, SAMPLE_RATE


@dataclass(frozen=True)
class AudioDeviceInfo:
    """Informasi ringkas perangkat mikrofon input yang tersedia."""

    index: int
    name: str
    default_samplerate: int
    max_input_channels: int
    is_default: bool = False

    @property
    def label(self) -> str:
        prefix = "[Default] " if self.is_default else ""
        return f"{prefix}{self.name} ({self.default_samplerate} Hz)"


@dataclass(frozen=True)
class AudioChunk:
    """Satu potongan audio streaming (16 kHz mono float32)."""

    samples: np.ndarray
    rms: float
    wall_time: float
    duration_sec: float


def compute_rms(samples: np.ndarray) -> float:
    """Menghitung Root Mean Square (RMS) energi amplitudo audio."""
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))


def resample_to_target(
    samples: np.ndarray,
    source_rate: int,
    target_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Resampling sinyal mono float32 dari `source_rate` ke `target_rate`."""
    if source_rate == target_rate or samples.size == 0:
        return samples.astype(np.float32, copy=False)
    divisor = math.gcd(int(source_rate), int(target_rate))
    up = int(target_rate) // divisor
    down = int(source_rate) // divisor
    resampled = resample_poly(samples, up=up, down=down)
    return resampled.astype(np.float32, copy=False)


def list_input_devices() -> list[AudioDeviceInfo]:
    """Mengembalikan daftar perangkat input (mikrofon) yang aktif di sistem."""
    devices = sd.query_devices()
    try:
        default_input = int(sd.default.device[0])
    except Exception:
        default_input = -1
    result: list[AudioDeviceInfo] = []
    for idx, dev in enumerate(devices):
        max_in = int(dev.get("max_input_channels", 0))
        if max_in <= 0:
            continue
        result.append(
            AudioDeviceInfo(
                index=idx,
                name=str(dev.get("name", f"Device {idx}")),
                default_samplerate=int(round(float(dev.get("default_samplerate", SAMPLE_RATE)))),
                max_input_channels=max_in,
                is_default=(idx == default_input),
            )
        )
    return result


class AudioStreamer:
    """Penangkap aliran mikrofon kontinu dengan fallback sample rate otomatis."""

    def __init__(
        self,
        device_index: int | None = None,
        target_sample_rate: int = SAMPLE_RATE,
        chunk_duration_ms: int = CHUNK_DURATION_MS,
        max_queue_chunks: int = 120,
        on_level: Callable[[float], None] | None = None,
    ) -> None:
        self.device_index = device_index
        self.target_sample_rate = target_sample_rate
        self.chunk_duration_ms = chunk_duration_ms
        self.on_level = on_level

        self.audio_queue: queue.Queue[AudioChunk] = queue.Queue(maxsize=max_queue_chunks)
        self._stream: sd.InputStream | None = None
        self._capture_sample_rate: int = target_sample_rate
        self._latest_rms: float = 0.0
        self._dropped_chunks: int = 0
        self._running: bool = False

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def capture_sample_rate(self) -> int:
        return self._capture_sample_rate

    @property
    def latest_rms(self) -> float:
        return self._latest_rms

    @property
    def dropped_chunks(self) -> int:
        return self._dropped_chunks

    def _resolve_capture_rate(self) -> int:
        """Cek apakah 16 kHz didukung native; jika tidak, pakai default rate perangkat."""
        try:
            sd.check_input_settings(
                device=self.device_index,
                channels=CHANNELS,
                dtype=DTYPE,
                samplerate=self.target_sample_rate,
            )
            return self.target_sample_rate
        except Exception:
            dev_info = sd.query_devices(self.device_index, kind="input")
            return int(round(float(dev_info["default_samplerate"])))

    def _audio_callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info: object,
        status: sd.CallbackFlags,
    ) -> None:
        del frames, time_info, status
        mono = np.squeeze(indata, axis=1) if indata.ndim > 1 else indata
        samples = np.array(mono, dtype=np.float32, copy=True)

        if self._capture_sample_rate != self.target_sample_rate:
            samples = resample_to_target(
                samples,
                source_rate=self._capture_sample_rate,
                target_rate=self.target_sample_rate,
            )

        rms = compute_rms(samples)
        self._latest_rms = rms
        if self.on_level is not None:
            try:
                self.on_level(rms)
            except Exception:
                pass

        chunk = AudioChunk(
            samples=samples,
            rms=rms,
            wall_time=time.perf_counter(),
            duration_sec=len(samples) / float(self.target_sample_rate),
        )

        # Jangan pernah memblokir audio callback thread; buang chunk tertua jika penuh.
        if self.audio_queue.full():
            try:
                self.audio_queue.get_nowait()
                self._dropped_chunks += 1
            except queue.Empty:
                pass
        try:
            self.audio_queue.put_nowait(chunk)
        except queue.Full:
            self._dropped_chunks += 1

    def start(self) -> None:
        """Mulai menangkap audio secara kontinu dari mikrofon."""
        if self._running:
            return

        self.clear_queue()
        self._dropped_chunks = 0
        self._latest_rms = 0.0
        self._capture_sample_rate = self._resolve_capture_rate()
        blocksize = max(1, int(round(self._capture_sample_rate * self.chunk_duration_ms / 1000.0)))

        self._stream = sd.InputStream(
            device=self.device_index,
            samplerate=self._capture_sample_rate,
            channels=CHANNELS,
            dtype=DTYPE,
            blocksize=blocksize,
            callback=self._audio_callback,
        )
        self._stream.start()
        self._running = True

    def stop(self) -> None:
        """Hentikan penangkapan audio dan bebaskan resource perangkat."""
        self._running = False
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            finally:
                self._stream = None
        self._latest_rms = 0.0

    def clear_queue(self) -> None:
        """Mengosongkan antrean chunk audio yang belum diproses."""
        while True:
            try:
                self.audio_queue.get_nowait()
            except queue.Empty:
                break

    def __enter__(self) -> AudioStreamer:
        self.start()
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        del exc_type, exc_val, exc_tb
        self.stop()
