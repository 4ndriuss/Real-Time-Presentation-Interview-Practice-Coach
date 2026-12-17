"""Kalkulasi kecepatan bicara real-time (WPM), zona pace, dan telemetri sistem (FR-03, FR-05)."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time

from src.asr.engine import WordToken
from src.asr.streaming import StreamingUpdate
from src.config import WPM_IDEAL_MAX, WPM_ROLLING_WINDOW_SEC, WPM_SLOW_MAX


@dataclass(frozen=True)
class PaceZone:
    """Status zona kecepatan bicara Bahasa Indonesia."""

    code: str   # "insufficient" | "slow" | "ideal" | "fast"
    label: str
    color: str  # Hex color untuk badge UI


PACE_INSUFFICIENT = PaceZone("insufficient", "MENUNGGU", "#94A3B8")
PACE_SLOW = PaceZone("slow", "TERLALU LAMBAT", "#F59E0B")
PACE_IDEAL = PaceZone("ideal", "IDEAL", "#22C55E")
PACE_FAST = PaceZone("fast", "TERLALU CEPAT", "#EF4444")


@dataclass(frozen=True)
class MetricsSnapshot:
    """Potret terkini metrik bicara & performa sistem untuk UI dan ringkasan sesi."""

    rolling_wpm: float
    session_wpm: float
    effective_wpm: float
    pace_zone: PaceZone
    total_words: int
    elapsed_sec: float
    speech_active_sec: float
    last_inference_latency_sec: float
    avg_inference_latency_sec: float
    p95_inference_latency_sec: float
    last_e2e_latency_sec: float
    avg_e2e_latency_sec: float
    last_rtf: float
    avg_rtf: float
    total_inferences: int


def classify_pace(wpm: float, *, total_words: int = 10, elapsed_sec: float = 10.0) -> PaceZone:
    """Mengklasifikasikan WPM ke zona Bahasa Indonesia (<110 Lambat, 110-150 Ideal, >150 Cepat)."""
    if total_words < 3 or elapsed_sec < 2.5 or wpm <= 0.0:
        return PACE_INSUFFICIENT
    if wpm < WPM_SLOW_MAX:
        return PACE_SLOW
    if wpm <= WPM_IDEAL_MAX:
        return PACE_IDEAL
    return PACE_FAST


def percentile(values: list[float], pct: float) -> float:
    """Menghitung persentil (mis. P95) secara deterministik tanpa dependency tambahan."""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return ordered[lo]
    weight = idx - lo
    return ordered[lo] * (1.0 - weight) + ordered[hi] * weight


def build_coaching_feedback(
    snapshot: MetricsSnapshot,
    filler_count: int,
    filler_pct: float,
    top_fillers: list[tuple[str, int]],
) -> str:
    """Menyusun saran latihan singkat Bahasa Indonesia untuk ringkasan pasca-sesi (FR-06)."""
    tips: list[str] = []

    if snapshot.total_words < 5:
        return "Belum cukup ucapan untuk dianalisis. Coba berbicara minimal 15–30 detik."

    zone = classify_pace(
        snapshot.session_wpm,
        total_words=snapshot.total_words,
        elapsed_sec=snapshot.elapsed_sec,
    )
    if zone.code == "fast":
        tips.append(
            f"Tempo rata-rata Anda ({snapshot.session_wpm:.0f} WPM) tergolong cepat (>150 WPM). "
            "Sisipkan jeda singkat di akhir kalimat agar audiens mudah mengikuti."
        )
    elif zone.code == "slow":
        tips.append(
            f"Tempo rata-rata Anda ({snapshot.session_wpm:.0f} WPM) agak lambat (<110 WPM). "
            "Coba jaga alur kalimat lebih mengalir pada target ideal 110–150 WPM."
        )
    else:
        tips.append(
            f"Tempo rata-rata Anda ({snapshot.session_wpm:.0f} WPM) sudah berada di zona ideal "
            "(110–150 WPM) — pertahankan ritme ini!"
        )

    if filler_count == 0:
        tips.append("Sangat baik: tidak ada filler words yang terdeteksi pada sesi ini.")
    elif filler_pct <= 4.0:
        top_str = ", ".join(f'"{t}" ({c}x)' for t, c in top_fillers[:2])
        tips.append(
            f"Penggunaan filler words masih terkendali ({filler_count}x / {filler_pct:.1f}%). "
            f"Perhatikan kata: {top_str}."
        )
    else:
        top_str = ", ".join(f'"{t}" ({c}x)' for t, c in top_fillers[:3])
        tips.append(
            f"Filler words cukup sering muncul ({filler_count}x / {filler_pct:.1f}%), "
            f"terutama {top_str}. Ganti jeda ragu dengan diam 0,5 detik daripada kata pengisi."
        )

    return " ".join(tips)


class SessionMetricsTracker:
    """Pelacak metrik WPM real-time dan log telemetri inferensi selama satu sesi latihan."""

    def __init__(self, rolling_window_sec: float = WPM_ROLLING_WINDOW_SEC) -> None:
        self.rolling_window_sec = rolling_window_sec
        self.reset()

    def reset(self) -> None:
        self._start_wall: float | None = None
        self._end_wall: float | None = None
        self._all_words: list[WordToken] = []
        self._session_audio_sec: float = 0.0
        self._speech_active_sec: float = 0.0

        self._infer_latencies: list[float] = []
        self._e2e_latencies: list[float] = []
        self._rtfs: list[float] = []
        self._logs: list[dict[str, object]] = []

    def start_session(self) -> None:
        self.reset()
        self._start_wall = time.perf_counter()

    def stop_session(self) -> None:
        if self._start_wall is not None and self._end_wall is None:
            self._end_wall = time.perf_counter()

    @property
    def inference_logs(self) -> list[dict[str, object]]:
        return list(self._logs)

    @property
    def elapsed_sec(self) -> float:
        if self._start_wall is None:
            return self._session_audio_sec
        end_ref = self._end_wall if self._end_wall is not None else time.perf_counter()
        wall_elapsed = max(0.0, end_ref - self._start_wall)
        return max(wall_elapsed, self._session_audio_sec)

    def record_update(self, update: StreamingUpdate) -> MetricsSnapshot:
        """Memperbarui state metrik dari satu `StreamingUpdate` dan mengembalikan snapshot."""
        self._all_words = list(update.committed_words) + list(update.partial_words)
        self._session_audio_sec = max(self._session_audio_sec, update.session_audio_sec)
        self._speech_active_sec = max(self._speech_active_sec, update.speech_active_sec)

        if update.inference_latency_sec > 0.0:
            self._infer_latencies.append(update.inference_latency_sec)
            self._e2e_latencies.append(update.e2e_latency_sec)
            self._rtfs.append(update.rtf)
            self._logs.append(
                {
                    "session_audio_sec": round(update.session_audio_sec, 3),
                    "event_type": update.event_type,
                    "audio_duration_sec": round(update.audio_duration_sec, 3),
                    "inference_latency_sec": round(update.inference_latency_sec, 4),
                    "e2e_latency_sec": round(update.e2e_latency_sec, 4),
                    "rtf": round(update.rtf, 4),
                    "buffer_duration_sec": round(update.buffer_duration_sec, 3),
                    "total_words": len(self._all_words),
                }
            )

        return self.snapshot()

    def snapshot(self) -> MetricsSnapshot:
        """Menghitung metrik WPM & telemetri terkini tanpa memodifikasi state."""
        total_words = len(self._all_words)
        elapsed = self.elapsed_sec
        audio_now = max(
            self._session_audio_sec,
            self._all_words[-1].end if self._all_words else 0.0,
        )

        # Rolling WPM (20 detik terakhir) dengan floor 3 detik agar tidak melonjak di awal sesi
        window_start = max(0.0, audio_now - self.rolling_window_sec)
        recent_words = [w for w in self._all_words if w.end >= window_start]
        if recent_words and audio_now > 0.0:
            effective_window = min(self.rolling_window_sec, max(3.0, audio_now - window_start))
            rolling_wpm = len(recent_words) / (effective_window / 60.0)
        else:
            rolling_wpm = 0.0

        session_wpm = (total_words / (max(elapsed, 3.0) / 60.0)) if total_words > 0 and elapsed > 0.0 else 0.0
        effective_wpm = (
            total_words / (max(self._speech_active_sec, 2.0) / 60.0)
            if total_words > 0 and self._speech_active_sec > 0.0
            else 0.0
        )

        pace_zone = classify_pace(rolling_wpm, total_words=total_words, elapsed_sec=elapsed)

        last_infer = self._infer_latencies[-1] if self._infer_latencies else 0.0
        avg_infer = (
            sum(self._infer_latencies) / len(self._infer_latencies)
            if self._infer_latencies
            else 0.0
        )
        p95_infer = percentile(self._infer_latencies, 95.0)

        last_e2e = self._e2e_latencies[-1] if self._e2e_latencies else 0.0
        avg_e2e = (
            sum(self._e2e_latencies) / len(self._e2e_latencies)
            if self._e2e_latencies
            else 0.0
        )

        last_rtf = self._rtfs[-1] if self._rtfs else 0.0
        avg_rtf = sum(self._rtfs) / len(self._rtfs) if self._rtfs else 0.0

        return MetricsSnapshot(
            rolling_wpm=rolling_wpm,
            session_wpm=session_wpm,
            effective_wpm=effective_wpm,
            pace_zone=pace_zone,
            total_words=total_words,
            elapsed_sec=elapsed,
            speech_active_sec=self._speech_active_sec,
            last_inference_latency_sec=last_infer,
            avg_inference_latency_sec=avg_infer,
            p95_inference_latency_sec=p95_infer,
            last_e2e_latency_sec=last_e2e,
            avg_e2e_latency_sec=avg_e2e,
            last_rtf=last_rtf,
            avg_rtf=avg_rtf,
            total_inferences=len(self._infer_latencies),
        )
