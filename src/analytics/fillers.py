"""Detektor dan highlighter filler words khas Bahasa Indonesia secara real-time (FR-04).

Mendukung pencocokan frasa multi-kata (mis. "apa namanya", "kayak gitu") dan kata
tunggal ("kayak", "gitu", "jadi", "kan", dll.) berbasis word-boundary (`(?<!\\w)...(?!\\w)`),
sehingga substring seperti "menjadi" tidak salah terdeteksi sebagai "jadi", dan frasa
panjang diprioritaskan agar tidak terhitung ganda.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import re

from src.config import DEFAULT_FILLER_PHRASES, DEFAULT_FILLER_WORDS

_WORD_RE = re.compile(r"\b\w+\b", flags=re.UNICODE)


@dataclass(frozen=True)
class FillerMatch:
    """Satu kemunculan filler word/frasa beserta posisi karakter untuk highlighting UI."""

    term: str
    start: int
    end: int
    matched_text: str


@dataclass(frozen=True)
class FillerReport:
    """Ringkasan deteksi filler words pada teks transkrip."""

    total_count: int
    total_words: int
    percentage: float
    counts: dict[str, int]
    top_fillers: list[tuple[str, int]]
    matches: list[FillerMatch]


def default_filler_terms() -> list[str]:
    """Mengembalikan daftar default filler words (frasa + kata tunggal) Bahasa Indonesia."""
    return list(DEFAULT_FILLER_PHRASES) + list(DEFAULT_FILLER_WORDS)


class IndonesianFillerDetector:
    """Detektor filler words Bahasa Indonesia yang mendukung kustomisasi daftar istilah."""

    def __init__(self, terms: list[str] | tuple[str, ...] | None = None) -> None:
        self._terms: list[str] = []
        self._pattern: re.Pattern[str] | None = None
        self.set_terms(default_filler_terms() if terms is None else list(terms))

    @property
    def terms(self) -> list[str]:
        return list(self._terms)

    def set_terms(self, terms: list[str]) -> None:
        """Memperbarui daftar filler words dan mengompilasi ulang regex prioritas-panjang."""
        cleaned: list[str] = []
        seen: set[str] = set()
        for raw in terms:
            norm = " ".join(raw.strip().lower().split())
            if norm and norm not in seen:
                seen.add(norm)
                cleaned.append(norm)

        # Urutkan dari frasa terpanjang agar "kayak gitu" cocok sebelum "kayak" / "gitu"
        cleaned.sort(key=lambda t: (-len(t.split()), -len(t), t))
        self._terms = cleaned

        if not cleaned:
            self._pattern = None
            return

        escaped = [r"\s+".join(re.escape(part) for part in term.split()) for term in cleaned]
        pattern_str = r"(?<!\w)(?:" + "|".join(escaped) + r")(?!\w)"
        self._pattern = re.compile(pattern_str, flags=re.IGNORECASE | re.UNICODE)

    def reset_defaults(self) -> None:
        """Mengembalikan daftar filler words ke bawaan Bahasa Indonesia."""
        self.set_terms(default_filler_terms())

    def analyze(self, text: str, top_k: int = 3) -> FillerReport:
        """Mendeteksi seluruh filler words pada `text` dan mengembalikan statistik & span."""
        total_words = len(_WORD_RE.findall(text))
        if not text.strip() or self._pattern is None:
            return FillerReport(
                total_count=0,
                total_words=total_words,
                percentage=0.0,
                counts={},
                top_fillers=[],
                matches=[],
            )

        matches: list[FillerMatch] = []
        counter: Counter[str] = Counter()

        for m in self._pattern.finditer(text):
            matched_text = m.group(0)
            canonical = " ".join(matched_text.lower().split())
            counter[canonical] += 1
            matches.append(
                FillerMatch(
                    term=canonical,
                    start=m.start(),
                    end=m.end(),
                    matched_text=matched_text,
                )
            )

        total_count = len(matches)
        percentage = (total_count / total_words * 100.0) if total_words > 0 else 0.0
        sorted_counts = dict(counter.most_common())
        top_fillers = counter.most_common(top_k)

        return FillerReport(
            total_count=total_count,
            total_words=total_words,
            percentage=percentage,
            counts=sorted_counts,
            top_fillers=top_fillers,
            matches=matches,
        )
