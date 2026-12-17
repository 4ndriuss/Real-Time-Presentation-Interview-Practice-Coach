"""Skrip rekap otomatis hasil User Testing nyata untuk Bab 6 & 7 Technical Report (LO-3).

Membaca data asli dari `docs/user_testing/user_testing_results.csv` (minimal 5 partisipan
nyata sesuai Section 6 & 21.7) lalu menghasilkan `docs/user_testing/user_testing_summary.md`
dengan tabel format Section 8 dokumen Word serta rangkuman feedback kualitatif.

Penggunaan:
    python scripts/analyze_user_testing.py
    python scripts/analyze_user_testing.py --input docs/user_testing/user_testing_results.csv
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_INPUT = PROJECT_ROOT / "docs" / "user_testing" / "user_testing_results.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "docs" / "user_testing" / "user_testing_summary.md"

SCORE_FIELDS: tuple[tuple[str, str], ...] = (
    ("ease_of_use", "Ease of Use"),
    ("responsiveness", "Responsiveness"),
    ("transcription_quality", "Transcription Quality"),
    ("usefulness", "Usefulness"),
    ("overall_satisfaction", "Overall Satisfaction"),
)


@dataclass(frozen=True)
class UserResponse:
    user_id: str
    major: str
    semester: str
    environment: str
    ease_of_use: int
    responsiveness: int
    transcription_quality: int
    usefulness: int
    overall_satisfaction: int
    useful_features: str
    recognition_problems: str
    latency_problems: str
    usability_issues: str
    missing_features_and_suggestions: str


def _parse_score(raw: str, field: str, user_id: str) -> int:
    val = int(raw.strip())
    if not 1 <= val <= 5:
        raise ValueError(f"Skor '{field}' untuk {user_id} harus berada di rentang 1–5 (ditemukan: {val}).")
    return val


def load_user_responses(csv_path: Path) -> list[UserResponse]:
    """Memuat seluruh baris respons partisipan nyata dari file CSV."""
    responses: list[UserResponse] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader, start=1):
            uid = (row.get("user_id") or "").strip()
            if not uid:
                continue
            responses.append(
                UserResponse(
                    user_id=uid,
                    major=(row.get("major") or "-").strip(),
                    semester=(row.get("semester") or "-").strip(),
                    environment=(row.get("environment") or "-").strip(),
                    ease_of_use=_parse_score(row["ease_of_use"], "ease_of_use", uid),
                    responsiveness=_parse_score(row["responsiveness"], "responsiveness", uid),
                    transcription_quality=_parse_score(
                        row["transcription_quality"], "transcription_quality", uid
                    ),
                    usefulness=_parse_score(row["usefulness"], "usefulness", uid),
                    overall_satisfaction=_parse_score(
                        row["overall_satisfaction"], "overall_satisfaction", uid
                    ),
                    useful_features=(row.get("useful_features") or "-").strip(),
                    recognition_problems=(row.get("recognition_problems") or "-").strip(),
                    latency_problems=(row.get("latency_problems") or "-").strip(),
                    usability_issues=(row.get("usability_issues") or "-").strip(),
                    missing_features_and_suggestions=(
                        row.get("missing_features_and_suggestions") or "-"
                    ).strip(),
                )
            )
    return responses


def render_user_testing_summary(responses: list[UserResponse]) -> str:
    """Menyusun laporan Markdown rekap User Testing sesuai format Section 7–9."""
    if not responses:
        raise ValueError("Tidak ada data partisipan yang ditemukan pada file CSV.")

    n = len(responses)
    avgs: dict[str, float] = {}
    mins: dict[str, int] = {}
    maxs: dict[str, int] = {}
    for key, _label in SCORE_FIELDS:
        vals = [int(getattr(r, key)) for r in responses]
        avgs[key] = sum(vals) / n
        mins[key] = min(vals)
        maxs[key] = max(vals)

    lines = [
        "# Ringkasan Hasil User Testing — LatihBicara (LO-3)",
        "",
        f"- **Tanggal Rekap:** {datetime.now().isoformat(timespec='seconds')}",
        f"- **Jumlah Partisipan Nyata:** {n} mahasiswa"
        + (" (memenuhi syarat minimal ≥5 partisipan)" if n >= 5 else " ⚠️ (kurang dari minimal 5 partisipan!)"),
        "",
        "---",
        "",
        "## 1. Profil Partisipan",
        "",
        "| User | Program Studi / Jurusan | Semester | Lingkungan Uji |",
        "| :---: | :--- | :---: | :--- |",
    ]
    for r in responses:
        lines.append(f"| {r.user_id} | {r.major} | {r.semester} | {r.environment} |")

    lines.extend(
        [
            "",
            "## 2. Hasil Penilaian Kuantitatif (Format Section 8 COMP6822001)",
            "",
            "| User | Ease of Use | Responsiveness | Transcription Quality | Usefulness | Overall Satisfaction |",
            "| :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for r in responses:
        lines.append(
            f"| {r.user_id} | {r.ease_of_use}/5 | {r.responsiveness}/5 | "
            f"{r.transcription_quality}/5 | {r.usefulness}/5 | {r.overall_satisfaction}/5 |"
        )

    lines.append(
        f"| **Rata-rata** | **{avgs['ease_of_use']:.2f}/5** | **{avgs['responsiveness']:.2f}/5** | "
        f"**{avgs['transcription_quality']:.2f}/5** | **{avgs['usefulness']:.2f}/5** | "
        f"**{avgs['overall_satisfaction']:.2f}/5** |"
    )
    lines.append(
        f"| Rentang (Min–Max) | {mins['ease_of_use']}–{maxs['ease_of_use']} | "
        f"{mins['responsiveness']}–{maxs['responsiveness']} | "
        f"{mins['transcription_quality']}–{maxs['transcription_quality']} | "
        f"{mins['usefulness']}–{maxs['usefulness']} | "
        f"{mins['overall_satisfaction']}–{maxs['overall_satisfaction']} |"
    )

    lines.extend(
        [
            "",
            "## 3. Rangkuman Feedback Kualitatif (Section 7.4)",
            "",
        ]
    )

    qual_sections = [
        ("Fitur yang Paling Membantu (*Useful Features*)", "useful_features"),
        ("Masalah Pengenalan Suara (*Recognition Problems*)", "recognition_problems"),
        ("Masalah Latensi / Kecepatan (*Latency Problems*)", "latency_problems"),
        ("Kendala Usability / Interaksi (*Usability Issues*)", "usability_issues"),
        ("Fitur Kurang & Saran Perbaikan (*Missing Features & Improvements*)", "missing_features_and_suggestions"),
    ]
    for heading, attr in qual_sections:
        lines.append(f"### {heading}")
        for r in responses:
            val = getattr(r, attr)
            lines.append(f"- **{r.user_id}:** {val}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def generate_summary(input_csv: Path, output_md: Path) -> tuple[int, Path]:
    responses = load_user_responses(input_csv)
    report = render_user_testing_summary(responses)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text(report, encoding="utf-8")
    return len(responses), output_md


def main() -> None:
    parser = argparse.ArgumentParser(description="Rekap hasil User Testing nyata LatihBicara (LO-3)")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="File CSV hasil user testing")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="File Markdown output ringkasan")
    args = parser.parse_args()

    if not args.input.exists():
        print(f"File input tidak ditemukan: {args.input}")
        print(
            "Salin template terlebih dahulu:\n"
            "  Copy-Item docs\\user_testing\\user_testing_results_template.csv docs\\user_testing\\user_testing_results.csv\n"
            "Lalu isi data nyata dari minimal 5 mahasiswa sebelum menjalankan skrip ini."
        )
        sys.exit(1)

    count, out_path = generate_summary(args.input, args.output)
    print(f"Rekap selesai untuk {count} partisipan nyata -> {out_path}")
    if count < 5:
        print("PERINGATAN: Jumlah partisipan masih < 5 (syarat minimal Section 6 adalah 5 target users).")


if __name__ == "__main__":
    main()
