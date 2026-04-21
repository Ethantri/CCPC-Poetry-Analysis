#!/usr/bin/env python3
"""Create a sentiment-by-dynasty visualization for CCPC test poems.

This version is intentionally simpler than the earlier lexicon-based approach:

1. Read only `ccpc_test_v1.0.json`.
2. Validate and clean the raw JSONL records.
3. Save a cleaned JSON file and then reload that cleaned file for analysis.
4. Score each poem with SnowNLP, a prebuilt Chinese sentiment library.
5. Aggregate results by dynasty and write CSV + chart outputs.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import statistics
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

try:
    from snownlp import SnowNLP
except ImportError as exc:  # pragma: no cover - handled with a clear runtime error
    SnowNLP = None
    SNOWNLP_IMPORT_ERROR = exc
else:
    SNOWNLP_IMPORT_ERROR = None


SCRIPT_DIR = Path(__file__).resolve().parent
REQUIRED_FIELDS = {"dynasty", "author", "content", "title", "keywords"}
DEFAULT_INPUT_FILE = SCRIPT_DIR / "ccpc_test_v1.0.json"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "sentiment_outputs"
BUCKETS: Sequence[Tuple[int, int]] = ((0, 20), (20, 40), (40, 60), (60, 80), (80, 100))
BUCKET_LABELS = ["0-20", "20-40", "40-60", "60-80", "80-100"]
BUCKET_COLORS = ["#d73027", "#fc8d59", "#fee08b", "#a6d96a", "#1a9850"]
LINE_COLOR = "#1f3b4d"
BACKGROUND_COLOR = "#ffffff"
GRID_COLOR = "#d9dde3"
TEXT_COLOR = "#263238"
TITLE_COLOR = "#0f172a"


@dataclass(frozen=True)
class DynastyInfo:
    canonical: str
    start_year: int
    aliases: Tuple[str, ...]


DYNASTY_INFOS: Sequence[DynastyInfo] = (
    DynastyInfo("NanBei", 420, ("nanbei", "nan bei")),
    DynastyInfo("Sui", 581, ("sui",)),
    DynastyInfo("Tang", 618, ("tang",)),
    DynastyInfo("Liao", 907, ("liao",)),
    DynastyInfo("Song", 960, ("song",)),
    DynastyInfo("Jin", 1115, ("jin",)),
    DynastyInfo("Yuan", 1271, ("yuan",)),
    DynastyInfo("Ming", 1368, ("ming",)),
    DynastyInfo("Qing", 1644, ("qing",)),
)

DYNASTY_ALIAS_MAP: Dict[str, DynastyInfo] = {}
DYNASTY_INFO_BY_CANONICAL: Dict[str, DynastyInfo] = {}
for dynasty_info in DYNASTY_INFOS:
    DYNASTY_INFO_BY_CANONICAL[dynasty_info.canonical] = dynasty_info
    DYNASTY_ALIAS_MAP[dynasty_info.canonical.lower()] = dynasty_info
    for alias in dynasty_info.aliases:
        DYNASTY_ALIAS_MAP[alias.lower()] = dynasty_info


class SchemaError(RuntimeError):
    """Raised when the dataset does not match the expected schema."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-file",
        default=str(DEFAULT_INPUT_FILE),
        help=f"Path to the CCPC test JSONL file (default: {DEFAULT_INPUT_FILE}).",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help=f"Directory for cleaned data, CSVs, and chart outputs (default: {DEFAULT_OUTPUT_DIR}).",
    )
    return parser.parse_args()


def ensure_output_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def normalize_dynasty(raw_dynasty: object) -> Optional[str]:
    """Normalize dynasty labels like 'tang' -> 'Tang'."""
    if raw_dynasty is None:
        return None
    text = str(raw_dynasty).strip()
    if not text:
        return None

    candidates = (
        text,
        text.lower(),
        re.sub(r"\s+", "", text.lower()),
        text.replace("-", "").replace("_", "").lower(),
    )
    for candidate in candidates:
        info = DYNASTY_ALIAS_MAP.get(candidate)
        if info:
            return info.canonical

    normalized = text.strip()
    return normalized[0].upper() + normalized[1:] if normalized else None


def dynasty_sort_key(dynasty_name: str) -> Tuple[int, str]:
    info = DYNASTY_INFO_BY_CANONICAL.get(dynasty_name)
    if info:
        return (info.start_year, info.canonical)
    return (9999, dynasty_name)


def bucket_for_score(score: float) -> str:
    if score >= 100:
        return BUCKET_LABELS[-1]
    for lower, upper in BUCKETS:
        if lower <= score < upper:
            return f"{lower}-{upper}"
    return BUCKET_LABELS[-1]


def clean_text_field(value: object) -> str:
    return str(value or "").strip()


def clean_content(raw_content: str, line_number: int, input_path: Path) -> Tuple[str, List[str], str]:
    """Normalize content and validate the expected 4-line quatrain structure."""
    collapsed = (
        str(raw_content)
        .replace("\r", "")
        .replace("\n", "")
        .replace("\t", "")
        .replace("\u3000", "")
        .strip()
    )
    parts = [re.sub(r"\s+", "", part) for part in collapsed.split("|")]
    parts = [part for part in parts if part]

    if len(parts) != 4:
        raise SchemaError(
            f"Expected 4 poem lines separated by '|' in {input_path} line {line_number}, "
            f"but found {len(parts)} lines."
        )

    cleaned_content = "|".join(parts)
    content_for_model = "。".join(parts)
    return cleaned_content, parts, content_for_model


def load_and_clean_raw_poems(input_path: Path) -> Tuple[List[dict], Counter, Counter]:
    """Read the raw JSONL file and create cleaned, normalized poem records."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    cleaned_records: List[dict] = []
    raw_dynasty_counts: Counter = Counter()
    skipped_counts: Counter = Counter()

    with input_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SchemaError(
                    f"Invalid JSON in {input_path} line {line_number}: {exc.msg}"
                ) from exc

            if not isinstance(record, dict):
                raise SchemaError(
                    f"Expected a JSON object in {input_path} line {line_number}, "
                    f"found {type(record).__name__}."
                )

            missing_fields = sorted(REQUIRED_FIELDS - set(record))
            if missing_fields:
                raise SchemaError(
                    f"Missing required fields {missing_fields} in {input_path} line {line_number}."
                )

            dynasty_raw = clean_text_field(record.get("dynasty"))
            content_raw = clean_text_field(record.get("content"))
            if not dynasty_raw:
                skipped_counts["missing_dynasty_value"] += 1
                continue
            if not content_raw:
                skipped_counts["missing_content_value"] += 1
                continue

            dynasty = normalize_dynasty(dynasty_raw)
            cleaned_content, content_lines, content_for_model = clean_content(
                content_raw,
                line_number=line_number,
                input_path=input_path,
            )

            raw_dynasty_counts[dynasty_raw] += 1
            cleaned_records.append(
                {
                    "source_file": input_path.name,
                    "source_line_number": line_number,
                    "dynasty_raw": dynasty_raw,
                    "dynasty": dynasty or "Unknown",
                    "author": clean_text_field(record.get("author")),
                    "title": clean_text_field(record.get("title")),
                    "keywords": clean_text_field(record.get("keywords")),
                    "content": cleaned_content,
                    "content_lines": content_lines,
                    "content_for_model": content_for_model,
                    "line_count": len(content_lines),
                }
            )

    if not cleaned_records:
        raise RuntimeError(f"No usable poem records were found in {input_path}.")

    return cleaned_records, raw_dynasty_counts, skipped_counts


def write_cleaned_json(path: Path, cleaned_records: Sequence[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(list(cleaned_records), handle, ensure_ascii=False, indent=2)


def load_cleaned_json(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    if not isinstance(data, list):
        raise SchemaError(f"Expected a JSON array in cleaned data file {path}.")
    if not data:
        raise RuntimeError(f"Cleaned data file {path} is empty.")

    return data


class SnowNLPSentimentScorer:
    """Thin wrapper around the imported SnowNLP sentiment model."""

    def __init__(self) -> None:
        if SnowNLP is None:
            raise RuntimeError(
                "SnowNLP is not installed. Install it with:\n"
                "python3 -m pip install --user snownlp"
            ) from SNOWNLP_IMPORT_ERROR

    def score(self, text: str) -> Tuple[float, float]:
        positive_probability = float(SnowNLP(text).sentiments)
        normalized_score = round(max(0.0, min(1.0, positive_probability)) * 100.0, 2)
        return normalized_score, round(positive_probability, 6)


def aggregate_poems(poems: Sequence[dict], scorer: SnowNLPSentimentScorer) -> Tuple[List[dict], List[dict]]:
    poem_rows: List[dict] = []
    grouped: Dict[str, List[dict]] = defaultdict(list)

    for poem in poems:
        sentiment_score, positive_probability = scorer.score(poem["content_for_model"])
        dynasty = poem["dynasty"]
        dynasty_info = DYNASTY_INFO_BY_CANONICAL.get(dynasty)
        bucket = bucket_for_score(sentiment_score)

        poem_row = {
            "source_file": poem["source_file"],
            "source_line_number": poem["source_line_number"],
            "dynasty_raw": poem["dynasty_raw"],
            "dynasty": dynasty,
            "dynasty_start_year": dynasty_info.start_year if dynasty_info else 9999,
            "author": poem["author"],
            "title": poem["title"],
            "keywords": poem["keywords"],
            "content": poem["content"],
            "content_for_model": poem["content_for_model"],
            "line_count": poem["line_count"],
            "sentiment_score": sentiment_score,
            "positive_probability": positive_probability,
            "sentiment_bucket": bucket,
            "sentiment_model": "SnowNLP",
        }
        poem_rows.append(poem_row)
        grouped[dynasty].append(poem_row)

    ordered_dynasties = sorted(grouped, key=dynasty_sort_key)
    dynasty_rows: List[dict] = []
    for dynasty in ordered_dynasties:
        rows = grouped[dynasty]
        scores = [row["sentiment_score"] for row in rows]
        bucket_counts = Counter(row["sentiment_bucket"] for row in rows)
        dynasty_info = DYNASTY_INFO_BY_CANONICAL.get(dynasty)
        poem_count = len(rows)

        dynasty_row = {
            "dynasty": dynasty,
            "dynasty_start_year": dynasty_info.start_year if dynasty_info else 9999,
            "poem_count": poem_count,
            "average_sentiment_score": round(statistics.mean(scores), 2),
            "median_sentiment_score": round(statistics.median(scores), 2),
            "min_sentiment_score": round(min(scores), 2),
            "max_sentiment_score": round(max(scores), 2),
            "sentiment_model": "SnowNLP",
        }
        for bucket_label in BUCKET_LABELS:
            count = bucket_counts.get(bucket_label, 0)
            dynasty_row[f"bucket_{bucket_label}_count"] = count
            dynasty_row[f"bucket_{bucket_label}_share_pct"] = round((count / poem_count) * 100.0, 2)
        dynasty_rows.append(dynasty_row)

    return poem_rows, dynasty_rows


def write_csv(path: Path, rows: Sequence[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows available to write to {path}.")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def format_count(value: int) -> str:
    return f"{value:,}"


def svg_text(
    x: float,
    y: float,
    text: str,
    *,
    font_size: int = 14,
    anchor: str = "middle",
    fill: str = TEXT_COLOR,
    weight: str = "400",
    rotate: Optional[float] = None,
) -> str:
    transform = ""
    if rotate is not None:
        transform = f' transform="rotate({rotate} {x:.2f} {y:.2f})"'
    escaped = (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )
    return (
        f'<text x="{x:.2f}" y="{y:.2f}" fill="{fill}" font-size="{font_size}" '
        f'font-family="PingFang SC, Helvetica, Arial, sans-serif" '
        f'font-weight="{weight}" text-anchor="{anchor}"{transform}>{escaped}</text>'
    )


def generate_svg_chart(dynasty_rows: Sequence[dict], output_path: Path) -> None:
    """Render a 100% stacked bar chart with average sentiment overlay."""
    if not dynasty_rows:
        raise ValueError("No dynasty rows provided for chart generation.")

    bar_count = len(dynasty_rows)
    width = max(1200, 180 + bar_count * 135)
    height = 860
    margin_left = 100
    margin_right = 120
    margin_top = 120
    chart_height = height - margin_top - 220
    chart_width = width - margin_left - margin_right
    bar_slot = chart_width / max(bar_count, 1)
    bar_width = min(82, bar_slot * 0.62)

    def y_from_value(value: float) -> float:
        return margin_top + chart_height - (value / 100.0) * chart_height

    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="{BACKGROUND_COLOR}"/>',
    ]

    parts.append(
        svg_text(
            width / 2,
            42,
            "CCPC Test Set Sentiment Distribution by Dynasty",
            font_size=28,
            fill=TITLE_COLOR,
            weight="700",
        )
    )
    parts.append(
        svg_text(
            width / 2,
            72,
            "100% stacked sentiment buckets per dynasty using SnowNLP poem scores",
            font_size=15,
            fill="#475569",
        )
    )

    for tick in range(0, 101, 20):
        y = y_from_value(tick)
        parts.append(
            f'<line x1="{margin_left}" y1="{y:.2f}" x2="{width - margin_right}" '
            f'y2="{y:.2f}" stroke="{GRID_COLOR}" stroke-width="1"/>'
        )
        parts.append(svg_text(margin_left - 12, y + 5, str(tick), font_size=13, anchor="end", fill="#475569"))
        parts.append(svg_text(width - margin_right + 12, y + 5, str(tick), font_size=13, anchor="start", fill="#475569"))

    parts.append(
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" '
        f'y2="{margin_top + chart_height}" stroke="#334155" stroke-width="1.5"/>'
    )
    parts.append(
        f'<line x1="{width - margin_right}" y1="{margin_top}" x2="{width - margin_right}" '
        f'y2="{margin_top + chart_height}" stroke="#334155" stroke-width="1.5"/>'
    )
    parts.append(
        f'<line x1="{margin_left}" y1="{margin_top + chart_height}" '
        f'x2="{width - margin_right}" y2="{margin_top + chart_height}" '
        f'stroke="#334155" stroke-width="1.5"/>'
    )
    parts.append(
        svg_text(
            26,
            margin_top + chart_height / 2,
            "Poem share in dynasty (%)",
            font_size=15,
            anchor="middle",
            fill="#334155",
            rotate=-90,
        )
    )
    parts.append(
        svg_text(
            width - 24,
            margin_top + chart_height / 2,
            "Average sentiment score (0-100)",
            font_size=15,
            anchor="middle",
            fill="#334155",
            rotate=90,
        )
    )

    legend_x = margin_left
    legend_y = 94
    for index, (label, color) in enumerate(zip(BUCKET_LABELS, BUCKET_COLORS)):
        item_x = legend_x + index * 145
        parts.append(f'<rect x="{item_x}" y="{legend_y}" width="18" height="18" rx="3" fill="{color}"/>')
        parts.append(svg_text(item_x + 24, legend_y + 14, label, font_size=13, anchor="start"))
    line_legend_x = legend_x + len(BUCKET_LABELS) * 145 + 10
    parts.append(
        f'<line x1="{line_legend_x}" y1="{legend_y + 9}" x2="{line_legend_x + 28}" '
        f'y2="{legend_y + 9}" stroke="{LINE_COLOR}" stroke-width="3"/>'
    )
    parts.append(f'<circle cx="{line_legend_x + 14}" cy="{legend_y + 9}" r="4.5" fill="{LINE_COLOR}"/>')
    parts.append(svg_text(line_legend_x + 36, legend_y + 14, "Average score", font_size=13, anchor="start"))

    line_points: List[str] = []
    for index, row in enumerate(dynasty_rows):
        x_center = margin_left + bar_slot * index + (bar_slot / 2)
        x_left = x_center - (bar_width / 2)
        y_cursor = margin_top + chart_height

        for label, color in zip(BUCKET_LABELS, BUCKET_COLORS):
            share = row[f"bucket_{label}_share_pct"]
            segment_height = chart_height * (share / 100.0)
            y_cursor -= segment_height
            parts.append(
                f'<rect x="{x_left:.2f}" y="{y_cursor:.2f}" width="{bar_width:.2f}" '
                f'height="{segment_height:.2f}" fill="{color}" stroke="{BACKGROUND_COLOR}" '
                f'stroke-width="1"/>'
            )

        parts.append(
            f'<rect x="{x_left:.2f}" y="{margin_top:.2f}" width="{bar_width:.2f}" '
            f'height="{chart_height:.2f}" fill="none" stroke="#334155" stroke-width="1.2"/>'
        )

        avg_score = row["average_sentiment_score"]
        point_y = y_from_value(avg_score)
        line_points.append(f"{x_center:.2f},{point_y:.2f}")

        parts.append(svg_text(x_center, margin_top + chart_height + 34, row["dynasty"], font_size=15, weight="600"))
        parts.append(svg_text(x_center, margin_top + chart_height + 58, f"n={format_count(row['poem_count'])}", font_size=12, fill="#64748b"))
        parts.append(f'<circle cx="{x_center:.2f}" cy="{point_y:.2f}" r="5.5" fill="{LINE_COLOR}"/>')
        parts.append(svg_text(x_center, point_y - 10, f"{avg_score:.1f}", font_size=12, weight="600", fill=LINE_COLOR))

    parts.append(
        f'<polyline fill="none" stroke="{LINE_COLOR}" stroke-width="3" '
        f'points="{" ".join(line_points)}"/>'
    )

    parts.append(
        svg_text(
            width / 2,
            height - 32,
            "Bars show the share of poems in each sentiment bucket; the line shows the dynasty average sentiment score.",
            font_size=13,
            fill="#64748b",
        )
    )
    parts.append("</svg>")

    output_path.write_text("\n".join(parts), encoding="utf-8")


def convert_svg_to_png(svg_path: Path, png_path: Path) -> None:
    """Convert the SVG chart to PNG using local macOS tools."""
    sips_path = shutil.which("sips")
    if sips_path:
        result = subprocess.run(
            [sips_path, "-s", "format", "png", str(svg_path), "--out", str(png_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode == 0 and png_path.exists():
            return

    qlmanage_path = shutil.which("qlmanage")
    if qlmanage_path:
        result = subprocess.run(
            [qlmanage_path, "-t", "-s", "2400", "-o", str(svg_path.parent), str(svg_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        quicklook_output = svg_path.parent / f"{svg_path.name}.png"
        if result.returncode == 0 and quicklook_output.exists():
            quicklook_output.replace(png_path)
            return

    raise RuntimeError(
        "Could not convert SVG to PNG with local macOS tools. Tried 'sips' and 'qlmanage'."
    )


def print_summary(
    raw_dynasty_counts: Counter,
    poem_rows: Sequence[dict],
    dynasty_rows: Sequence[dict],
    skipped_counts: Counter,
    cleaned_json_path: Path,
) -> None:
    print("\nSentiment model:")
    print("  SnowNLP (imported Chinese sentiment library)")

    print("\nDetected raw dynasty values:")
    for dynasty, count in sorted(raw_dynasty_counts.items(), key=lambda item: (-item[1], item[0].lower())):
        print(f"  {dynasty:<10} {format_count(count)}")

    print("\nNormalized dynasties in chronological order:")
    for row in dynasty_rows:
        print(
            f"  {row['dynasty']:<10} start={row['dynasty_start_year']:<4} "
            f"poems={format_count(row['poem_count']):>8} avg={row['average_sentiment_score']:.2f}"
        )

    if skipped_counts:
        print("\nSkipped records during cleaning:")
        for reason, count in skipped_counts.items():
            print(f"  {reason:<24} {format_count(count)}")
    else:
        print("\nSkipped records during cleaning: none")

    all_scores = [row["sentiment_score"] for row in poem_rows]
    print("\nOverall summary:")
    print(f"  Poems analyzed: {format_count(len(poem_rows))}")
    print(f"  Unique normalized dynasties: {len({row['dynasty'] for row in poem_rows})}")
    print(f"  Mean sentiment score: {statistics.mean(all_scores):.2f}")
    print(f"  Median sentiment score: {statistics.median(all_scores):.2f}")
    print(f"  Cleaned JSON created: {cleaned_json_path}")


def main() -> None:
    args = parse_args()
    input_path = Path(args.input_file).resolve()
    output_dir = Path(args.output_dir).resolve()
    ensure_output_dir(output_dir)

    cleaned_records, raw_dynasty_counts, skipped_counts = load_and_clean_raw_poems(input_path)

    cleaned_json_path = output_dir / f"{input_path.stem}.cleaned.json"
    poem_csv_path = output_dir / f"{input_path.stem}_poem_sentiment_scores.csv"
    dynasty_csv_path = output_dir / f"{input_path.stem}_dynasty_sentiment_summary.csv"
    svg_chart_path = output_dir / f"{input_path.stem}_sentiment_by_dynasty.svg"
    png_chart_path = output_dir / f"{input_path.stem}_sentiment_by_dynasty.png"

    # Save a cleaned JSON file first, then use that cleaned data for scoring.
    write_cleaned_json(cleaned_json_path, cleaned_records)
    cleaned_poems = load_cleaned_json(cleaned_json_path)

    scorer = SnowNLPSentimentScorer()
    poem_rows, dynasty_rows = aggregate_poems(cleaned_poems, scorer)

    write_csv(poem_csv_path, poem_rows)
    write_csv(dynasty_csv_path, dynasty_rows)
    generate_svg_chart(dynasty_rows, svg_chart_path)
    convert_svg_to_png(svg_chart_path, png_chart_path)

    print_summary(raw_dynasty_counts, poem_rows, dynasty_rows, skipped_counts, cleaned_json_path)
    print("\nSaved outputs:")
    print(f"  Cleaned JSON:       {cleaned_json_path}")
    print(f"  Poem-level CSV:     {poem_csv_path}")
    print(f"  Dynasty-level CSV:  {dynasty_csv_path}")
    print(f"  Chart SVG:          {svg_chart_path}")
    print(f"  Chart PNG:          {png_chart_path}")


if __name__ == "__main__":
    main()
