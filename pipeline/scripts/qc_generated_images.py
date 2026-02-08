from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from PIL import Image


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


def measure_image(
    path: Path,
    color_delta_threshold: int,
    white_threshold: int,
    dark_threshold: int,
    grid_rows: int,
    grid_cols: int,
) -> dict[str, Any]:
    img = Image.open(path).convert("RGB")
    pixels = list(img.getdata())
    total = len(pixels)
    if total == 0:
        return {"color_ratio": 1.0, "white_ratio": 0.0, "dark_ratio": 0.0}

    color_count = 0
    color_nonwhite_count = 0
    nonwhite_count = 0
    white_count = 0
    dark_count = 0

    for r, g, b in pixels:
        max_c = max(r, g, b)
        min_c = min(r, g, b)
        if (max_c - min_c) >= color_delta_threshold:
            color_count += 1
        is_white = r >= white_threshold and g >= white_threshold and b >= white_threshold
        if not is_white:
            nonwhite_count += 1
            if (max_c - min_c) >= color_delta_threshold:
                color_nonwhite_count += 1
        if is_white:
            white_count += 1
        if r <= dark_threshold and g <= dark_threshold and b <= dark_threshold:
            dark_count += 1

    quadrant_dark_ratios: list[float] = []
    if grid_rows > 0 and grid_cols > 0:
        for row in range(grid_rows):
            for col in range(grid_cols):
                x0 = int(col * img.width / grid_cols)
                x1 = int((col + 1) * img.width / grid_cols)
                y0 = int(row * img.height / grid_rows)
                y1 = int((row + 1) * img.height / grid_rows)
                total_q = max((x1 - x0) * (y1 - y0), 1)
                dark_q = 0
                for y in range(y0, y1):
                    for x in range(x0, x1):
                        r, g, b = img.getpixel((x, y))
                        if r <= dark_threshold and g <= dark_threshold and b <= dark_threshold:
                            dark_q += 1
                quadrant_dark_ratios.append(dark_q / total_q)

    return {
        "color_ratio": color_count / total,
        "color_nonwhite_ratio": (color_nonwhite_count / nonwhite_count) if nonwhite_count else 0.0,
        "white_ratio": white_count / total,
        "dark_ratio": dark_count / total,
        "quadrant_dark_ratios": quadrant_dark_ratios,
    }


def evaluate(
    metrics: dict[str, Any],
    max_color_ratio: float,
    max_color_nonwhite_ratio: float,
    min_white_ratio: float,
    dark_ratio_min: float,
    dark_ratio_max: float,
    quadrant_dark_min: float,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if metrics["color_ratio"] > max_color_ratio:
        reasons.append("too_colorful")
    if metrics["color_nonwhite_ratio"] > max_color_nonwhite_ratio:
        reasons.append("too_colorful_on_lines")
    if metrics["white_ratio"] < min_white_ratio:
        reasons.append("background_not_clean")
    if metrics["dark_ratio"] < dark_ratio_min:
        reasons.append("line_too_light_or_blank")
    if metrics["dark_ratio"] > dark_ratio_max:
        reasons.append("line_too_dense")
    for idx, q_dark_ratio in enumerate(metrics.get("quadrant_dark_ratios", []), start=1):
        if q_dark_ratio < quadrant_dark_min:
            reasons.append(f"missing_or_too_small_element_q{idx}")
    return len(reasons) == 0, reasons


def main() -> None:
    parser = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--run-dir", required=True, help="Path to replicate run dir")
    parser.add_argument("--results", default="results.jsonl", help="Results filename under run dir")
    parser.add_argument("--max-color-ratio", type=float, default=0.015)
    parser.add_argument("--max-color-nonwhite-ratio", type=float, default=0.02)
    parser.add_argument("--min-white-ratio", type=float, default=0.75)
    parser.add_argument("--dark-ratio-min", type=float, default=0.01)
    parser.add_argument("--dark-ratio-max", type=float, default=0.20)
    parser.add_argument("--grid-rows", type=int, default=2)
    parser.add_argument("--grid-cols", type=int, default=2)
    parser.add_argument("--quadrant-dark-min", type=float, default=0.01)
    parser.add_argument("--color-delta-threshold", type=int, default=14)
    parser.add_argument("--white-threshold", type=int, default=245)
    parser.add_argument("--dark-threshold", type=int, default=45)
    args = parser.parse_args()

    run_dir = Path(args.run_dir).resolve()
    if not run_dir.is_dir():
        raise FileNotFoundError(f"run dir not found: {run_dir}")

    results_path = run_dir / args.results
    rows = read_jsonl(results_path)

    qc_rows: list[dict[str, Any]] = []
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for row in rows:
        files = row.get("local_files", [])
        if not files:
            report = {**row, "qc_pass": False, "qc_reasons": ["missing_local_file"], "qc_metrics": {}}
            qc_rows.append(report)
            rejected.append(report)
            continue

        image_path = Path(files[0])
        if not image_path.exists():
            report = {**row, "qc_pass": False, "qc_reasons": ["file_not_found"], "qc_metrics": {}}
            qc_rows.append(report)
            rejected.append(report)
            continue

        metrics = measure_image(
            image_path,
            color_delta_threshold=args.color_delta_threshold,
            white_threshold=args.white_threshold,
            dark_threshold=args.dark_threshold,
            grid_rows=args.grid_rows,
            grid_cols=args.grid_cols,
        )
        qc_pass, reasons = evaluate(
            metrics,
            max_color_ratio=args.max_color_ratio,
            max_color_nonwhite_ratio=args.max_color_nonwhite_ratio,
            min_white_ratio=args.min_white_ratio,
            dark_ratio_min=args.dark_ratio_min,
            dark_ratio_max=args.dark_ratio_max,
            quadrant_dark_min=args.quadrant_dark_min,
        )
        report = {**row, "qc_pass": qc_pass, "qc_reasons": reasons, "qc_metrics": metrics}
        qc_rows.append(report)
        if qc_pass:
            accepted.append(report)
        else:
            rejected.append(report)

    qc_dir = run_dir / "qc"
    qc_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(qc_dir / "qc_report.jsonl", qc_rows)
    write_jsonl(qc_dir / "accepted.jsonl", accepted)
    write_jsonl(qc_dir / "rejected.jsonl", rejected)

    summary = {
        "run_dir": str(run_dir),
        "total": len(qc_rows),
        "accepted": len(accepted),
        "rejected": len(rejected),
        "thresholds": {
            "max_color_ratio": args.max_color_ratio,
            "max_color_nonwhite_ratio": args.max_color_nonwhite_ratio,
            "min_white_ratio": args.min_white_ratio,
            "dark_ratio_min": args.dark_ratio_min,
            "dark_ratio_max": args.dark_ratio_max,
            "grid_rows": args.grid_rows,
            "grid_cols": args.grid_cols,
            "quadrant_dark_min": args.quadrant_dark_min,
            "color_delta_threshold": args.color_delta_threshold,
            "white_threshold": args.white_threshold,
            "dark_threshold": args.dark_threshold,
        },
    }
    (qc_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"QC done: total={summary['total']} accepted={summary['accepted']} rejected={summary['rejected']}")
    print(f"QC dir: {qc_dir}")


if __name__ == "__main__":
    main()
