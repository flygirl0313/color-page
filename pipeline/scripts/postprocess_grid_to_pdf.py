from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def list_source_images(run_dir: Path, results_filename: str, images_subdir: str) -> list[Path]:
    results_path = run_dir / results_filename
    if results_path.exists():
        rows = read_jsonl(results_path)
        files: list[Path] = []
        for row in rows:
            for local_file in row.get("local_files", []):
                p = Path(local_file)
                if p.exists():
                    files.append(p)
        if files:
            return files

    images_dir = run_dir / images_subdir
    return sorted(images_dir.glob("*.png"))


def to_gray_clean(img: Image.Image) -> Image.Image:
    gray = img.convert("L")
    return ImageOps.autocontrast(gray, cutoff=1)


def threshold_black_white(img: Image.Image, threshold: int) -> Image.Image:
    bw = img.convert("L").point(lambda p: 255 if p >= threshold else 0, mode="1")
    return bw.convert("RGB")


def extract_content_bbox(gray_img: Image.Image, bg_threshold: int, padding_ratio: float) -> tuple[int, int, int, int]:
    mask = gray_img.point(lambda p: 255 if p < bg_threshold else 0, mode="L")
    bbox = mask.getbbox()
    if not bbox:
        return (0, 0, gray_img.width, gray_img.height)

    x0, y0, x1, y1 = bbox
    bw = x1 - x0
    bh = y1 - y0
    pad_x = int(bw * padding_ratio)
    pad_y = int(bh * padding_ratio)
    nx0 = max(0, x0 - pad_x)
    ny0 = max(0, y0 - pad_y)
    nx1 = min(gray_img.width, x1 + pad_x)
    ny1 = min(gray_img.height, y1 + pad_y)
    return (nx0, ny0, nx1, ny1)


def resize_keep_ratio(img: Image.Image, target_w: int, target_h: int, no_upscale: bool) -> Image.Image:
    canvas = Image.new("RGB", (target_w, target_h), "white")
    src_w, src_h = img.size
    scale = min(target_w / src_w, target_h / src_h)
    if no_upscale:
        scale = min(scale, 1.0)
    new_w = max(1, int(src_w * scale))
    new_h = max(1, int(src_h * scale))
    resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    x = (target_w - new_w) // 2
    y = (target_h - new_h) // 2
    canvas.paste(resized, (x, y))
    return canvas


def crop_grid(img: Image.Image, rows: int, cols: int) -> list[Image.Image]:
    crops: list[Image.Image] = []
    w, h = img.size
    for r in range(rows):
        for c in range(cols):
            x0 = int(c * w / cols)
            x1 = int((c + 1) * w / cols)
            y0 = int(r * h / rows)
            y1 = int((r + 1) * h / rows)
            crops.append(img.crop((x0, y0, x1, y1)))
    return crops


def make_a4_page(img: Image.Image, page_w: int, page_h: int, margin: int, no_upscale: bool) -> Image.Image:
    page = Image.new("RGB", (page_w, page_h), "white")
    max_w = max(1, page_w - margin * 2)
    max_h = max(1, page_h - margin * 2)
    placed = resize_keep_ratio(img, max_w, max_h, no_upscale=no_upscale)
    x = (page_w - placed.width) // 2
    y = (page_h - placed.height) // 2
    page.paste(placed, (x, y))
    return page


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--results", default="results.jsonl")
    parser.add_argument("--images-subdir", default="images")
    parser.add_argument("--grid-rows", type=int, default=2)
    parser.add_argument("--grid-cols", type=int, default=2)
    parser.add_argument("--content-bg-threshold", type=int, default=245)
    parser.add_argument("--content-padding-ratio", type=float, default=0.10)
    parser.add_argument("--bw-threshold", type=int, default=215)
    parser.add_argument("--allow-upscale", action="store_true")
    parser.add_argument("--crop-width", type=int, default=1200)
    parser.add_argument("--crop-height", type=int, default=1600)
    parser.add_argument("--a4-width", type=int, default=2480)
    parser.add_argument("--a4-height", type=int, default=3508)
    parser.add_argument("--page-margin", type=int, default=180)
    parser.add_argument("--output-subdir", default="postprocess")
    parser.add_argument("--pdf-name", default="coloring_pages_a4.pdf")
    args = parser.parse_args()

    run_dir = Path(args.run_dir).resolve()
    out_dir = run_dir / args.output_subdir
    crops_dir = out_dir / "crops"
    pages_dir = out_dir / "pages"
    out_dir.mkdir(parents=True, exist_ok=True)
    crops_dir.mkdir(parents=True, exist_ok=True)
    pages_dir.mkdir(parents=True, exist_ok=True)

    sources = list_source_images(run_dir, args.results, args.images_subdir)
    if not sources:
        raise FileNotFoundError("No source images found")

    page_images: list[Image.Image] = []
    manifest: list[dict[str, Any]] = []
    index = 0

    no_upscale = not args.allow_upscale

    for src_path in sources:
        src = Image.open(src_path).convert("RGB")
        cells = crop_grid(src, args.grid_rows, args.grid_cols)
        for cell_i, cell in enumerate(cells, start=1):
            index += 1
            gray = to_gray_clean(cell)
            bbox = extract_content_bbox(gray, bg_threshold=args.content_bg_threshold, padding_ratio=args.content_padding_ratio)
            focused = gray.crop(bbox).convert("RGB")

            crop_scaled = resize_keep_ratio(focused, args.crop_width, args.crop_height, no_upscale=no_upscale)
            crop_out = threshold_black_white(crop_scaled, threshold=args.bw_threshold)

            crop_name = f"{index:03d}_{src_path.stem}_q{cell_i}.png"
            crop_path = crops_dir / crop_name
            crop_out.save(crop_path, format="PNG")

            page_gray = make_a4_page(crop_scaled, args.a4_width, args.a4_height, args.page_margin, no_upscale=no_upscale)
            page = threshold_black_white(page_gray, threshold=args.bw_threshold)
            page_name = f"{index:03d}.png"
            page_path = pages_dir / page_name
            page.save(page_path, format="PNG")
            page_images.append(page)

            manifest.append(
                {
                    "index": index,
                    "source": str(src_path),
                    "quadrant": cell_i,
                    "bbox": [int(v) for v in bbox],
                    "crop_file": str(crop_path),
                    "page_file": str(page_path),
                }
            )

    pdf_path = out_dir / args.pdf_name
    if page_images:
        first = page_images[0].convert("RGB")
        rest = [im.convert("RGB") for im in page_images[1:]]
        first.save(pdf_path, save_all=True, append_images=rest, resolution=300)

    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {
        "run_dir": str(run_dir),
        "source_images": len(sources),
        "grid_rows": args.grid_rows,
        "grid_cols": args.grid_cols,
        "total_crops": len(manifest),
        "no_upscale": no_upscale,
        "content_bg_threshold": args.content_bg_threshold,
        "content_padding_ratio": args.content_padding_ratio,
        "bw_threshold": args.bw_threshold,
        "crops_dir": str(crops_dir),
        "pages_dir": str(pages_dir),
        "pdf": str(pdf_path),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Processed source images: {len(sources)}")
    print(f"Generated crops: {len(manifest)}")
    print(f"PDF: {pdf_path}")


if __name__ == "__main__":
    main()
