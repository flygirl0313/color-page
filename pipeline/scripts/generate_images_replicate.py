from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
import urllib.error
from datetime import datetime
from pathlib import Path
from typing import Any


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


def request_json(method: str, url: str, token: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url=url, data=data, method=method)
    req.add_header("Authorization", f"Bearer {token}")
    req.add_header("Content-Type", "application/json")
    req.add_header("Accept", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code} {e.reason}: {body}") from e


def download_file(url: str, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, output_path)


def build_input(row: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    payload = dict(config.get("input_defaults", {}))
    mapping = config.get("input_field_mapping", {})

    prompt_key = mapping.get("prompt", "prompt")
    payload[prompt_key] = row["prompt"]

    neg_key = mapping.get("negative_prompt")
    if neg_key and row.get("negative_prompt"):
        payload[neg_key] = row["negative_prompt"]

    return payload


def poll_prediction(get_url: str, token: str, timeout_seconds: int, interval_seconds: int) -> dict[str, Any]:
    started = time.time()
    while True:
        pred = request_json("GET", get_url, token)
        status = pred.get("status")
        if status in {"succeeded", "failed", "canceled"}:
            return pred
        if time.time() - started > timeout_seconds:
            raise TimeoutError(f"prediction timeout: {get_url}")
        time.sleep(interval_seconds)


def normalize_output_urls(output: Any) -> list[str]:
    if output is None:
        return []
    if isinstance(output, str):
        return [output]
    if isinstance(output, list):
        return [x for x in output if isinstance(x, str)]
    return []


def build_prediction_target(config: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    model = str(config.get("model", "")).strip()
    if model and "/" in model:
        owner, name = model.split("/", 1)
        return f"https://api.replicate.com/v1/models/{owner}/{name}/predictions", {}

    version = str(config.get("version", "")).strip()
    if version:
        return "https://api.replicate.com/v1/predictions", {"version": version}

    raise ValueError("config 需要 model(owner/name) 或 version")


def main() -> None:
    parser = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    parser.add_argument(
        "--config",
        default=str(root / "configs" / "replicate.stationery.json"),
        help="Replicate config path",
    )
    parser.add_argument(
        "--prompts",
        default=str(root / "themes" / "stationery" / "generated_prompts" / "prompts.jsonl"),
        help="Input prompts jsonl path",
    )
    parser.add_argument("--limit", type=int, default=0, help="Only run first N prompts (0 = all)")
    parser.add_argument("--dry-run", action="store_true", help="Only render request payloads")
    parser.add_argument("--run-qc", action="store_true", help="Run QC after images are generated")
    parser.add_argument("--qc-max-color-ratio", type=float, default=0.015)
    parser.add_argument("--qc-max-color-nonwhite-ratio", type=float, default=0.02)
    parser.add_argument("--qc-min-white-ratio", type=float, default=0.75)
    parser.add_argument("--qc-dark-ratio-min", type=float, default=0.01)
    parser.add_argument("--qc-dark-ratio-max", type=float, default=0.20)
    parser.add_argument("--qc-grid-rows", type=int, default=2)
    parser.add_argument("--qc-grid-cols", type=int, default=2)
    parser.add_argument("--qc-quadrant-dark-min", type=float, default=0.01)
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    prompts_path = Path(args.prompts).resolve()

    config = read_json(config_path)
    rows = read_jsonl(prompts_path)
    if args.limit and args.limit > 0:
        rows = rows[: args.limit]

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = root / "runs" / f"replicate_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)

    prediction_url, create_payload_base = build_prediction_target(config)

    request_rows: list[dict[str, Any]] = []
    for row in rows:
        request_rows.append(
            {
                "id": row.get("id"),
                "theme": row.get("theme"),
                "items": row.get("items", []),
                "model": config.get("model"),
                "version": config.get("version"),
                "input": build_input(row, config),
            }
        )

    write_jsonl(run_dir / "request_payloads.jsonl", request_rows)

    if args.dry_run:
        print(f"Dry run complete: {len(request_rows)} payloads")
        print(f"Run dir: {run_dir}")
        return

    token = os.getenv("REPLICATE_API_TOKEN", "").strip()
    if not token:
        raise EnvironmentError("Missing REPLICATE_API_TOKEN")

    timeout_seconds = int(config.get("timeout_seconds", 420))
    interval_seconds = int(config.get("poll_interval_seconds", 2))

    result_rows: list[dict[str, Any]] = []
    for req_row in request_rows:
        create_payload = dict(create_payload_base)
        create_payload["input"] = req_row["input"]
        created = request_json("POST", prediction_url, token, create_payload)
        pred_id = created.get("id")
        get_url = created.get("urls", {}).get("get")
        if not pred_id or not get_url:
            raise RuntimeError(f"Invalid create response: {created}")

        final_pred = poll_prediction(get_url, token, timeout_seconds, interval_seconds)
        output_urls = normalize_output_urls(final_pred.get("output"))

        local_files: list[str] = []
        for idx, file_url in enumerate(output_urls, start=1):
            local_path = run_dir / "images" / f"{req_row['id']}_{pred_id}_{idx}.png"
            download_file(file_url, local_path)
            local_files.append(str(local_path))

        result_rows.append(
            {
                "id": req_row["id"],
                "theme": req_row["theme"],
                "items": req_row["items"],
                "prediction_id": pred_id,
                "status": final_pred.get("status"),
                "error": final_pred.get("error"),
                "output_urls": output_urls,
                "local_files": local_files,
                "metrics": final_pred.get("metrics"),
            }
        )

    write_jsonl(run_dir / "results.jsonl", result_rows)
    print(f"Completed {len(result_rows)} predictions")
    print(f"Run dir: {run_dir}")

    if args.run_qc:
        qc_script = root / "scripts" / "qc_generated_images.py"
        subprocess.run(
            [
                sys.executable,
                str(qc_script),
                "--run-dir",
                str(run_dir),
                "--max-color-ratio",
                str(args.qc_max_color_ratio),
                "--min-white-ratio",
                str(args.qc_min_white_ratio),
                "--max-color-nonwhite-ratio",
                str(args.qc_max_color_nonwhite_ratio),
                "--dark-ratio-min",
                str(args.qc_dark_ratio_min),
                "--dark-ratio-max",
                str(args.qc_dark_ratio_max),
                "--grid-rows",
                str(args.qc_grid_rows),
                "--grid-cols",
                str(args.qc_grid_cols),
                "--quadrant-dark-min",
                str(args.qc_quadrant_dark_min),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
