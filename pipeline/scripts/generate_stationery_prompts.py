from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def load_lines(file_path: Path) -> list[str]:
    return [line.strip() for line in file_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def chunked(items: list[str], size: int) -> list[list[str]]:
    return [items[i:i + size] for i in range(0, len(items), size) if len(items[i:i + size]) == size]


def build_prompt(template: str, picked: list[str]) -> str:
    return template.format(obj1=picked[0], obj2=picked[1], obj3=picked[2], obj4=picked[3])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--theme-dir",
        default=str(Path(__file__).resolve().parents[1] / "themes" / "stationery"),
        help="Path to theme directory",
    )
    args = parser.parse_args()

    theme_dir = Path(args.theme_dir).resolve()
    config = json.loads((theme_dir / "config.json").read_text(encoding="utf-8"))

    items = load_lines(theme_dir / config["items_file"])
    template = (theme_dir / config["template_file"]).read_text(encoding="utf-8")
    negative_prompt = (theme_dir / config["negative_prompt_file"]).read_text(encoding="utf-8").strip()

    items_per_prompt = int(config["items_per_prompt"])
    prompts_to_generate = int(config["prompts_to_generate"])
    seed = int(config["seed"])

    if len(items) < items_per_prompt:
        raise ValueError("items 数量不足，无法生成 1 条 prompt")

    random.seed(seed)
    shuffled = items[:]
    random.shuffle(shuffled)

    groups = chunked(shuffled, items_per_prompt)
    if len(groups) < prompts_to_generate:
        raise ValueError(
            f"items 不足以生成 {prompts_to_generate} 条不重复 prompt，当前最多 {len(groups)} 条"
        )

    groups = groups[:prompts_to_generate]
    output_dir = theme_dir / config["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    jsonl_path = output_dir / "prompts.jsonl"
    txt_path = output_dir / "prompts.txt"

    jsonl_rows = []
    txt_rows = []

    for idx, picked in enumerate(groups, start=1):
        prompt = build_prompt(template, picked)
        row = {
            "id": idx,
            "theme": config["theme"],
            "items": picked,
            "prompt": prompt,
            "negative_prompt": negative_prompt,
        }
        jsonl_rows.append(json.dumps(row, ensure_ascii=False))
        txt_rows.append(f"## Prompt {idx}\n{prompt}\n\nNegative:\n{negative_prompt}\n")

    jsonl_path.write_text("\n".join(jsonl_rows) + "\n", encoding="utf-8")
    txt_path.write_text("\n".join(txt_rows), encoding="utf-8")

    print(f"Generated {len(groups)} prompts")
    print(f"JSONL: {jsonl_path}")
    print(f"TXT:   {txt_path}")


if __name__ == "__main__":
    main()
