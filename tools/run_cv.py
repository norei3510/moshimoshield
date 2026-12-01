"""Run the three dev folds sequentially and concatenate out-of-fold predictions.

Standard library plus ``subprocess``.  Only one training process runs at a
time.  Each fold writes to its own working directory.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def _fold_command(args, fold_index: int, fold_dir: Path) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "tools.train_classifier",
        "--windows",
        str(Path(args.windows).resolve()),
        "--manifest",
        str(Path(args.manifest).resolve()),
        "--model",
        args.model,
        "--output-dir",
        str(fold_dir.resolve()),
        "--fold",
        str(fold_index),
        "--epochs",
        str(args.epochs),
        "--lr",
        str(args.lr),
        "--batch-size",
        str(args.batch_size),
        "--max-length",
        str(args.max_length),
        "--seed",
        str(args.seed),
    ]
    if args.fp16:
        command.append("--fp16")
    if args.max_steps is not None:
        command.extend(["--max-steps", str(args.max_steps)])
    if args.extra_train:
        command.extend(["--extra-train", *args.extra_train])
    if args.extra_windows:
        command.extend(["--extra-windows", *args.extra_windows])
    return command


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", required=True, help="window JSONL")
    parser.add_argument("--manifest", required=True, help="manifest-v0.json")
    parser.add_argument("--output", required=True, help="oof-predictions.jsonl")
    parser.add_argument(
        "--work-dir",
        default=None,
        help="per-fold directory (default: <output parent>/cv-work)",
    )
    parser.add_argument("--model", default="tohoku-nlp/bert-base-japanese-v3")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument(
        "--extra-train",
        nargs="*",
        default=[],
        help="add these dev window files to the training set",
    )
    parser.add_argument(
        "--extra-windows",
        nargs="*",
        default=[],
        help="also predict these window files; written next to --output as <stem>-<folder>.jsonl",
    )
    args = parser.parse_args(argv)

    output = Path(args.output)
    work_dir = Path(args.work_dir) if args.work_dir else output.parent / "cv-work"
    work_dir.mkdir(parents=True, exist_ok=True)

    labels = [Path(path).parent.name for path in args.extra_windows]
    extra_rows: dict[str, list[dict]] = {label: [] for label in labels}
    rows: list[dict] = []
    for fold_index in range(3):
        fold_dir = work_dir / f"fold{fold_index}"
        command = _fold_command(args, fold_index, fold_dir)
        print(f"fold {fold_index}: {' '.join(command)}")
        completed = subprocess.run(command, cwd=ROOT)
        if completed.returncode != 0:
            print(f"fold {fold_index} が失敗しました", file=sys.stderr)
            return completed.returncode
        predictions = fold_dir / "predictions.jsonl"
        if not predictions.is_file():
            print(f"fold {fold_index} の予測がありません: {predictions}", file=sys.stderr)
            return 1
        with predictions.open("r", encoding="utf-8-sig") as stream:
            for line in stream:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        for label in labels:
            with (fold_dir / f"predictions-{label}.jsonl").open(encoding="utf-8") as stream:
                extra_rows[label].extend(json.loads(line) for line in stream if line.strip())

    output.parent.mkdir(parents=True, exist_ok=True)
    for label, values in extra_rows.items():
        extra_output = output.with_name(f"{output.stem}-{label}.jsonl")
        with extra_output.open("w", encoding="utf-8", newline="\n") as stream:
            for row in values:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"追加の予測: {len(values)} 窓 -> {extra_output}")

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(output)
    print(f"OOF予測: {len(rows)} 窓 -> {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
