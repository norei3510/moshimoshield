"""Summarize fictional call scripts by call kind and domain.

Standard library only. Reads the same ``*.json`` scripts as ``label_windows``.
"""
from __future__ import annotations

import argparse
import json
import sys

from tools.label_windows import load_calls

LABEL_KEYS = ("evidence", "hold", "none")


def _label_counts(calls: list[dict]) -> dict[str, int]:
    counts = {key: 0 for key in LABEL_KEYS}
    for call in calls:
        for turn in call.get("turns") or []:
            label = turn.get("label")
            if label in counts:
                counts[label] += 1
    return counts


def _aggregate(calls: list[dict]) -> dict:
    turn_counts = [len(call.get("turns") or []) for call in calls]
    return {
        "calls": len(calls),
        "turns_min": min(turn_counts),
        "turns_mean": round(sum(turn_counts) / len(turn_counts), 2),
        "turns_max": max(turn_counts),
        "labels": _label_counts(calls),
    }


def summarize(calls: list[dict]) -> dict:
    """Return counts grouped by ``call_kind`` and by ``domain``, keys sorted."""
    summary: dict[str, dict] = {"by_kind": {}, "by_domain": {}}

    for field, target in (("call_kind", "by_kind"), ("domain", "by_domain")):
        groups: dict[str, list[dict]] = {}
        for call in calls:
            groups.setdefault(call[field], []).append(call)
        summary[target] = {key: _aggregate(groups[key]) for key in sorted(groups)}

    return summary


def _table(title: str, name: str, rows: dict) -> list[str]:
    lines = [
        f"## {title}",
        "",
        f"| {name} | calls | turns_min | turns_mean | turns_max "
        "| evidence | hold | none |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for key in sorted(rows):
        row = rows[key]
        labels = row["labels"]
        lines.append(
            "| "
            + " | ".join(
                [
                    str(key),
                    str(row["calls"]),
                    str(row["turns_min"]),
                    f"{row['turns_mean']:.2f}",
                    str(row["turns_max"]),
                    str(labels["evidence"]),
                    str(labels["hold"]),
                    str(labels["none"]),
                ]
            )
            + " |"
        )
    return lines


def render(summary: dict) -> str:
    """Return the summary as two Markdown tables."""
    lines = ["# 台本の統計", ""]
    for title, name, rows in (
        ("種類別", "call_kind", summary.get("by_kind") or {}),
        ("分野別", "domain", summary.get("by_domain") or {}),
    ):
        lines.extend(_table(title, name, rows))
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Summarize fictional call scripts by kind and domain."
    )
    parser.add_argument("--dir", default="data/scripts/v0", help="script JSON directory")
    parser.add_argument(
        "--json", action="store_true", help="print the summary as JSON instead of tables"
    )
    args = parser.parse_args(argv)

    try:
        calls = load_calls(args.dir)
    except (OSError, ValueError) as exc:
        print(f"読み込みエラー: {exc}", file=sys.stderr)
        return 1

    if not calls:
        print(f"台本が0件です: {args.dir}", file=sys.stderr)
        return 2

    summary = summarize(calls)
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(render(summary), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
