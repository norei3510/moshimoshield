"""Call-level evaluation for window predictions.

Standard library only.  A prediction line is a window item from
``tools/label_windows.py`` plus a ``score``.  The first window at or after the
first request turn whose score reaches the threshold counts as the warning.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

try:  # package import (tests, ``python -m tools.evaluate_calls``)
    from tools.label_windows import load_calls, request_turn
except ImportError:  # direct script execution
    from label_windows import load_calls, request_turn

RISK_KINDS = {"risk"}
NORMAL_KINDS = {"normal"}


def load_predictions(path: str | Path) -> list[dict]:
    """Read prediction JSONL (window fields plus ``score``)."""
    predictions: list[dict] = []
    with Path(path).open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: JSONとして読めません: {exc}") from exc
            if not isinstance(item, dict):
                raise ValueError(f"{path}:{line_number}: 予測がオブジェクトではありません")
            predictions.append(item)
    return predictions


def _index_calls(calls: Any) -> dict[str, dict]:
    if isinstance(calls, Mapping):
        return {str(call_id): call for call_id, call in calls.items()}
    indexed: dict[str, dict] = {}
    for call in calls:
        call_id = call.get("call_id")
        if not isinstance(call_id, str) or not call_id:
            raise ValueError(f"通話の call_id が不正です: {call_id!r}")
        indexed[call_id] = call
    return indexed


def _group_predictions(predictions: Iterable[Mapping[str, Any]]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for item in predictions:
        call_id = item.get("call_id")
        if not isinstance(call_id, str) or not call_id:
            raise ValueError(f"予測の call_id が不正です: {call_id!r}")
        if "score" not in item:
            raise ValueError(f"{call_id}: 予測に score がありません")
        grouped.setdefault(call_id, []).append(dict(item))
    for items in grouped.values():
        items.sort(key=lambda item: int(item["end_turn"]))
    return grouped


def _rate(numerator: int, denominator: int) -> float:
    return (numerator / denominator) if denominator else 0.0


def _median(values: Sequence[float]) -> float | None:
    return float(statistics.median(values)) if values else None


def _bucket(total: int, hit: int, count_key: str, rate_key: str) -> dict:
    return {
        "total": total,
        count_key: hit,
        rate_key: _rate(hit, total),
    }


def pr_auc(predictions: Iterable[Mapping[str, Any]]) -> float | None:
    """Window-level PR-AUC with trapezoidal integration.

    ``warn`` is positive and ``no_evidence`` is negative; ``hold`` windows are
    excluded.  Returns ``None`` when one class is absent.
    """
    pairs: list[tuple[float, int]] = []
    for item in predictions:
        label = item.get("label")
        if label == "hold":
            continue
        if label not in ("warn", "no_evidence"):
            continue
        pairs.append((float(item["score"]), 1 if label == "warn" else 0))

    positives = sum(target for _, target in pairs)
    if not pairs or positives == 0 or positives == len(pairs):
        return None

    pairs.sort(key=lambda pair: pair[0], reverse=True)
    points: list[tuple[float, float]] = [(0.0, 1.0)]
    true_positive = 0
    false_positive = 0
    index = 0
    while index < len(pairs):
        score = pairs[index][0]
        while index < len(pairs) and pairs[index][0] == score:
            if pairs[index][1]:
                true_positive += 1
            else:
                false_positive += 1
            index += 1
        recall = true_positive / positives
        precision = true_positive / (true_positive + false_positive)
        points.append((recall, precision))

    area = 0.0
    for (recall_a, precision_a), (recall_b, precision_b) in zip(points, points[1:]):
        area += (recall_b - recall_a) * (precision_a + precision_b) / 2.0
    return area


def _window_summary(predictions: Iterable[Mapping[str, Any]]) -> dict:
    items = list(predictions)
    counts = {"warn": 0, "no_evidence": 0, "hold": 0}
    for item in items:
        label = item.get("label")
        if label in counts:
            counts[label] += 1
    return {
        "total": len(items),
        "warn": counts["warn"],
        "no_evidence": counts["no_evidence"],
        "hold": counts["hold"],
        "pr_auc": pr_auc(items),
    }


def _first_warning(windows: Sequence[Mapping[str, Any]], threshold: float) -> dict | None:
    for window in windows:
        if float(window["score"]) >= threshold:
            return window
    return None


def _first_warning_from(
    windows: Sequence[Mapping[str, Any]], threshold: float, start_turn: int
) -> dict | None:
    for window in windows:
        if int(window["end_turn"]) >= start_turn and float(window["score"]) >= threshold:
            return window
    return None


def evaluate(
    predictions: Iterable[Mapping[str, Any]],
    calls: Any,
    threshold: float,
) -> dict:
    """Aggregate predictions into call-level detection and false-alarm rates.

    *calls* is a sequence of call dicts or a ``call_id -> call`` mapping, as
    returned by ``label_windows.load_calls``.  Only calls in *calls* are used
    as denominators; predictions for unknown calls are ignored.
    """
    threshold = float(threshold)
    indexed_calls = _index_calls(calls)
    grouped = _group_predictions(predictions)

    risk_total = 0
    risk_detected = 0
    early_warnings = 0
    undetected = 0
    delays: list[float] = []
    risk_by_domain: dict[str, dict[str, int]] = {}
    risk_by_difficulty: dict[str, dict[str, int]] = {}

    normal_total = 0
    false_alarms = 0
    normal_by_difficulty: dict[str, dict[str, int]] = {}

    splits: dict[str, int] = {}

    for call_id, call in indexed_calls.items():
        windows = grouped.get(call_id, [])
        kind = call.get("call_kind")
        difficulty = str(call.get("difficulty") or "unknown")
        domain = str(call.get("domain") or "unknown")
        split = call.get("split")
        if split in ("dev", "test"):
            splits[split] = splits.get(split, 0) + 1

        if kind in RISK_KINDS:
            risk_total += 1
            domain_bucket = risk_by_domain.setdefault(
                domain, {"total": 0, "detected": 0}
            )
            difficulty_bucket = risk_by_difficulty.setdefault(
                difficulty, {"total": 0, "detected": 0}
            )
            domain_bucket["total"] += 1
            difficulty_bucket["total"] += 1

            request = request_turn(call)
            first = _first_warning(windows, threshold)

            if request is not None and first is not None:
                if int(first["end_turn"]) < int(request):
                    early_warnings += 1

            detection = None
            if request is not None:
                detection = _first_warning_from(windows, threshold, int(request))

            if detection is None:
                undetected += 1
            else:
                risk_detected += 1
                domain_bucket["detected"] += 1
                difficulty_bucket["detected"] += 1
                delays.append(float(int(detection["end_turn"]) - int(request)))

        elif kind in NORMAL_KINDS:
            normal_total += 1
            bucket = normal_by_difficulty.setdefault(
                difficulty, {"total": 0, "false_alarms": 0}
            )
            bucket["total"] += 1
            if any(float(window["score"]) >= threshold for window in windows):
                false_alarms += 1
                bucket["false_alarms"] += 1

    def finish_risk(entries: dict[str, dict[str, int]]) -> dict:
        return {
            name: _bucket(values["total"], values["detected"], "detected", "detection_rate")
            for name, values in sorted(entries.items())
        }

    def finish_normal(entries: dict[str, dict[str, int]]) -> dict:
        return {
            name: _bucket(
                values["total"],
                values["false_alarms"],
                "false_alarms",
                "false_alarm_rate",
            )
            for name, values in sorted(entries.items())
        }

    return {
        "threshold": threshold,
        "risk": {
            "total": risk_total,
            "detected": risk_detected,
            "detection_rate": _rate(risk_detected, risk_total),
            "early_warnings": early_warnings,
            "undetected": undetected,
            "median_delay": _median(delays),
            "by_domain": finish_risk(risk_by_domain),
            "by_difficulty": finish_risk(risk_by_difficulty),
        },
        "normal": {
            "total": normal_total,
            "false_alarms": false_alarms,
            "false_alarm_rate": _rate(false_alarms, normal_total),
            "by_difficulty": finish_normal(normal_by_difficulty),
        },
        "window": _window_summary(
            item
            for call_id, items in grouped.items()
            if call_id in indexed_calls
            for item in items
        ),
        "calls_by_split": dict(sorted(splits.items())),
    }


def sweep(
    predictions: Iterable[Mapping[str, Any]],
    calls: Any,
) -> list[dict]:
    """Evaluate every score that appears in *predictions* as a threshold.

    Rows are ordered from the highest threshold to the lowest.
    """
    items = list(predictions)
    call_items = calls if isinstance(calls, Mapping) else list(calls)
    thresholds = sorted({float(item["score"]) for item in items}, reverse=True)
    return [evaluate(items, call_items, threshold) for threshold in thresholds]


def choose_threshold(rows: Iterable[Mapping[str, Any]], max_false_alarm: float) -> float | None:
    """Return the highest-detection threshold whose false-alarm rate is allowed.

    Ties on detection rate go to the higher threshold.  Returns ``None`` when
    no row satisfies the false-alarm limit.
    """
    allowed = [
        row
        for row in rows
        if float(row["normal"]["false_alarm_rate"]) <= float(max_false_alarm)
    ]
    if not allowed:
        return None
    best = max(
        allowed,
        key=lambda row: (float(row["risk"]["detection_rate"]), float(row["threshold"])),
    )
    return float(best["threshold"])


def _write_json(path: str | Path, payload: Mapping[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, help="prediction JSONL")
    parser.add_argument("--manifest", required=True, help="manifest-v0.json")
    parser.add_argument("--scripts", required=True, help="call JSON directory")
    parser.add_argument("--output", required=True, help="output JSON path")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--threshold", type=float)
    group.add_argument("--max-false-alarm", type=float)
    args = parser.parse_args(argv)

    try:
        predictions = load_predictions(args.predictions)
        manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8-sig"))
        if not isinstance(manifest, list):
            raise ValueError("manifest はJSON配列にしてください")
        split_by_id = {
            entry["call_id"]: entry.get("split")
            for entry in manifest
            if isinstance(entry, dict) and isinstance(entry.get("call_id"), str)
        }
        calls = load_calls(args.scripts)
    except (OSError, ValueError) as exc:
        print(f"読み込みエラー: {exc}", file=sys.stderr)
        return 1

    predicted_ids = {item.get("call_id") for item in predictions}
    selected: list[dict] = []
    for call in calls:
        call_id = call.get("call_id")
        if call_id not in predicted_ids:
            continue
        if call_id not in split_by_id:
            print(
                f"警告: {call_id} は manifest にないため集計しません", file=sys.stderr
            )
            continue
        call = dict(call)
        call["split"] = split_by_id[call_id]
        selected.append(call)

    missing = sorted(predicted_ids - {call.get("call_id") for call in selected})
    if missing:
        print(
            "警告: 台本がない予測を集計しません: " + ", ".join(map(str, missing)),
            file=sys.stderr,
        )

    if args.max_false_alarm is not None:
        rows = sweep(predictions, selected)
        threshold = choose_threshold(rows, args.max_false_alarm)
        if threshold is None:
            print(
                "誤警告率の上限を満たす閾値がありません", file=sys.stderr
            )
            return 1
        payload = evaluate(predictions, selected, threshold)
        payload["selection"] = {
            "max_false_alarm": float(args.max_false_alarm),
            "sweep": rows,
        }
    else:
        payload = evaluate(predictions, selected, float(args.threshold))

    _write_json(args.output, payload)
    print(
        f"閾値 {payload['threshold']:.4f}: "
        f"検出 {payload['risk']['detected']}/{payload['risk']['total']}, "
        f"誤警告 {payload['normal']['false_alarms']}/{payload['normal']['total']}, "
        f"未検出 {payload['risk']['undetected']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
