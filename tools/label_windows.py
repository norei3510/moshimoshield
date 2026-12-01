"""Validate fictional call scripts and build labeling input windows.

Standard library only. No model, network, audio, or transcript access.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

SPEAKERS = {"caller", "callee"}
SPEAKER_LABELS = {"caller": "かけた側", "callee": "受けた側"}
LABEL_NAMES = {"evidence": "根拠", "hold": "保留", "none": ""}
TAG_NAMES = {
    "money_action": "金銭操作",
    "credential_request": "番号の聞き出し",
    "channel_shift": "別経路へ誘導",
    "secrecy": "口止め",
    "urgency_threat": "急がせる・脅す",
}
LABELS = {"evidence", "hold", "none"}
REASON_TAGS = {
    "money_action",
    "credential_request",
    "channel_shift",
    "secrecy",
    "urgency_threat",
}
REQUEST_TAGS = {"money_action", "credential_request", "channel_shift"}
DOMAINS = {"nise_police", "kakuu_seikyu", "kanpukin", "other_scheme", "normal"}  # other_scheme: OOD set only
CALL_KINDS = {"risk", "normal"}
DIFFICULTIES = {"typical", "hard_negative", "plain"}
SOURCES = {"fictional_ai_draft", "fictional_ood_draft"}
REVIEW_STATUSES = {"ai_draft"}

REQUIRED_FIELDS = (
    "call_id",
    "series_id",
    "domain",
    "call_kind",
    "difficulty",
    "source",
    "review_status",
    "turns",
)
TURN_FIELDS = ("turn", "speaker", "text", "label", "reasons", "context_from")


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def load_calls(directory: str | Path) -> list[dict]:
    """Read every ``*.json`` call file in *directory*, sorted by file name."""
    path = Path(directory)
    if not path.is_dir():
        raise ValueError(f"入力ディレクトリがありません: {path}")
    calls = []
    for file in sorted(path.glob("*.json")):
        try:
            data = json.loads(file.read_text(encoding="utf-8-sig"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{file.name}: JSONとして読めません: {exc}") from exc
        calls.append(data)
    return calls


def validate_call(call: Any) -> list[str]:
    """Return a list of human-readable problems. An empty list means valid."""
    if not isinstance(call, dict):
        return ["通話データがオブジェクトではありません"]

    problems: list[str] = []
    for key in REQUIRED_FIELDS:
        if key not in call:
            problems.append(f"必須項目がありません: {key}")

    for key in ("call_id", "series_id"):
        if key in call and (not isinstance(call[key], str) or not call[key].strip()):
            problems.append(f"{key} は空でない文字列にしてください")

    for key, allowed in (
        ("domain", DOMAINS),
        ("call_kind", CALL_KINDS),
        ("difficulty", DIFFICULTIES),
        ("source", SOURCES),
        ("review_status", REVIEW_STATUSES),
    ):
        if key in call and call[key] not in allowed:
            problems.append(f"{key} が不正です: {call[key]!r}")

    turns = call.get("turns")
    if not isinstance(turns, list) or not turns:
        problems.append("turns は1件以上のリストにしてください")
        turns = []

    evidence_seen = False
    request_tags: set[str] = set()

    for position, turn in enumerate(turns, 1):
        where = f"{position}番目の発話"
        if not isinstance(turn, dict):
            problems.append(f"{where}がオブジェクトではありません")
            continue

        for key in TURN_FIELDS:
            if key not in turn:
                problems.append(f"{where}: 必須項目がありません: {key}")

        if "turn" in turn:
            if not _is_int(turn["turn"]):
                problems.append(f"{where}: turn は整数にしてください")
            elif turn["turn"] != position:
                problems.append(
                    f"{where}: turn は1から連番にしてください"
                    f"（{turn['turn']} ではなく {position}）"
                )

        if "speaker" in turn and turn["speaker"] not in SPEAKERS:
            problems.append(f"{where}: speaker が不正です: {turn['speaker']!r}")

        if "text" in turn and (
            not isinstance(turn["text"], str) or not turn["text"].strip()
        ):
            problems.append(f"{where}: text は空でない文字列にしてください")

        label = turn.get("label")
        if "label" in turn and label not in LABELS:
            problems.append(f"{where}: label が不正です: {label!r}")

        if "reasons" in turn:
            reasons = turn["reasons"]
            if not isinstance(reasons, list):
                problems.append(f"{where}: reasons はリストにしてください")
            else:
                for tag in reasons:
                    if not isinstance(tag, str) or tag not in REASON_TAGS:
                        problems.append(f"{where}: 未知の理由タグです: {tag!r}")
                valid_tags = {
                    tag
                    for tag in reasons
                    if isinstance(tag, str) and tag in REASON_TAGS
                }
                if label == "evidence":
                    if not valid_tags:
                        problems.append(
                            f"{where}: evidence には理由タグが1つ以上必要です"
                        )
                    request_tags |= valid_tags & REQUEST_TAGS
                elif label in ("none", "hold") and reasons:
                    problems.append(f"{where}: {label} の reasons は空にしてください")

        if label == "evidence":
            evidence_seen = True
            context = turn.get("context_from")
            if context is not None and (
                not _is_int(context) or context < 1 or context > position
            ):
                problems.append(
                    f"{where}: context_from は1以上この発話番号以下にしてください"
                )
        elif label in ("none", "hold") and turn.get("context_from") is not None:
            problems.append(f"{where}: {label} の context_from は null にしてください")

    kind = call.get("call_kind")
    domain = call.get("domain")

    if kind == "risk":
        if not request_tags & REQUEST_TAGS:
            problems.append(
                "risk には要求タグ（money_action, credential_request, "
                "channel_shift）を1つ以上付けてください"
            )
    elif kind == "normal" and evidence_seen:
        problems.append("normal に evidence を置けません")

    if kind in CALL_KINDS and domain in DOMAINS:
        if (kind == "normal") != (domain == "normal"):
            problems.append(f"call_kind={kind} と domain={domain} が整合しません")

    return problems


def validate_manifest(calls: list[dict], manifest: Any) -> list[str]:
    """Check call files against the manifest.

    The checks are: every manifest entry has a call file, the call attributes
    match the manifest, each call has ``target_turns`` ±1 turns, and one
    ``series_id`` is not split across different ``split`` values.
    """
    problems: list[str] = []
    if not isinstance(manifest, list):
        return ["manifest はリストにしてください"]

    calls_by_id: dict[str, dict] = {}
    for index, call in enumerate(calls, 1):
        if not isinstance(call, dict):
            continue
        call_id = call.get("call_id")
        if not isinstance(call_id, str) or not call_id.strip():
            continue
        if call_id in calls_by_id:
            problems.append(f"call_id が重複しています: {call_id}")
        else:
            calls_by_id[call_id] = call

    manifest_by_id: dict[str, dict] = {}
    series_splits: dict[str, set[str]] = {}
    for index, entry in enumerate(manifest, 1):
        if not isinstance(entry, dict):
            problems.append(f"manifest {index}件目がオブジェクトではありません")
            continue
        call_id = entry.get("call_id")
        if not isinstance(call_id, str) or not call_id.strip():
            problems.append(f"manifest {index}件目: call_id がありません")
            continue
        if call_id in manifest_by_id:
            problems.append(f"manifest の call_id が重複しています: {call_id}")
            continue
        manifest_by_id[call_id] = entry
        series_id = entry.get("series_id")
        split = entry.get("split")
        if isinstance(series_id, str) and isinstance(split, str):
            series_splits.setdefault(series_id, set()).add(split)

    for call_id, entry in manifest_by_id.items():
        call = calls_by_id.get(call_id)
        if call is None:
            problems.append(f"{call_id}: 台本ファイルがありません")
            continue

        for key in ("series_id", "domain", "difficulty"):
            if call.get(key) != entry.get(key):
                problems.append(
                    f"{call_id}: {key} が manifest と一致しません"
                    f"（台本 {call.get(key)!r} / manifest {entry.get(key)!r}）"
                )

        expected_kind = "normal" if entry.get("domain") == "normal" else "risk"
        if call.get("call_kind") != expected_kind:
            problems.append(
                f"{call_id}: call_kind が manifest の domain と一致しません"
                f"（台本 {call.get('call_kind')!r} / 期待 {expected_kind!r}）"
            )

        target = entry.get("target_turns")
        if not _is_int(target) or target < 1:
            problems.append(
                f"{call_id}: manifest の target_turns が不正です: {target!r}"
            )
            continue
        turns = call.get("turns")
        if not isinstance(turns, list):
            problems.append(f"{call_id}: turns がリストではありません")
            continue
        if abs(len(turns) - target) > 1:
            problems.append(
                f"{call_id}: 発話数 {len(turns)} が target_turns {target} の±1を外れています"
            )

    for call_id in calls_by_id:
        if call_id not in manifest_by_id:
            problems.append(f"{call_id}: manifest にない台本ファイルです")

    for series_id, splits in sorted(series_splits.items()):
        if len(splits) > 1:
            problems.append(
                f"series_id {series_id} が複数の split に分かれています: "
                f"{', '.join(sorted(splits))}"
            )

    return problems


def _format_turn(turn: dict) -> str:
    # Speech recognition gives no speaker labels, so training text must not have them.
    return str(turn.get("text", ""))


def request_turn(call: dict) -> int | None:
    """Return the first turn number carrying a request tag (t_request in turns)."""
    for turn in call.get("turns") or []:
        if turn.get("label") == "evidence" and REQUEST_TAGS & set(turn.get("reasons") or []):
            return turn.get("turn")
    return None


def build_windows(call: dict, max_chars: int = 250) -> list[dict]:
    """Return one window per turn, newest turn last and at most *max_chars*."""
    if not _is_int(max_chars) or max_chars < 1:
        raise ValueError("max_chars は1以上の整数にしてください")

    turns = call.get("turns") or []
    windows: list[dict] = []

    for end_index, end_turn in enumerate(turns):
        end_line = _format_turn(end_turn)
        if len(end_line) > max_chars:
            text = end_line[-max_chars:]
            start_index = end_index
        else:
            lines = [end_line]
            total = len(end_line)
            start_index = end_index
            for index in range(end_index - 1, -1, -1):
                line = _format_turn(turns[index])
                if total + 1 + len(line) > max_chars:
                    break
                lines.insert(0, line)
                total += 1 + len(line)
                start_index = index
            text = "\n".join(lines)

        window_turns = turns[start_index : end_index + 1]
        start_turn = window_turns[0].get("turn")
        if not _is_int(start_turn):
            start_turn = start_index + 1
        end_number = end_turn.get("turn")
        if not _is_int(end_number):
            end_number = end_index + 1

        has_hold = False
        context_inside = False
        context_cut = False
        evidence_turns: list[int] = []

        for turn in window_turns:
            if turn.get("label") == "hold":
                has_hold = True
            elif turn.get("label") == "evidence":
                number = turn.get("turn")
                if _is_int(number):
                    evidence_turns.append(number)
                context = turn.get("context_from")
                if context is None:
                    context_inside = True
                elif _is_int(context) and start_turn <= context <= end_number:
                    context_inside = True
                else:
                    context_cut = True

        if context_inside:
            label = "warn"
        elif context_cut or has_hold:
            label = "hold"
        else:
            label = "no_evidence"

        windows.append(
            {
                "call_id": call.get("call_id"),
                "series_id": call.get("series_id"),
                "call_kind": call.get("call_kind"),
                "domain": call.get("domain"),
                "difficulty": call.get("difficulty"),
                "end_turn": end_number,
                "text": text,
                "label": label,
                "evidence_turns": evidence_turns,
            }
        )

    return windows


def _write_jsonl(path: Path, windows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for window in windows:
            stream.write(json.dumps(window, ensure_ascii=False) + "\n")


def _md_escape(value: Any) -> str:
    text = "" if value is None else str(value)
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", "<br>")


def render_review(calls: list[dict], windows: list[dict]) -> str:
    counts = Counter(window["label"] for window in windows)
    lines = [
        "# 入力窓レビュー v0",
        "",
        f"- 通話数: {len(calls)}",
        f"- 窓数: {len(windows)}",
        f"- warn: {counts.get('warn', 0)}",
        f"- hold: {counts.get('hold', 0)}",
        f"- no_evidence: {counts.get('no_evidence', 0)}",
    ]

    for call in calls:
        call_id = call.get("call_id", "?")
        lines.extend(
            [
                "",
                f"## {call_id}",
                "",
                f"- series_id: {call.get('series_id', '?')}",
                f"- domain: {call.get('domain', '?')}",
                f"- call_kind: {call.get('call_kind', '?')}",
                f"- difficulty: {call.get('difficulty', '?')}",
                f"- 最初の要求: {request_turn(call) or 'なし'}",
                "",
                "| 番号 | 話者 | 本文 | AI案 | 理由 | 文脈 |",
                "|---|---|---|---|---|---|",
            ]
        )
        for turn in call.get("turns", []):
            speaker = turn.get("speaker")
            reasons = turn.get("reasons") or []
            context = turn.get("context_from")
            lines.append(
                "| "
                + " | ".join(
                    [
                        _md_escape(turn.get("turn")),
                        _md_escape(SPEAKER_LABELS.get(speaker, speaker)),
                        _md_escape(turn.get("text")),
                        _md_escape(LABEL_NAMES.get(turn.get("label"), turn.get("label"))),
                        _md_escape("、".join(TAG_NAMES.get(tag, tag) for tag in reasons)),
                        "-" if context is None else _md_escape(context),
                    ]
                )
                + " |"
            )

    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build labeling windows for fictional call scripts."
    )
    parser.add_argument("--input", default="data/scripts/v0", help="call JSON directory")
    parser.add_argument("--output", required=True, help="window JSONL path")
    parser.add_argument("--review-md", required=True, help="review Markdown path")
    parser.add_argument(
        "--manifest",
        default=None,
        help="manifest JSON path; when given, also validate calls against it",
    )
    args = parser.parse_args(argv)

    try:
        calls = load_calls(args.input)
    except (OSError, ValueError) as exc:
        print(f"読み込みエラー: {exc}", file=sys.stderr)
        return 1

    problems: list[str] = []
    for index, call in enumerate(calls, 1):
        call_id = call.get("call_id") if isinstance(call, dict) else None
        prefix = call_id if isinstance(call_id, str) and call_id else f"#{index}"
        for problem in validate_call(call):
            problems.append(f"{prefix}: {problem}")

    if args.manifest:
        try:
            manifest = json.loads(
                Path(args.manifest).read_text(encoding="utf-8-sig")
            )
        except OSError as exc:
            print(f"manifest 読み込みエラー: {exc}", file=sys.stderr)
            return 1
        except json.JSONDecodeError as exc:
            print(f"manifest が JSON として読めません: {exc}", file=sys.stderr)
            return 1
        problems.extend(validate_manifest(calls, manifest))

    if problems:
        for problem in problems:
            print(f"検証エラー: {problem}", file=sys.stderr)
        print(f"検証エラーが {len(problems)} 件あります", file=sys.stderr)
        return 1

    windows: list[dict] = []
    for call in calls:
        windows.extend(build_windows(call))

    _write_jsonl(Path(args.output), windows)
    Path(args.review_md).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.review_md).open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(render_review(calls, windows))

    counts = Counter(window["label"] for window in windows)
    print(f"通話数: {len(calls)}")
    print(f"窓数: {len(windows)}")
    for label in ("warn", "hold", "no_evidence"):
        print(f"{label}: {counts.get(label, 0)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
