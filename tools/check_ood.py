"""Check the out-of-distribution evaluation set and write its manifest.

The set is for evaluation only: it never trains a model or picks a threshold.
Checks: the call format, unique ids, and that no utterance shares a run of
15 or more characters with the training scripts (punctuation and spaces ignored).
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys
import unicodedata

sys.path.insert(0, str(Path(__file__).resolve().parent))
from label_windows import load_calls, validate_call  # noqa: E402

OVERLAP_CHARS = 15
GROUPS = {"single", "short", "long", "other_scheme", "asr_like", "hard_negative", "plain"}
WRITERS = {"ai-writer-a", "ai-writer-b", "external-ai", "app-sample", "user"}  # external-ai: 別系統の生成AIで作成した保持評価用台本


def squeeze(text: str) -> str:
    return re.sub(r"[\s、。，．,.!?！？…「」『』（）()・ー〜~]", "", unicodedata.normalize("NFKC", text))


def shingles(text: str, size: int = OVERLAP_CHARS) -> set[str]:
    text = squeeze(text)
    return {text[i:i + size] for i in range(len(text) - size + 1)}


def check(calls: list[dict], training: list[dict]) -> list[str]:
    problems = []
    seen = Counter(call.get("call_id") for call in calls)
    problems += [f"call_id が重複しています: {cid}" for cid, n in seen.items() if n > 1]
    known = set()
    for call in training:
        for turn in call["turns"]:
            known |= shingles(turn["text"])
    for call in calls:
        cid = call.get("call_id")
        problems += [f"{cid}: {p}" for p in validate_call(call)]
        if call.get("series_id") != cid:
            problems.append(f"{cid}: series_id は call_id と同じにしてください")
        if call.get("source") != "fictional_ood_draft":
            problems.append(f"{cid}: source は fictional_ood_draft にしてください")
        if call.get("writer") not in WRITERS:
            problems.append(f"{cid}: writer が不正です: {call.get('writer')!r}")
        if call.get("ood_group") not in GROUPS:
            problems.append(f"{cid}: ood_group が不正です: {call.get('ood_group')!r}")
        for turn in call.get("turns", []):
            shared = shingles(turn.get("text", "")) & known
            if shared:
                problems.append(f"{cid} 発話{turn.get('turn')}: 学習用台本と15字以上一致: {sorted(shared)[0]}")
    return problems


# Calls already scored by a model while choosing methods; the rest stay unseen
# until the method and threshold are fixed, then are scored once.
HOLDOUT_WRITERS = {"external-ai"}


def split_of(call: dict) -> str:
    return "ood_holdout" if call.get("writer") in HOLDOUT_WRITERS else "ood_dev"


def manifest(calls: list[dict]) -> list[dict]:
    return [
        {key: call[key] for key in ("call_id", "series_id", "domain", "difficulty", "writer", "ood_group")}
        | {"split": split_of(call), "turns": len(call["turns"])}
        for call in sorted(calls, key=lambda c: c["call_id"])
    ]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/scripts/ood-v0")
    parser.add_argument("--training", default="data/scripts/v0")
    parser.add_argument("--manifest", default=None, help="write the manifest here when the check passes")
    args = parser.parse_args(argv)

    calls = load_calls(args.input)
    problems = check(calls, load_calls(args.training))
    for problem in problems:
        print(problem)
    counts = Counter((c.get("call_kind"), c.get("ood_group"), c.get("writer")) for c in calls)
    for key, value in sorted(counts.items(), key=str):
        print(*key, value)
    print(f"通話 {len(calls)}、問題 {len(problems)}")
    if problems:
        return 1
    if args.manifest:
        Path(args.manifest).write_text(json.dumps(manifest(calls), ensure_ascii=False, indent=1) + "\n",
                                       encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
