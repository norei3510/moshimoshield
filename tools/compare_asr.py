"""Compare methods on script text and recognized text at fixed thresholds.

Expects the files listed in docs/TRAINING.md section 5 under work/asr. The
thresholds came from the script-text folds and are not tuned on recognized text.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

MANIFEST = "data/scripts/manifest-v0.json"
CONDITIONS = ("wide", "phone")
THRESHOLDS = {
    "bert": 0.8180109858512878,
    "tfidf": 0.5879040446806523,
    "rules": 1.0,
    "app": 1.0,
    "nli": 0.70,
}


def run(*command: str) -> None:
    subprocess.run([sys.executable, *command], check=True, capture_output=True)


def main() -> int:
    for condition in CONDITIONS:
        for method in ("tfidf", "rules"):
            run("tools/baseline.py", "--windows", "work/windows-v0.jsonl", "--manifest", MANIFEST,
                "--method", method, "--predict-windows", f"work/asr/{condition}/windows.jsonl",
                "--output", f"work/asr/{method}-{condition}.jsonl")
    files = {
        "bert": {"script": "work/oof-predictions.jsonl",
                 "wide": "work/asr/oof-wide.jsonl", "phone": "work/asr/oof-phone.jsonl"},
        "tfidf": {"script": "work/baseline-tfidf.jsonl",
                  "wide": "work/asr/tfidf-wide.jsonl", "phone": "work/asr/tfidf-phone.jsonl"},
        "rules": {"script": "work/baseline-rules.jsonl",
                  "wide": "work/asr/rules-wide.jsonl", "phone": "work/asr/rules-phone.jsonl"},
        "app": {name: f"work/asr/app-{name}.jsonl" for name in ("script", *CONDITIONS)},
        "nli": {name: f"work/asr/nli-{name}.jsonl" for name in ("script", *CONDITIONS)},
    }
    for method, conditions in files.items():
        for condition, path in conditions.items():
            output = f"work/asr/eval-{method}-{condition}.json"
            run("tools/evaluate_calls.py", "--predictions", path, "--manifest", MANIFEST,
                "--scripts", "data/scripts/v0", "--threshold", str(THRESHOLDS[method]),
                "--output", output)
            result = json.loads(Path(output).read_text(encoding="utf-8"))
            risk, normal = result["risk"], result["normal"]
            print(f"{method:6}{condition:7} 検出 {risk['detected']}/{risk['total']} "
                  f"誤警告 {normal['false_alarms']}/{normal['total']} "
                  f"早すぎる警告 {risk['early_warnings']} 遅延 {risk['median_delay']} "
                  f"PR-AUC {result['window']['pr_auc']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
