"""Compare training sets on held-out calls with thresholds from other calls.

Each fold's threshold is chosen on the phone-band predictions of the other two
folds, so no call helps pick its own threshold. Expected layout:
work/asr2/<method>/<config>/seed<seed>/oof.jsonl, oof-wide.jsonl, oof-phone.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_calls import choose_threshold, evaluate, pr_auc, sweep  # noqa: E402
from folds import build_folds, call_records, load_manifest, load_windows  # noqa: E402
from label_windows import load_calls  # noqa: E402

CONDITIONS = {"script": "oof.jsonl", "wide": "oof-wide.jsonl", "phone": "oof-phone.jsonl"}
MAX_FALSE_ALARM = 0.1


def fold_thresholds(predictions, calls, fold_ids, max_false_alarm=MAX_FALSE_ALARM):
    """Return call_id -> threshold, chosen without that call's fold."""
    thresholds = {}
    for held_out in fold_ids:
        others = [p for p in predictions if p["call_id"] not in held_out]
        other_calls = {key: value for key, value in calls.items() if key not in held_out}
        chosen = choose_threshold(sweep(others, other_calls), max_false_alarm)
        if chosen is None:  # nothing meets the limit: stay silent on this fold
            chosen = max(p["score"] for p in predictions) + 1
        thresholds.update({call_id: chosen for call_id in held_out})
    return thresholds


def evaluate_with(predictions, calls, thresholds) -> dict:
    """Evaluate with per-call thresholds by shifting each score to a threshold of 1."""
    shifted = [{**p, "score": p["score"] - thresholds[p["call_id"]] + 1} for p in predictions]
    return evaluate(shifted, calls, 1.0)


def load_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="work/asr2")
    parser.add_argument("--windows", default="work/windows-v0.jsonl")
    parser.add_argument("--manifest", default="data/scripts/manifest-v0.json")
    parser.add_argument("--scripts", default="data/scripts/v0")
    parser.add_argument("--output", default="work/asr2/summary.json")
    args = parser.parse_args(argv)

    manifest = load_manifest(args.manifest)
    dev_ids = {row["call_id"] for row in manifest if row["split"] == "dev"}
    windows = [w for w in load_windows(args.windows) if w["call_id"] in dev_ids]
    fold_ids = [set(f.valid_call_ids) for f in build_folds(call_records(windows), manifest)]
    calls = {c["call_id"]: c for c in load_calls(args.scripts) if c["call_id"] in dev_ids}

    summary = []
    for method_dir in sorted(p for p in Path(args.root).iterdir() if p.is_dir()):
        for config_dir in sorted(p for p in method_dir.iterdir() if p.is_dir()):
            runs = {name: [] for name in CONDITIONS}
            for seed_dir in sorted(config_dir.glob("seed*")):
                thresholds = fold_thresholds(load_rows(seed_dir / CONDITIONS["phone"]), calls, fold_ids)
                for name, filename in CONDITIONS.items():
                    rows = load_rows(seed_dir / filename)
                    result = evaluate_with(rows, calls, thresholds)
                    runs[name].append({
                        "detected": result["risk"]["detected"],
                        "false_alarms": result["normal"]["false_alarms"],
                        "early": result["risk"]["early_warnings"],
                        "delay": result["risk"]["median_delay"],
                        "pr_auc": pr_auc(rows),
                    })
            for name, values in runs.items():
                row = {
                    "method": method_dir.name, "train": config_dir.name, "evaluated_on": name,
                    "seeds": len(values),
                    "detected": [v["detected"] for v in values],
                    "false_alarms": [v["false_alarms"] for v in values],
                    "early": [v["early"] for v in values],
                    "delay": [v["delay"] for v in values],
                    "pr_auc_mean": mean(v["pr_auc"] for v in values),
                }
                summary.append(row)
                print(f"{row['method']:6}{row['train']:18}{name:7} 検出 {row['detected']} "
                      f"誤警告 {row['false_alarms']} 早すぎる {row['early']} "
                      f"遅延 {row['delay']} PR-AUC {row['pr_auc_mean']:.3f}")
    Path(args.output).write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
