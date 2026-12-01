"""Score windows with the current app judgment (NLI zero-shot plus rules).

The text is the cumulative conversation, as in the app, not the 250-character
window. Two prediction files come out: the NLI score alone, and the app's
binary warning at its fixed threshold.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from label_windows import load_calls  # noqa: E402
from moshimoshield.engine import CATEGORIES, rule_signals  # noqa: E402

APP_THRESHOLD = 0.70
APP_MAX_CHARS = 1200


def conversation_text(turns: list[dict], end_turn: int, max_chars: int = APP_MAX_CHARS) -> str:
    kept = []
    for turn in turns:
        if turn["turn"] > end_turn:
            break
        text = turn["text"].strip()
        if text and (not kept or kept[-1] != text):
            kept.append(text)
    while len(kept) > 1 and len("\n".join(kept)) > max_chars:
        kept.pop(0)
    return "\n".join(kept)[-max_chars:]


def decide(scores: dict[str, float], text: str, threshold: float = APP_THRESHOLD) -> tuple[float, bool]:
    risk = max(scores, key=scores.get)
    risk_score = 0.0 if risk == "通常会話" else scores[risk]
    return risk_score, bool(rule_signals(text)) or risk_score >= threshold


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scripts", required=True, help="call JSON directory for this condition")
    parser.add_argument("--windows", required=True)
    parser.add_argument("--manifest", default="data/scripts/manifest-v0.json")
    parser.add_argument("--model", required=True, help="local NLI directory")
    parser.add_argument("--output-score", required=True)
    parser.add_argument("--output-app", required=True)
    args = parser.parse_args(argv)

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    splits = {row["call_id"]: row["split"] for row in manifest}
    calls = {c["call_id"]: c for c in load_calls(args.scripts)}
    with open(args.windows, encoding="utf-8") as stream:
        windows = [json.loads(line) for line in stream if line.strip()]
    windows = [w for w in windows if splits.get(w["call_id"]) == "dev"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, local_files_only=True, use_safetensors=True).eval().to(device)
    labels = {str(v).lower(): int(k) for k, v in model.config.id2label.items()}
    entailment, contradiction = labels["entailment"], labels["contradiction"]

    truncated = 0
    with open(args.output_score, "w", encoding="utf-8", newline="\n") as score_stream, \
            open(args.output_app, "w", encoding="utf-8", newline="\n") as app_stream:
        for window in windows:
            text = conversation_text(calls[window["call_id"]]["turns"], window["end_turn"])
            if not text:
                risk_score, warning = 0.0, False
            else:
                truncated += len(tokenizer(text)["input_ids"]) > 300
                tokens = tokenizer(
                    [text] * len(CATEGORIES),
                    ["この会話では、" + description + "。" for _, description in CATEGORIES],
                    padding=True, truncation="only_first", max_length=384,
                    return_tensors="pt").to(device)
                with torch.inference_mode():
                    logits = model(**tokens).logits
                    values = logits[:, [contradiction, entailment]].softmax(-1)[:, 1].tolist()
                scores = {name: float(v) for (name, _), v in zip(CATEGORIES, values)}
                risk_score, warning = decide(scores, text)
            score_stream.write(json.dumps({**window, "score": risk_score}, ensure_ascii=False) + "\n")
            app_stream.write(json.dumps({**window, "score": float(warning)}, ensure_ascii=False) + "\n")
    print(f"{args.scripts}: {len(windows)} 窓, 300トークン超 {truncated} 窓")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
