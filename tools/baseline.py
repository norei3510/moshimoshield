"""Baseline window predictions for the same dev folds as the BERT model.

``rules`` uses the transparent signals in ``moshimoshield.engine``.  ``tfidf``
uses character 2-4 gram TF-IDF and balanced logistic regression.  ``hold``
windows are excluded from training but still predicted.  ``test`` windows are
only used with ``--final``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Iterable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:  # package import (tests, ``python -m tools.baseline``)
    from tools.folds import (
        TARGETS,
        build_folds,
        call_records,
        load_manifest,
        load_windows,
        split_by_call,
        training_pool,
        training_windows,
        windows_for_call_ids,
    )
except ImportError:  # direct script execution
    from folds import (
        TARGETS,
        build_folds,
        call_records,
        load_manifest,
        load_windows,
        split_by_call,
        training_pool,
        training_windows,
        windows_for_call_ids,
    )


def rule_scores(windows: Iterable[Mapping[str, Any]]) -> list[float]:
    """1 when any transparent rule fires, otherwise 0."""
    from moshimoshield.engine import rule_signals

    return [1.0 if rule_signals(str(window.get("text", ""))) else 0.0 for window in windows]


def _fit_tfidf(train: Sequence[Mapping[str, Any]]):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    texts = [str(window.get("text", "")) for window in train]
    labels = [TARGETS[window["label"]] for window in train]
    if not texts:
        raise ValueError("tfidf の学習窓がありません")
    if len(set(labels)) == 1:
        return None, None, float(labels[0])

    vectorizer = TfidfVectorizer(
        analyzer="char", ngram_range=(2, 4), sublinear_tf=True
    )
    matrix = vectorizer.fit_transform(texts)
    classifier = LogisticRegression(
        class_weight="balanced", max_iter=2000, random_state=42
    )
    classifier.fit(matrix, labels)
    positive_column = list(classifier.classes_).index(1)
    return vectorizer, (classifier, positive_column), None


def _predict_tfidf(fitted, windows: Sequence[Mapping[str, Any]]) -> list[float]:
    vectorizer, model, constant = fitted
    if constant is not None:
        return [constant for _ in windows]
    classifier, positive_column = model
    matrix = vectorizer.transform([str(window.get("text", "")) for window in windows])
    probabilities = classifier.predict_proba(matrix)
    return [float(value) for value in probabilities[:, positive_column]]


def _tfidf_oof(
    dev_windows: Sequence[Mapping[str, Any]],
    manifest: Sequence[Mapping[str, Any]],
    target_windows: Sequence[Mapping[str, Any]] | None = None,
    extra_train: Sequence[Mapping[str, Any]] = (),
) -> dict:
    """Train on *dev_windows* folds; score the held-out calls of *target_windows*."""
    target = dev_windows if target_windows is None else target_windows
    records = call_records(dev_windows)
    folds = build_folds(records, manifest)
    scores: dict[tuple[str, int], float] = {}
    for fold in folds:
        train = training_pool(dev_windows, extra_train, fold.train_call_ids)
        valid = windows_for_call_ids(target, fold.valid_call_ids)
        if not valid:  # a partial recording set may miss a whole fold
            continue
        fitted = _fit_tfidf(train)
        for window, score in zip(valid, _predict_tfidf(fitted, valid)):
            scores[(window["call_id"], int(window["end_turn"]))] = score
    return scores


def _write_jsonl(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> int:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with target.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", required=True, help="window JSONL")
    parser.add_argument("--manifest", required=True, help="manifest-v0.json")
    parser.add_argument("--method", choices=("rules", "tfidf"), required=True)
    parser.add_argument("--output", required=True, help="prediction JSONL")
    parser.add_argument(
        "--final",
        action="store_true",
        help="train on all dev windows and predict test windows",
    )
    parser.add_argument(
        "--extra-train",
        nargs="*",
        default=[],
        help="add these dev window files to the training set",
    )
    parser.add_argument(
        "--predict-windows",
        default=None,
        help="score these dev windows, e.g. recognized text, with the same folds",
    )
    args = parser.parse_args(argv)
    if args.final and args.predict_windows:
        parser.error("--final と --predict-windows は同時に使えません")

    try:
        windows = load_windows(args.windows)
        manifest = load_manifest(args.manifest)
        splits = split_by_call(manifest)
    except (OSError, ValueError) as exc:
        print(f"読み込みエラー: {exc}", file=sys.stderr)
        return 1

    dev_windows = [w for w in windows if splits.get(w.get("call_id")) == "dev"]
    test_windows = [w for w in windows if splits.get(w.get("call_id")) == "test"]

    extra_train = [
        window
        for path in args.extra_train
        for window in load_windows(path)
        if splits.get(window.get("call_id")) == "dev"
    ]

    if not dev_windows:
        print("dev の窓がありません", file=sys.stderr)
        return 1
    if args.final and not test_windows:
        print("test の窓がありません", file=sys.stderr)
        return 1

    if args.final:
        target_windows = test_windows
        train = training_windows(dev_windows + extra_train)
        if args.method == "rules":
            scores = rule_scores(target_windows)
        else:
            fitted = _fit_tfidf(train)
            scores = _predict_tfidf(fitted, target_windows)
        predictions = []
        for window, score in zip(target_windows, scores):
            entry = dict(window)
            entry["score"] = score
            predictions.append(entry)
    else:
        target_windows = dev_windows
        if args.predict_windows:
            target_windows = [
                w for w in load_windows(args.predict_windows)
                if splits.get(w.get("call_id")) == "dev"
            ]
        if args.method == "rules":
            scored = rule_scores(target_windows)
            predictions = []
            for window, score in zip(target_windows, scored):
                entry = dict(window)
                entry["score"] = score
                predictions.append(entry)
        else:
            scores = _tfidf_oof(dev_windows, manifest, target_windows, extra_train)
            missing = [
                (w["call_id"], w["end_turn"])
                for w in target_windows
                if (w["call_id"], int(w["end_turn"])) not in scores
            ]
            if missing:
                print(f"予測がない窓があります: {missing[:3]}", file=sys.stderr)
                return 1
            predictions = []
            for window in target_windows:
                entry = dict(window)
                entry["score"] = scores[(window["call_id"], int(window["end_turn"]))]
                predictions.append(entry)

    count = _write_jsonl(args.output, predictions)
    print(f"手法: {args.method}")
    print(f"予測窓数: {count}")
    print(f"出力: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
