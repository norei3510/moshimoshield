"""Shared call-level dev folds for baselines and BERT training.

Standard library plus scikit-learn.  Calls are the unit of splitting, the
stratification label is ``domain`` and the grouping label is ``series_id`` so
a series never appears in both the training and prediction side of a fold.
Only calls whose manifest ``split`` is ``dev`` are used.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

N_SPLITS = 3
RANDOM_STATE = 42
FOLD_INDICES = tuple(range(N_SPLITS))
SPLITS = {"dev", "test"}

# Window labels used by label_windows.py.  ``hold`` is not a binary target.
TARGETS = {"warn": 1, "no_evidence": 0, "hold": None}


@dataclass(frozen=True)
class Fold:
    """One stratified group fold of call ids."""

    index: int
    train_call_ids: frozenset[str]
    valid_call_ids: frozenset[str]


def load_manifest(path: str | Path) -> list[dict]:
    """Read the script manifest JSON array."""
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(data, list):
        raise ValueError("manifest はJSON配列にしてください")
    return data


def split_by_call(manifest: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    """Map call_id to its manifest split (dev or test)."""
    mapping: dict[str, str] = {}
    for entry in manifest:
        call_id = entry.get("call_id")
        split = entry.get("split")
        if not isinstance(call_id, str) or not call_id:
            raise ValueError(f"manifest の call_id が不正です: {call_id!r}")
        if split not in SPLITS:
            raise ValueError(f"{call_id}: split が不正です: {split!r}")
        if call_id in mapping:
            raise ValueError(f"manifest に重複した call_id があります: {call_id}")
        mapping[call_id] = split
    return mapping


def load_windows(path: str | Path) -> list[dict]:
    """Read window JSONL produced by label_windows.py."""
    windows: list[dict] = []
    with Path(path).open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            line = line.strip()
            if not line:
                continue
            try:
                window = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: JSONとして読めません: {exc}") from exc
            if not isinstance(window, dict):
                raise ValueError(f"{path}:{line_number}: 窓がオブジェクトではありません")
            windows.append(window)
    return windows


def call_records(windows: Iterable[Mapping[str, Any]]) -> list[dict]:
    """Collapse windows into unique call records for fold assignment."""
    records: dict[str, dict] = {}
    for window in windows:
        call_id = window.get("call_id")
        if not isinstance(call_id, str) or not call_id:
            raise ValueError(f"窓の call_id が不正です: {call_id!r}")
        if call_id not in records:
            records[call_id] = {
                "call_id": call_id,
                "series_id": window.get("series_id"),
                "domain": window.get("domain"),
            }
    return list(records.values())


def dev_call_records(
    calls: Iterable[Mapping[str, Any]],
    manifest: Sequence[Mapping[str, Any]],
) -> list[dict]:
    """Return the input calls that belong to the manifest ``dev`` split."""
    split = split_by_call(manifest)
    records: list[dict] = []
    seen: set[str] = set()
    for call in calls:
        call_id = call.get("call_id")
        if call_id in seen:
            continue
        if split.get(call_id) != "dev":
            continue
        series_id = call.get("series_id")
        domain = call.get("domain")
        if not isinstance(series_id, str) or not series_id:
            raise ValueError(f"{call_id}: series_id が不正です: {series_id!r}")
        if not isinstance(domain, str) or not domain:
            raise ValueError(f"{call_id}: domain が不正です: {domain!r}")
        seen.add(call_id)
        records.append(
            {"call_id": call_id, "series_id": series_id, "domain": domain}
        )
    return records


def build_folds(
    calls: Iterable[Mapping[str, Any]],
    manifest: Sequence[Mapping[str, Any]],
    n_splits: int = N_SPLITS,
    random_state: int = RANDOM_STATE,
) -> list[Fold]:
    """Assign dev calls to stratified group folds.

    *calls* may be full call dicts or records from ``call_records``.  Calls not
    in the manifest ``dev`` split, including every ``test`` call, are ignored.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    records = dev_call_records(calls, manifest)
    if len(records) < n_splits:
        raise ValueError(
            f"dev の通話が {len(records)} 件しかなく、{n_splits} 分割できません"
        )

    indices = list(range(len(records)))
    labels = [record["domain"] for record in records]
    groups = [record["series_id"] for record in records]

    splitter = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )
    folds: list[Fold] = []
    for index, (train_index, valid_index) in enumerate(
        splitter.split(indices, labels, groups)
    ):
        train_ids = frozenset(records[i]["call_id"] for i in train_index)
        valid_ids = frozenset(records[i]["call_id"] for i in valid_index)
        train_series = {records[i]["series_id"] for i in train_index}
        valid_series = {records[i]["series_id"] for i in valid_index}
        overlap = train_series & valid_series
        if overlap:
            raise ValueError(
                f"fold {index}: series_id が学習と予測に分かれました: {sorted(overlap)}"
            )
        folds.append(Fold(index, train_ids, valid_ids))
    return folds


def windows_for_call_ids(
    windows: Iterable[Mapping[str, Any]], call_ids: Iterable[str]
) -> list[dict]:
    """Select windows belonging to *call_ids*, preserving input order."""
    wanted = set(call_ids)
    return [dict(window) for window in windows if window.get("call_id") in wanted]


def training_windows(windows: Iterable[Mapping[str, Any]]) -> list[dict]:
    """Drop ``hold`` windows from a training set."""
    return [dict(window) for window in windows if window.get("label") != "hold"]


def training_pool(
    windows: Iterable[Mapping[str, Any]],
    extra_windows: Iterable[Mapping[str, Any]],
    call_ids: Iterable[str],
) -> list[dict]:
    """Training windows of *call_ids* from both sources, so held-out calls stay out."""
    combined = [*windows, *extra_windows]
    return training_windows(windows_for_call_ids(combined, call_ids))
