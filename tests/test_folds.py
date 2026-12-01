import unittest

from tools.folds import build_folds, dev_call_records, split_by_call, training_windows


def call(call_id, series_id, domain):
    return {
        "call_id": call_id,
        "series_id": series_id,
        "domain": domain,
    }


MANIFEST = [
    {"call_id": "D1", "series_id": "S1", "domain": "nise_police", "split": "dev"},
    {"call_id": "D2", "series_id": "S1", "domain": "nise_police", "split": "dev"},
    {"call_id": "D3", "series_id": "S2", "domain": "kakuu_seikyu", "split": "dev"},
    {"call_id": "D4", "series_id": "S3", "domain": "kakuu_seikyu", "split": "dev"},
    {"call_id": "D5", "series_id": "S4", "domain": "kanpukin", "split": "dev"},
    {"call_id": "D6", "series_id": "S5", "domain": "kanpukin", "split": "dev"},
    {"call_id": "D7", "series_id": "S6", "domain": "normal", "split": "dev"},
    {"call_id": "D8", "series_id": "S7", "domain": "normal", "split": "dev"},
    {"call_id": "D9", "series_id": "S8", "domain": "normal", "split": "dev"},
    {"call_id": "T1", "series_id": "S9", "domain": "nise_police", "split": "test"},
    {"call_id": "T2", "series_id": "S10", "domain": "normal", "split": "test"},
]

CALLS = [call(entry["call_id"], entry["series_id"], entry["domain"]) for entry in MANIFEST]


class FoldTests(unittest.TestCase):
    def test_valid_folds_are_disjoint_and_cover_dev(self):
        folds = build_folds(CALLS, MANIFEST)
        self.assertEqual(len(folds), 3)
        dev_ids = {entry["call_id"] for entry in MANIFEST if entry["split"] == "dev"}
        valid_ids = [fold.valid_call_ids for fold in folds]
        combined = set().union(*valid_ids)
        self.assertEqual(combined, dev_ids)
        self.assertEqual(sum(len(ids) for ids in valid_ids), len(dev_ids))
        for left in range(3):
            for right in range(left + 1, 3):
                self.assertFalse(valid_ids[left] & valid_ids[right])

    def test_train_and_valid_do_not_share_calls_or_series(self):
        folds = build_folds(CALLS, MANIFEST)
        series = {entry["call_id"]: entry["series_id"] for entry in MANIFEST}
        for fold in folds:
            self.assertFalse(fold.train_call_ids & fold.valid_call_ids)
            train_series = {series[call_id] for call_id in fold.train_call_ids}
            valid_series = {series[call_id] for call_id in fold.valid_call_ids}
            self.assertFalse(train_series & valid_series)

    def test_test_calls_never_appear(self):
        folds = build_folds(CALLS, MANIFEST)
        test_ids = {entry["call_id"] for entry in MANIFEST if entry["split"] == "test"}
        for fold in folds:
            self.assertFalse(fold.train_call_ids & test_ids)
            self.assertFalse(fold.valid_call_ids & test_ids)

    def test_split_is_deterministic(self):
        first = build_folds(CALLS, MANIFEST)
        second = build_folds(CALLS, MANIFEST)
        self.assertEqual(
            [(f.train_call_ids, f.valid_call_ids) for f in first],
            [(f.train_call_ids, f.valid_call_ids) for f in second],
        )

    def test_dev_records_exclude_test_and_hold_windows_are_dropped(self):
        self.assertEqual(split_by_call(MANIFEST)["T1"], "test")
        records = dev_call_records(CALLS, MANIFEST)
        self.assertEqual(len(records), 9)
        windows = [
            {"call_id": "D1", "label": "warn"},
            {"call_id": "D1", "label": "hold"},
            {"call_id": "D1", "label": "no_evidence"},
        ]
        self.assertEqual(
            [window["label"] for window in training_windows(windows)],
            ["warn", "no_evidence"],
        )


if __name__ == "__main__":
    unittest.main()
