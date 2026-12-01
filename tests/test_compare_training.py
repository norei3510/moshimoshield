import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from compare_training import evaluate_with, fold_thresholds
from folds import training_pool


def call(call_id, kind):
    turns = [{"turn": 1, "speaker": "caller", "text": "a", "label": "none", "reasons": [], "context_from": None}]
    if kind == "risk":
        turns.append({"turn": 2, "speaker": "caller", "text": "b", "label": "evidence",
                      "reasons": ["money_action"], "context_from": None})
    return {"call_id": call_id, "call_kind": kind, "domain": "kanpukin" if kind == "risk" else "normal",
            "difficulty": "typical" if kind == "risk" else "plain", "turns": turns}


def pred(call_id, turn, score, label="no_evidence"):
    return {"call_id": call_id, "end_turn": turn, "score": score, "label": label}


class TrainingPoolTest(unittest.TestCase):
    def test_held_out_calls_stay_out_of_every_source(self):
        script = [{"call_id": "A", "label": "warn", "text": "s"}, {"call_id": "B", "label": "warn", "text": "s"}]
        recognized = [
            {"call_id": "A", "label": "warn", "text": "r"},
            {"call_id": "B", "label": "warn", "text": "r"},
            {"call_id": "A", "label": "hold", "text": "r"},
        ]
        pool = training_pool(script, recognized, {"A"})
        self.assertEqual([(w["call_id"], w["text"]) for w in pool], [("A", "s"), ("A", "r")])


class PartialTargetTest(unittest.TestCase):
    def test_tfidf_skips_folds_without_target_calls(self):
        from baseline import _tfidf_oof

        manifest = []
        windows = []
        for index in range(9):
            call_id = f"C{index}"
            manifest.append({"call_id": call_id, "series_id": f"S{index}", "domain": "normal",
                             "difficulty": "plain", "split": "dev"})
            windows.extend(
                {"call_id": call_id, "series_id": f"S{index}", "domain": "normal", "end_turn": turn,
                 "label": label, "text": f"{label}の文 {index}"}
                for turn, label in ((1, "warn"), (2, "no_evidence"))
            )
        target = [w for w in windows if w["call_id"] == "C0"]
        scores = _tfidf_oof(windows, manifest, target)
        self.assertEqual(set(scores), {("C0", 1), ("C0", 2)})


class FoldThresholdTest(unittest.TestCase):
    def setUp(self):
        self.calls = {c["call_id"]: c for c in (
            call("R1", "risk"), call("N1", "normal"), call("R2", "risk"), call("N2", "normal"))}
        self.folds = [{"R1", "N1"}, {"R2", "N2"}]

    def test_threshold_ignores_the_calls_it_is_applied_to(self):
        rows = [pred("R1", 2, .9, "warn"), pred("N1", 1, .2), pred("R2", 2, .6, "warn"), pred("N2", 1, .1)]
        thresholds = fold_thresholds(rows, self.calls, self.folds, max_false_alarm=0)
        self.assertEqual(thresholds["R1"], .6)
        self.assertEqual(thresholds["R2"], .9)

    def test_per_call_thresholds_decide_detection(self):
        rows = [pred("R1", 2, .9, "warn"), pred("N1", 1, .2), pred("R2", 2, .6, "warn"), pred("N2", 1, .1)]
        thresholds = {"R1": .6, "N1": .6, "R2": .9, "N2": .9}
        result = evaluate_with(rows, self.calls, thresholds)
        self.assertEqual(result["risk"]["detected"], 1)
        self.assertEqual(result["normal"]["false_alarms"], 0)


if __name__ == "__main__":
    unittest.main()
