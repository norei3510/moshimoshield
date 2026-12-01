import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import numpy as np

from label_windows import build_windows
from score_nli import conversation_text, decide
from transcribe_wavs import comparable, edit_distance, replace_turns, telephone_band


def call():
    return {
        "call_id": "X", "series_id": "S", "call_kind": "risk", "domain": "kanpukin",
        "difficulty": "typical",
        "turns": [
            {"turn": 1, "speaker": "caller", "text": "こんにちは。", "label": "none"},
            {"turn": 2, "speaker": "callee", "text": "はい。", "label": "none"},
            {"turn": 3, "speaker": "caller", "text": "ATMへ行ってください。", "label": "evidence",
             "reasons": ["money_action"], "context_from": None},
        ],
    }


class AsrPipelineTest(unittest.TestCase):
    def test_edit_distance(self):
        self.assertEqual(edit_distance("abc", "abc"), 0)
        self.assertEqual(edit_distance("abc", "axc"), 1)
        self.assertEqual(edit_distance("", "ab"), 2)

    def test_comparable_ignores_punctuation_and_width(self):
        self.assertEqual(comparable("ＡＴＭ、 行く。"), "ATM行く")

    def test_labels_survive_recognized_text(self):
        converted = replace_turns(call(), {1: "今日は", 2: "", 3: "ATMへ"})
        self.assertEqual(converted["turns"][2]["script_text"], "ATMへ行ってください。")
        windows = build_windows(converted)
        self.assertEqual([w["label"] for w in windows], ["no_evidence", "no_evidence", "warn"])
        self.assertIn("ATMへ", windows[2]["text"])

    def test_conversation_stops_at_end_turn_and_skips_empty(self):
        turns = replace_turns(call(), {1: "今日は", 2: "", 3: "ATMへ"})["turns"]
        self.assertEqual(conversation_text(turns, 2), "今日は")
        self.assertEqual(conversation_text(turns, 3), "今日は\nATMへ")

    def test_app_decision(self):
        normal = {"ニセ警察": .9, "架空請求": .1, "還付金": .1, "通常会話": .95}
        self.assertEqual(decide(normal, "天気の話"), (0.0, False))
        risk = {"ニセ警察": .8, "架空請求": .1, "還付金": .1, "通常会話": .2}
        self.assertEqual(decide(risk, "天気の話"), (.8, True))
        self.assertEqual(decide(normal, "ATMで還付金を受け取る")[1], True)

    def test_telephone_band_removes_high_frequency(self):
        t = np.arange(16000) / 16000
        high = np.sin(2 * np.pi * 6000 * t).astype("float32")
        self.assertLess(np.sqrt(np.mean(telephone_band(high, 1, snr_db=100) ** 2)), .01)
        mid = np.sin(2 * np.pi * 1000 * t).astype("float32")
        self.assertGreater(np.sqrt(np.mean(telephone_band(mid, 1, snr_db=100) ** 2)), .5)
        self.assertEqual(len(telephone_band(mid, 1)), len(mid))


if __name__ == "__main__":
    unittest.main()
