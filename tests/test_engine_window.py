import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from label_windows import build_windows, load_calls
from moshimoshield.engine import (
    BERT_DEFAULT_THRESHOLD,
    DEFAULT_THRESHOLD,
    LLM_DEFAULT_THRESHOLD,
    MODEL_DIR,
    Conversation,
    recent_window,
)


class RecentWindowTest(unittest.TestCase):
    def test_matches_the_training_windows_for_every_script(self):
        for call in load_calls(ROOT / "data/scripts/v0"):
            texts = [turn["text"] for turn in call["turns"]]
            for index, window in enumerate(build_windows(call)):
                self.assertEqual(recent_window(texts[: index + 1]), window["text"], (call["call_id"], index))

    def test_long_newest_turn_keeps_its_end(self):
        self.assertEqual(recent_window(["前", "あ" * 10 + "い" * 250]), "い" * 250)

    def test_app_context_lines_give_the_same_window(self):
        conversation = Conversation()
        turns = [f"発話{i}です。" + "あ" * 40 for i in range(12)]
        for turn in turns:
            context = conversation.append(turn)
        lines = [line for line in context.split("\n") if line.strip()]
        self.assertEqual(recent_window(lines), recent_window(turns))

    def test_threshold_is_the_dev_fold_value(self):
        self.assertAlmostEqual(BERT_DEFAULT_THRESHOLD, 0.8180109858512878)
        self.assertAlmostEqual(LLM_DEFAULT_THRESHOLD, 0.9382252862504535)
        self.assertAlmostEqual(DEFAULT_THRESHOLD, LLM_DEFAULT_THRESHOLD)


@unittest.skipUnless((MODEL_DIR / "model.safetensors").is_file()
                     and (MODEL_DIR / "model.safetensors").stat().st_size > 1_000_000,
                     "model weights not pulled from Git LFS")
class ModelFilesTest(unittest.TestCase):
    def test_model_matches_the_registered_version(self):
        run = json.loads((MODEL_DIR / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(run["model_commit"], "65243d6e5629b969c77309f217bd7b1a79d43c7e")
        self.assertTrue(run["saved_model_verified"])


if __name__ == "__main__":
    unittest.main()
