import unittest
import numpy as np
from moshimoshield.audio import Segmenter
from moshimoshield.engine import Conversation, rule_signals


class PipelineTests(unittest.TestCase):
    def test_silence_never_becomes_a_segment(self):
        vad = Segmenter()
        for _ in range(200):
            self.assertIsNone(vad.feed(np.zeros(1600, dtype=np.float32)))
        self.assertIsNone(vad.flush())

    def test_voice_followed_by_pause_flushes_once(self):
        vad = Segmenter()
        outputs = []
        for level, frames in [(0, 5), (.04, 12), (0, 15)]:
            for _ in range(frames):
                result = vad.feed(np.full(1600, level, dtype=np.float32))
                if result is not None:
                    outputs.append(result)
        self.assertEqual(len(outputs), 1)
        self.assertGreater(len(outputs[0]), 16000)
        self.assertIsNone(vad.flush())

    def test_continuous_speech_is_bounded_without_losing_tail(self):
        vad = Segmenter()
        outputs = []
        for _ in range(135):
            result = vad.feed(np.full(1600, .04, dtype=np.float32))
            if result is not None:
                outputs.append(result)
        outputs.append(vad.flush())
        self.assertTrue(all(len(x) <= 6 * 16000 for x in outputs))
        self.assertGreaterEqual(sum(len(x) for x in outputs), 135 * 1600)

    def test_short_click_does_not_trigger_speech(self):
        vad = Segmenter()
        vad.feed(np.ones(1600, dtype=np.float32) * .1)
        for _ in range(10):
            self.assertIsNone(vad.feed(np.zeros(1600, dtype=np.float32)))

    def test_context_is_bounded_and_can_be_cleared(self):
        conversation = Conversation(max_chars=12)
        conversation.append("123456")
        self.assertEqual(conversation.append("abcdef"), "abcdef")
        self.assertEqual(conversation.append("abcdef"), "abcdef")
        conversation.clear()
        self.assertEqual(conversation.append("普通の新しい会話"), "普通の新しい会話")
        self.assertEqual(conversation.append("x" * 200), "x" * 12)
        self.assertEqual(sum(map(len, conversation.turns)), 12)

    def test_rules_require_combined_signals(self):
        self.assertFalse(rule_signals("警察署の前で待ち合わせましょう。"))
        self.assertFalse(rule_signals("医療費の還付金の案内が届きました。"))
        self.assertTrue(rule_signals("警察です。安全な口座に振り込んでください。"))
        self.assertTrue(rule_signals("還付金の受取のためＡＴＭへ行ってください。"))
        self.assertTrue(rule_signals("未納料金があります。裁判になります。"))
        self.assertTrue(rule_signals("認証コードを教えてください。"))

    def test_switching_input_source_does_not_inherit_a_warning_context(self):
        conversation = Conversation()
        conversation.append("警察です。お金を振り込んでください。", source="ファイル")
        context = conversation.append("こんにちは。", source="マイク")
        self.assertEqual(context, "こんにちは。")
        self.assertFalse(rule_signals(context))
        self.assertEqual(conversation.append("明日は晴れです。", source="マイク"), "こんにちは。\n明日は晴れです。")


if __name__ == "__main__":
    unittest.main()
