import math
import unittest

from tools.score_llm import score_from_top


class ScoreFromTopTest(unittest.TestCase):
    def test_normalises_yes_and_no(self):
        top = [{"token": "Y", "logprob": math.log(0.6)}, {"token": "N", "logprob": math.log(0.2)},
               {"token": "は", "logprob": math.log(0.2)}]
        self.assertAlmostEqual(score_from_top(top), 0.75)

    def test_merges_spaced_and_lowercase_tokens(self):
        top = [{"token": " y", "logprob": math.log(0.3)}, {"token": "Y", "logprob": math.log(0.3)},
               {"token": "N", "logprob": math.log(0.4)}]
        self.assertAlmostEqual(score_from_top(top), 0.6)

    def test_neither_answer_is_neutral(self):
        self.assertEqual(score_from_top([{"token": "は", "logprob": 0.0}]), 0.5)


if __name__ == "__main__":
    unittest.main()
