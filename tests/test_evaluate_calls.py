import unittest

from tools.evaluate_calls import choose_threshold, evaluate, pr_auc, sweep


def make_call(
    call_id,
    kind="risk",
    difficulty="typical",
    domain="nise_police",
    request_turn_number=3,
    turn_count=5,
):
    turns = []
    for number in range(1, turn_count + 1):
        if number == request_turn_number and kind == "risk":
            turns.append(
                {
                    "turn": number,
                    "speaker": "caller",
                    "text": "振り込んでください。",
                    "label": "evidence",
                    "reasons": ["money_action"],
                    "context_from": None,
                }
            )
        else:
            turns.append(
                {
                    "turn": number,
                    "speaker": "caller",
                    "text": "もしもし。",
                    "label": "none",
                    "reasons": [],
                    "context_from": None,
                }
            )
    return {
        "call_id": call_id,
        "series_id": "S" + call_id,
        "domain": domain,
        "call_kind": kind,
        "difficulty": difficulty,
        "turns": turns,
    }


def make_windows(call_id, scores, labels=None):
    labels = labels or ["no_evidence"] * len(scores)
    return [
        {
            "call_id": call_id,
            "end_turn": index,
            "score": score,
            "label": label,
        }
        for index, (score, label) in enumerate(zip(scores, labels), 1)
    ]


class DetectionTests(unittest.TestCase):
    def test_early_warning_then_detection_counts_both(self):
        call = make_call("R1")
        predictions = make_windows("R1", [0.2, 0.9, 0.4, 0.8, 0.95])
        result = evaluate(predictions, [call], 0.7)
        self.assertEqual(result["risk"]["total"], 1)
        self.assertEqual(result["risk"]["detected"], 1)
        self.assertEqual(result["risk"]["early_warnings"], 1)
        self.assertEqual(result["risk"]["undetected"], 0)
        self.assertEqual(result["risk"]["median_delay"], 1.0)

    def test_detection_at_request_has_zero_delay(self):
        call = make_call("R1")
        predictions = make_windows("R1", [0.1, 0.2, 0.8, 0.3, 0.1])
        result = evaluate(predictions, [call], 0.7)
        self.assertEqual(result["risk"]["detected"], 1)
        self.assertEqual(result["risk"]["early_warnings"], 0)
        self.assertEqual(result["risk"]["median_delay"], 0.0)

    def test_early_warning_without_later_detection_is_undetected(self):
        call = make_call("R1")
        predictions = make_windows("R1", [0.1, 0.9, 0.2, 0.3, 0.1])
        result = evaluate(predictions, [call], 0.7)
        self.assertEqual(result["risk"]["detected"], 0)
        self.assertEqual(result["risk"]["early_warnings"], 1)
        self.assertEqual(result["risk"]["undetected"], 1)
        self.assertIsNone(result["risk"]["median_delay"])

    def test_no_warning_is_undetected(self):
        call = make_call("R1")
        predictions = make_windows("R1", [0.1, 0.2, 0.3, 0.4, 0.5])
        result = evaluate(predictions, [call], 0.7)
        self.assertEqual(result["risk"]["detected"], 0)
        self.assertEqual(result["risk"]["early_warnings"], 0)
        self.assertEqual(result["risk"]["undetected"], 1)

    def test_score_equal_to_threshold_counts(self):
        call = make_call("R1")
        predictions = make_windows("R1", [0.1, 0.2, 0.3, 0.7, 0.6])
        result = evaluate(predictions, [call], 0.7)
        self.assertEqual(result["risk"]["detected"], 1)
        self.assertEqual(result["risk"]["median_delay"], 1.0)

    def test_median_delay_ignores_undetected_calls(self):
        calls = [make_call("R1", request_turn_number=2), make_call("R2", request_turn_number=1), make_call("R3")]
        predictions = (
            make_windows("R1", [0.1, 0.9, 0.2, 0.2, 0.2])
            + make_windows("R2", [0.1, 0.1, 0.9, 0.1, 0.1])
            + make_windows("R3", [0.1, 0.1, 0.1, 0.1, 0.1])
        )
        result = evaluate(predictions, calls, 0.7)
        self.assertEqual(result["risk"]["detected"], 2)
        self.assertEqual(result["risk"]["undetected"], 1)
        self.assertEqual(result["risk"]["median_delay"], 1.0)


class NormalAndBucketTests(unittest.TestCase):
    def test_false_alarm_split_by_difficulty(self):
        hard = make_call(
            "N1", kind="normal", domain="normal", difficulty="hard_negative"
        )
        plain = make_call("N2", kind="normal", domain="normal", difficulty="plain")
        risk = make_call("R1")
        predictions = (
            make_windows("N1", [0.1, 0.9, 0.2])
            + make_windows("N2", [0.1, 0.2, 0.3])
            + make_windows("R1", [0.1, 0.2, 0.9, 0.1, 0.1])
        )
        result = evaluate(predictions, [hard, plain, risk], 0.7)
        self.assertEqual(result["normal"]["total"], 2)
        self.assertEqual(result["normal"]["false_alarms"], 1)
        self.assertEqual(result["normal"]["false_alarm_rate"], 0.5)
        self.assertEqual(
            result["normal"]["by_difficulty"]["hard_negative"]["false_alarms"], 1
        )
        self.assertEqual(result["normal"]["by_difficulty"]["plain"]["false_alarms"], 0)
        self.assertEqual(result["risk"]["detected"], 1)
        self.assertEqual(result["risk"]["by_domain"]["nise_police"]["total"], 1)

    def test_threshold_removes_false_alarm(self):
        hard = make_call(
            "N1", kind="normal", domain="normal", difficulty="hard_negative"
        )
        result = evaluate(make_windows("N1", [0.9, 0.2, 0.1]), [hard], 0.95)
        self.assertEqual(result["normal"]["false_alarms"], 0)

    def test_sweep_uses_each_observed_score(self):
        call = make_call("R1")
        predictions = make_windows("R1", [0.2, 0.5, 0.8, 0.5, 0.1])
        rows = sweep(predictions, [call])
        self.assertEqual([row["threshold"] for row in rows], [0.8, 0.5, 0.2, 0.1])

    def test_choose_threshold_prefers_detection_then_higher_threshold(self):
        rows = [
            {
                "threshold": 0.9,
                "risk": {"detection_rate": 0.9},
                "normal": {"false_alarm_rate": 0.1},
            },
            {
                "threshold": 0.8,
                "risk": {"detection_rate": 0.9},
                "normal": {"false_alarm_rate": 0.2},
            },
            {
                "threshold": 0.5,
                "risk": {"detection_rate": 0.95},
                "normal": {"false_alarm_rate": 0.3},
            },
        ]
        self.assertEqual(choose_threshold(rows, 0.2), 0.9)
        self.assertEqual(choose_threshold(rows, 0.3), 0.5)
        self.assertIsNone(choose_threshold(rows, 0.05))

    def test_pr_auc_excludes_hold(self):
        predictions = make_windows(
            "N1",
            [0.95, 0.9, 0.8, 0.3],
            ["hold", "warn", "warn", "no_evidence"],
        )
        call = make_call("N1", kind="normal", domain="normal", difficulty="plain")
        self.assertEqual(pr_auc(predictions), 1.0)
        result = evaluate(predictions, [call], 0.5)
        self.assertEqual(result["window"]["hold"], 1)
        self.assertEqual(result["window"]["warn"], 2)
        self.assertEqual(result["window"]["no_evidence"], 1)
        self.assertEqual(result["window"]["pr_auc"], 1.0)


if __name__ == "__main__":
    unittest.main()
