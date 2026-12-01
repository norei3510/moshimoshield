import json
import unittest
from pathlib import Path

from tools.label_windows import (
    build_windows,
    load_calls,
    validate_call,
    validate_manifest,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "scripts" / "v0"
MANIFEST_PATH = ROOT / "data" / "scripts" / "manifest-v0.json"


def turn(speaker, text, label="none", reasons=None, context=None):
    return {
        "speaker": speaker,
        "text": text,
        "label": label,
        "reasons": list(reasons or []),
        "context_from": context,
    }


def make_call(turns, **overrides):
    call = {
        "call_id": "T-01",
        "series_id": "S01",
        "domain": "nise_police",
        "call_kind": "risk",
        "difficulty": "typical",
        "source": "fictional_ai_draft",
        "review_status": "ai_draft",
        "turns": [],
    }
    call.update(overrides)
    for position, item in enumerate(turns, 1):
        entry = dict(item)
        entry["turn"] = position
        call["turns"].append(entry)
    return call


def risk_turns():
    return [
        turn("caller", "もしもし。"),
        turn("callee", "はい。"),
        turn("caller", "口座へ振り込んでください。", "evidence", ["money_action"]),
        turn("callee", "わかりました。"),
    ]


def normal_turns():
    return [
        turn("caller", "もしもし。"),
        turn("callee", "はい。"),
        turn("caller", "書類を送りますので、確認してください。"),
        turn("callee", "わかりました。"),
    ]


def context_call():
    return make_call(
        [
            turn("caller", "あ"),
            turn("callee", "い"),
            turn("caller", "う", "evidence", ["money_action"], 1),
            turn("callee", "え"),
        ]
    )


class ValidationTests(unittest.TestCase):
    def test_valid_risk_and_normal_calls_have_no_problems(self):
        self.assertEqual(validate_call(make_call(risk_turns())), [])
        self.assertEqual(
            validate_call(
                make_call(
                    normal_turns(), domain="normal", call_kind="normal", difficulty="plain"
                )
            ),
            [],
        )

    def test_non_object_is_rejected(self):
        self.assertTrue(validate_call([]))

    def test_missing_required_fields(self):
        for key in (
            "call_id",
            "series_id",
            "domain",
            "call_kind",
            "difficulty",
            "source",
            "review_status",
            "turns",
        ):
            call = make_call(risk_turns())
            del call[key]
            problems = validate_call(call)
            self.assertTrue(problems, key)
            self.assertTrue(any(key in problem for problem in problems), key)

    def test_missing_turn_field(self):
        call = make_call(risk_turns())
        del call["turns"][1]["text"]
        problems = validate_call(call)
        self.assertTrue(any("text" in problem for problem in problems))

    def test_invalid_field_values(self):
        for key, value in (
            ("domain", "bogus"),
            ("call_kind", "maybe"),
            ("difficulty", "easy"),
            ("source", "real_call"),
            ("review_status", "approved"),
        ):
            call = make_call(risk_turns())
            call[key] = value
            self.assertTrue(validate_call(call), key)

    def test_turn_numbers_must_be_sequential(self):
        call = make_call(risk_turns())
        call["turns"][2]["turn"] = 9
        self.assertTrue(
            any("連番" in problem for problem in validate_call(call))
        )

    def test_speaker_must_be_caller_or_callee(self):
        call = make_call(risk_turns())
        call["turns"][0]["speaker"] = "operator"
        self.assertTrue(
            any("speaker" in problem for problem in validate_call(call))
        )

    def test_evidence_requires_a_reason_tag(self):
        call = make_call(risk_turns())
        call["turns"][2]["reasons"] = []
        self.assertTrue(
            any("理由タグ" in problem for problem in validate_call(call))
        )

    def test_none_and_hold_reject_reasons(self):
        for label in ("none", "hold"):
            call = make_call(risk_turns())
            call["turns"][0]["label"] = label
            call["turns"][0]["reasons"] = ["money_action"]
            self.assertTrue(
                any("reasons" in problem for problem in validate_call(call)), label
            )

    def test_none_and_hold_reject_context_from(self):
        for label in ("none", "hold"):
            call = make_call(risk_turns())
            call["turns"][0]["label"] = label
            call["turns"][0]["context_from"] = 1
            self.assertTrue(
                any("context_from" in problem for problem in validate_call(call)), label
            )

    def test_unknown_reason_tag_is_rejected(self):
        call = make_call(risk_turns())
        call["turns"][2]["reasons"] = ["money_action", "bogus_tag"]
        self.assertTrue(
            any("未知の理由タグ" in problem for problem in validate_call(call))
        )

    def test_context_from_must_be_within_the_utterance(self):
        for value in (0, 9, "1", True):
            call = make_call(risk_turns())
            call["turns"][2]["context_from"] = value
            self.assertTrue(
                any("context_from" in problem for problem in validate_call(call)), value
            )

    def test_risk_requires_a_request_tag(self):
        call = make_call(
            [
                turn("caller", "もしもし。"),
                turn("callee", "はい。"),
                turn("caller", "誰にも言わないでください。", "evidence", ["secrecy"]),
            ]
        )
        self.assertTrue(
            any("要求タグ" in problem for problem in validate_call(call))
        )

    def test_normal_rejects_evidence(self):
        call = make_call(risk_turns(), domain="normal", call_kind="normal")
        self.assertTrue(
            any("evidence" in problem for problem in validate_call(call))
        )

    def test_domain_and_call_kind_must_match(self):
        call = make_call(risk_turns(), call_kind="normal")
        self.assertTrue(
            any("整合" in problem for problem in validate_call(call))
        )
        call = make_call(risk_turns(), domain="normal")
        self.assertTrue(
            any("整合" in problem for problem in validate_call(call))
        )


def manifest_entry(call, *, split="dev", target_turns=None, status="done"):
    return {
        "call_id": call["call_id"],
        "series_id": call["series_id"],
        "domain": call["domain"],
        "difficulty": call["difficulty"],
        "split": split,
        "target_turns": len(call["turns"]) if target_turns is None else target_turns,
        "scenario": "テスト用",
        "status": status,
    }


class ManifestValidationTests(unittest.TestCase):
    def test_valid_manifest_and_calls_have_no_problems(self):
        call = make_call(risk_turns())
        self.assertEqual(validate_manifest([call], [manifest_entry(call)]), [])

    def test_missing_call_file_is_reported(self):
        call = make_call(risk_turns())
        manifest = [manifest_entry(call), dict(manifest_entry(call), call_id="T-99")]
        problems = validate_manifest([call], manifest)
        self.assertTrue(any("T-99" in problem for problem in problems))
        self.assertTrue(any("台本ファイルがありません" in problem for problem in problems))

    def test_extra_call_file_is_reported(self):
        call = make_call(risk_turns())
        extra = make_call(risk_turns(), call_id="T-02", series_id="S02")
        problems = validate_manifest([call, extra], [manifest_entry(call)])
        self.assertTrue(any("T-02" in problem for problem in problems))
        self.assertTrue(any("manifest にない" in problem for problem in problems))

    def test_attribute_mismatch_is_reported(self):
        call = make_call(risk_turns())
        for key, value in (
            ("series_id", "S99"),
            ("domain", "normal"),
            ("difficulty", "plain"),
        ):
            manifest = [dict(manifest_entry(call), **{key: value})]
            problems = validate_manifest([call], manifest)
            self.assertTrue(any(key in problem for problem in problems), key)

    def test_call_kind_must_match_domain(self):
        call = make_call(risk_turns(), call_kind="normal")
        problems = validate_manifest([call], [manifest_entry(call)])
        self.assertTrue(any("call_kind" in problem for problem in problems))

    def test_turn_count_must_be_within_one_of_target(self):
        call = make_call(risk_turns())
        target = len(call["turns"])
        for target_turns, valid in (
            (target - 1, True),
            (target, True),
            (target + 1, True),
            (target + 2, False),
            (target - 2, False),
        ):
            problems = validate_manifest(
                [call], [manifest_entry(call, target_turns=target_turns)]
            )
            self.assertEqual(problems == [], valid, target_turns)

    def test_invalid_target_turns_is_reported(self):
        call = make_call(risk_turns())
        for value in (0, -1, "4", True, None):
            entry = manifest_entry(call)
            entry["target_turns"] = value
            problems = validate_manifest([call], [entry])
            self.assertTrue(any("target_turns" in problem for problem in problems), value)

    def test_series_must_not_cross_splits(self):
        first = make_call(risk_turns())
        second = make_call(risk_turns(), call_id="T-02")
        problems = validate_manifest(
            [first, second],
            [
                manifest_entry(first, split="dev"),
                manifest_entry(second, split="test"),
            ],
        )
        self.assertTrue(any("series_id" in problem for problem in problems))
        self.assertTrue(any("split" in problem for problem in problems))

    def test_same_series_in_the_same_split_is_allowed(self):
        first = make_call(risk_turns())
        second = make_call(risk_turns(), call_id="T-02")
        problems = validate_manifest(
            [first, second],
            [
                manifest_entry(first, split="dev"),
                manifest_entry(second, split="dev"),
            ],
        )
        self.assertEqual(problems, [])

    def test_manifest_must_be_a_list(self):
        self.assertTrue(validate_manifest([], {}))

    def test_duplicate_manifest_call_ids_are_reported(self):
        call = make_call(risk_turns())
        entry = manifest_entry(call)
        problems = validate_manifest([call], [entry, dict(entry)])
        self.assertTrue(any("重複" in problem for problem in problems))

    def test_duplicate_call_files_are_reported(self):
        call = make_call(risk_turns())
        problems = validate_manifest([call, dict(call)], [manifest_entry(call)])
        self.assertTrue(any("重複" in problem for problem in problems))


class WindowTests(unittest.TestCase):
    def test_warn_when_evidence_context_is_inside(self):
        labels = [w["label"] for w in build_windows(context_call(), max_chars=100)]
        self.assertEqual(
            labels, ["no_evidence", "no_evidence", "warn", "warn"]
        )

    def test_hold_when_evidence_context_is_cut(self):
        windows = build_windows(context_call(), max_chars=1)
        self.assertEqual(windows[2]["label"], "hold")
        self.assertEqual(windows[3]["label"], "no_evidence")
        self.assertEqual(
            [w["label"] for w in windows],
            ["no_evidence", "no_evidence", "hold", "no_evidence"],
        )

    def test_hold_when_a_hold_turn_is_inside(self):
        call = make_call(
            [
                turn("caller", "もしもし"),
                turn("caller", "たぶんね", "hold"),
                turn("caller", "そうです"),
            ]
        )
        self.assertEqual(
            [w["label"] for w in build_windows(call, max_chars=100)],
            ["no_evidence", "hold", "hold"],
        )

    def test_warn_wins_over_hold(self):
        call = make_call(
            [
                turn("caller", "えっと", "hold"),
                turn("caller", "振り込んでください。", "evidence", ["money_action"], 1),
                turn("caller", "お願いします。"),
            ]
        )
        self.assertEqual(
            [w["label"] for w in build_windows(call, max_chars=100)],
            ["hold", "warn", "warn"],
        )

    def test_no_evidence_without_evidence_or_hold(self):
        windows = build_windows(
            make_call(normal_turns(), domain="normal", call_kind="normal"),
            max_chars=100,
        )
        self.assertEqual({w["label"] for w in windows}, {"no_evidence"})

    def test_text_does_not_exceed_max_chars(self):
        for window in build_windows(make_call(risk_turns()), max_chars=30):
            self.assertLessEqual(len(window["text"]), 30)

    def test_latest_utterance_is_truncated_to_its_tail(self):
        body = "あ" * 100
        call = make_call([turn("caller", body)])
        window = build_windows(call, max_chars=20)[0]
        expected = body[-20:]
        self.assertEqual(window["text"], expected)
        self.assertEqual(len(window["text"]), 20)

    def test_older_utterances_are_dropped_whole(self):
        call = make_call(risk_turns())
        lines = [
            t["text"]
            for t in call["turns"]
        ]
        for window in build_windows(call, max_chars=25):
            self.assertLessEqual(len(window["text"]), 25)
            for line in window["text"].split("\n"):
                self.assertIn(line, lines)

    def test_window_fields_and_evidence_turns(self):
        key_order = [
            "call_id",
            "series_id",
            "call_kind",
            "domain",
            "difficulty",
            "end_turn",
            "text",
            "label",
            "evidence_turns",
        ]
        window = build_windows(context_call(), max_chars=100)[-1]
        self.assertEqual(list(window), key_order)
        self.assertEqual(window["end_turn"], 4)
        self.assertEqual(window["evidence_turns"], [3])
        self.assertNotIn("nise_police", window["text"])
        self.assertNotIn("risk", window["text"])

    def test_bad_max_chars_is_rejected(self):
        for value in (0, -1, True, 2.5):
            with self.assertRaises(ValueError):
                build_windows(make_call(risk_turns()), max_chars=value)


class RealScriptTests(unittest.TestCase):
    def test_all_sixty_scripts_validate(self):
        calls = load_calls(DATA_DIR)
        self.assertEqual(len(calls), 60)
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        self.assertEqual(
            sorted(call["call_id"] for call in calls),
            sorted(entry["call_id"] for entry in manifest),
        )
        for call in calls:
            self.assertEqual(validate_call(call), [], call["call_id"])
            self.assertGreaterEqual(len(call["turns"]), 12, call["call_id"])
            self.assertLessEqual(len(call["turns"]), 18, call["call_id"])

    def test_manifest_matches_all_scripts(self):
        calls = load_calls(DATA_DIR)
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        self.assertEqual(validate_manifest(calls, manifest), [])

    def test_scripts_include_at_least_two_hold_turns(self):
        calls = load_calls(DATA_DIR)
        holds = [
            turn
            for call in calls
            for turn in call["turns"]
            if turn["label"] == "hold"
        ]
        self.assertGreaterEqual(len(holds), 2)


if __name__ == "__main__":
    unittest.main()
