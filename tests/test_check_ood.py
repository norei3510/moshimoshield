import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from check_ood import check, manifest


def turn(n, text, label="none", reasons=(), context=None, speaker="caller"):
    return {"turn": n, "speaker": speaker, "text": text, "label": label,
            "reasons": list(reasons), "context_from": context}


def ood(call_id="OOD-A01", **extra):
    call = {"call_id": call_id, "series_id": call_id, "domain": "other_scheme", "call_kind": "risk",
            "difficulty": "typical", "source": "fictional_ood_draft", "review_status": "ai_draft",
            "writer": "ai-writer-a", "ood_group": "other_scheme",
            "turns": [turn(1, "投資の枠が今日だけ空いています。手付金を振り込んでください。", "evidence",
                           ["money_action"])]}
    call.update(extra)
    return call


TRAINING = [{"call_id": "NP-01", "turns": [turn(1, "安全な口座へお金を移していただく必要があります。")]}]


class CheckOodTest(unittest.TestCase):
    def test_valid_call_passes_and_other_scheme_is_a_risk_domain(self):
        self.assertEqual(check([ood()], TRAINING), [])

    def test_training_overlap_is_rejected_ignoring_punctuation(self):
        call = ood(turns=[turn(1, "安全な口座へ、お金を移して いただく必要があります", "evidence", ["money_action"])])
        self.assertTrue(any("15字以上一致" in p for p in check([call], TRAINING)))

    def test_bad_group_writer_and_duplicate_ids(self):
        problems = check([ood(ood_group="x"), ood(writer="someone")], TRAINING)
        self.assertTrue(any("ood_group" in p for p in problems))
        self.assertTrue(any("writer" in p for p in problems))
        self.assertTrue(any("重複" in p for p in problems))

    def test_manifest_keeps_the_external_writer_as_holdout(self):
        rows = manifest([ood("OOD-B01", writer="external-ai"), ood("OOD-A02"), ood("OOD-A01")])
        self.assertEqual([r["call_id"] for r in rows], ["OOD-A01", "OOD-A02", "OOD-B01"])
        self.assertEqual([r["split"] for r in rows], ["ood_dev", "ood_dev", "ood_holdout"])


if __name__ == "__main__":
    unittest.main()
