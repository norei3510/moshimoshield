import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from tools.script_stats import main, render, summarize


def call(call_id, call_kind, domain, labels):
    return {
        "call_id": call_id,
        "call_kind": call_kind,
        "domain": domain,
        "turns": [
            {"turn": number, "label": label}
            for number, label in enumerate(labels, 1)
        ],
    }


CALLS = [
    call("R1", "risk", "nise_police", ["none", "evidence"]),
    call("R2", "risk", "nise_police", ["none", "evidence"]),
    call("R3", "risk", "kakuu_seikyu", ["hold", "evidence"]),
    call("R4", "risk", "kakuu_seikyu", ["none", "none"]),
    call("N1", "normal", "normal", ["none"]),
    call("N2", "normal", "normal", ["none"]),
]


class ScriptStatsTests(unittest.TestCase):
    def test_turns_summary_includes_rounding(self):
        summary = summarize(CALLS)
        risk = summary["by_kind"]["risk"]
        self.assertEqual(risk["calls"], 4)
        self.assertEqual(risk["turns_min"], 2)
        self.assertEqual(risk["turns_mean"], 2.0)
        self.assertEqual(risk["turns_max"], 2)

        uneven = summarize(
            [
                call("A", "risk", "nise_police", ["none"]),
                call("B", "risk", "nise_police", ["none", "none"]),
                call("C", "risk", "nise_police", ["none", "none"]),
            ]
        )
        self.assertEqual(uneven["by_kind"]["risk"]["turns_mean"], 1.67)
        self.assertEqual(uneven["by_kind"]["risk"]["turns_min"], 1)
        self.assertEqual(uneven["by_kind"]["risk"]["turns_max"], 2)

    def test_labels_are_zero_filled(self):
        summary = summarize(CALLS)
        self.assertEqual(
            summary["by_kind"]["risk"]["labels"],
            {"evidence": 3, "hold": 1, "none": 4},
        )
        self.assertEqual(
            summary["by_kind"]["normal"]["labels"],
            {"evidence": 0, "hold": 0, "none": 2},
        )

    def test_keys_are_sorted(self):
        summary = summarize(CALLS)
        self.assertEqual(list(summary), ["by_kind", "by_domain"])
        self.assertEqual(list(summary["by_kind"]), ["normal", "risk"])
        self.assertEqual(
            list(summary["by_domain"]),
            ["kakuu_seikyu", "nise_police", "normal"],
        )

    def test_empty_list(self):
        self.assertEqual(summarize([]), {"by_kind": {}, "by_domain": {}})

    def test_missing_call_kind_raises_key_error(self):
        broken = {"call_id": "X1", "domain": "normal", "turns": []}
        with self.assertRaises(KeyError):
            summarize([broken])

    def test_render_contains_kind_names_and_tables(self):
        text = render(summarize(CALLS))
        self.assertIn("| risk |", text)
        self.assertIn("| normal |", text)
        self.assertIn("nise_police", text)
        self.assertIn("turns_mean", text)
        for line in text.splitlines():
            if line.startswith("| "):
                self.assertTrue(line.endswith(" |"))

    def test_cli_without_scripts_exits_2(self):
        with tempfile.TemporaryDirectory() as directory:
            stderr = io.StringIO()
            with redirect_stderr(stderr):
                code = main(["--dir", directory])
        self.assertEqual(code, 2)
        self.assertTrue(stderr.getvalue().strip())

    def test_cli_json_matches_summarize(self):
        risk = call("R1", "risk", "nise_police", ["evidence", "none"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "r1.json"
            path.write_text(json.dumps(risk, ensure_ascii=False), encoding="utf-8")
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                code = main(["--dir", directory, "--json"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(stdout.getvalue()), summarize([risk]))


if __name__ == "__main__":
    unittest.main()
