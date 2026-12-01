import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import numpy as np

from record_scripts import SAMPLE_RATE, App, Item, Session, clean_take, load_items, save_wav
from transcribe_wavs import complete_calls


def voice(seconds=1.0, peak=0.3):
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    return (peak * np.sin(2 * np.pi * 440 * t)).astype("float32")


class PlanTest(unittest.TestCase):
    def test_plan_reads_only_dev_calls_of_every_kind(self):
        plan = json.loads((ROOT / "data/scripts/recording-plan-v0.json").read_text(encoding="utf-8"))
        manifest = json.loads((ROOT / "data/scripts/manifest-v0.json").read_text(encoding="utf-8"))
        rows = {row["call_id"]: row for row in manifest}
        self.assertEqual(len(set(plan["calls"])), 12)
        self.assertEqual({rows[c]["split"] for c in plan["calls"]}, {"dev"})
        kinds = [rows[c]["domain"] == "normal" for c in plan["calls"]]
        self.assertEqual(kinds.count(True), 6)
        with tempfile.TemporaryDirectory() as directory:
            items = load_items(ROOT / "data/scripts/recording-plan-v0.json", ROOT / "data/scripts/v0", directory)
        self.assertEqual(len(items), 177)


class TakeTest(unittest.TestCase):
    def test_good_take_loses_the_key_press_at_both_ends(self):
        take, problem = clean_take(voice(1.0))
        self.assertIsNone(problem)
        self.assertEqual(len(take), int(.8 * SAMPLE_RATE))

    def test_bad_takes_are_refused(self):
        self.assertIn("短すぎ", clean_take(voice(.4))[1])
        self.assertIn("声が入っていません", clean_take(voice(1.0, .001))[1])
        self.assertIn("割れて", clean_take(voice(1.0, 1.0))[1])


class SessionTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        base = Path(self.directory.name)
        self.items = [Item("A", n, "caller", f"発話{n}", base / "A" / f"{n}.wav") for n in (1, 2, 3)]

    def test_saves_in_16k_mono_and_moves_on(self):
        session = Session(self.items)
        session.save(voice(.5))
        self.assertEqual(session.current.turn, 2)
        self.assertEqual(session.previous.turn, 1)
        with wave.open(str(self.items[0].path), "rb") as stream:
            self.assertEqual((stream.getframerate(), stream.getnchannels(), stream.getsampwidth()),
                             (16000, 1, 2))

    def test_resumes_at_first_missing_turn(self):
        save_wav(self.items[0].path, voice(.5))
        self.assertEqual(Session(self.items).current.turn, 2)

    def test_redo_overwrites_then_returns_to_first_missing(self):
        session = Session(self.items)
        session.save(voice(.5))
        session.save(voice(.5))
        session.back()
        session.back()
        self.assertEqual(session.current.turn, 1)
        session.save(voice(.7))
        self.assertEqual(session.current.turn, 3)
        with wave.open(str(self.items[0].path), "rb") as stream:
            self.assertEqual(stream.getnframes(), int(.7 * SAMPLE_RATE))

    def test_finishes_and_can_go_back_from_the_end(self):
        session = Session(self.items)
        for _ in self.items:
            session.save(voice(.5))
        self.assertIsNone(session.current)
        session.back()
        self.assertEqual(session.current.turn, 3)


class FakeRecorder:
    level = 0.0

    def start(self):
        pass

    def stop(self):
        return voice(1.0)

    def play(self, path):
        self.played = path


class WindowTest(unittest.TestCase):
    def test_space_records_two_turns(self):
        try:
            import tkinter as tk
            root = tk.Tk()
        except Exception as exc:
            self.skipTest(f"ウィンドウを開けません: {exc}")
        self.addCleanup(root.destroy)
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            items = [Item("A", n, "caller", f"発話{n}", base / "A" / f"{n}.wav") for n in (1, 2)]
            app = App(root, Session(items), FakeRecorder())
            root.update()
            self.assertEqual(app.line.cget("text"), "発話1")
            for _ in range(2):
                app.toggle()
                self.assertTrue(app.recording)
                app.toggle()
            root.update()
            self.assertTrue(all(item.path.is_file() for item in items))
            self.assertIn("全部録音", app.line.cget("text"))


class CompleteCallsTest(unittest.TestCase):
    def test_partly_recorded_calls_are_left_out(self):
        calls = [{"call_id": "A", "turns": [{"turn": 1}, {"turn": 2}]},
                 {"call_id": "B", "turns": [{"turn": 1}]},
                 {"call_id": "C", "turns": [{"turn": 1}]}]
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            save_wav(base / "A" / "1.wav", voice(.5))
            save_wav(base / "B" / "1.wav", voice(.5))
            kept, partial = complete_calls(calls, base)
        self.assertEqual([c["call_id"] for c in kept], ["B"])
        self.assertEqual(partial, ["A"])


if __name__ == "__main__":
    unittest.main()
