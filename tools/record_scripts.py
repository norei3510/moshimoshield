"""Record the reader's voice one turn at a time for the planned fictional scripts.

Space starts and stops a take. A good take is saved and the next missing turn
appears, so closing the window and running this again resumes the session.
Recordings stay under work/, which Git ignores.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
import wave

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from label_windows import load_calls  # noqa: E402

SAMPLE_RATE = 16000
TRIM_SECONDS = 0.1  # the key press is audible at both ends of a take
MIN_SECONDS = 0.3
MIN_PEAK = 0.01
CLIP_PEAK = 0.999
ROLES = {"caller": "かける人", "callee": "受ける人"}


@dataclass(frozen=True)
class Item:
    call_id: str
    turn: int
    speaker: str
    text: str
    path: Path


def load_items(plan_path, scripts, output) -> list[Item]:
    plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    calls = {c["call_id"]: c for c in load_calls(scripts)}
    manifest = json.loads(Path(plan_path).with_name("manifest-v0.json").read_text(encoding="utf-8"))
    splits = {row["call_id"]: row["split"] for row in manifest}
    items = []
    for call_id in plan["calls"]:
        if splits.get(call_id) != "dev":
            raise ValueError(f"開発用ではない通話です: {call_id}")
        for turn in calls[call_id]["turns"]:
            path = Path(output) / call_id / f"{turn['turn']}.wav"
            items.append(Item(call_id, turn["turn"], turn["speaker"], turn["text"], path))
    return items


def clean_take(audio, sample_rate: int = SAMPLE_RATE):
    """Return (trimmed audio, None), or (None, a message to show the reader)."""
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    trim = int(TRIM_SECONDS * sample_rate)
    audio = audio[trim:-trim] if len(audio) > 2 * trim else audio[:0]
    if len(audio) < MIN_SECONDS * sample_rate:
        return None, "短すぎます。もう一度読んでください。"
    peak = float(np.max(np.abs(audio)))
    if peak < MIN_PEAK:
        return None, "声が入っていません。マイクを確認してください。"
    if peak >= CLIP_PEAK:
        return None, "音が割れています。マイクから少し離れてください。"
    return audio, None


def save_wav(path: Path, audio, sample_rate: int = SAMPLE_RATE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    samples = (np.clip(audio, -1, 1) * 32767).astype("<i2")
    temporary = path.with_suffix(".tmp")
    with wave.open(str(temporary), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(sample_rate)
        stream.writeframes(samples.tobytes())
    os.replace(temporary, path)


class Session:
    """Which turn is on screen. No audio device or window, so tests can drive it."""

    def __init__(self, items: list[Item]):
        self.items = items
        self.index = self._first_missing()

    def _first_missing(self) -> int | None:
        return next((i for i, item in enumerate(self.items) if not item.path.is_file()), None)

    @property
    def current(self) -> Item | None:
        return None if self.index is None else self.items[self.index]

    @property
    def previous(self) -> Item | None:
        if self.index in (None, 0):
            return None
        item = self.items[self.index - 1]
        return item if item.call_id == self.current.call_id else None

    @property
    def recorded(self) -> int:
        return sum(item.path.is_file() for item in self.items)

    def save(self, audio) -> None:
        save_wav(self.current.path, audio)
        self.index = self._first_missing()

    def back(self) -> None:
        if self.index is None:
            self.index = len(self.items) - 1
        elif self.index > 0:
            self.index -= 1


class Recorder:
    def __init__(self, device=None):
        import sounddevice as sd

        self.sd = sd
        self.device = device
        self.stream = None
        self.parts = []
        self.level = 0.0

    def _callback(self, indata, frames, timing, status):
        self.parts.append(indata[:, 0].copy())
        self.level = float(np.sqrt(np.mean(indata[:, 0] ** 2)))

    def start(self):
        self.parts = []
        self.stream = self.sd.InputStream(
            device=self.device, samplerate=SAMPLE_RATE, channels=1, dtype="float32",
            blocksize=1600, callback=self._callback)
        self.stream.start()

    def stop(self):
        self.stream.stop()
        self.stream.close()
        self.stream = None
        self.level = 0.0
        return np.concatenate(self.parts) if self.parts else np.zeros(0, dtype=np.float32)

    def play(self, path: Path):
        with wave.open(str(path), "rb") as stream:
            audio = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2")
        self.sd.play(audio.astype("float32") / 32768, SAMPLE_RATE)


class App:
    def __init__(self, root, session: Session, recorder):
        import tkinter as tk

        self.root, self.session, self.recorder = root, session, recorder
        self.recording = False
        root.title("もしもシールド 読み上げ録音")
        root.geometry("860x520")
        pad = {"padx": 24, "pady": 8}
        self.progress = tk.Label(root, font=("Yu Gothic UI", 13), anchor="w")
        self.progress.pack(fill="x", **pad)
        self.context = tk.Label(root, font=("Yu Gothic UI", 13), fg="#666", anchor="w",
                                justify="left", wraplength=800)
        self.context.pack(fill="x", **pad)
        self.role = tk.Label(root, font=("Yu Gothic UI", 15, "bold"), anchor="w")
        self.role.pack(fill="x", **pad)
        self.line = tk.Label(root, font=("Yu Gothic UI", 26), anchor="w", justify="left",
                             wraplength=800, height=3)
        self.line.pack(fill="x", **pad)
        self.status = tk.Label(root, font=("Yu Gothic UI", 14), anchor="w")
        self.status.pack(fill="x", **pad)
        self.meter = tk.Canvas(root, height=14, highlightthickness=0, bg="#e6e6e6")
        self.meter.pack(fill="x", **pad)
        buttons = tk.Frame(root)
        buttons.pack(fill="x", **pad)
        self.toggle_button = tk.Button(buttons, command=self.toggle, takefocus=0, width=18,
                                       font=("Yu Gothic UI", 13))
        self.toggle_button.pack(side="left", padx=(0, 10))
        tk.Button(buttons, text="1つ戻る（Backspace）", command=self.back, takefocus=0,
                  font=("Yu Gothic UI", 13)).pack(side="left", padx=(0, 10))
        tk.Button(buttons, text="直前を聞く（P）", command=self.play, takefocus=0,
                  font=("Yu Gothic UI", 13)).pack(side="left")
        root.bind("<space>", lambda _: self.toggle())
        root.bind("<BackSpace>", lambda _: self.back())
        root.bind("p", lambda _: self.play())
        self.render("スペースキーで録音を始めます。")
        self.tick()

    def render(self, message: str = "") -> None:
        session = self.session
        total = len(session.items)
        self.progress.config(text=f"録音済み {session.recorded} / {total} 発話")
        item = session.current
        if item is None:
            self.context.config(text="")
            self.role.config(text="")
            self.line.config(text="全部録音できました。お疲れさまでした。")
            self.toggle_button.config(text="完了", state="disabled")
            self.status.config(text="ウィンドウを閉じてください。", fg="#000")
            return
        calls = list(dict.fromkeys(i.call_id for i in session.items))
        before = session.previous
        self.progress.config(text=f"録音済み {session.recorded} / {total} 発話　"
                                  f"通話 {calls.index(item.call_id) + 1} / {len(calls)}（{item.call_id}）")
        self.context.config(text=f"直前：{before.text}" if before else "通話の始まり")
        self.role.config(text=ROLES.get(item.speaker, item.speaker))
        self.line.config(text=item.text)
        self.toggle_button.config(text="録音を止める（Space）" if self.recording else "録音する（Space）",
                                  state="normal")
        self.status.config(text=message, fg="#c00000" if self.recording else "#000")

    def toggle(self) -> None:
        if self.session.current is None:
            return
        if not self.recording:
            try:
                self.recorder.start()
            except Exception as exc:
                self.render(f"マイクを開けませんでした：{exc}")
                return
            self.recording = True
            self.render("録音中…読み終えたらスペースキー")
            return
        audio = self.recorder.stop()
        self.recording = False
        take, problem = clean_take(audio)
        if problem:
            self.render(problem)
            return
        self.session.save(take)
        self.render("保存しました。スペースキーで次を録音します。")

    def back(self) -> None:
        if not self.recording:
            self.session.back()
            self.render("読み直す場合はスペースキーを押してください。")

    def play(self) -> None:
        if self.recording:
            return
        item = self.session.current
        path = item.path if item and item.path.is_file() else None
        if path is None:
            done = [i for i in self.session.items if i.path.is_file()]
            path = done[-1].path if done else None
        if path is not None:
            self.recorder.play(path)

    def tick(self) -> None:
        width = self.meter.winfo_width()
        self.meter.delete("all")
        self.meter.create_rectangle(0, 0, min(1.0, self.recorder.level * 8) * width, 14,
                                    fill="#2e7d32", width=0)
        self.root.after(100, self.tick)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", default="data/scripts/recording-plan-v0.json")
    parser.add_argument("--scripts", default="data/scripts/v0")
    parser.add_argument("--output", default="work/recordings/reader1")
    parser.add_argument("--device", type=int, default=None)
    args = parser.parse_args(argv)

    import tkinter as tk

    session = Session(load_items(args.plan, args.scripts, args.output))
    root = tk.Tk()
    App(root, session, Recorder(args.device))
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
