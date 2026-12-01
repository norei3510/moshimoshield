from __future__ import annotations

from collections import deque
import queue
import threading
import time
import numpy as np


class Segmenter:
    """Energy VAD: 100ms frames, 0.7s trailing silence, bounded 6s chunks."""
    def __init__(self, sample_rate=16000, threshold=.001, max_seconds=6):
        self.sample_rate = sample_rate
        self.threshold = threshold
        self.max_seconds = max_seconds
        self.pre = deque(maxlen=3)
        self.parts = []
        self.samples = 0
        self.silence = 0
        self.voiced = 0

    def feed(self, frame):
        frame = np.asarray(frame, dtype=np.float32).reshape(-1)
        voiced = float(np.sqrt(np.mean(frame * frame))) >= self.threshold
        if not self.parts:
            self.pre.append(frame.copy())
            if not voiced:
                return None
            self.parts = list(self.pre)
            self.pre.clear()
            self.samples = sum(map(len, self.parts))
            self.voiced = len(frame)
            self.silence = 0
        else:
            self.parts.append(frame.copy())
            self.samples += len(frame)
            self.voiced += len(frame) if voiced else 0
            self.silence = 0 if voiced else self.silence + len(frame)
        if self.silence >= .7 * self.sample_rate or self.samples >= self.max_seconds * self.sample_rate:
            return self.flush(overlap=self.silence < .7 * self.sample_rate)
        return None

    def flush(self, overlap=False):
        if not self.parts:
            return None
        audio = np.concatenate(self.parts)
        valid = self.voiced >= .3 * self.sample_rate
        self.parts, self.samples, self.voiced, self.silence = [], 0, 0, 0
        if overlap:
            self.pre.append(audio[-int(.3 * self.sample_rate):].copy())
        return audio if valid else None


class Microphone:
    def __init__(self, on_segment, on_status, on_level, threshold=.001):
        self.on_segment, self.on_status, self.on_level = on_segment, on_status, on_level
        self.threshold = threshold
        self.stop_event = threading.Event()
        self.thread = None

    def start(self, device=None):
        if self.thread and self.thread.is_alive():
            raise RuntimeError("マイクは既に動作中です。")
        self.stop_event.clear()
        self.thread = threading.Thread(target=self._run, args=(device,), daemon=True)
        self.thread.start()

    def _run(self, device):
        import sounddevice as sd
        frames = queue.Queue(maxsize=100)
        segmenter = Segmenter(threshold=self.threshold)
        overflow = threading.Event()

        def callback(indata, count, timing, status):
            if status:
                overflow.set()
            try:
                frames.put_nowait(indata[:, 0].copy())
            except queue.Full:
                overflow.set()

        failed = False
        try:
            # MME input supports 16kHz on this PC; report errors instead of pretending to listen.
            with sd.InputStream(device=device, samplerate=16000, channels=1, dtype="float32",
                                blocksize=1600, callback=callback):
                self.on_status("マイク入力中。停止すると録音を終了します。")
                while not self.stop_event.is_set():
                    try:
                        frame = frames.get(timeout=.15)
                    except queue.Empty:
                        continue
                    self.on_level(float(np.sqrt(np.mean(frame * frame))))
                    if overflow.is_set():
                        self.on_status("音声入力に欠落がありました。会話をもう一度確認してください。")
                        overflow.clear()
                    segment = segmenter.feed(frame)
                    if segment is not None:
                        self.on_segment(segment, 16000, time.monotonic())
        except Exception as exc:
            failed = True
            self.on_status(f"マイクエラー：{exc}")
        finally:
            self.stop_event.set()
            self.on_level(0)
            if not failed:
                self.on_status("マイク停止。未処理音声は破棄しました。")

    def stop(self):
        self.stop_event.set()
        if self.thread and self.thread is not threading.current_thread():
            self.thread.join(timeout=.5)


def warning_sound():
    """One short local warning. No background repeat or Windows volume changes."""
    import winsound
    winsound.Beep(880, 180)
