"""Bounded speaker-to-microphone functional check; no microphone audio is saved."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wav", type=Path, required=True, help="Synthetic test voice played through speakers")
    parser.add_argument("--device", type=int, default=None)
    args = parser.parse_args()
    import sounddevice as sd
    import soundfile as sf
    from moshimoshield.audio import Microphone, warning_sound
    from moshimoshield.engine import LocalEngine, Conversation
    with LocalEngine(lambda _: None) as engine:
        segments, statuses, levels = [], [], []
        audio, rate = sf.read(args.wav, dtype="float32")
        started = threading.Event()

        def on_status(value):
            statuses.append(value)
            if "マイク入力中" in value:
                started.set()

        mic = Microphone(lambda audio, rate, ended: segments.append((audio, rate, ended)), on_status, levels.append)
        mic.start(args.device)
        try:
            if not started.wait(8):
                raise RuntimeError("Microphone did not start: " + repr(statuses))
            time.sleep(.5)
            sd.play(audio, rate, blocking=True)
            time.sleep(1.2)
        finally:
            mic.stop()
        if mic.thread.is_alive():
            raise RuntimeError("Microphone failed to stop")
        context = Conversation()
        decisions = []
        for segment, sample_rate, _ in segments:
            text = engine.transcribe(segment, sample_rate)
            if text:
                decision = engine.classify(context.append(text))
                # Never save actual mic text; report only control-flow facts/length.
                decisions.append({"characters": len(text), "score": round(decision.score, 3), "model_version": decision.model_version,
                                  "warning": decision.warning, "inference_seconds": decision.inference_seconds})
    warning = any(item["warning"] for item in decisions)
    sound_called = False
    if warning:
        warning_sound()
        sound_called = True
    report = {"created_at": datetime.now(timezone.utc).isoformat(),
              "input_device": args.device if args.device is not None else int(sd.default.device[0]),
              "microphone_opened": started.is_set(), "microphone_stopped": not mic.thread.is_alive(),
              "microphone_audio_saved": False, "microphone_text_saved": False,
              "input_frames": len(levels), "peak_rms": max(levels, default=0),
              "segments": len(segments), "decisions": decisions,
              "warning_generated": warning, "warning_sound_call_succeeded": sound_called,
              "scope": "Synthetic speaker-to-mic functional check, not fraud accuracy or audibility evaluation"}
    out = ROOT / "work/live-smoke.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=True, indent=2))
    if not warning:
        raise RuntimeError("No risk warning from speaker-to-microphone test. Inspect input device/level.")


if __name__ == "__main__":
    main()
