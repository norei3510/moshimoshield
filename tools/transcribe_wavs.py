"""Transcribe per-turn WAVs and rebuild the windows from the recognized text.

Generation settings match moshimoshield.engine.LocalEngine.transcribe. Turn
boundaries come from the script, which is easier than the app's energy VAD.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
import wave
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parent))
from label_windows import build_windows, load_calls  # noqa: E402


def read_wav(path):
    import numpy as np

    with wave.open(str(path), "rb") as stream:
        if stream.getframerate() != 16000 or stream.getsampwidth() != 2 or stream.getnchannels() != 1:
            raise ValueError(f"16kHz 16bit モノラルではありません: {path}")
        return np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2").astype("float32") / 32768


def telephone_band(audio, seed: int, snr_db: float = 20.0):
    """Approximate a landline: 8 kHz, 300-3400 Hz, with fixed-seed noise."""
    import numpy as np
    from scipy.signal import butter, resample_poly, sosfilt

    narrow = resample_poly(audio, 1, 2)
    narrow = sosfilt(butter(4, [300, 3400], "bandpass", fs=8000, output="sos"), narrow)
    power = float(np.mean(narrow ** 2))
    if power > 0:
        noise = np.random.default_rng(seed).normal(size=len(narrow))
        narrow = narrow + noise * (power / 10 ** (snr_db / 10)) ** 0.5
    return resample_poly(narrow, 2, 1).astype("float32")


def edit_distance(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(previous[j] + 1, current[-1] + 1, previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def comparable(text: str) -> str:
    """Drop spacing and punctuation so the rate reflects the words."""
    import re
    import unicodedata

    return re.sub(r"[\s、。，．,.!?！？…「」]", "", unicodedata.normalize("NFKC", text))


def replace_turns(call: dict, recognized: dict[int, str]) -> dict:
    result = copy.deepcopy(call)
    for turn in result["turns"]:
        turn["script_text"] = turn["text"]
        turn["text"] = recognized[turn["turn"]]
    return result


def complete_calls(calls, wav_dir: Path):
    """Split calls into those with every turn recorded and those only partly done."""
    kept, partial = [], []
    for call in calls:
        folder = Path(wav_dir) / call["call_id"]
        if not folder.is_dir():
            continue
        if all((folder / f"{turn['turn']}.wav").is_file() for turn in call["turns"]):
            kept.append(call)
        else:
            partial.append(call["call_id"])
    return kept, partial


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wav-dir", required=True)
    parser.add_argument("--scripts", default="data/scripts/v0")
    parser.add_argument("--model", required=True, help="local Whisper directory")
    parser.add_argument("--condition", choices=("wide", "phone"), required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)

    import numpy as np
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = WhisperProcessor.from_pretrained(args.model, local_files_only=True)
    model = WhisperForConditionalGeneration.from_pretrained(
        args.model, local_files_only=True, use_safetensors=True,
        attn_implementation="eager").eval().to(device)

    wav_dir = Path(args.wav_dir)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    calls, partial = complete_calls(load_calls(args.scripts), wav_dir)
    if partial:
        print(f"録音が途中の通話を除外: {partial}")

    windows = []
    errors = characters = empty = turns = 0
    for call in calls:
        recognized = {}
        for turn in call["turns"]:
            path = wav_dir / call["call_id"] / f"{turn['turn']}.wav"
            audio = read_wav(path)
            if args.condition == "phone":
                audio = telephone_band(audio, zlib.crc32(str(path.relative_to(wav_dir)).encode()))
            peak = float(np.max(np.abs(audio)))
            if 0 < peak < .5:
                audio = audio * min(50.0, .5 / peak)
            features = processor(audio, sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
            with torch.inference_mode():
                ids = model.generate(
                    features.input_features.to(device),
                    attention_mask=features.attention_mask.to(device),
                    language="ja", task="transcribe",
                    max_new_tokens=128, num_beams=1, do_sample=False)
            text = processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
            recognized[turn["turn"]] = text
            reference, hypothesis = comparable(turn["text"]), comparable(text)
            errors += edit_distance(reference, hypothesis)
            characters += len(reference)
            empty += not hypothesis
            turns += 1
        converted = replace_turns(call, recognized)
        (output / f"{call['call_id']}.json").write_text(
            json.dumps(converted, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        windows.extend(build_windows(converted))

    with (output / "windows.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for window in windows:
            stream.write(json.dumps(window, ensure_ascii=False) + "\n")
    stats = {"condition": args.condition, "calls": len(calls), "turns": turns, "empty_turns": empty,
             "characters": characters, "edit_errors": errors, "cer": errors / characters}
    (output.parent / f"asr-stats-{args.condition}.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
