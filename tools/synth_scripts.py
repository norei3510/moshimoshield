"""Synthesize one WAV per turn with the Windows SAPI Japanese voice.

Only calls in the requested split are written, so the test scripts stay out of
ASR tuning. Output: <output>/<call_id>/<turn>.wav, 16 kHz, 16-bit, mono.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from label_windows import load_calls  # noqa: E402

VOICE = "Microsoft Haruka Desktop"
# One voice only: a slower rate for the callee is a crude speaker difference.
CALLEE_RATE = -2

POWERSHELL = r"""
param([string]$JobsPath, [string]$Voice)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$speech = New-Object System.Speech.Synthesis.SpeechSynthesizer
$speech.SelectVoice($Voice)
$format = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(
    16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,
    [System.Speech.AudioFormat.AudioChannel]::Mono)
$jobs = Get-Content -Raw -Encoding UTF8 $JobsPath | ConvertFrom-Json
foreach ($job in $jobs) {
    $speech.Rate = [int]$job.rate
    $speech.SetOutputToWaveFile($job.path, $format)
    $speech.Speak($job.text)
    $speech.SetOutputToNull()
}
$speech.Dispose()
"""


def build_jobs(calls, splits, split, output):
    jobs = []
    for call in calls:
        if splits.get(call["call_id"]) != split:
            continue
        caller = call["turns"][0]["speaker"]
        for turn in call["turns"]:
            path = Path(output) / call["call_id"] / f"{turn['turn']}.wav"
            path.parent.mkdir(parents=True, exist_ok=True)
            jobs.append({
                "path": str(path.resolve()),
                "text": turn["text"],
                "rate": 0 if turn["speaker"] == caller else CALLEE_RATE,
            })
    return jobs


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scripts", default="data/scripts/v0")
    parser.add_argument("--manifest", default="data/scripts/manifest-v0.json")
    parser.add_argument("--split", default="dev", choices=("dev",))
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    splits = {row["call_id"]: row["split"] for row in manifest}
    jobs = build_jobs(load_calls(args.scripts), splits, args.split, args.output)
    with tempfile.TemporaryDirectory() as directory:
        script = Path(directory) / "synth.ps1"
        script.write_text("﻿" + POWERSHELL, encoding="utf-8")
        jobs_path = Path(directory) / "jobs.json"
        jobs_path.write_text("﻿" + json.dumps(jobs, ensure_ascii=False), encoding="utf-8")
        subprocess.run(
            ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
             str(script), str(jobs_path), VOICE],
            check=True,
        )
    print(f"音声 {len(jobs)} 件 -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
