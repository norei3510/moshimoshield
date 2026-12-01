"""Zero-shot scam judgment with a local LLM served by llama.cpp (llama-server).

The model reads one input window (the same 250-character window as BERT) and
answers Y (a scam request or strong push is already present) or N.  The score
is P(Y) / (P(Y) + P(N)) from the first answer token's top log-probabilities,
so the same threshold tools as BERT work.  Nothing leaves this PC: the server
listens on 127.0.0.1 only.

Example::

    models/llama.cpp/b12498-vulkan/llama-server.exe -m models/llm/Qwen3.5-4B-Q4_K_M.gguf \
        --host 127.0.0.1 --port 8089 -c 4096 --jinja
    python tools/score_llm.py --scripts data/scripts/ood-v0 --output work/llm/ood.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "tools"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from label_windows import build_windows, load_calls  # noqa: E402
from moshimoshield.llm import NO, SYSTEM_PROMPT, YES, ask, score_from_top  # noqa: E402, F401


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scripts", required=True, help="call JSON directory")
    parser.add_argument("--output", required=True, help="prediction JSONL (window fields + score)")
    parser.add_argument("--url", default="http://127.0.0.1:8089")
    parser.add_argument("--call-ids", nargs="*", default=None, help="only these calls")
    parser.add_argument("--max-chars", type=int, default=250)
    args = parser.parse_args(argv)

    calls = load_calls(args.scripts)
    if args.call_ids:
        wanted = set(args.call_ids)
        calls = [call for call in calls if call["call_id"] in wanted]
    windows = [window for call in calls for window in build_windows(call, args.max_chars)]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if output.exists():  # resume an interrupted run
        for line in output.read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line)
                done.add((item["call_id"], int(item["end_turn"])))
    seconds = []
    with output.open("a", encoding="utf-8", newline="\n") as stream:
        for index, window in enumerate(windows, 1):
            key = (window["call_id"], int(window["end_turn"]))
            if key in done:
                continue
            score, token, took = ask(args.url, window["text"])
            seconds.append(took)
            stream.write(json.dumps(window | {"score": score, "token": token, "seconds": took},
                                    ensure_ascii=False) + "\n")
            stream.flush()
            if index % 20 == 0 or index == len(windows):
                print(f"{index}/{len(windows)} 平均 {sum(seconds) / len(seconds):.2f} 秒/窓", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
