"""Offline integration check using explicitly supplied synthetic/test audio."""
from __future__ import annotations
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import ipaddress
import json
from pathlib import Path
import socket
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def is_loopback_address(address) -> bool:
    host = address[0] if isinstance(address, (tuple, list)) and address else address
    if not isinstance(host, str):
        return False
    host = host.strip().lower().rstrip(".")
    if host.startswith("[") and host.endswith("]"):
        host = host[1:-1]
    if ":" in host and "%" in host:
        host = host.split("%", 1)[0]
    if host == "localhost":
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    if ip.is_loopback:
        return True
    return isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None and ip.ipv4_mapped.is_loopback


@contextmanager
def _block_external_network():
    orig_connect = socket.socket.connect
    orig_connect_ex = socket.socket.connect_ex
    orig_create_connection = socket.create_connection
    orig_sendto = socket.socket.sendto

    def guarded_connect(self, address):
        if not is_loopback_address(address):
            raise RuntimeError("External network is blocked during offline verification")
        return orig_connect(self, address)

    def guarded_connect_ex(self, address):
        if not is_loopback_address(address):
            raise RuntimeError("External network is blocked during offline verification")
        return orig_connect_ex(self, address)

    def guarded_create_connection(address, *a, **kw):
        if not is_loopback_address(address):
            raise RuntimeError("External network is blocked during offline verification")
        return orig_create_connection(address, *a, **kw)

    def guarded_sendto(self, data, *args):
        if args and not is_loopback_address(args[-1]):
            raise RuntimeError("External network is blocked during offline verification")
        return orig_sendto(self, data, *args)

    socket.socket.connect = guarded_connect
    socket.socket.connect_ex = guarded_connect_ex
    socket.create_connection = guarded_create_connection
    socket.socket.sendto = guarded_sendto
    try:
        yield
    finally:
        socket.socket.connect = orig_connect
        socket.socket.connect_ex = orig_connect_ex
        socket.create_connection = orig_create_connection
        socket.socket.sendto = orig_sendto


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wav", type=Path, required=True, help="Synthetic or consented test speech")
    parser.add_argument("--output", type=Path, default=ROOT / "work/pipeline-smoke.json")
    args = parser.parse_args()
    with _block_external_network():
        import numpy as np
        import soundfile as sf
        from moshimoshield.engine import LocalEngine
        from moshimoshield.app import SAMPLES
        with LocalEngine(print) as engine:
            checks = {}
            for name, text in SAMPLES.items():
                checks[name] = engine.classify(text).to_dict()
            silence = engine.transcribe(np.zeros(16000, dtype=np.float32))
            audio, rate = sf.read(args.wav, dtype="float32")
            started = time.perf_counter()
            transcript = engine.transcribe(audio, rate)
            if not transcript:
                raise RuntimeError("Test speech produced no transcription")
            decision = engine.classify(transcript)
            pipeline_seconds = time.perf_counter() - started
            backend = engine.backend
    if not decision.warning:
        raise RuntimeError("Synthetic risk speech did not produce a warning")
    assert not checks["通常会話"]["warning"], checks["通常会話"]
    assert all(checks[name]["warning"] for name in SAMPLES if name != "通常会話")
    assert silence == ""
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "external_network_connect_blocked": True,
        "loopback_allowed_for_local_llm": True,
        "backend": backend,
        "fine_tuning_performed": (backend == "bert"),
        "model_version": decision.model_version,
        "samples_are_synthetic": True, "silence_skipped": silence == "",
        "text_checks": checks, "audio_transcript": transcript,
        "audio_decision": decision.to_dict(), "audio_duration_seconds": len(audio) / rate,
        "pipeline_seconds": pipeline_seconds,
        "scope": "Functional integration on four hand-written samples; NOT an accuracy evaluation",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
