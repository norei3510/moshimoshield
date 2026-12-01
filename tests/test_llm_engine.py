from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import math
import os
from pathlib import Path
import socket
import sys
import tempfile
import threading
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from moshimoshield import llm
from moshimoshield.engine import (
    LLM_DEFAULT_THRESHOLD,
    LLM_METHOD_LABEL,
    LLM_MODEL_VERSION,
    LLM_NOTICE_TEXT,
    LocalEngine,
    resolve_backend,
)
from tools import score_llm, smoke_pipeline


def _make_llm_engine(server: llm.LocalLLMServer) -> LocalEngine:
    engine = LocalEngine.__new__(LocalEngine)
    engine.backend = "llm"
    engine.llm_server = server
    engine.model_version = LLM_MODEL_VERSION
    engine.default_threshold = LLM_DEFAULT_THRESHOLD
    engine.method_label = LLM_METHOD_LABEL
    engine.notice_text = LLM_NOTICE_TEXT
    return engine


class _MockLLMServer:
    def __init__(self, responses: list[dict | int]) -> None:
        self.responses = list(responses)
        self.requests: list[dict] = []
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8") if length else "{}"
                parent.requests.append(json.loads(raw))
                item = parent.responses.pop(0) if len(parent.responses) > 1 else parent.responses[0]
                if isinstance(item, int):
                    self.send_response(item)
                    self.end_headers()
                    return
                body = json.dumps(item).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format, *args):
                return

        self.httpd = HTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=2.0)

    def __enter__(self) -> _MockLLMServer:
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.close()
        return False


def _chat_payload(p_yes: float, p_no: float, content: str = "Y") -> dict:
    return {
        "choices": [
            {
                "message": {"content": content},
                "logprobs": {
                    "content": [
                        {
                            "top_logprobs": [
                                {"token": "Y", "logprob": math.log(p_yes)},
                                {"token": "N", "logprob": math.log(p_no)},
                            ]
                        }
                    ]
                },
            }
        ]
    }


class LocalLLMEngineTest(unittest.TestCase):
    def test_score_llm_reexports_identical_symbols(self):
        self.assertEqual(score_llm.SYSTEM_PROMPT, llm.SYSTEM_PROMPT)
        self.assertEqual(score_llm.YES, llm.YES)
        self.assertEqual(score_llm.NO, llm.NO)
        self.assertIs(score_llm.score_from_top, llm.score_from_top)
        self.assertIs(score_llm.ask, llm.ask)

    def test_rejects_non_loopback_urls(self):
        for bad_url in (
            "http://example.com:8080",
            "https://8.8.8.8:8080",
            "http://192.168.1.10:8089",
            "ftp://127.0.0.1:8089",
        ):
            with self.subTest(url=bad_url):
                with self.assertRaises(ValueError):
                    llm.LocalLLMServer(url=bad_url)

    def test_local_llm_server_and_engine_classify(self):
        responses = [
            _chat_payload(0.98, 0.02, "Y"),
            _chat_payload(0.10, 0.90, "N"),
        ]
        with _MockLLMServer(responses) as mock:
            with llm.LocalLLMServer(url=mock.url) as server:
                engine = _make_llm_engine(server)

                risk_text = "警察の捜査担当です。安全な口座へお金を振り込んでください。"
                risk = engine.classify(risk_text)
                self.assertAlmostEqual(risk.score, 0.98, places=6)
                self.assertTrue(risk.warning)
                self.assertEqual(risk.model_version, LLM_MODEL_VERSION)
                self.assertEqual(risk.method, LLM_METHOD_LABEL)
                self.assertEqual(len(risk.reasons), 1)
                self.assertIn("ローカルLLMのスコア", risk.reasons[0])
                self.assertTrue(risk.rule_hints)

                safe = engine.classify("こんにちは。明日の午後にお茶を飲みに行きませんか。")
                self.assertAlmostEqual(safe.score, 0.10, places=6)
                self.assertFalse(safe.warning)
                self.assertEqual(safe.reasons, [])
                self.assertEqual(safe.rule_hints, [])

    def test_retries_once_after_transient_error(self):
        responses = [500, _chat_payload(0.96, 0.04, "Y")]
        with _MockLLMServer(responses) as mock:
            with llm.LocalLLMServer(url=mock.url) as server:
                score, token, _seconds = server.score("今すぐATMで振り込んでください。")
                self.assertAlmostEqual(score, 0.96, places=6)
                self.assertEqual(token, "Y")
                self.assertEqual(len(mock.requests), 2)

    def test_close_is_idempotent(self):
        server = llm.LocalLLMServer(url="http://127.0.0.1:8089")
        server.close()
        server.close()
        engine = _make_llm_engine(server)
        engine.close()
        engine.close()

    def test_smoke_pipeline_is_loopback_address(self):
        for allowed in (
            ("127.0.0.1", 8089),
            ("127.0.1.5", 80),
            ("::1", 8089, 0, 0),
            ("::ffff:127.0.0.1", 8089, 0, 0),
            ("localhost", 8089),
            "127.0.0.1",
            "::1",
            "localhost",
        ):
            with self.subTest(allowed=allowed):
                self.assertTrue(smoke_pipeline.is_loopback_address(allowed))

        for blocked in (
            ("8.8.8.8", 443),
            ("example.com", 80),
            ("localhost%evil.com", 80),
            ("192.168.1.1", 8080),
            ("0.0.0.0", 80),
            "8.8.8.8",
            "example.com",
            "localhost%evil.com",
        ):
            with self.subTest(blocked=blocked):
                self.assertFalse(smoke_pipeline.is_loopback_address(blocked))

    def test_ask_rejects_non_loopback_url(self):
        with self.assertRaises(ValueError):
            llm.ask("http://example.com:8080", "テスト発話")

    def test_local_llm_ignores_http_proxy_env(self):
        with _MockLLMServer([_chat_payload(0.95, 0.05, "Y")]) as mock:
            prev_http = os.environ.get("HTTP_PROXY")
            prev_lower = os.environ.get("http_proxy")
            os.environ["HTTP_PROXY"] = "http://192.0.2.1:9999"
            os.environ["http_proxy"] = "http://192.0.2.1:9999"
            try:
                with llm.LocalLLMServer(url=mock.url) as server:
                    score, token, _ = server.score("今すぐ振り込んでください。")
                    self.assertAlmostEqual(score, 0.95, places=6)
                    self.assertEqual(token, "Y")
            finally:
                for key, old in (("HTTP_PROXY", prev_http), ("http_proxy", prev_lower)):
                    if old is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = old

    def test_resolve_backend_handles_blank_env(self):
        prev = os.environ.get("MOSHIMOSHIELD_BACKEND")
        try:
            os.environ.pop("MOSHIMOSHIELD_BACKEND", None)
            self.assertEqual(resolve_backend(), "llm")
            os.environ["MOSHIMOSHIELD_BACKEND"] = ""
            self.assertEqual(resolve_backend(), "llm")
            os.environ["MOSHIMOSHIELD_BACKEND"] = "   "
            self.assertEqual(resolve_backend(), "llm")
            os.environ["MOSHIMOSHIELD_BACKEND"] = "BERT"
            self.assertEqual(resolve_backend(), "bert")
            os.environ["MOSHIMOSHIELD_BACKEND"] = "unknown"
            with self.assertRaises(ValueError):
                resolve_backend()
        finally:
            if prev is None:
                os.environ.pop("MOSHIMOSHIELD_BACKEND", None)
            else:
                os.environ["MOSHIMOSHIELD_BACKEND"] = prev

    def test_smoke_pipeline_blocks_connect_ex_and_restores_sockets(self):
        with smoke_pipeline._block_external_network():
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                with self.assertRaises(RuntimeError):
                    sock.connect_ex(("8.8.8.8", 443))

    def test_managed_subprocess_fallback_and_cleanup(self):
        fake_server_code = (
            "import json, sys\n"
            "from http.server import BaseHTTPRequestHandler, HTTPServer\n"
            "port = int(sys.argv[1])\n"
            "class H(BaseHTTPRequestHandler):\n"
            "    def do_GET(self):\n"
            "        self.send_response(200); self.end_headers()\n"
            "    def do_POST(self):\n"
            "        n = int(self.headers.get('Content-Length', '0'))\n"
            "        _ = self.rfile.read(n)\n"
            "        body = json.dumps({'choices':[{'message':{'content':'Y'},'logprobs':{'content':[{'top_logprobs':[{'token':'Y','logprob':-0.01},{'token':'N','logprob':-4.6}]}]}}]}).encode()\n"
            "        self.send_response(200); self.send_header('Content-Type','application/json'); self.send_header('Content-Length', str(len(body))); self.end_headers(); self.wfile.write(body)\n"
            "    def log_message(self, *a): return\n"
            "HTTPServer(('127.0.0.1', port), H).serve_forever()\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            model_file = tmp_dir / "fake.gguf"
            model_file.write_bytes(b"GGUF")
            fail_bin = tmp_dir / "fail-bin"
            ok_bin = tmp_dir / "ok-bin"
            fail_bin.write_text("fail", encoding="utf-8")
            ok_bin.write_text("ok", encoding="utf-8")

            def builder(binary: Path, _model: Path, port: int) -> list[str]:
                if binary == fail_bin:
                    return [sys.executable, "-c", "import sys; sys.exit(2)"]
                return [sys.executable, "-c", fake_server_code, str(port)]

            server = llm.LocalLLMServer(
                model_path=model_file,
                server_binaries=(fail_bin, ok_bin),
                command_builder=builder,
                startup_timeout=10.0,
            )
            try:
                url = server.start()
                self.assertTrue(url.startswith("http://127.0.0.1:"))
                proc = server._proc
                self.assertIsNotNone(proc)
                self.assertIsNone(proc.poll())
                score, token, _ = server.score("今すぐ振り込んでください。")
                self.assertGreater(score, 0.95)
                self.assertEqual(token, "Y")
            finally:
                server.close()
            self.assertIsNotNone(proc.poll())


if __name__ == "__main__":
    unittest.main()
