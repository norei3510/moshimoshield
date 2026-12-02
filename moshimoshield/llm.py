"""Local LLM client and managed llama-server lifecycle for MoshiMoShield.

The model reads one input window (the same 250-character window as BERT) and
answers Y (a scam request or strong push is already present) or N.  The score
is P(Y) / (P(Y) + P(N)) from the first answer token's top log-probabilities,
so the same threshold tools as BERT work.  Nothing leaves this PC: the server
listens on 127.0.0.1 only, with WebUI and logging disabled.
"""
from __future__ import annotations

import atexit
from collections.abc import Callable, Sequence
import http.client
import ipaddress
import json
import math
from pathlib import Path
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = ROOT / "models" / "llm" / "Qwen3.5-4B-Q4_K_M.gguf"
DEFAULT_SERVER_BINARIES = (
    ROOT / "models" / "llama.cpp" / "b12498-vulkan" / "llama-server.exe",
    ROOT / "models" / "llama.cpp" / "b12498-cpu" / "llama-server.exe",
)

SYSTEM_PROMPT = """あなたは高齢者の固定電話を見守る詐欺対策の補助です。
電話の会話の直近部分（音声認識の文字起こしで、話者名はなく、誤字や表記ゆれがある）を読み、受け手に対する詐欺の要求や誘導がすでに出ているかを判定します。

Y にする例：
- 振込、送金、ATMの操作、電子マネーやギフトカードの購入、現金やキャッシュカードの受け渡しを指示する
- 暗証番号、認証コード、口座番号、カード番号などを聞き出す
- 相手が指定する別の電話・アプリ・場所へ移らせる
- 家族や銀行に話さないよう求める、逮捕・裁判・当日限りなどで急がせる

N にする例：
- 挨拶、名乗り、近況、日常の予定だけ
- 詐欺についての注意喚起、体験談、ニュースの話
- 「暗証番号は電話でお聞きしません」のような正当な案内、要求を断る発話
- 家族どうしの普通のお金の相談

「警察」「お金」「ATM」などの語があるだけでは Y にしません。
答えは Y か N の1文字だけにしてください。"""

YES, NO = "Y", "N"


def _validate_loopback_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"ローカルLLMのURLスキームが不正です: {url!r}")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError(f"ローカルLLMのURLにホスト名がありません: {url!r}")
    if host != "localhost":
        try:
            if not ipaddress.ip_address(host).is_loopback:
                raise ValueError(f"ローカルLLMのURLはループバックアドレスのみ許可されています: {url!r}")
        except ValueError as exc:
            raise ValueError(f"ローカルLLMのURLはループバックアドレスのみ許可されています: {url!r}") from exc
    return url.rstrip("/")


def _pick_ephemeral_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(
            req.full_url,
            code,
            "ローカルLLM通信ではリダイレクトを許可していません",
            headers,
            fp,
        )


_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirectHandler())


def _default_command_builder(binary: Path, model_path: Path, port: int) -> list[str]:
    return [
        str(binary),
        "-m",
        str(model_path),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-c",
        "4096",
        "--jinja",
        "--no-webui",
        "--log-disable",
    ]


def score_from_top(top: list[dict]) -> float:
    """P(Y) / (P(Y) + P(N)); tokens are compared after stripping spaces."""
    p = {YES: 0.0, NO: 0.0}
    for item in top:
        token = str(item.get("token", "")).strip().upper()
        if token in p:
            p[token] += math.exp(float(item["logprob"]))
    total = p[YES] + p[NO]
    return p[YES] / total if total > 0 else 0.5


def ask(url: str, window: str, timeout: float = 120.0) -> tuple[float, str, float]:
    """Return (score, top token, seconds) for one window."""
    url = _validate_loopback_url(url)
    body = {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"会話：\n{window}\n\n判定（Y/N）："},
        ],
        "max_tokens": 1,
        "temperature": 0,
        "logprobs": True,
        "top_logprobs": 20,
        "cache_prompt": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    request = urllib.request.Request(
        url + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    with _LOCAL_OPENER.open(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    seconds = time.perf_counter() - start
    content = payload["choices"][0]
    top = content["logprobs"]["content"][0]["top_logprobs"]
    return score_from_top(top), content["message"]["content"], seconds


def _terminate_process(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
    except OSError:
        return
    try:
        proc.wait(timeout=3.0)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        proc.kill()
        proc.wait(timeout=3.0)
    except (OSError, subprocess.SubprocessError):
        pass


class LocalLLMServer:
    """Manage a local loopback-only llama-server subprocess (or wrap an external loopback URL)."""

    def __init__(
        self,
        model_path: Path | str | None = None,
        url: str | None = None,
        server_binaries: Sequence[Path | str] | None = None,
        command_builder: Callable[[Path, Path, int], list[str]] | None = None,
        startup_timeout: float = 60.0,
        request_timeout: float = 120.0,
    ) -> None:
        self.model_path = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH
        self._external_url = _validate_loopback_url(url) if url is not None else None
        self.server_binaries = tuple(
            Path(p) for p in (server_binaries if server_binaries is not None else DEFAULT_SERVER_BINARIES)
        )
        self._command_builder = command_builder or _default_command_builder
        self.startup_timeout = float(startup_timeout)
        self.request_timeout = float(request_timeout)

        self._state_lock = threading.Lock()
        self._start_lock = threading.Lock()
        self._request_lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._url: str | None = self._external_url
        self._active_binary: Path | None = None
        self._closing = False
        self._atexit_registered = False

    @property
    def url(self) -> str | None:
        with self._state_lock:
            return self._url

    def start(self) -> str:
        with self._start_lock:
            with self._state_lock:
                if self._closing:
                    raise RuntimeError("LocalLLMServerは終了処理中です。")
                if self._external_url is not None:
                    return self._external_url
                if self._proc is not None and self._proc.poll() is None and self._url is not None:
                    return self._url

            if not self.model_path.is_file():
                raise FileNotFoundError(
                    f"ローカルLLMモデルが見つかりません: {self.model_path}"
                    "（tools/download_models.py を実行してください）"
                )
            candidates = [binary for binary in self.server_binaries if binary.is_file()]
            if not candidates:
                searched = ", ".join(str(p) for p in self.server_binaries)
                raise FileNotFoundError(
                    f"llama-server実行ファイルが見つかりません（確認先: {searched}。"
                    "tools/download_models.py を実行してください）"
                )

            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            errors: list[str] = []
            for binary in candidates:
                port = _pick_ephemeral_port()
                cmd = self._command_builder(binary, self.model_path, port)
                base_url = f"http://127.0.0.1:{port}"
                with self._state_lock:
                    if self._closing:
                        raise RuntimeError("LocalLLMServerは起動中に終了されました。")
                    try:
                        proc = subprocess.Popen(
                            cmd,
                            stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            creationflags=creationflags,
                        )
                    except OSError as exc:
                        errors.append(f"{binary.name}: {exc}")
                        continue
                    self._proc = proc
                    self._url = base_url
                    self._active_binary = binary
                    if not self._atexit_registered:
                        atexit.register(self.close)
                        self._atexit_registered = True

                try:
                    ready, reason = self._wait_for_health(proc, base_url)
                except BaseException:
                    self._stop_current_process(proc)
                    raise
                if ready:
                    with self._state_lock:
                        if not self._closing:
                            return base_url
                    self._stop_current_process(proc)
                    raise RuntimeError("LocalLLMServerは起動中に終了されました。")

                self._stop_current_process(proc)
                with self._state_lock:
                    if self._closing:
                        raise RuntimeError("LocalLLMServerは起動中に終了されました。")
                errors.append(f"{binary.name}: {reason}")

            raise RuntimeError(
                "ローカルLLMサーバーの起動に失敗しました: " + "; ".join(errors)
            )

    def _wait_for_health(self, proc: subprocess.Popen, base_url: str) -> tuple[bool, str]:
        health_url = f"{base_url}/health"
        deadline = time.monotonic() + self.startup_timeout
        last_error = "timeout"
        while time.monotonic() < deadline:
            with self._state_lock:
                if self._closing:
                    return False, "closed"
            code = proc.poll()
            if code is not None:
                return False, f"exited early (code {code})"
            try:
                with _LOCAL_OPENER.open(health_url, timeout=2.0) as response:
                    if response.status == 200:
                        return True, "ok"
                    last_error = f"HTTP {response.status}"
            except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
                last_error = str(exc)
            time.sleep(0.2)
        return False, f"health check timeout ({last_error})"

    def _stop_current_process(self, expected: subprocess.Popen | None = None) -> None:
        with self._state_lock:
            proc = self._proc
            if expected is not None and proc is not expected:
                proc = expected
            else:
                self._proc = None
                if self._external_url is None:
                    self._url = None
                self._active_binary = None
        _terminate_process(proc)

    def score(self, window: str) -> tuple[float, str, float]:
        with self._request_lock:
            with self._state_lock:
                if self._closing:
                    raise RuntimeError("LocalLLMServerは終了しています。")
                external_url = self._external_url
                proc = self._proc
                current_url = self._url

            if external_url is not None:
                try:
                    return ask(external_url, window, timeout=self.request_timeout)
                except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError):
                    with self._state_lock:
                        if self._closing:
                            raise
                    return ask(external_url, window, timeout=self.request_timeout)

            if proc is None or proc.poll() is not None or current_url is None:
                current_url = self.start()

            try:
                return ask(current_url, window, timeout=self.request_timeout)
            except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError):
                with self._state_lock:
                    if self._closing:
                        raise
                self._stop_current_process()
                current_url = self.start()
                return ask(current_url, window, timeout=self.request_timeout)

    def close(self) -> None:
        with self._state_lock:
            self._closing = True
            proc = self._proc
            self._proc = None
            self._url = self._external_url
            self._active_binary = None
            registered = self._atexit_registered
            self._atexit_registered = False
        if registered:
            atexit.unregister(self.close)
        _terminate_process(proc)

    def __enter__(self) -> LocalLLMServer:
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.close()
        return False
