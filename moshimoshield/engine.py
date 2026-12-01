from __future__ import annotations

from dataclasses import dataclass, asdict
import os
from pathlib import Path
import re
import time
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["HF_HOME"] = str(ROOT / ".cache" / "huggingface")

# Classifier versions and thresholds. Neither backend is calibrated or evaluated on real calls.
BERT_MODEL_VERSION = "bert-ja-v0-seed42"
BERT_MODEL_DIR = ROOT / "artifacts" / "models" / BERT_MODEL_VERSION
BERT_DEFAULT_THRESHOLD = 0.8180109858512878  # chosen on dev folds before the one test run
LLM_MODEL_VERSION = "qwen35-4b-q4_k_m"
LLM_DEFAULT_THRESHOLD = 0.9382252862504535  # chosen on combined ASR dev (asr-wide + asr-phone)
MODEL_VERSION = LLM_MODEL_VERSION
MODEL_DIR = BERT_MODEL_DIR  # kept for compatibility with BERT model file checks
DEFAULT_THRESHOLD = LLM_DEFAULT_THRESHOLD
WINDOW_CHARS = 250  # same window as training (tools/label_windows.build_windows)
MAX_TOKENS = 256

LLM_METHOD_LABEL = "ローカルLLM（Qwen3.5-4B、追加学習なし・未校正・実通話は未評価）"
LLM_NOTICE_TEXT = (
    f"判定モデル {LLM_MODEL_VERSION}：ローカルLLM（Qwen3.5-4B、追加学習なし）によるPC内試作版です。"
    "実際の通話では評価していません。スコアは詐欺の確率ではありません。警告が出なくても安全とは限りません。"
)
BERT_METHOD_LABEL = "追加学習BERT（架空台本で学習・未校正・実通話は未評価）"
BERT_NOTICE_TEXT = (
    f"判定モデル {BERT_MODEL_VERSION}：AIが書いた架空の台本で追加学習した試作版です。"
    "実際の通話では評価していません。スコアは詐欺の確率ではありません。警告が出なくても安全とは限りません。"
)

# Zero-shot NLI labels, kept for tools/score_nli.py comparisons; the app no longer uses them.
CATEGORIES = (
    ("ニセ警察", "警察や検察を名乗り、捜査や口座の安全確認のためにお金を振り込むよう要求している"),
    ("架空請求", "身に覚えのない料金や未納料金を請求し、支払わなければ裁判や逮捕になると脅している"),
    ("還付金", "税金や医療費の還付金を受け取るためにATMを操作したり送金するよう要求している"),
    ("通常会話", "日常の予定や近況について話しており、不審な送金や個人情報を要求していない"),
)


def normalized(text: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))


def rule_signals(text: str) -> list[str]:
    """Transparent provisional rules. The app shows them for reference; the model alone warns."""
    text = normalized(text)
    signals = []
    if re.search("警察|検察|捜査", text) and re.search("振[り]?込|送金|安全な口座|口座.*移", text):
        signals.append("警察等の名乗りと送金・口座移動の組合せ")
    if re.search("還付|払い戻し|返金", text) and re.search("ATM|現金自動|振[り]?込|送金", text, re.I):
        signals.append("還付・返金とATM・送金の組合せ")
    if re.search("未納|未払い|滞納|利用料金", text) and re.search("裁判|逮捕|法的措置|電子マネー|ギフトカード", text):
        signals.append("料金請求と脅し・特殊な支払方法の組合せ")
    if re.search("暗証番号|認証コード|ワンタイムパスワード", text) and re.search("教え|伝え|読み上げ|送って", text):
        signals.append("暗証番号・認証コードを伝える要求")
    return signals


def recent_window(turns: list[str], max_chars: int = WINDOW_CHARS) -> str:
    """Newest turns that fit in *max_chars*, as in training; a long newest turn keeps its end."""
    if not turns:
        return ""
    newest = turns[-1]
    if len(newest) > max_chars:
        return newest[-max_chars:]
    lines = [newest]
    total = len(newest)
    for line in reversed(turns[:-1]):
        if total + 1 + len(line) > max_chars:
            break
        lines.insert(0, line)
        total += 1 + len(line)
    return "\n".join(lines)


@dataclass
class Decision:
    text: str
    score: float
    threshold: float
    warning: bool
    reasons: list[str]
    rule_hints: list[str]
    inference_seconds: float
    model_version: str = MODEL_VERSION
    method: str = LLM_METHOD_LABEL

    def to_dict(self):
        return asdict(self)


class Conversation:
    def __init__(self, max_chars=1200):
        self.max_chars = max_chars
        self.turns: list[str] = []
        self.source = None

    def append(self, text: str, source=None) -> str:
        if source is not None and source != self.source:
            self.clear()
            self.source = source
        text = text.strip()[-self.max_chars:]
        if text and (not self.turns or self.turns[-1] != text):
            self.turns.append(text)
        # Keep a bounded recent window; never persist it.
        while len(self.turns) > 1 and len("\n".join(self.turns)) > self.max_chars:
            self.turns.pop(0)
        return "\n".join(self.turns)[-self.max_chars:]

    def clear(self):
        self.turns.clear()
        self.source = None


def resolve_backend(backend: str | None = None) -> str:
    """Resolve classifier backend name ('llm' or 'bert'), treating blank values as 'llm'."""
    raw = backend if backend is not None else os.environ.get("MOSHIMOSHIELD_BACKEND", "")
    resolved = raw.strip().lower() or "llm"
    if resolved not in ("llm", "bert"):
        raise ValueError(f"未対応の判定バックエンドです: {resolved!r}（'llm' または 'bert' を指定してください）")
    return resolved


class LocalEngine:
    def __init__(self, progress=lambda _: None, backend: str | None = None, llm_server=None):
        self.backend = resolve_backend(backend)
        self.llm_server = None
        self.tokenizer = None
        self.classifier = None
        if self.backend == "llm":
            self.model_version = LLM_MODEL_VERSION
            self.default_threshold = LLM_DEFAULT_THRESHOLD
            self.method_label = LLM_METHOD_LABEL
            self.notice_text = LLM_NOTICE_TEXT
        else:
            self.model_version = BERT_MODEL_VERSION
            self.default_threshold = BERT_DEFAULT_THRESHOLD
            self.method_label = BERT_METHOD_LABEL
            self.notice_text = BERT_NOTICE_TEXT

        try:
            import torch
            from transformers import WhisperProcessor, WhisperForConditionalGeneration
            torch.set_num_threads(min(4, os.cpu_count() or 1))
            self.torch = torch
            if not (ROOT / "models" / "asr" / "model.safetensors").is_file():
                raise FileNotFoundError("音声認識モデル未取得。tools/download_models.pyを実行してください。")
            if self.backend == "bert":
                weights = BERT_MODEL_DIR / "model.safetensors"
                # A checkout without Git LFS holds a ~130-byte pointer instead of the weights.
                if not weights.is_file() or weights.stat().st_size < 1_000_000:
                    raise FileNotFoundError(
                        f"判定モデル {BERT_MODEL_VERSION} の重みがありません。git lfs pull を実行してください。"
                    )
            progress("文字起こしモデルを準備中…")
            self.processor = WhisperProcessor.from_pretrained(ROOT / "models/asr", local_files_only=True)
            self.asr = WhisperForConditionalGeneration.from_pretrained(
                ROOT / "models/asr", local_files_only=True, use_safetensors=True,
                attn_implementation="eager").eval()
            if self.backend == "llm":
                progress("ローカルLLMを準備中…")
                if llm_server is None:
                    from .llm import LocalLLMServer
                    self.llm_server = LocalLLMServer()
                else:
                    self.llm_server = llm_server
                if hasattr(self.llm_server, "start"):
                    self.llm_server.start()
            else:
                from transformers import AutoTokenizer, AutoModelForSequenceClassification
                progress("判定モデルを準備中…")
                self.tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL_DIR, local_files_only=True)
                self.tokenizer.truncation_side = "left"  # keep the newest words, as in training
                self.classifier = AutoModelForSequenceClassification.from_pretrained(
                    BERT_MODEL_DIR, local_files_only=True, use_safetensors=True).eval()
            progress("準備完了。マイク開始またはサンプルを選んでください。")
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        if getattr(self, "llm_server", None) is not None:
            self.llm_server.close()

    def __enter__(self) -> LocalEngine:
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.close()
        return False

    def transcribe(self, audio, sample_rate=16000) -> str:
        import numpy as np
        from scipy.signal import resample_poly
        from math import gcd
        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        if not len(audio) or not np.isfinite(audio).all():
            return ""
        if sample_rate != 16000:
            divisor = gcd(int(sample_rate), 16000)
            audio = resample_poly(audio, 16000 // divisor, int(sample_rate) // divisor)
        if len(audio) > 30 * 16000:
            raise ValueError("音声は30秒以内の区間で処理してください。")
        if float(np.sqrt(np.mean(audio ** 2))) < .0002:
            return ""
        # Normalise quiet microphone speech without changing Windows volume.
        peak = float(np.max(np.abs(audio)))
        if 0 < peak < .5:
            audio = audio * min(50.0, .5 / peak)
        features = self.processor(audio, sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
        with self.torch.inference_mode():
            ids = self.asr.generate(features.input_features, attention_mask=features.attention_mask,
                                    language="ja", task="transcribe",
                                    max_new_tokens=128, num_beams=1, do_sample=False)
        return self.processor.batch_decode(ids, skip_special_tokens=True)[0].strip()

    def classify(self, text: str, threshold: float | None = None) -> Decision:
        if not text.strip():
            raise ValueError("判定する会話がありません。")
        if threshold is None:
            threshold = self.default_threshold
        start = time.perf_counter()
        window = recent_window([line for line in text.split("\n") if line.strip()])
        if self.backend == "llm":
            score, _token, _llm_seconds = self.llm_server.score(window)
            warning = score >= threshold
            reasons = [f"ローカルLLMのスコア {score:.2f}（閾値 {threshold:.3f} 以上）"] if warning else []
        else:
            tokens = self.tokenizer(window, truncation=True, max_length=MAX_TOKENS, return_tensors="pt")
            with self.torch.inference_mode():
                # Class 1 = a scam request has appeared. Uncalibrated, so not a probability of fraud.
                score = float(self.classifier(**tokens).logits.softmax(-1)[0, 1])
            warning = score >= threshold
            reasons = [f"追加学習モデルのスコア {score:.2f}（閾値 {threshold:.3f} 以上）"] if warning else []
        return Decision(window, score, float(threshold), warning, reasons, rule_signals(window),
                        time.perf_counter() - start, model_version=self.model_version, method=self.method_label)
