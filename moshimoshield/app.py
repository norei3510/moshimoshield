from __future__ import annotations

from datetime import datetime
from pathlib import Path
import queue
import threading
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from .audio import Microphone, warning_sound
from .engine import (
    BERT_DEFAULT_THRESHOLD,
    BERT_NOTICE_TEXT,
    Conversation,
    LLM_DEFAULT_THRESHOLD,
    LLM_NOTICE_TEXT,
    LocalEngine,
    resolve_backend,
)
from .llm import LocalLLMServer

SAMPLES = {
    "通常会話": "こんにちは。明日の午後、お茶を飲みに行きませんか。駅で待ち合わせましょう。",
    "ニセ警察": "警察の捜査担当です。あなたの口座が犯罪に使われています。確認のため、安全な口座へお金を振り込んでください。",
    "架空請求": "利用料金が未納です。今日中に電子マネーで支払わなければ裁判になります。",
    "還付金": "市役所です。医療費の還付金があります。今すぐATMへ行って、電話の指示どおりに操作してください。",
}

# First installed family wins. BIZ UDPゴシック is a universal-design face bundled with Windows 10 1809+.
FONT_CANDIDATES = ("BIZ UDPゴシック", "BIZ UDPGothic", "Meiryo UI", "Yu Gothic UI")
FONT = "Yu Gothic UI"
SCALE = 1.0  # display scale (1.0 = 96 dpi); set in main()


def px(value):
    return round(value * SCALE)


def pads(*values):
    return tuple(px(v) for v in values)


BG = "#eef2f6"
SURFACE = "#ffffff"
INK = "#14283a"
MUTED = "#4a5f70"
BORDER = "#d5dee6"
NAVY = "#142d43"
ACCENT = "#1f6f8b"
ACCENT_ACTIVE = "#185a71"
DANGER = "#b42336"
DANGER_ACTIVE = "#911c2b"
DANGER_SOFT = "#fbe9eb"
NEUTRAL_SOFT = "#e3eaf0"

# state: (tag text, background, main text, secondary text)
STATES = {
    "loading": ("… 準備中", NEUTRAL_SOFT, INK, MUTED),
    "idle": ("○ 待機中", NEUTRAL_SOFT, INK, MUTED),
    "listening": ("● 聞き取り中", "#d9eef4", "#0b3f4f", "#1d5566"),
    "clear": ("－ 警告なし", NEUTRAL_SOFT, INK, MUTED),
    "warning": ("⚠ 要注意", DANGER, "#ffffff", "#ffffff"),
    "error": ("× エラー", DANGER_SOFT, DANGER, "#7d1826"),
}


class App:
    def __init__(self, root):
        self.root = root
        self.root.title("MoshiMoShield — PC試作")
        self.root.geometry(f"{px(1180)}x{px(820)}")
        self.root.minsize(px(1000), px(720))
        self.root.configure(bg=BG)
        self.events = queue.Queue()
        self.jobs = queue.Queue(maxsize=5)
        self.generation = 0
        self.ready = False
        self.listening = False
        self.state = "loading"
        self.engine = None
        self._close_lock = threading.Lock()
        self._closing = False
        self._pending_llm_server = None
        self.conversation = Conversation()
        try:
            initial_backend = resolve_backend()
        except ValueError:
            initial_backend = "llm"
        self._initial_notice_text = BERT_NOTICE_TEXT if initial_backend == "bert" else LLM_NOTICE_TEXT
        initial_threshold = BERT_DEFAULT_THRESHOLD if initial_backend == "bert" else LLM_DEFAULT_THRESHOLD
        self.threshold = tk.DoubleVar(value=round(initial_threshold, 3))
        self.vad_threshold = tk.DoubleVar(value=.001)
        self.sound = tk.BooleanVar(value=True)
        self.status = tk.StringVar(value="ローカルモデルを準備中…")
        self.device = tk.StringVar()
        self.input_text = tk.StringVar()
        self.settings_open = False
        self._build()
        self._devices()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.after(80, self._poll)
        threading.Thread(target=self._worker, daemon=True).start()

    def _styles(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure(".", font=(FONT, 11), background=BG, foreground=INK)
        style.configure("TFrame", background=BG)
        style.configure("Card.TFrame", background=SURFACE)
        style.configure("TLabel", font=(FONT, 11), background=BG, foreground=INK)
        style.configure("Card.TLabel", background=SURFACE)
        style.configure("Section.TLabel", background=SURFACE, font=(FONT, 12, "bold"))
        style.configure("Muted.TLabel", background=SURFACE, foreground=MUTED, font=(FONT, 10))
        style.configure("Card.TCheckbutton", background=SURFACE, font=(FONT, 11))
        style.map("Card.TCheckbutton", background=[("active", SURFACE)])
        style.configure("TButton", font=(FONT, 11), padding=pads(12, 8), background=SURFACE, foreground=INK,
                        bordercolor=BORDER, lightcolor=SURFACE, darkcolor=SURFACE, focuscolor=ACCENT)
        style.map("TButton", background=[("disabled", "#f1f4f7"), ("pressed", "#dbe4eb"), ("active", "#e8eef3")],
                  foreground=[("disabled", "#7a8a96")])
        for name, base, active in (("Primary", ACCENT, ACCENT_ACTIVE), ("Danger", DANGER, DANGER_ACTIVE)):
            style.configure(f"{name}.TButton", font=(FONT, 13, "bold"), padding=pads(16, 12), background=base,
                            foreground="#ffffff", bordercolor=base, lightcolor=base, darkcolor=base, focuscolor="#ffffff")
            style.map(f"{name}.TButton", background=[("disabled", "#c9d4dc"), ("pressed", active), ("active", active)],
                      foreground=[("disabled", "#4f5f6b")], bordercolor=[("disabled", "#c9d4dc")])
        style.configure("Link.TButton", font=(FONT, 11), padding=pads(4, 6), background=SURFACE, foreground=ACCENT,
                        bordercolor=SURFACE, lightcolor=SURFACE, darkcolor=SURFACE)
        style.map("Link.TButton", background=[("active", "#eef4f7")])
        style.configure("Treeview", font=(FONT, 10), rowheight=px(32), background=SURFACE, fieldbackground=SURFACE,
                        foreground=INK, bordercolor=BORDER)
        style.configure("Treeview.Heading", font=(FONT, 10, "bold"), background=NEUTRAL_SOFT, foreground=INK,
                        bordercolor=BORDER, relief="flat")
        style.map("Treeview", background=[("selected", "#cfe3ea")], foreground=[("selected", INK)])
        style.configure("Level.Horizontal.TProgressbar", troughcolor=NEUTRAL_SOFT, background=ACCENT,
                        bordercolor=NEUTRAL_SOFT, lightcolor=ACCENT, darkcolor=ACCENT)
        style.configure("TCombobox", padding=px(6))
        style.configure("TEntry", padding=px(8))
        style.configure("TSpinbox", padding=px(4))

    def _card(self, parent, title=None, **pack):
        card = ttk.Frame(parent, style="Card.TFrame", padding=px(16))
        card.pack(**pack)
        if title:
            ttk.Label(card, text=title, style="Section.TLabel").pack(anchor="w", pady=pads(0, 8))
        return card

    @staticmethod
    def _wrap(label, pad=24):
        label.bind("<Configure>", lambda e: label.configure(wraplength=max(px(200), e.width - px(pad))))

    def _build(self):
        self._styles()

        header = tk.Frame(self.root, bg=NAVY, padx=px(24), pady=px(12))
        header.pack(fill="x")
        tk.Label(header, text="MoshiMoShield", font=(FONT, 22, "bold"), fg="white", bg=NAVY).pack(side="left")
        tk.Label(header, text="PC内で処理 ｜ 自動保存・外部送信なし", font=(FONT, 10), fg="#d6ecf3", bg="#1f4460",
                 padx=px(12), pady=px(6)).pack(side="right")

        self.notice_label = tk.Label(self.root, text=self._initial_notice_text,
                                     font=(FONT, 10), fg=INK, bg=NEUTRAL_SOFT, anchor="w", padx=px(24), pady=px(6))
        self.notice_label.pack(fill="x")

        # Reserve the status bar first so DPI scaling never hides it.
        status_bar = tk.Frame(self.root, bg=SURFACE, highlightthickness=1, highlightbackground=BORDER)
        status_bar.pack(side="bottom", fill="x")
        self.status_label = tk.Label(status_bar, textvariable=self.status, font=(FONT, 10), fg=MUTED, bg=SURFACE,
                                     anchor="w", justify="left", padx=px(24), pady=px(8))
        self.status_label.pack(fill="x")
        self._wrap(self.status_label, 48)

        body = ttk.Frame(self.root, padding=px(16))
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=1)
        body.columnconfigure(1, minsize=px(340))
        body.rowconfigure(0, weight=1)
        main = ttk.Frame(body)
        main.grid(row=0, column=0, sticky="nsew", padx=pads(0, 16))
        side = ttk.Frame(body, style="Card.TFrame", padding=px(16))
        side.grid(row=0, column=1, sticky="nsew")

        # --- Main column: state, transcript, history, manual input ---
        self.state_panel = tk.Frame(main, bg=NEUTRAL_SOFT, padx=px(20), pady=px(14))
        self.state_panel.pack(fill="x")
        self.state_tag = tk.Label(self.state_panel, text="", font=(FONT, 11, "bold"), anchor="w", bg=NEUTRAL_SOFT)
        self.state_tag.pack(fill="x")
        self.banner = tk.Label(self.state_panel, text="", font=(FONT, 19, "bold"), anchor="w", justify="left", bg=NEUTRAL_SOFT)
        self.banner.pack(fill="x", pady=pads(2, 4))
        self.reason = tk.Label(self.state_panel, text="", font=(FONT, 11), anchor="w", justify="left", bg=NEUTRAL_SOFT)
        self.reason.pack(fill="x")
        self._wrap(self.banner, 8)
        self._wrap(self.reason, 8)
        self._set_state("loading", "ローカルモデルを準備しています", "")

        entry_card = self._card(main, side="bottom", fill="x", pady=pads(12, 0))
        ttk.Label(entry_card, text="会話文を入力して確認", style="Card.TLabel").pack(anchor="w", pady=pads(0, 6))
        entry_row = ttk.Frame(entry_card, style="Card.TFrame")
        entry_row.pack(fill="x")
        self.entry = ttk.Entry(entry_row, textvariable=self.input_text, font=(FONT, 12))
        self.entry.pack(side="left", fill="x", expand=True, padx=pads(0, 8))
        self.entry.bind("<Return>", lambda _: self.submit_text())
        self.text_button = ttk.Button(entry_row, text="確認", command=self.submit_text, state="disabled")
        self.text_button.pack(side="right")

        history = self._card(main, "判定の履歴", side="bottom", fill="x", pady=pads(12, 0))
        tree_frame = ttk.Frame(history, style="Card.TFrame")
        tree_frame.pack(fill="x")
        columns = ("time", "source", "score", "warning", "hint", "seconds")
        self.timeline = ttk.Treeview(tree_frame, columns=columns, show="headings", height=5)
        headings = ("時刻", "入力", "モデルのスコア", "警告", "参考ルール", "処理時間")
        widths = (80, 80, 120, 100, 200, 100)
        for col, name, width in zip(columns, headings, widths):
            self.timeline.heading(col, text=name, anchor="w")
            self.timeline.column(col, width=px(width), stretch=True, anchor="w")
        self.timeline.tag_configure("warning", foreground=DANGER, background=DANGER_SOFT)
        tree_scroll = ttk.Scrollbar(tree_frame, command=self.timeline.yview)
        self.timeline.configure(yscrollcommand=tree_scroll.set)
        tree_scroll.pack(side="right", fill="y")
        self.timeline.pack(fill="x", expand=True)

        transcript_card = self._card(main, None, fill="both", expand=True, pady=pads(12, 0))
        ttk.Label(transcript_card, text="文字起こし", style="Section.TLabel").pack(anchor="w", pady=pads(0, 8))
        text_frame = ttk.Frame(transcript_card, style="Card.TFrame")
        text_frame.pack(fill="both", expand=True)
        self.transcript = tk.Text(text_frame, height=4, font=(FONT, 12), wrap="word", relief="flat", padx=px(12), pady=px(10),
                                  bg="#f7f9fb", fg=INK, state="disabled", highlightthickness=1,
                                  highlightbackground=BORDER, highlightcolor=ACCENT, spacing1=px(2), spacing3=px(6))
        scroll = ttk.Scrollbar(text_frame, command=self.transcript.yview)
        self.transcript.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.transcript.pack(fill="both", expand=True)

        # --- Side panel: inputs and settings ---
        ttk.Label(side, text="マイク", style="Section.TLabel").pack(anchor="w", pady=pads(0, 8))
        self.device_box = ttk.Combobox(side, textvariable=self.device, state="readonly", width=34, font=(FONT, 10))
        self.device_box.pack(fill="x")
        self.start_button = ttk.Button(side, text="マイク開始", style="Primary.TButton", command=self.start, state="disabled")
        self.start_button.pack(fill="x", pady=pads(12, 8))
        self.stop_button = ttk.Button(side, text="停止", command=self.stop)
        self.stop_button.pack(fill="x")
        ttk.Label(side, text="音量", style="Muted.TLabel").pack(anchor="w", pady=pads(12, 0))
        self.meter = ttk.Progressbar(side, maximum=.1, style="Level.Horizontal.TProgressbar")
        self.meter.pack(fill="x", pady=pads(4, 0))

        ttk.Separator(side).pack(fill="x", pady=px(16))
        self.file_button = ttk.Button(side, text="音声ファイルを選ぶ", command=self.choose_file, state="disabled")
        self.file_button.pack(fill="x")
        ttk.Label(side, text="架空のサンプル", style="Muted.TLabel").pack(anchor="w", pady=pads(12, 4))
        samples = ttk.Frame(side, style="Card.TFrame")
        samples.pack(fill="x")
        samples.columnconfigure((0, 1), weight=1, uniform="sample")
        self.sample_buttons = []
        for i, name in enumerate(SAMPLES):
            button = ttk.Button(samples, text=name, command=lambda n=name: self.sample(n), state="disabled")
            button.grid(row=i // 2, column=i % 2, sticky="ew", padx=pads(0, 4) if i % 2 == 0 else pads(4, 0), pady=px(4))
            self.sample_buttons.append(button)

        ttk.Button(side, text="新しい会話", command=self.reset).pack(side="bottom", fill="x", pady=pads(12, 0))

        ttk.Separator(side).pack(fill="x", pady=pads(16, 4))
        self.settings_toggle = ttk.Button(side, text="詳細設定 ▾", style="Link.TButton", command=self._toggle_settings)
        self.settings_toggle.pack(anchor="w")
        self.settings = ttk.Frame(side, style="Card.TFrame")
        ttk.Checkbutton(self.settings, text="警告音", variable=self.sound, style="Card.TCheckbutton").grid(
            row=0, column=0, columnspan=2, sticky="w", pady=pads(4, 8))
        ttk.Label(self.settings, text="判定の閾値（0.50〜0.995）", style="Card.TLabel").grid(row=1, column=0, sticky="w", pady=pads(0, 8))
        ttk.Spinbox(self.settings, from_=.5, to=.995, increment=.005, format="%.3f", textvariable=self.threshold, width=7).grid(
            row=1, column=1, sticky="e", pady=pads(0, 8))
        ttk.Label(self.settings, text="発話検出値（0.0005〜0.02）", style="Card.TLabel").grid(row=2, column=0, sticky="w")
        ttk.Spinbox(self.settings, from_=.0005, to_=.02, increment=.0005, textvariable=self.vad_threshold, width=7).grid(
            row=2, column=1, sticky="e")
        ttk.Label(self.settings, text="小さいほど静かな声を検出します", style="Muted.TLabel").grid(
            row=3, column=0, columnspan=2, sticky="w", pady=pads(2, 0))
        self.settings.columnconfigure(0, weight=1)

    def _toggle_settings(self):
        self.settings_open = not self.settings_open
        if self.settings_open:
            self.settings.pack(fill="x", after=self.settings_toggle, pady=pads(4, 0))
            self.settings_toggle.configure(text="詳細設定 ▴")
        else:
            self.settings.pack_forget()
            self.settings_toggle.configure(text="詳細設定 ▾")

    def _set_state(self, state, message, reason=None):
        self.state = state
        tag, bg, fg, sub = STATES[state]
        for widget in (self.state_panel, self.state_tag, self.banner, self.reason):
            widget.configure(bg=bg)
        self.state_tag.configure(text=tag, fg=fg)
        self.banner.configure(text=message, fg=fg)
        self.reason.configure(fg=sub)
        if reason is not None:
            self.reason.configure(text=reason)

    def _set_listening(self, listening):
        self.listening = listening
        if listening:
            self.start_button.configure(state="disabled")
            self.stop_button.configure(style="Danger.TButton")
        else:
            self.start_button.configure(state="normal" if self.ready else "disabled")
            self.stop_button.configure(style="TButton")
            if self.state == "listening":
                self._set_state("idle", "マイクを停止しました", "次の入力は新しい会話として判定します。")

    def _devices(self):
        import sounddevice as sd
        self.devices = {}
        try:
            for i, d in enumerate(sd.query_devices()):
                if d["max_input_channels"]:
                    host = sd.query_hostapis(d["hostapi"])["name"]
                    self.devices[f"{i}: {d['name']} [{host}]"] = i
            self.device_box["values"] = list(self.devices)
            default = sd.default.device[0]
            self.device.set(next((key for key, value in self.devices.items() if value == default), next(iter(self.devices), "")))
        except Exception as exc:
            self.status.set(f"マイク一覧の取得エラー：{exc}")

    def _emit(self, generation, kind, payload):
        self.events.put((generation, kind, payload))

    def _submit(self, kind, payload):
        try:
            threshold = float(self.threshold.get())
            if not .5 <= threshold <= .995:
                raise ValueError()
        except (ValueError, tk.TclError):
            self.status.set("AI閾値は0.50〜0.995で指定してください。")
            return
        try:
            self.jobs.put_nowait((self.generation, kind, payload, threshold))
        except queue.Full:
            self.stop()
            self.status.set("処理が入力に追いつかないため停止しました。音声ファイルで短く区切って確認してください。")

    def _worker(self):
        try:
            backend = resolve_backend()
            llm_server = None
            if backend == "llm":
                llm_server = LocalLLMServer()
                with self._close_lock:
                    if self._closing:
                        llm_server.close()
                        return
                    self._pending_llm_server = llm_server
            engine = LocalEngine(lambda s: self._emit(None, "status", s), backend=backend, llm_server=llm_server)
            with self._close_lock:
                self._pending_llm_server = None
                if self._closing:
                    engine.close()
                    return
                self.engine = engine
            self._emit(None, "ready", None)
        except Exception as exc:
            with self._close_lock:
                pending = self._pending_llm_server
                self._pending_llm_server = None
                closing = self._closing
            if pending is not None:
                pending.close()
            if not closing:
                self._emit(None, "error", str(exc))
            return
        while True:
            generation, kind, payload, threshold = self.jobs.get()
            if generation != self.generation:
                continue
            try:
                if kind == "reset":
                    self.conversation.clear()
                    continue
                # A generation change always starts a fresh conversation on this worker.
                if getattr(self, "worker_generation", -1) != generation:
                    self.conversation.clear()
                    self.worker_generation = generation
                if kind == "file":
                    self._file(generation, payload, threshold)
                elif kind == "audio":
                    audio, rate, ended = payload
                    self._process_audio(generation, audio, rate, ended, "マイク", threshold)
                elif kind == "text":
                    self._classify(generation, payload, "手入力", threshold, time.monotonic())
            except Exception as exc:
                self._emit(generation, "error", str(exc))

    def _process_audio(self, generation, audio, rate, ended, source, threshold):
        self._emit(generation, "status", f"{source}の文字起こし中…")
        text = self.engine.transcribe(audio, rate)
        if generation != self.generation:
            return
        if text:
            self._classify(generation, text, source, threshold, ended)
        else:
            self._emit(generation, "status", "発話を認識できませんでした。無音・音量・入力マイクを確認してください。")

    def _classify(self, generation, text, source, threshold, started):
        if generation != self.generation:
            return
        context = self.conversation.append(text, source=source)
        self._emit(generation, "status", "直近の会話から危険兆候を確認中…")
        result = self.engine.classify(context, threshold)
        self._emit(generation, "result", (text, source, result, time.monotonic() - started))

    def _file(self, generation, path, threshold):
        import soundfile as sf
        from .audio import Segmenter
        info = sf.info(path)
        if info.duration > 600:
            raise ValueError("音声ファイルは10分以内にしてください。「停止」で途中で終了できます。")
        # Stream from disk instead of loading an entire recording into memory.
        from scipy.signal import resample_poly
        from math import gcd
        import numpy as np
        segmenter = Segmenter()
        for block in sf.blocks(path, blocksize=int(info.samplerate / 10), dtype="float32", always_2d=True):
            if generation != self.generation:
                return
            block = block.mean(axis=1)
            if info.samplerate != 16000:
                divisor = gcd(info.samplerate, 16000)
                block = resample_poly(block, 16000 // divisor, info.samplerate // divisor)
            segment = segmenter.feed(block)
            if segment is not None:
                self._process_audio(generation, segment, 16000, time.monotonic(), "ファイル", threshold)
        last = segmenter.flush()
        if last is not None:
            self._process_audio(generation, last, 16000, time.monotonic(), "ファイル", threshold)
        self._emit(generation, "status", "音声ファイルの処理が完了しました。")

    def _poll(self):
        try:
            while True:
                generation, kind, payload = self.events.get_nowait()
                if generation is not None and generation != self.generation:
                    continue
                if kind == "ready":
                    self.ready = True
                    if self.engine is not None:
                        self.notice_label.configure(text=self.engine.notice_text)
                        self.threshold.set(round(self.engine.default_threshold, 3))
                    for button in [self.start_button, self.file_button, self.text_button, *self.sample_buttons]:
                        button.configure(state="normal")
                    self._set_state("idle", "「マイク開始」を押すか、サンプルを選んでください")
                elif kind == "status":
                    self.status.set(payload)
                    if "マイク停止" in payload or "マイクエラー" in payload:
                        self._set_listening(False)
                elif kind == "level":
                    self.meter["value"] = payload
                elif kind == "audio_segment":
                    self._submit("audio", payload)
                elif kind == "error":
                    self.status.set("エラー：" + payload)
                    self._set_state("error", "処理できませんでした。入力とモデルを確認してください")
                elif kind == "result":
                    self._show_result(*payload)
        except queue.Empty:
            pass
        self.root.after(80, self._poll)

    def _show_result(self, text, source, result, seconds):
        self.transcript.configure(state="normal")
        self.transcript.insert("end", f"[{source}] {text}\n")
        # Keep the visible history bounded too.
        if int(self.transcript.index("end-1c").split(".")[0]) > 100:
            self.transcript.delete("1.0", "2.0")
        self.transcript.see("end")
        self.transcript.configure(state="disabled")
        hints = " / ".join(result.rule_hints)
        self.timeline.insert("", "end", values=(datetime.now().strftime("%H:%M:%S"), source, f"{result.score:.2f}",
                            "要注意" if result.warning else "警告なし", hints or "—", f"{seconds:.1f}秒"),
                             tags=("warning",) if result.warning else ())
        if len(self.timeline.get_children()) > 50:
            self.timeline.delete(self.timeline.get_children()[0])
        self.timeline.yview_moveto(1)
        # Rules are shown for reference only; the warning comes from the model alone, as evaluated.
        hint_text = f" ／ 参考ルール：{hints}" if hints else ""
        if result.warning:
            self._set_state("warning", "送金や情報の提供はやめ、いったん電話を切って確認してください",
                            " / ".join(result.reasons) + hint_text)
            if self.sound.get():
                threading.Thread(target=warning_sound, daemon=True).start()
        else:
            detail = f"モデルのスコア {result.score:.2f}（閾値 {result.threshold:.3f} 未満）" + hint_text
            self._set_state("listening" if self.listening else "clear", "現時点で警告はありません", detail)
        self.status.set(f"判定モデル {result.model_version} ｜ スコア {result.score:.2f} ｜ "
                        f"処理 {seconds:.1f}秒（AI {result.inference_seconds:.2f}秒）")

    def start(self):
        if not self.ready or self.listening:
            return
        if not self.devices:
            self.status.set("入力マイクが見つかりません。")
            return
        try:
            vad_threshold = float(self.vad_threshold.get())
            if not .0005 <= vad_threshold <= .02:
                raise ValueError()
        except (ValueError, tk.TclError):
            self.status.set("発話検出値は0.0005〜0.02を指定してください。小さいほど静かな声を検出します。")
            return
        self.stop()
        self._set_state("listening", "新しい会話の発話を待っています", "前の入力の文脈を使わずに判定します。表示中の履歴は残ります。")
        generation = self.generation
        self.microphone = Microphone(
            lambda audio, rate, ended: self._emit(generation, "audio_segment", (audio, rate, ended)),
            lambda status: self._emit(generation, "status", status),
            lambda level: self._emit(generation, "level", level), threshold=vad_threshold)
        # Segment events are submitted on the Tk thread, so no Tk variable is read from a worker.
        self._set_listening(True)
        self.microphone.start(self.devices[self.device.get()])

    def stop(self):
        if hasattr(self, "microphone"):
            self.microphone.stop()
        self.generation += 1
        while True:
            try:
                self.jobs.get_nowait()
            except queue.Empty:
                break
        self.meter["value"] = 0
        self._set_listening(False)
        self.status.set("停止しました。録音を終え、未処理の音声を破棄しました。")

    def reset(self):
        self.stop()
        self.transcript.configure(state="normal")
        self.transcript.delete("1.0", "end")
        self.transcript.configure(state="disabled")
        for item in self.timeline.get_children():
            self.timeline.delete(item)
        self._set_state("idle", "新しい会話で入力を待っています", "前の会話の文脈を使わずに判定します。")

    def sample(self, name):
        self.reset()
        self.input_text.set(SAMPLES[name])
        self.submit_text()

    def submit_text(self):
        if self.ready and self.input_text.get().strip():
            self._submit("text", self.input_text.get().strip())
            self.input_text.set("")

    def choose_file(self):
        path = filedialog.askopenfilename(title="同意済み・自作の音声を選択", filetypes=[("音声", "*.wav *.flac *.ogg"), ("全ファイル", "*.*")])
        if path:
            self.reset()
            self._submit("file", path)

    def close(self):
        with self._close_lock:
            self._closing = True
            engine = self.engine
            pending = self._pending_llm_server
            self._pending_llm_server = None
        if pending is not None:
            pending.close()
        if engine is not None:
            engine.close()
        self.stop()
        self.root.destroy()


def _enable_dpi_awareness():
    # Without this, Windows bitmap-stretches the window on scaled displays and text looks blurry.
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
        return ctypes.windll.user32.GetDpiForSystem() / 96
    except Exception:
        return 1.0


def main():
    global FONT, SCALE
    SCALE = _enable_dpi_awareness()
    root = tk.Tk()
    root.tk.call("tk", "scaling", SCALE * 96 / 72)
    from tkinter import font as tkfont
    families = set(tkfont.families(root))
    FONT = next((name for name in FONT_CANDIDATES if name in families), FONT)
    for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont"):
        tkfont.nametofont(name).configure(family=FONT)
    app = App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
