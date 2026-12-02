# MoshiMoShield（PC試作）

固定電話の通話音声から特殊詐欺の兆候（振込・ATM操作・電子マネー購入・暗証番号等の聞き出し・別経路への誘導・口止め・脅し）をリアルタイムに検知し、画面と警告音で注意を促す PC 試作アプリケーションです。  
外部クラウドへ通話内容や音声を送らず、音声認識とリスク判定の両方をローカル PC 内で完結させる設計になっています。

---

## システム構成・処理パイプライン

```text
マイク入力 / 音声ファイル / テキスト入力 (16kHz モノラル)
  └─▶ エネルギー VAD (moshimoshield/audio.py: 100ms フレーム, 無音 0.7s または最大 6s 区切り)
        └─▶ 音声認識: openai/whisper-small (日本語, ローカル推論)
              └─▶ 直近会話ウィンドウ (最大 250 文字, moshimoshield/engine.py)
                    ├─▶ ローカル LLM: Qwen3.5-4B (Q4_K_M, llama-server / 127.0.0.1 限定)
                    │     └─ Y/N 初回トークン対数確率比スコア >= 0.938 (0.938225) で警告
                    └─▶ 明示ルール (参考ヒント表示, 警告トリガは LLM スコアのみ)
                          └─▶ 警告UI (赤色表示・注意文・180ms ビープ音, moshimoshield/app.py)
```

### プライバシー・ローカル動作の設計

- **外部送信なし**：音声認識（`local_files_only=True`・`HF_HUB_OFFLINE=1`）と判定処理のすべてがローカルで動作し、会話文や音声を自動保存・外部送信しません。
- **ローカル LLM 通信制限**（`moshimoshield/llm.py`）：`llama-server` は `127.0.0.1` の動的空きポートのみで起動し、`--no-webui --log-disable`・プロキシ無効・リダイレクト禁止を固定しています。

---

## 評価結果サマリ

学習用台本（`data/scripts/v0`）とは異なる書き手による未知台本評価セット `ood_holdout`（30通話・130窓：詐欺 15通話・通常 15通話）に対し、閾値固定（`0.938225`）で 1 回のみ実施した評価結果です。詳細・ASR 劣化条件（`asr-wide`, `asr-phone`）・推論速度・誤警告分析は [docs/EVALUATION.md](docs/EVALUATION.md) を参照してください。

| 判定方式 | 固定閾値 | 詐欺検出率 (通話) | 誤警告率 (通話) | 通常会話誤警告 (`plain`) | 難しい負例 (`hard_negative`) | 検出遅延中央値 | 窓 PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| **ローカル LLM (`Qwen3.5-4B Q4_K_M`, 既定)** | 0.938 | **100.0% (15/15)** | 13.3% (2/15) | **0.0% (0/7)** | 25.0% (2/8) | 0.0 発話 | **0.9172** |
| 追加学習 BERT (`bert-ja-v0-seed42`) | 0.818 | 6.7% (1/15) | 0.0% (0/15) | 0.0% (0/7) | 0.0% (0/8) | 0.0 発話 | 0.8154 |
| 明示ルール（正規表現ベース） | 0.500 | 53.3% (8/15) | 20.0% (3/15) | 0.0% (0/7) | 37.5% (3/8) | 0.0 発話 | 0.7141 |

- **電話帯域模擬 ASR 条件**（開発用 36通話・564窓、`asr-phone` 文字誤り率 CER 13.1%）：ローカル LLM（閾値 `0.938`）で検出率 **100.0% (18/18)**・誤警告率 **11.1% (2/18, `plain` 0/9・`hard_negative` 2/9)**・PR-AUC **0.9583**。
- **同時稼働メモリ実測**（Windows PC・Vulkan 版 `llama-server`）：Python ＋ `llama-server` 合計ピーク **3,512.1 MB（約 3.43 GB）**、1窓あたりの LLM 推論中央値 **0.427 秒**（`ood_holdout`）／**0.584 秒**（`asr-phone`）。

---

## リポジトリ構成

```text
moshimoshield/
  app.py          # Tkinter UI、入力切替（マイク/音声ファイル/テキスト/サンプル）、警告表示
  audio.py        # エネルギー VAD (Segmenter)、マイク入力 (sounddevice)、警告音
  engine.py       # Whisper-small 音声認識、250文字コンテキスト窓、LLM/BERT/ルール統合
  llm.py          # llama-server プロセス管理・127.0.0.1 専用クライアント・対数確率比スコア算出
data/scripts/
  v0/             # 開発・学習用架空台本 (60通話, manifest-v0.json)
  ood-v0/         # 未知台本 開発比較セット (30通話, manifest-ood-v0.json)
  ood-holdout-v0/ # 未知台本 最終評価セット (30通話, manifest-ood-holdout-v0.json)
docs/
  EVALUATION.md   # モデル比較・ASR 劣化評価・リソース実測の詳細レポート
  LABELING.md     # 発話・入力窓ラベル基準 v0
  OOD_EVAL.md     # 未知台本評価セットの設計・検査手順・開封記録
tools/            # 台本検査、ASR 合成評価、LLM/NLI/BERT スコアリング・評価スクリプト
tests/            # 単体テスト群
```

> **リポジトリに含まれないもの**：巨大モデル重み（`openai/whisper-small` 約 971 MB、`Qwen3.5-4B-Q4_K_M.gguf` 約 2.74 GB、`llama-server` バイナリ、比較用追加学習 BERT 重み）およびデモ実演動画はリポジトリには含めていません。

---

## ローカルで試す手順（Windows 64bit）

リポジトリには巨大ファイルを含めていませんが、事前取得スクリプトで公開配布元のモデルと推論バイナリを一括取得（SHA-256 検証付き）してすぐ試せます。取得後は外部通信なしでローカル PC 内だけで動作します。

### 動作環境・容量の目安

- **OS / Python**：Windows 10 / 11（64bit）、Python 3.11（`py -3.11` が利用できること）
- **メモリ**：8 GB 以上推奨（アプリ＋Vulkan 版 `llama-server` 同時稼働の実測ピーク約 3.43 GB）
- **ディスク空き容量**：**6〜7 GB 以上推奨**（既定構成すべてを揃えた場合の合計使用量は **約 5.5 GB**）

| 項目 | ダウンロード目安 | 展開後ディスク使用量 |
|---|---:|---:|
| リポジトリ本体 (`git clone`) | 約 0.6 MB | 約 0.6 MB |
| Python 3.11 仮想環境・依存一式 (`.venv`) | —（pip 経由で取得） | 約 1.61 GB |
| 音声認識 `openai/whisper-small` (`models/asr`) | 約 971 MB | 約 971 MB |
| 既定 LLM `Qwen3.5-4B-Q4_K_M.gguf` (`models/llm`) | 約 2.74 GB | 約 2.74 GB |
| 推論バイナリ `llama.cpp b12498`（Vulkan + CPU 版） | 約 64 MB（zip） | 約 174 MB（Vulkan 約 108 MB + CPU 約 66 MB） |
| **既定構成 合計** | **モデル類 約 3.78 GB**（＋pip 依存） | **約 5.5 GB**（作業用一時領域込みで 6〜7 GB 推奨） |
| （任意）比較用 NLI (`--with-nli`, `models/classifier`) | +約 578 MB | +約 578 MB（全部入り合計 約 6.1 GB） |

### セットアップから起動まで

1. リポジトリを取得する：

```powershell
git clone https://github.com/norei3510/moshimoshield.git
cd moshimoshield
```

2. Python 3.11 仮想環境（`.venv`）と依存パッケージを準備する：

```powershell
.\tools\setup_pc.ps1
# PowerShell の実行ポリシーでスクリプト実行が止まる場合：
powershell -ExecutionPolicy Bypass -File .\tools\setup_pc.ps1
```

3. 既定構成のモデル・推論バイナリを一括取得する（SHA-256 検証付き）：

```powershell
.\.venv\Scripts\python.exe tools/download_models.py
```

   - 配置済みファイルの整合性検証のみ行う場合：`.\.venv\Scripts\python.exe tools/download_models.py --check`
   - 比較用の NLI モデル（`MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`、約 578 MB）も取得する場合：`.\.venv\Scripts\python.exe tools/download_models.py --with-nli`

4. PC 試作アプリを起動する：

```powershell
.\.venv\Scripts\python.exe -m moshimoshield.app
# または
./start.ps1
```

   起動後は画面内の「架空サンプル」やテキスト入力ですぐ動作を確認でき、マイク入力・音声ファイル（WAV/FLAC/OGG）からの文字起こし判定も試せます。

---

## テストと確認（参考）

### 単体テスト（モデルファイル未配置でも実行可能）

```powershell
python -m unittest discover -s tests -v
```

台本データの整合性チェック：

```powershell
python tools/check_ood.py --input data/scripts/ood-v0 --manifest data/scripts/manifest-ood-v0.json
python tools/check_ood.py --input data/scripts/ood-holdout-v0 --manifest data/scripts/manifest-ood-holdout-v0.json
```

`tools/download_models.py` は [config/models.json](config/models.json) に定義された `asr`（`models/asr`）、`llm`（`models/llm/Qwen3.5-4B-Q4_K_M.gguf`）、`llama_vulkan` / `llama_cpu`（`models/llama.cpp/b12498-vulkan`・`b12498-cpu`）を取得し、[config/models.lock.json](config/models.lock.json) の SHA-256 で検証します（Windows 64bit 以外の環境では Windows 用 `llama.cpp` バイナリのみスキップします）。

---

## 現状の限界と今後の予定

1. **実通話・人の声での未評価**：本リポジトリの定量評価はすべて架空台本および合成音声（広帯域・電話帯域模擬）を用いたものであり、実電話回線や高齢者・詐欺犯の実音声での評価は未実施です。
2. **スコアの性質**：判定スコアは初回トークン対数確率比の未校正値であり、統計的な詐欺確率そのものではありません。また、警告が出ない場合でも安全を保証するものではありません。
3. **今後の予定**：固定電話デモ機を用いた実音声の取り込みと評価、誤警告の多い体験談引用・家族間相談に対するプロンプト・判定設計の改善、および Raspberry Pi 等の組込み機器への軽量移植（LED・スピーカーによる警告含む）を進める予定です。
