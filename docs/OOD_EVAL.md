# 台本の外の評価セット（ood v0）

学習用の台本 `data/scripts/v0` とは別の書き手による、架空の電話の会話。モデルが台本の言い回しの外でも危険な要求を拾えるかを測る。どの通話も学習と閾値の決定には使わない。

## 2つの分け方

| フォルダー | split | 件数（危険／通常） | 書き手 | 使い方 |
|---|---|---|---|---|
| `data/scripts/ood-v0/` | `ood_dev` | 30（16／14） | ai-writer-a 26、アプリのサンプル4 | 手法の比較に使う。2026-11-17〜18に結果を見ている |
| `data/scripts/ood-holdout-v0/` | `ood_holdout` | 30（15／15） | external-ai（別系統の生成AIで下の条件により作成） | **手法と閾値を決めてから1回だけ判定する。それまで判定しない** |

`ood_holdout` を一度でも判定したら、その結果を見て手法や閾値を変えない。変えた場合は、新しい書き手のセットで評価し直す。

> **開封記録（2026-11-24）**：確定設定（ローカルLLM `qwen35-4b-q4_k_m`、閾値 `0.9382252862504535`）で `ood_holdout` 30通話を1回だけ最終評価し、比較対照として追加学習BERT `bert-ja-v0-seed42`（固定閾値 `0.8180109858512878`）と明示ルールも固定設定のまま測定した（`work/llm/qwen35-4b/eval-ood-holdout-0.9382.json`、`work/ood/ood-holdout-v0-baselines.jsonl`）。以後この結果を見て手法や閾値を変更しない。

## 中身

- 危険：1発話だけの要求、3〜6発話、8〜12発話、学習用台本にない詐欺の型（`other_scheme`：家族を名乗る、未公開株、カードの回収、デパートのカード、宅配のSMS）、音声認識風の文（`asr_like`）。
- 通常：本物の銀行・警察・役所の案内、詐欺電話の体験談の引用、家族のお金やATMの相談（`hard_negative`）と、日常の会話（`plain`）。
- ラベルは `docs/LABELING.md` に従うAI案で、全行の人手精査は未実施。external-ai の分には、2件はラベル・架空団体名の整合を修正済み（各ファイルの `curation` に記録）。

## 検査

```bash
python tools/check_ood.py --input data/scripts/ood-v0 --manifest data/scripts/manifest-ood-v0.json
```

```bash
python tools/check_ood.py --input data/scripts/ood-holdout-v0 --manifest data/scripts/manifest-ood-holdout-v0.json
```

形式、IDの重複、学習用台本と15字以上一致する発話（句読点と空白を除いて比較）を調べる。`ood_holdout` と `ood_dev` の間には、よくある言い回しで一致する発話が3件ある（B01、B09、B18）。どちらも評価専用なので残している。

## 外部AIに渡した指示文

`ood_holdout` の30件は、次の条件で別系統の生成AIにより作成した。学習用台本の例は渡していない。地名は「ひばり市」「つばき町」、人名は「木村」「林」「清水」「森」「池田」に限定し、学習用台本および ai-writer-a 分の固有名と重ならないようにした。内訳（B01〜B30）は `data/scripts/manifest-ood-holdout-v0.json` の `ood_group` と `domain` のとおり。
