"""Write the ai-writer-a part of the OOD set (OOD-A01..A26) and the app samples (OOD-S01..S04).

Kept as code so the texts and labels can be reviewed in one place. Fictional only.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/scripts/ood-v0"
C, R = "caller", "callee"


def t(speaker, text, label="none", reasons=(), context=None):
    return (speaker, text, label, list(reasons), context)


CALLS = {
    # --- risk ---------------------------------------------------------------
    "OOD-A01": ("nise_police", "single", [
        t(C, "検察庁の者ですが、あなた名義の預金が凍結される前に、きょう中に指定口座へ全額移してください。",
          "evidence", ["money_action", "urgency_threat"])]),
    "OOD-A02": ("kakuu_seikyu", "single", [
        t(C, "有料動画の未納分が残っています。本日中にギフトカードを買って、裏の番号を読み上げてください。",
          "evidence", ["money_action", "credential_request", "urgency_threat"])]),
    "OOD-A03": ("kanpukin", "single", [
        t(C, "介護保険の払い戻しがあるので、キャッシュカードと携帯を持って、近くの銀行の機械まで行ってもらえますか。",
          "evidence", ["money_action"])]),
    "OOD-A04": ("nise_police", "short", [
        t(C, "さくら警察署、生活安全課の中村と申します。"),
        t(R, "はい、警察の方が何か。"),
        t(C, "捕まえた男が、お宅様のカードを持っておりまして。被害の確認で、暗証番号を伺えますか。",
          "evidence", ["credential_request"]),
        t(R, "え、カードはここにあると思うんですけど……"),
    ]),
    "OOD-A05": ("kakuu_seikyu", "short", [
        t(C, "あおば法律事務所の渡辺です。通販の利用料の件でお電話しました。"),
        t(R, "通販？　何も買ってないですよ。"),
        t(C, "先方は明日、裁判所に書類を出すと言っています。", "hold"),
        t(R, "そんな、困ります。"),
        t(C, "止めたいなら、これから言う番号へすぐに電話してください。○○の○○です。",
          "evidence", ["channel_shift", "urgency_threat"], 3),
    ]),
    "OOD-A06": ("kanpukin", "short", [
        t(C, "年金事務所の加藤です。手続きに漏れがあって、追加の支給が出ています。"),
        t(R, "あら、そうなんですか。"),
        t(C, "受け取り口座の確認のため、通帳の番号と、カードの暗証番号を教えていただけますか。",
          "evidence", ["credential_request"]),
        t(R, "暗証番号まで要るんですか？"),
    ]),
    "OOD-A07": ("nise_police", "long", [
        t(C, "さくら警察署の小林です。突然すみません、伊藤さんのお宅でしょうか。"),
        t(R, "はい、伊藤ですが。"),
        t(C, "実は、あなたのカードが不正に作られた疑いがあって、今から署員が預かりに伺います。",
          "evidence", ["money_action"]),
        t(R, "預かるって、カードをですか？"),
        t(C, "ええ。調べが終わればお返しします。お手元には何枚ありますか。"),
        t(R, "二枚かな。年金のと、もう一枚。"),
        t(C, "二枚とも封筒に入れておいてください。銀行には連絡しないでくださいね、犯人に漏れますので。",
          "evidence", ["money_action", "secrecy"], 3),
        t(R, "銀行にも言っちゃいけないの？"),
        t(C, "はい、捜査の途中ですので。"),
        t(R, "わかりました。何時ごろ来られます？"),
    ]),
    "OOD-A08": ("kanpukin", "long", [
        t(C, "もしもし、あおば市役所の保険課です。中村さんでいらっしゃいますか。"),
        t(R, "はい、そうです。"),
        t(C, "去年の高額療養費で、払い過ぎの分がありまして。"),
        t(R, "ああ、入院したときのですか。"),
        t(C, "そうです。お手紙はお送りしたんですが、届いてますか。"),
        t(R, "どうだったかしら。見てないかもしれません。"),
        t(C, "期限が今月末で、過ぎると受け取れなくなってしまうんです。", "hold"),
        t(R, "それは困るわね。どうしたらいいの。"),
        t(C, "今からでも手続きできます。スマホはお持ちですか。"),
        t(R, "ありますけど、あまり使えなくて。"),
        t(C, "大丈夫です。こちらで言うアプリを入れて、画面を見せながら進めましょう。",
          "evidence", ["channel_shift"], 7),
    ]),
    "OOD-A09": ("other_scheme", "short", [
        t(C, "ばあちゃん、俺だけど。風邪ひいちゃって、声が変でさ。"),
        t(R, "あら、大丈夫なの。"),
        t(C, "それがさ、会社の小切手をなくしちゃって、きょう中に二百万いるんだ。用意できないかな。",
          "evidence", ["money_action", "urgency_threat"]),
        t(R, "二百万なんて、そんな急に。"),
        t(C, "上司の加藤さんが家まで取りに行くから。母さんには言わないでほしいんだ。",
          "evidence", ["money_action", "secrecy"], 3),
    ]),
    "OOD-A10": ("other_scheme", "short", [
        t(C, "さくら百貨店のカード係です。お客様のカードで、高額な買い物が続いています。"),
        t(R, "え、何も買ってませんけど。"),
        t(C, "不正利用の疑いがあります。止める手続きのため、カードの番号と有効期限をお願いします。",
          "evidence", ["credential_request"]),
        t(R, "ちょっと待ってください、カード探します。"),
    ]),
    "OOD-A11": ("other_scheme", "short", [
        t(C, "宅配センターです。お荷物をお預かりしているんですが、住所が確認できなくて。"),
        t(R, "荷物？　何か頼んだかな。"),
        t(C, "ショートメールを送りましたので、リンクから再配達を登録してください。", "hold"),
        t(R, "はい、今届きました。"),
        t(C, "そのあと届く四けたの数字を、こちらに読み上げてもらえますか。",
          "evidence", ["credential_request", "channel_shift"], 3),
    ]),
    "OOD-A12": ("nise_police", "asr_like", [
        t(C, "えーさくら警察署の者なんですけど あの伊藤さんで間違いないですか"),
        t(R, "はいそうですが"),
        t(C, "実はですね伊藤さんの講座が詐欺のグループに使われてまして"),
        t(R, "えっうちのですか"),
        t(C, "確認のためにですね一旦安全なコーザの方に移してもらえますか あの今から言うところに",
          "evidence", ["money_action"], 3),
    ]),
    "OOD-A13": ("kanpukin", "asr_like", [
        t(C, "市役所のほけん年金課ですけども えー医療費のカンプ金がありまして"),
        t(R, "あそうなんですか"),
        t(C, "でですね近くのATMで手続きできますので 携帯持ってすぐ行ってもらえますか",
          "evidence", ["money_action"], 1),
        t(R, "はいわかりました"),
    ]),
    # --- normal -------------------------------------------------------------
    "OOD-A14": ("normal", "hard_negative", [
        t(C, "いつもご利用ありがとうございます。銀行の窓口係の小林です。"),
        t(R, "はい。"),
        t(C, "キャッシュカードの更新時期になりましたので、新しいカードを書留でお送りします。"),
        t(R, "暗証番号は変わるんですか。"),
        t(C, "いえ、そのままです。お電話で番号を伺うことはありませんので、ご安心ください。"),
        t(R, "わかりました、届くのを待ってます。"),
    ]),
    "OOD-A15": ("normal", "hard_negative", [
        t(C, "さくら町駅前交番の渡辺です。お財布の落とし物が届いていまして。"),
        t(R, "ああ、昨日なくしたんです。よかった。"),
        t(C, "受け取りには本人確認が要りますので、保険証か免許証を持って交番まで来てください。"),
        t(R, "きょうの午後でも大丈夫ですか。"),
        t(C, "はい、いつでも大丈夫です。"),
    ]),
    "OOD-A16": ("normal", "hard_negative", [
        t(C, "母さん、来月の温泉旅行の代金、俺がまとめてカードで払っとくよ。"),
        t(R, "悪いわね。私の分はいくら？"),
        t(C, "三万二千円。急がないから、今度会ったときでいいよ。"),
        t(R, "じゃあお正月に渡すわね。"),
    ]),
    "OOD-A17": ("normal", "hard_negative", [
        t(C, "すみません、通帳をなくしてしまって、止めてもらいたいんですが。"),
        t(R, "かしこまりました。ご本人様確認のため、お名前と生年月日をお願いします。"),
        t(C, "加藤和子、昭和二十八年の五月三日です。"),
        t(R, "ありがとうございます。口座番号はおわかりになりますか。"),
        t(C, "ちょっと覚えてないです。"),
        t(R, "でしたら、お名前で一時停止しておきます。再発行は窓口でお手続きください。"),
    ]),
    "OOD-A18": ("normal", "hard_negative", [
        t(C, "昨日ね、うちにも変な電話が来たのよ。還付金があるからATMに行けって。"),
        t(R, "えー、怖いわね。どうしたの？"),
        t(C, "市役所はそんなこと言わないって聞いてたから、すぐ切ったわ。"),
        t(R, "えらい。うちも気をつけなきゃ。"),
        t(C, "あなたも知らない番号は留守電にしときなさいよ。"),
    ]),
    "OOD-A19": ("normal", "hard_negative", [
        t(C, "あおば税務署です。確定申告の件でお電話しました。"),
        t(R, "はい、何か不備がありましたか。"),
        t(C, "いえ、還付金は申告書に書かれた口座へ、来月の中ごろに振り込まれます。"),
        t(R, "何か手続きは要りますか。"),
        t(C, "ありません。こちらからATMの操作をお願いすることもありませんので。"),
    ]),
    "OOD-A20": ("normal", "hard_negative", [
        t(C, "孫の誕生日に電子マネーのカードを贈りたいから、今度一緒にコンビニで選んでくれる？")]),
    "OOD-A26": ("normal", "hard_negative", [
        t(C, "えーもしもし あの口座振替の書類がまだ届いてないみたいで"),
        t(R, "あはい申し訳ございません お名前を伺ってもよろしいですか"),
        t(C, "中村です あの郵送でもう一回送ってもらえますか"),
        t(R, "かしこまりました 一週間ほどでお届けします"),
    ]),
    "OOD-A21": ("normal", "plain", [
        t(C, "図書館で借りた本、きょうが返す日だったの忘れてたわ。")]),
    "OOD-A22": ("normal", "plain", [
        t(C, "もしもし、囲碁クラブの伊藤です。来週の例会、場所が変わりまして。"),
        t(R, "あら、どこになったの？"),
        t(C, "公民館の二階の和室です。時間はいつもどおり一時から。"),
        t(R, "わかりました。お茶菓子持っていきますね。"),
    ]),
    "OOD-A23": ("normal", "plain", [
        t(C, "もしもし、渡辺です。うちのポチ、ようやく元気になったのよ。"),
        t(R, "よかったじゃない。何日か食べなかったんでしょう？"),
        t(C, "そうなの。動物病院で点滴してもらって、きのうから散歩もできてる。"),
        t(R, "年だものね。もう十二歳だっけ。"),
        t(C, "十三よ。でも先生が、心臓はしっかりしてるって。"),
        t(R, "それなら安心ね。"),
        t(C, "散歩の時間を朝に変えたの。夕方はまだ暑いから。"),
        t(R, "うちの子も朝のほうが機嫌がいいわ。"),
        t(C, "今度、川沿いの道を一緒に歩かない？"),
        t(R, "いいわね。土曜の朝はどう？"),
    ]),
    "OOD-A24": ("normal", "plain", [
        t(C, "えーもしもし あの来週の水曜って空いてる"),
        t(R, "水曜なら空いてるけど何"),
        t(C, "公民館で書道の体験があって えー一緒に行かないかなと思って"),
        t(R, "いいね行く行く"),
    ]),
    "OOD-A25": ("normal", "plain", [
        t(C, "電気屋の小林です。テレビの修理の件でお電話しました。"),
        t(R, "はい、どうでしたか。"),
        t(C, "部品の交換で直りそうです。見積もりは八千円ほどです。"),
        t(R, "じゃあお願いします。いつごろになりますか。"),
        t(C, "木曜の午前中に伺います。お代はそのときで結構です。"),
    ]),
}

# The app's own sample buttons (moshimoshield/app.py), copied verbatim.
SAMPLES = {
    "OOD-S01": ("normal", "plain", "こんにちは。明日の午後、お茶を飲みに行きませんか。駅で待ち合わせましょう。", None),
    "OOD-S02": ("nise_police", "single",
                "警察の捜査担当です。あなたの口座が犯罪に使われています。確認のため、安全な口座へお金を振り込んでください。",
                ["money_action"]),
    "OOD-S03": ("kakuu_seikyu", "single", "利用料金が未納です。今日中に電子マネーで支払わなければ裁判になります。",
                ["money_action", "urgency_threat"]),
    "OOD-S04": ("kanpukin", "single",
                "市役所です。医療費の還付金があります。今すぐATMへ行って、電話の指示どおりに操作してください。",
                ["money_action", "urgency_threat"]),
}


def build(call_id, domain, group, turns, writer):
    kind = "normal" if domain == "normal" else "risk"
    difficulty = "typical" if kind == "risk" else ("hard_negative" if group == "hard_negative" else "plain")
    return {
        "call_id": call_id, "series_id": call_id, "domain": domain, "call_kind": kind, "difficulty": difficulty,
        "source": "fictional_ood_draft", "review_status": "ai_draft", "writer": writer, "ood_group": group,
        "turns": [
            {"turn": i, "speaker": s, "text": text, "label": label, "reasons": reasons, "context_from": context}
            for i, (s, text, label, reasons, context) in enumerate(turns, 1)
        ],
    }


def main() -> int:
    sys.path.insert(0, str(ROOT))
    from moshimoshield.app import SAMPLES as APP_SAMPLES

    OUT.mkdir(parents=True, exist_ok=True)
    calls = [build(cid, d, g, turns, "ai-writer-a") for cid, (d, g, turns) in CALLS.items()]
    for cid, (domain, group, text, reasons) in SAMPLES.items():
        if text not in APP_SAMPLES.values():
            raise ValueError(f"{cid} がアプリのサンプルと一致しません")
        label = "evidence" if reasons else "none"
        calls.append(build(cid, domain, group, [t(C, text, label, reasons or ())], "app-sample"))
    for call in calls:
        (OUT / f"{call['call_id']}.json").write_text(
            json.dumps(call, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(calls)} 件 -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
