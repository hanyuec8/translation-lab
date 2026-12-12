#!/usr/bin/env python3
"""Modal A100 single-GPU large-batch JA Fast-Path seed dictionary generator.

Uses cached /vol/jako-v2/models/pruned_hymt_1.8b (falls back to tencent/HY-MT1.5-1.8B)
in bfloat16 with batch_size=128 to generate ja_fastpath_v1.json, audit JSONL, and summary.
"""

from __future__ import annotations

import json
import re
import time
import unicodedata
from pathlib import Path
from typing import Any

import modal

APP_NAME = "jako-ja-fastpath-seed"
VOLUME_NAME = "jako-v2"
VOL_MOUNT = "/vol/jako-v2"
PRUNED_MODEL_DIR = f"{VOL_MOUNT}/models/pruned_hymt_1.8b"
FALLBACK_MODEL_ID = "tencent/HY-MT1.5-1.8B"

OFFICIAL_PREFIX = (
    "<｜hy_begin▁of▁sentence｜><｜hy_User｜>"
    "Translate the following segment into Korean, without additional explanation.\n\n"
)
ASSISTANT_SUFFIX = "<｜hy_Assistant｜>"
HYMT_EOS = "<｜hy_place▁holder▁no▁2｜>"

AMBIGUOUS_BLACKLIST = sorted(
    {
        "いや",
        "もう",
        "ちょっと",
        "だめ",
        "ダメ",
        "やめて",
        "いいよ",
        "いい",
        "それ",
        "これ",
        "あれ",
        "まだ",
        "また",
        "でも",
        "だって",
        "しかし",
        "まあ",
        "一応",
        "とりあえず",
        "別に",
        "べつに",
        "なんでもない",
        "うーん",
        "あの",
        "その",
        "えっと",
        "えーと",
        "そう",
        "なに",
        "何",
        "は",
        "あ",
        "え",
        "お",
        "う",
        "ん",
    }
)

INTERJECTIONS_STEM = [
    # Surprise / gasp / shock
    "えっ", "えぇっ", "えーっ", "あっ", "あぁっ", "あーっ", "うわっ", "うわぁ", "うわあ",
    "わっ", "わぁ", "わあ", "わぁっ", "ひゃっ", "ひゃあ", "ひぃっ", "ひっ", "きゃっ", "きゃあ",
    "ぎゃっ", "ぎゃあ", "ぎゃー", "おっ", "おぉ", "おおっ", "おおお", "へぇ", "へー", "へぇー",
    "ほぉ", "ほー", "ほお", "ほぉー", "うそっ", "うそー", "うそぉ", "げっ", "ぎょっ", "どひゃー",
    "うげっ", "うへぇ", "げげっ", "なっ", "なぬっ", "むっ", "むむっ", "むぅ", "ぬっ", "ぬぅ",
    "はっ", "はぁっ", "はっはっ", "うぐっ", "ぐっ", "ぐぬぬ", "ぐぬっ", "くっ", "くぅっ", "くぅ",
    "うっ", "うぅっ", "うぅ", "ううっ", "いっ", "いぃっ", "いたっ", "いてっ", "いてて", "あいたっ",
    "あちっ", "あつっ", "さむっ", "つめたっ", "こわっ", "やばっ", "まずっ", "うまっ", "すごっ",
    # Sigh / breath / groan / hesitation
    "はぁ", "はあ", "はぁー", "ふぅ", "ふう", "ふぅー", "ふー", "ほっ", "ほっと", "んっ", "んんっ",
    "んぁ", "んぅ", "んー", "んん", "あー", "あぁ", "あーあ", "あああ", "えー", "えぇ", "うー",
    "うぅー", "おー", "おぉー", "はぁはぁ", "はあはあ", "ぜぇぜぇ", "ぜえぜえ", "ひぃひぃ",
    "げほっ", "ごほっ", "けほっ", "くしゅん", "へくしゅん", "ぶはっ", "ぷはっ", "ごくん", "ごくっ",
    # Laugh / chuckle / smirk
    "ふふ", "ふふっ", "ふふふ", "ふっ", "くすっ", "くすくす", "くっくっ", "くくく", "くっくっく",
    "あはは", "あははは", "ははは", "ははっ", "わはは", "がはは", "ぎゃはは", "うはは",
    "えへへ", "えへっ", "てへ", "てへっ", "てへぺろ", "にやり", "にやっ", "にこっ", "うふふ",
    "おほほ", "いひひ", "けけけ", "ひひひ", "ぶふっ", "ぷっ", "ぷぷっ", "ぷくく", "へへっ",
    "へへへ", "へっ", "ふふん", "ふんっ", "ふん", "ちっ", "けっ", "べー", "あっかんべー",
    # Calls / exclamations / short responses
    "おい", "おーい", "おいおい", "こら", "こらっ", "ほら", "ほらほら", "ねえ", "ねぇ", "ねえねえ",
    "やあ", "やぁ", "よっ", "よー", "もしもし", "おっと", "おっとっと", "あら", "あらら", "あらまあ",
    "まあまあ", "おやおや", "やれやれ", "まったく", "ほんと", "ほんとに", "マジで", "マジか",
    "よし", "よーし", "よっしゃ", "やった", "やったー", "やったね", "イェイ", "いぇい", "バンザイ",
    "くそ", "くそっ", "くっそ", "ちくしょう", "ちくしょー", "しまった", "やられた", "おわた",
    "はい", "はーい", "はいはい", "うん", "うんうん", "ううん", "いいえ", "いえ", "いやいや",
    "ええ", "ええっ", "ああ", "ああっ", "そうそう", "そっか", "そうか", "なるほど", "なるほどね",
    "ふーん", "ふむ", "ふむふむ", "へーえ", "ほーう", "おおー", "わーい", "わーお", "おーっ",
    "しーっ", "シーッ", "えいっ", "やあっ", "とあっ", "てやっ", "おりゃっ", "うりゃっ", "せーの",
]

MANGA_SFX_STEM = [
    # Impact / action
    "ドン", "ドーン", "ドドン", "ドドド", "ドカン", "ドカーン", "ドゴォ", "ドゴーン", "ドサッ",
    "ドスン", "ドスッ", "ドタン", "ドタバタ", "バン", "バーン", "ババン", "バタン", "バタッ",
    "バタバタ", "バシッ", "バチン", "バキッ", "バキバキ", "ボキッ", "ボコッ", "ボコン", "ボカン",
    "ボーン", "ボン", "ポン", "ポンッ", "ポンポン", "パン", "パーン", "パチン", "パチッ", "パチパチ",
    "パタッ", "パタパタ", "ペシッ", "ペチン", "ペタッ", "ペタペタ", "ビシッ", "ビタン", "ピシャッ",
    "ピシャン", "ガタン", "ガタッ", "ガタガタ", "ガチャン", "ガチャ", "ガチャッ", "ガシャーン",
    "ガシャン", "ガツン", "ガツッ", "ガシッ", "ガブッ", "ガブリ", "ガリッ", "ガリガリ", "ゴツン",
    "ゴツッ", "ゴトン", "ゴロゴロ", "ゴゴゴ", "ゴォォ", "ゴオォ", "ザッ", "ザザッ", "ザザー",
    "ザーザー", "ザクッ", "ザクザク", "ザワザワ", "ザワ", "サッ", "ササッ", "サワサワ", "サラサラ",
    "シュッ", "シュルッ", "シュワ", "シュワシュワ", "スッ", "ススッ", "スッと", "スイスイ", "スーッ",
    "ズッ", "ズズッ", "ズズズ", "ズドン", "ズドーン", "ズバン", "ズバッ", "ズキン", "ズキッ",
    "ズキズキ", "ズキューン", "ズサッ", "ズシャッ", "グサッ", "グサリ", "グイッ", "グイグイ",
    "ギュッ", "ギュウ", "ギュー", "ギュウギュウ", "ギッ", "ギギギ", "ギィィ", "ギシッ", "ギシギシ",
    "キィィ", "キーッ", "キッ", "キリッ", "カチッ", "カチカチ", "カチャッ", "カチャン", "カラン",
    "カランコロン", "カンカン", "カーン", "コーン", "コンコン", "コツコツ", "トントン", "トンッ",
    "トコトコ", "タッタッタ", "タタタ", "ダダダ", "ダッ", "ビュッ", "ビューン", "ヒュー", "ヒュッ",
    "ブーン", "ブォン", "ブルン", "ブルブル", "プルプル", "プルルル", "ピンポーン", "ピンポン",
    "ピッ", "ピピッ", "ピーッ", "ピコン", "ピロリン", "チーン", "チン", "チリン", "チャリン",
    "リンリン", "ブーブー", "ブーッ", "プップー", "ガヤガヤ", "ワイワイ", "ヒソヒソ", "コソコソ",
    "ボソッ", "ボソボソ", "ブツブツ", "ペチャクチャ", "ペラペラ", "ベラベラ",
    # Emotion / atmosphere / silence / blush / reaction
    "シーン", "シィン", "シーーーン", "ドキッ", "ドキドキ", "ドクン", "ドクドク", "トゥクン",
    "ビクッ", "ビクビク", "ビクリ", "ギクッ", "ギクリ", "ゾクッ", "ゾクゾク", "ゾッ", "ゾワッ",
    "ヒヤッ", "ヒヤヒヤ", "ハッ", "ハッと", "ガーン", "ガビーン", "ガクッ", "ガクガク", "ガクブル",
    "ズーン", "ズゥン", "ショボン", "しょぼん", "シュン", "スンッ", "ポツン", "ぽつん", "ポツポツ",
    "ポタッ", "ポタポタ", "ポロッ", "ポロポロ", "ボロッ", "ボロボロ", "シクシク", "メソメソ",
    "ワンワン", "エーン", "ニコッ", "ニコニコ", "ニヤッ", "ニヤニヤ", "ニヤリ", "ニマッ", "ニマニマ",
    "ニッコリ", "クスッ", "クスクス", "フフッ", "ケラケラ", "ゲラゲラ", "カァッ", "カッ", "ポッ",
    "ポワ", "ポワポワ", "ホッ", "ホカホカ", "ポカポカ", "ムッ", "ムカムカ", "イライラ", "プンプン",
    "プイッ", "フンッ", "ツン", "デレ", "モヤモヤ", "ソワソワ", "ワクワク", "ウキウキ", "ルンルン",
    "オドオド", "モジモジ", "ウジウジ", "クヨクヨ", "オロオロ", "アタフタ", "ウロウロ", "キョロキョロ",
    "ジロッ", "ジロジロ", "ジーッ", "じーっ", "チラッ", "チラチラ", "ガン見", "ボーッ", "ぼーっ",
    "ボッ", "ポカン", "ぽかん", "キョトン", "きょとん", "キラン", "キラッ", "キラキラ", "ピカッ",
    "ピカピカ", "チカチカ", "ギラッ", "ギラギラ", "メラメラ", "モクモク", "フワッ", "フワフワ",
    "モフモフ", "モチモチ", "プルン", "プニッ", "プニプニ", "スベスベ", "ツルツル", "ツヤツヤ",
    "ベタベタ", "ヌルヌル", "ビショビショ", "グショグショ", "カサカサ", "パサパサ", "ザラザラ",
    "フラッ", "フラフラ", "クラッ", "クラクラ", "グラッ", "グラグラ", "ユラユラ", "ヘトヘト",
    "クタクタ", "ペコペコ", "グゥー", "グーッ", "ぐぅ", "モグモグ", "パクッ", "パクパク", "ガツガツ",
    "ゴクッ", "ゴクゴク", "ズルズル", "ジュルッ", "ジュッ", "ジュワッ", "チュッ", "チュウ", "チュー",
    "ペロッ", "ペロペロ", "ペチャ", "クチャ", "クルッ", "クルクル", "グルグル", "ピタッ", "ピタリ",
    "ピョン", "ピョンピョン", "ジャーン", "ジャン", "デデン", "テッテレー", "パァッ", "パッ",
    "スヤスヤ", "グーグー", "ムニャムニャ", "ウトウト", "コクリ", "コクン", "コクコク",
    "ブンブン", "フルフル", "プルンッ", "ビヨーン", "ボヨン", "ポヨン", "ポンポコ",
]

SHORT_PHRASES_EXACT = [
    # Greetings & etiquette
    "ありがとう", "ありがとうございます", "ありがとうね", "ありがとうな", "ありがと", "ありがとー",
    "サンキュー", "すみません", "すいません", "ごめん", "ごめんなさい", "ごめんね", "ごめんよ",
    "すまん", "すまない", "申し訳ありません", "申し訳ない", "悪かった", "悪いね", "どういたしまして",
    "気にしないで", "おはよう", "おはようございます", "おはよー", "こんにちは", "こんばんは",
    "おやすみ", "おやすみなさい", "ただいま", "おかえり", "おかえりなさい", "いってきます",
    "いってらっしゃい", "いただきます", "ごちそうさまでした", "ごちそうさま", "さようなら",
    "さよなら", "じゃあね", "じゃね", "またね", "また明日", "バイバイ", "ばいばい", "よろしく",
    "よろしくお願いします", "よろしくね", "お疲れ様", "お疲れ様です", "お疲れ", "おつかれ",
    "ご苦労様", "おめでとう", "おめでとうございます", "お邪魔します", "失礼します", "失礼しました",
    "いらっしゃいませ", "お大事に", "お気をつけて", "お待たせ", "お待たせしました", "お先に",
    "どうぞ", "お任せ", "任せて", "まかせて", "お願い", "おねがい", "お願いします", "頼む", "たのむ",
    "頼んだよ", "助かった", "たすかった", "助かったー", "助けて", "たすけて",
    # Clear reactions / assessments
    "まさか", "うそ", "ウソ", "嘘でしょ", "嘘だろ", "嘘だ", "本当", "ほんと", "本当に", "ほんとに",
    "本当か", "マジ", "マジか", "マジで", "すごい", "すごいね", "すごいよ", "すごいな", "すごいじゃん",
    "すげー", "すげぇ", "やばい", "ヤバい", "やばいよ", "よかった", "よかったね", "よかったー",
    "うれしい", "嬉しい", "たのしい", "楽しい", "かなしい", "悲しい", "おいしい", "美味しい",
    "うまい", "うまいな", "かわいい", "可愛い", "かわいいね", "きれい", "綺麗", "かっこいい",
    "最高", "さいこう", "最悪", "さいあく", "ひどい", "ひどいよ", "ずるい", "ずるいよ",
    "たしかに", "確かに", "もちろん", "勿論", "当然", "わかった", "分かった", "わかりました",
    "分かりました", "了解", "りょうかい", "オッケー", "おっけー", "OK", "大丈夫", "大丈夫だよ",
    "大丈夫か", "平気", "問題ない", "無理", "ムリ", "無理だよ", "絶対無理", "ありえない",
    "信じられない", "なんだって", "何だって", "なんで", "どうして", "どういうこと", "なぜ",
    "誰", "だれ", "どこ", "いつ", "こっち", "そっち", "あっち", "ここ", "そこ", "あそこ",
    "待って", "ちょっと待って", "待て", "止まれ", "危ない", "あぶない", "気をつけて",
    "頑張って", "がんばって", "ファイト", "ドンマイ", "どんまい", "おかしいな", "変だな",
    "ばか", "バカ", "馬鹿", "あほ", "アホ", "うざい", "うるさい", "黙れ", "静かに",
    "痛い", "いたい", "熱い", "あつい", "寒い", "さむい", "冷たい", "つめたい", "怖い", "こわい",
    "眠い", "ねむい", "疲れた", "つかれた", "お腹すいた", "腹減った", "喉乾いた",
    "急いで", "いそいで", "早く", "はやく", "ゆっくり", "落ち着いて", "おちついて", "安心して",
    "元気", "どうしたの", "どうした", "何してるの", "どこ行くの", "そうなの", "そうだね",
    "そうだよ", "そうかも", "ちがう", "違う", "ちがうよ", "違うよ", "そうじゃない",
    "わからない", "分からない", "知らない", "しらない", "知ってる", "覚えてる", "忘れた", "わすれた",
    "やっぱり", "やっぱ", "さすが", "流石", "お見事", "見事", "完璧", "かんぺき", "やるじゃん",
    "いい感じ", "ばっちり", "バッチリ", "まずい", "マズい", "終わった", "おわった", "もうダメ",
    "ほっとした", "びっくりした", "驚いた", "焦った", "あせった", "怖かった", "痛かった",
    "恥ずかしい", "はずかしい", "照れる", "てれる", "楽しみ", "たのしみ", "期待してる",
    "構わない", "いいけど", "本当ですか", "そうですか", "そうなんですか", "わかります",
    "わかりません", "知りません", "存じません", "お願いしますね", "頑張ります", "がんばります",
    "行こう", "いこう", "行くよ", "帰ろう", "かえろう", "始めよう", "やめよう", "見せて",
    "聞いて", "見て", "来て", "こっち来て", "座って", "立って", "起きて", "寝て", "食べて", "飲んで",
]

RE_HAS_JA_KANA = re.compile(r"[\u3040-\u309F\u30A0-\u30FF]")
RE_HAS_HAN = re.compile(r"[\u4E00-\u9FFF]")
RE_HAS_KO = re.compile(r"[\uAC00-\uD7A3]")
RE_SUFFIX = re.compile(r"[!?！？…・。、♡♥♪☆〜～ー]+$")

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

seed_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.4.0",
        "transformers>=4.56.0",
        "accelerate>=1.0.0",
        "huggingface_hub>=0.30.0",
        "safetensors>=0.4.5",
        "sentencepiece>=0.2.0",
        "protobuf>=4.25.0",
    )
)


def katakana_to_hiragana(text: str) -> str:
    return "".join(
        chr(ord(ch) - 0x60) if 0x30A1 <= ord(ch) <= 0x30F6 else ch for ch in text
    )


def build_candidate_items() -> list[dict[str, str]]:
    blacklist = set(AMBIGUOUS_BLACKLIST)
    seen: set[str] = set()
    items: list[dict[str, str]] = []

    def add(ja: str, bucket: str, category: str) -> None:
        ja = unicodedata.normalize("NFKC", ja).strip()
        if not ja or ja in seen or ja in blacklist or len(ja) > 10:
            return
        seen.add(ja)
        items.append({"ja": ja, "bucket": bucket, "category": category})

    for s in INTERJECTIONS_STEM:
        add(s, "stem", "interjection")
    for s in MANGA_SFX_STEM:
        add(s, "stem", "sfx")
        h = katakana_to_hiragana(s)
        if h != s and len(h) <= 6:
            add(h, "stem", "sfx_hira")
    for s in SHORT_PHRASES_EXACT:
        add(s, "exact", "short_phrase")
    return items


def validate_pair(ja: str, ko: str) -> tuple[bool, str]:
    if not ko:
        return False, "empty"
    if RE_HAS_JA_KANA.search(ko) or RE_HAS_HAN.search(ko):
        return False, "residual_ja_or_han"
    if not RE_HAS_KO.search(ko) and ko.upper() != "OK":
        return False, "no_korean"
    if len(ko) > max(14, len(ja) * 3 + 4):
        return False, "too_long_or_explanation"
    if any(bad in ko for bad in ("번역", "의미", "표현", "문장", "설명")):
        return False, "meta_explanation"
    return True, "ok"


@app.function(
    image=seed_image,
    gpu="A100",
    volumes={VOL_MOUNT: vol},
    timeout=600,
    scaledown_window=30,
)
def generate_fastpath_seed(batch_size: int = 128) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    vol.reload()

    model_src = PRUNED_MODEL_DIR if Path(PRUNED_MODEL_DIR).exists() else FALLBACK_MODEL_ID
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[a100] device={gpu_name}, model={model_src}, batch_size={batch_size}", flush=True)

    tok = AutoTokenizer.from_pretrained(model_src, trust_remote_code=True)
    tok.padding_side = "left"
    eos_id = tok.convert_tokens_to_ids(HYMT_EOS)
    if tok.pad_token_id is None:
        tok.pad_token_id = eos_id

    model = AutoModelForCausalLM.from_pretrained(
        model_src,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    ).to("cuda").eval()

    t_load = time.time() - t0
    print(f"[a100] model loaded in {t_load:.1f}s", flush=True)

    candidates = build_candidate_items()
    t_inf0 = time.time()
    all_rows: list[dict[str, Any]] = []

    for start in range(0, len(candidates), batch_size):
        batch = candidates[start : start + batch_size]
        prompts = [f"{OFFICIAL_PREFIX}{row['ja']}{ASSISTANT_SUFFIX}" for row in batch]
        enc = tok(
            prompts,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        ).to("cuda")
        in_len = enc["input_ids"].shape[1]

        with torch.inference_mode():
            gen = model.generate(
                **enc,
                max_new_tokens=24,
                do_sample=False,
                eos_token_id=eos_id,
                pad_token_id=tok.pad_token_id,
            )

        for row, seq in zip(batch, gen):
            new_ids = seq[in_len:].tolist()
            if eos_id in new_ids:
                new_ids = new_ids[: new_ids.index(eos_id)]
            ko = tok.decode(new_ids, skip_special_tokens=True).strip()
            ko = ko.splitlines()[0].strip() if ko else ""
            all_rows.append(
                {
                    "ja": row["ja"],
                    "ko": ko,
                    "bucket": row["bucket"],
                    "category": row["category"],
                }
            )

    t_inf = time.time() - t_inf0
    print(f"[a100] inferred {len(all_rows)} items in {t_inf:.1f}s", flush=True)

    exact_map: dict[str, str] = {}
    stem_map: dict[str, str] = {}
    audit_rows: list[dict[str, Any]] = []
    rejected_counts: dict[str, int] = {}

    for row in sorted(all_rows, key=lambda r: (r["category"], r["ja"])):
        ja = row["ja"]
        ko = row["ko"]
        bucket = row["bucket"]
        ok, reason = validate_pair(ja, ko)
        clean_ko = ko
        if ok and bucket == "stem":
            stripped = RE_SUFFIX.sub("", clean_ko).strip()
            if stripped:
                clean_ko = stripped
        audit_rows.append(
            {
                "ja": ja,
                "ko": clean_ko,
                "raw_ko": ko,
                "bucket": bucket,
                "category": row["category"],
                "kept": ok,
                "reason": reason,
            }
        )
        if not ok:
            rejected_counts[reason] = rejected_counts.get(reason, 0) + 1
            continue
        if bucket == "exact":
            exact_map[ja] = clean_ko
        else:
            stem_map[ja] = clean_ko

    dict_payload = {
        "schema_version": 1,
        "dict_version": "2026.12.12-v1",
        "source_model": model_src,
        "max_core_chars": 8,
        "exact": exact_map,
        "stem": stem_map,
        "blacklist": AMBIGUOUS_BLACKLIST,
    }
    summary = {
        "status": "ok",
        "gpu": gpu_name,
        "model_src": model_src,
        "batch_size": batch_size,
        "load_sec": round(t_load, 2),
        "infer_sec": round(t_inf, 2),
        "total_sec": round(time.time() - t0, 2),
        "candidates": len(candidates),
        "kept_exact": len(exact_map),
        "kept_stem": len(stem_map),
        "kept_total": len(exact_map) + len(stem_map),
        "rejected": rejected_counts,
        "sample_exact": list(exact_map.items())[:15],
        "sample_stem": list(stem_map.items())[:15],
    }

    vol_out = Path(VOL_MOUNT) / "exports" / "ja_fastpath_seed"
    vol_out.mkdir(parents=True, exist_ok=True)
    (vol_out / "ja_fastpath_v1.json").write_text(
        json.dumps(dict_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (vol_out / "ja_fastpath_v1_audit.jsonl").open("w", encoding="utf-8") as f:
        for r in audit_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (vol_out / "ja_fastpath_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    vol.commit()

    return {
        "dict_payload": dict_payload,
        "audit_rows": audit_rows,
        "summary": summary,
    }


@app.local_entrypoint()
def main(batch_size: int = 128) -> None:
    res = generate_fastpath_seed.remote(batch_size=batch_size)
    out_dir = Path(__file__).resolve().parent / "output"
    out_dir.mkdir(parents=True, exist_ok=True)

    dict_path = out_dir / "ja_fastpath_v1.json"
    dict_path.write_text(
        json.dumps(res["dict_payload"], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    audit_path = out_dir / "ja_fastpath_v1_audit.jsonl"
    with audit_path.open("w", encoding="utf-8") as f:
        for r in res["audit_rows"]:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = res["summary"]
    summary["dict_kb"] = round(dict_path.stat().st_size / 1024.0, 2)
    (out_dir / "ja_fastpath_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
