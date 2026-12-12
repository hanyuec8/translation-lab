#!/usr/bin/env python3
"""Kaggle T4 x2 (2-GPU parallel) JA Fast-Path seed dictionary generator using tencent/HY-MT1.5-1.8B.

Generates /kaggle/working/ja_fastpath_v1.json and /kaggle/working/ja_fastpath_v1_audit.jsonl
for 0ms interjection / SFX / context-free short-utterance translation in translation_lab_v2.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import re
import subprocess
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any

# Ensure transformers supports HunYuanDenseV1 on Kaggle
subprocess.run(
    [
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "--upgrade",
        "transformers>=4.56.0",
        "accelerate>=1.0.0",
        "huggingface_hub>=0.30.0",
    ],
    check=True,
)

MODEL_ID = "tencent/HY-MT1.5-1.8B"
OFFICIAL_PREFIX = (
    "<｜hy_begin▁of▁sentence｜><｜hy_User｜>"
    "Translate the following segment into Korean, without additional explanation.\n\n"
)
ASSISTANT_SUFFIX = "<｜hy_Assistant｜>"
HYMT_EOS = "<｜hy_place▁holder▁no▁2｜>"

# Context-dependent / ambiguous short utterances that MUST NEVER be fast-pathed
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

# Category A: Interjections, gasps, laughs, sighs, reactions (matched via stem)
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

# Category B: Manga SFX / Onomatopoeia (katakana + hiragana variants)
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

# Category C: Context-free short phrases (greetings, thanks, apologies, clear short reactions)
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


def katakana_to_hiragana(text: str) -> str:
    out = []
    for ch in text:
        code = ord(ch)
        if 0x30A1 <= code <= 0x30F6:
            out.append(chr(code - 0x60))
        else:
            out.append(ch)
    return "".join(out)


def normalize_key(text: str) -> str:
    s = unicodedata.normalize("NFKC", text).strip()
    return s


def build_candidate_items() -> list[dict[str, str]]:
    blacklist = set(AMBIGUOUS_BLACKLIST)
    seen: set[str] = set()
    items: list[dict[str, str]] = []

    def add(ja: str, bucket: str, category: str) -> None:
        ja = normalize_key(ja)
        if not ja or ja in seen or ja in blacklist:
            return
        if len(ja) > 10:
            return
        seen.add(ja)
        items.append({"ja": ja, "bucket": bucket, "category": category})

    for s in INTERJECTIONS_STEM:
        add(s, "stem", "interjection")
    for s in MANGA_SFX_STEM:
        add(s, "stem", "sfx")
        # Also add hiragana variant for common katakana SFX so both match cleanly
        h = katakana_to_hiragana(s)
        if h != s and len(h) <= 6:
            add(h, "stem", "sfx_hira")
    for s in SHORT_PHRASES_EXACT:
        add(s, "exact", "short_phrase")

    return items


def worker_translate(
    gpu_id: int,
    shard: list[dict[str, str]],
    batch_size: int,
    out_queue: mp.Queue,
) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    tok.padding_side = "left"
    eos_id = tok.convert_tokens_to_ids(HYMT_EOS)
    if tok.pad_token_id is None:
        tok.pad_token_id = eos_id

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=dtype,
        trust_remote_code=True,
    ).to(device).eval()

    print(
        f"[gpu {gpu_id}] loaded {MODEL_ID} on {device} ({dtype}) in {time.time() - t0:.1f}s; shard={len(shard)}",
        flush=True,
    )

    results: list[dict[str, Any]] = []
    for start in range(0, len(shard), batch_size):
        batch = shard[start : start + batch_size]
        prompts = [f"{OFFICIAL_PREFIX}{row['ja']}{ASSISTANT_SUFFIX}" for row in batch]
        enc = tok(
            prompts,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        ).to(device)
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
            # Keep only first line if model emitted extra line
            ko = ko.splitlines()[0].strip() if ko else ""
            results.append(
                {
                    "ja": row["ja"],
                    "ko": ko,
                    "bucket": row["bucket"],
                    "category": row["category"],
                }
            )

    print(
        f"[gpu {gpu_id}] finished {len(results)} items in {time.time() - t0:.1f}s",
        flush=True,
    )
    out_queue.put((gpu_id, results))


def validate_pair(ja: str, ko: str, bucket: str) -> tuple[bool, str]:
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
    # Strip trailing punctuation from stem entries so runtime suffix restoration stays clean
    return True, "ok"


def main() -> None:
    import torch

    t_start = time.time()
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    print(f"[main] detected GPUs: {n_gpus}", flush=True)
    for i in range(n_gpus):
        print(f"  - cuda:{i} = {torch.cuda.get_device_name(i)}", flush=True)

    candidates = build_candidate_items()
    print(f"[main] total seed candidates: {len(candidates)}", flush=True)

    # Pre-download once in main process so parallel workers hit local HF cache
    from huggingface_hub import snapshot_download

    snapshot_download(repo_id=MODEL_ID)

    n_workers = max(1, n_gpus)
    shards: list[list[dict[str, str]]] = [candidates[i::n_workers] for i in range(n_workers)]

    ctx = mp.get_context("spawn")
    q: mp.Queue = ctx.Queue()
    procs = []
    for gpu_id in range(n_workers):
        p = ctx.Process(target=worker_translate, args=(gpu_id, shards[gpu_id], 32, q))
        p.start()
        procs.append(p)

    all_rows: list[dict[str, Any]] = []
    for _ in range(n_workers):
        _, part = q.get()
        all_rows.extend(part)
    for p in procs:
        p.join()

    exact_map: dict[str, str] = {}
    stem_map: dict[str, str] = {}
    audit_rows: list[dict[str, Any]] = []
    rejected_counts: dict[str, int] = {}

    for row in sorted(all_rows, key=lambda r: (r["category"], r["ja"])):
        ja = row["ja"]
        ko = row["ko"]
        bucket = row["bucket"]
        ok, reason = validate_pair(ja, ko, bucket)
        clean_ko = ko
        if ok and bucket == "stem":
            # Strip trailing punctuation on stem values so suffix restoration works cleanly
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

    out_dir = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
    dict_payload = {
        "schema_version": 1,
        "dict_version": "2026.12.12-v1",
        "source_model": MODEL_ID,
        "max_core_chars": 8,
        "exact": exact_map,
        "stem": stem_map,
        "blacklist": AMBIGUOUS_BLACKLIST,
    }
    dict_path = out_dir / "ja_fastpath_v1.json"
    dict_path.write_text(json.dumps(dict_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    audit_path = out_dir / "ja_fastpath_v1_audit.jsonl"
    with audit_path.open("w", encoding="utf-8") as f:
        for r in audit_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "status": "ok",
        "gpus": n_gpus,
        "elapsed_sec": round(time.time() - t_start, 2),
        "candidates": len(candidates),
        "kept_exact": len(exact_map),
        "kept_stem": len(stem_map),
        "kept_total": len(exact_map) + len(stem_map),
        "rejected": rejected_counts,
        "dict_kb": round(dict_path.stat().st_size / 1024.0, 2),
        "sample_exact": list(exact_map.items())[:15],
        "sample_stem": list(stem_map.items())[:15],
    }
    (out_dir / "ja_fastpath_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("[main] SUMMARY:", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
