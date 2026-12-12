import 'dart:convert';

import 'package:flutter/services.dart' show rootBundle;

/// Parsed Fast-Path dictionary payload (schema_version == 1).
class JaFastPathDict {
  final int schemaVersion;
  final String dictVersion;
  final int maxCoreChars;
  final Map<String, String> exact;
  final Map<String, String> stem;
  final Set<String> blacklist;

  const JaFastPathDict({
    required this.schemaVersion,
    required this.dictVersion,
    required this.maxCoreChars,
    required this.exact,
    required this.stem,
    required this.blacklist,
  });

  static JaFastPathDict? tryParseJson(String raw) {
    try {
      final decoded = jsonDecode(raw);
      if (decoded is! Map<String, dynamic>) return null;
      final schema = decoded['schema_version'];
      if (schema != 1) return null;
      final dictVersion = (decoded['dict_version'] ?? 'unknown').toString();
      final maxCore = (decoded['max_core_chars'] is int)
          ? (decoded['max_core_chars'] as int).clamp(4, 16)
          : 8;

      Map<String, String> parseMap(dynamic v) {
        if (v is! Map) return const {};
        final out = <String, String>{};
        v.forEach((k, val) {
          final ks = k.toString().trim();
          final vs = val.toString().trim();
          if (ks.isNotEmpty && vs.isNotEmpty) {
            out[ks] = vs;
          }
        });
        return out;
      }

      final exactMap = parseMap(decoded['exact']);
      final stemMap = parseMap(decoded['stem']);
      if (exactMap.isEmpty && stemMap.isEmpty) return null;

      final bl = <String>{};
      final rawBl = decoded['blacklist'];
      if (rawBl is List) {
        for (final item in rawBl) {
          final s = item.toString().trim();
          if (s.isNotEmpty) bl.add(s);
        }
      }

      return JaFastPathDict(
        schemaVersion: 1,
        dictVersion: dictVersion,
        maxCoreChars: maxCore,
        exact: exactMap,
        stem: stemMap,
        blacklist: bl,
      );
    } catch (_) {
      return null;
    }
  }
}

/// Layer 0 (input normalization) + Layer 1 (0ms Fast-Path dictionary) for JA -> KO.
///
/// Lookup priority:
///   1. OTA-updated dictionary (loaded via FastPathDictUpdater)
///   2. Bundled seed asset (`assets/dict/ja_fastpath_v1.json`)
///   3. Minimal built-in fallback map (ensures unit tests & offline cold-start work)
class JaDictFastPath {
  static const String bundledAssetPath = 'assets/dict/ja_fastpath_v1.json';

  static final Set<String> _builtinBlacklist = {
    'いや', 'もう', 'ちょっと', 'だめ', 'ダメ', 'やめて', 'いいよ', 'いい',
    'それ', 'これ', 'あれ', 'まだ', 'また', 'でも', 'だって', 'しかし',
    'まあ', '一応', 'とりあえず', '別に', 'べつに', 'なんでもない', 'うーん',
    'あの', 'その', 'えっと', 'えーと', 'そう', 'なに', '何',
    'は', 'あ', 'え', 'お', 'う', 'ん',
  };

  static const Map<String, String> _builtinExact = {
    'ありがとう': '고마워',
    'ありがとうございます': '감사합니다',
    'ごめん': '미안',
    'ごめんなさい': '미안해요',
    'まさか': '설마',
    'うそ': '거짓말',
    '嘘': '거짓말',
    '嘘だろ': '거짓말이지',
    '嘘でしょ': '거짓말이지',
    'ほんと': '정말',
    '本当': '정말',
    'ほんとに': '정말로',
    'マジ': '진짜',
    'マジか': '진짜냐',
    '無理': '무리야',
    'むり': '무리야',
    '助けて': '살려줘',
    'お願い': '부탁해',
    'おねがい': '부탁해',
    'おはよう': '안녕',
    'おやすみ': '잘 자',
    'ただいま': '다녀왔어',
    'おかえり': '어서 와',
    'バイバイ': '바이바이',
    'じゃあね': '그럼 이만',
    'またね': '또 봐',
    'わかった': '알겠어',
    'わかりました': '알겠습니다',
  };

  static const Map<String, String> _builtinStem = {
    'えっ': '엣',
    'えぇっ': '에엣',
    'えーっ': '에엣',
    'あっ': '앗',
    'あぁっ': '아앗',
    'うわ': '우와',
    'うわっ': '우와',
    'うわぁ': '우와아',
    'はっ': '헉',
    'はぁ': '하아',
    'はあ': '하아',
    'ふぅ': '휴',
    'ふう': '휴',
    'ひっ': '히익',
    'ひぃ': '히익',
    'ひぃっ': '히익',
    'ぎゃっ': '꺄악',
    'ぎゃあ': '꺄악',
    'ぐっ': '윽',
    'くっ': '큭',
    'うっ': '윽',
    'げっ': '켁',
    'むっ': '음',
    'んっ': '응',
    'んんっ': '으응',
    'ちっ': '칫',
    'くそ': '젠장',
    'くそっ': '젠장',
    'しまった': '이런',
    'やばっ': '큰일이다',
    'ふふ': '후후',
    'ふふっ': '후훗',
    'ふふふ': '후후후',
    'くすっ': '풋',
    'くすくす': '키득키득',
    'あはは': '아하하',
    'ははっ': '하핫',
    'へへっ': '헤헷',
    'にやり': '씨익',
    'にやっ': '씨익',
    'うん': '응',
    'ううん': '아니',
    'はい': '네',
    'いえ': '아니요',
    'おい': '어이',
    'ねえ': '저기',
    'ねぇ': '저기',
    'なるほど': '그렇군',
    'なるほどね': '그렇구나',
    'そっか': '그렇구나',
    'そうか': '그런가',
    'へぇ': '헤에',
    'ほぉ': '호오',
    'ふーん': '흐음',
    'ドキ': '두근',
    'ドキッ': '두근',
    'ドキドキ': '두근두근',
    'ビクッ': '움찔',
    'ブルブル': '부들부들',
    'ガタッ': '덜컹',
    'バン': '쾅',
    'ドン': '쿵',
    'シーン': '조용',
    'ザワザワ': '웅성웅성',
    'ジロッ': '찌릿',
    'チラッ': '힐끔',
    'ニコッ': '생긋',
    'コクン': '끄덕',
    'ギュッ': '꼬옥',
    'ポカン': '멍',
    'シュン': '시무룩',
    'ボソッ': '중얼',
    'ヒソヒソ': '소곤소곤',
    'キラキラ': '반짝반짝',
    'ふわふわ': '폭신폭신',
  };

  static JaFastPathDict? _bundledDict;
  static JaFastPathDict? _otaDict;
  static bool _assetLoadAttempted = false;

  static final RegExp _leadingPunctRegex = RegExp(r'^([!?\.…~・、,\-─━「『(\[]+)');
  static final RegExp _trailingPunctRegex = RegExp(r'([!?\.…~・。、♡♥♪☆」』)\]]+)$');
  static final RegExp _purePunctRegex = RegExp(r'^[!?\.…~・。、♡♥♪☆\-─━\s]+$');
  static final RegExp _kanjiRegex = RegExp(r'[\u4E00-\u9FFF]');
  static final RegExp _stutterSepRegex = RegExp(r'^(.+?)(…|\.{2,}|、|,)\s*(.+)$');

  static String get activeVersion =>
      _otaDict?.dictVersion ?? _bundledDict?.dictVersion ?? 'builtin';

  static int get activeEntryCount {
    final d = _otaDict ?? _bundledDict;
    if (d != null) return d.exact.length + d.stem.length;
    return _builtinExact.length + _builtinStem.length;
  }

  /// Loads the bundled `assets/dict/ja_fastpath_v1.json` once (safe no-op if unavailable).
  static Future<void> ensureLoaded() async {
    if (_assetLoadAttempted) return;
    _assetLoadAttempted = true;
    try {
      final raw = await rootBundle.loadString(bundledAssetPath);
      final parsed = JaFastPathDict.tryParseJson(raw);
      if (parsed != null) {
        _bundledDict = parsed;
      }
    } catch (_) {
      // Fall back silently to built-in map (e.g. headless unit tests).
    }
  }

  /// Applies an OTA-loaded dictionary payload at runtime.
  static bool applyOtaJson(String rawJson) {
    final parsed = JaFastPathDict.tryParseJson(rawJson);
    if (parsed == null) return false;
    _otaDict = parsed;
    return true;
  }

  /// Applies a bundled dictionary payload directly (useful for tests).
  static bool applyBundledJson(String rawJson) {
    final parsed = JaFastPathDict.tryParseJson(rawJson);
    if (parsed == null) return false;
    _bundledDict = parsed;
    _assetLoadAttempted = true;
    return true;
  }

  /// Resets loaded dictionaries (for unit tests).
  static void resetForTest() {
    _bundledDict = null;
    _otaDict = null;
    _assetLoadAttempted = false;
  }

  /// Normalizes Japanese input for Fast-Path & short-utterance cache keys.
  static String normalizeForLookup(String input) {
    return input
        .replaceAll('\u3000', ' ')
        .replaceAll('！', '!')
        .replaceAll('？', '?')
        .replaceAll('…', '...')
        .replaceAll('・・・', '...')
        .replaceAll('‥', '..')
        .replaceAll('〜', '~')
        .replaceAll('～', '~')
        .replaceAll(RegExp(r'\s+'), '')
        .trim();
  }

  /// Converts Katakana (U+30A1..U+30F6) to Hiragana (U+3041..U+3096).
  static String katakanaToHiragana(String input) {
    final sb = StringBuffer();
    for (final code in input.codeUnits) {
      if (code >= 0x30A1 && code <= 0x30F6) {
        sb.writeCharCode(code - 0x60);
      } else {
        sb.writeCharCode(code);
      }
    }
    return sb.toString();
  }

  /// Collapses prolonged sound marks & repeated small kana / vowels for fuzzy stem matching.
  static String collapseElongation(String input) {
    var s = input
        .replaceAll(RegExp(r'ー{2,}'), 'ー')
        .replaceAll(RegExp(r'っ{2,}'), 'っ')
        .replaceAll(RegExp(r'ッ{2,}'), 'ッ')
        .replaceAll(RegExp(r'ぁ{2,}'), 'ぁ')
        .replaceAll(RegExp(r'ぃ{2,}'), 'ぃ')
        .replaceAll(RegExp(r'ぅ{2,}'), 'ぅ')
        .replaceAll(RegExp(r'ぇ{2,}'), 'ぇ')
        .replaceAll(RegExp(r'ぉ{2,}'), 'ぉ')
        .replaceAll(RegExp(r'あ{3,}'), 'ああ')
        .replaceAll(RegExp(r'え{3,}'), 'ええ')
        .replaceAll(RegExp(r'お{3,}'), 'おお')
        .replaceAll(RegExp(r'う{3,}'), 'うう');
    return s;
  }

  static bool isBlacklisted(String text) {
    final compact = normalizeForLookup(text);
    final stripped = _stripOuterPunct(compact).core;
    if (stripped.isEmpty) return false;
    final hira = katakanaToHiragana(stripped);
    final bl = _effectiveBlacklist();
    return bl.contains(stripped) || bl.contains(hira);
  }

  static Set<String> _effectiveBlacklist() {
    if (_otaDict != null) return _otaDict!.blacklist;
    if (_bundledDict != null) return _bundledDict!.blacklist;
    return _builtinBlacklist;
  }

  static int _maxCoreChars() {
    return _otaDict?.maxCoreChars ?? _bundledDict?.maxCoreChars ?? 8;
  }

  static ({String prefix, String core, String suffix}) _stripOuterPunct(String compact) {
    var s = compact;
    var prefix = '';
    var suffix = '';

    final lead = _leadingPunctRegex.firstMatch(s);
    if (lead != null) {
      prefix = lead.group(0)!;
      s = s.substring(prefix.length);
    }
    final trail = _trailingPunctRegex.firstMatch(s);
    if (trail != null) {
      suffix = trail.group(0)!;
      s = s.substring(0, trail.start);
    }
    return (prefix: prefix, core: s, suffix: suffix);
  }

  static String _cleanPunct(String punct) {
    return punct
        .replaceAll('。', '')
        .replaceAll(RegExp(r'\.{4,}'), '...');
  }

  static String? _lookupExact(String key) {
    final ota = _otaDict?.exact[key];
    if (ota != null) return ota;
    final bundled = _bundledDict?.exact[key];
    if (bundled != null) return bundled;
    return _builtinExact[key];
  }

  static String? _lookupStem(String key) {
    final ota = _otaDict?.stem[key];
    if (ota != null) return ota;
    final bundled = _bundledDict?.stem[key];
    if (bundled != null) return bundled;
    return _builtinStem[key];
  }

  static String? _lookupCore(String core, {required bool allowFuzzyStem}) {
    if (core.isEmpty) return null;
    final hira = katakanaToHiragana(core);
    final bl = _effectiveBlacklist();
    if (bl.contains(core) || bl.contains(hira)) {
      return null;
    }

    // 1. Exact match (allows up to 10 chars, e.g. ありがとうございます)
    if (core.length <= 10) {
      final exactHit = _lookupExact(core) ?? _lookupExact(hira);
      if (exactHit != null) return exactHit;
    }

    // 2. Stem match (strict length & kanji guardrails)
    if (core.length > _maxCoreChars()) return null;
    final kanjiCount = _kanjiRegex.allMatches(core).length;
    if (kanjiCount >= 2) return null;

    final directStem = _lookupStem(core) ?? _lookupStem(hira);
    if (directStem != null) return directStem;

    if (!allowFuzzyStem) return null;

    // 3. Elongation / repeated vowel / trailing prolonged mark collapse
    final collapsed = collapseElongation(core);
    final collapsedHira = katakanaToHiragana(collapsed);
    if (bl.contains(collapsed) || bl.contains(collapsedHira)) {
      return null;
    }
    final collapsedHit = _lookupStem(collapsed) ?? _lookupStem(collapsedHira);
    if (collapsedHit != null) return collapsedHit;

    // Also try single-vowel reduction (e.g. うわあああ -> うわあ, えええっ -> えっ)
    final singleVowel = collapsed
        .replaceAll(RegExp(r'あ{2,}'), 'あ')
        .replaceAll(RegExp(r'い{2,}'), 'い')
        .replaceAll(RegExp(r'う{2,}'), 'う')
        .replaceAll(RegExp(r'え{2,}'), 'え')
        .replaceAll(RegExp(r'お{2,}'), 'お');
    if (singleVowel != collapsed) {
      final svHira = katakanaToHiragana(singleVowel);
      if (!bl.contains(singleVowel) && !bl.contains(svHira)) {
        final svHit = _lookupStem(singleVowel) ?? _lookupStem(svHira);
        if (svHit != null) return svHit;
      }
    }

    // Try stripping single trailing 'ー' (e.g. ドカーンー -> ドカーン, あーっ -> あっ)
    if (collapsed.contains('ー')) {
      final noBar = collapsed.replaceAll('ー', '');
      final noBarHira = katakanaToHiragana(noBar);
      if (noBar.isNotEmpty && !bl.contains(noBar) && !bl.contains(noBarHira)) {
        final hit = _lookupStem(noBar) ?? _lookupStem(noBarHira);
        if (hit != null) return hit;
      }
    }

    return null;
  }

  /// Main Layer 0 + Layer 1 lookup entry point.
  /// Returns translated Korean text in 0ms, or `null` to route to cache/LLM.
  static String? lookup(String text) {
    final compact = normalizeForLookup(text);
    if (compact.isEmpty || compact.length > 18) return null;

    // Pure punctuation / symbols (e.g. "...", "!?", "♡")
    if (_purePunctRegex.hasMatch(compact)) {
      return compact.replaceAll(RegExp(r'\.{4,}'), '...');
    }

    final parts = _stripOuterPunct(compact);
    if (parts.core.isEmpty) {
      return _cleanPunct(compact);
    }

    // Standard single-core lookup
    final coreHit = _lookupCore(parts.core, allowFuzzyStem: true);
    if (coreHit != null) {
      final cleanPrefix = _cleanPunct(parts.prefix);
      final cleanSuffix = _cleanPunct(parts.suffix);
      return '$cleanPrefix$coreHit$cleanSuffix';
    }

    // Safe compound repetition / stutter pattern (e.g. "はぁ…はぁ…", "あっ…あっ…", "え、えっ…")
    final stutterMatch = _stutterSepRegex.firstMatch(parts.core);
    if (stutterMatch != null) {
      final left = stutterMatch.group(1)!.trim();
      final sep = stutterMatch.group(2)!;
      final right = stutterMatch.group(3)!.trim();
      if (left.isNotEmpty && right.isNotEmpty) {
        final rightHit = _lookupCore(right, allowFuzzyStem: true);
        if (rightHit != null) {
          // Case A: Exact repetition ("はぁ...はぁ", "あっ...あっ")
          final leftHit = _lookupCore(left, allowFuzzyStem: false);
          if (leftHit != null) {
            final koSep = (sep == '、' || sep == ',') ? ', ' : '... ';
            return '${_cleanPunct(parts.prefix)}$leftHit$koSep$rightHit${_cleanPunct(parts.suffix)}';
          }
          // Case B: 1-char kana stutter prefix ("え、えっ" -> "에, 엣", "あ、あっ" -> "아, 앗")
          if (left.length == 1 && right.startsWith(left)) {
            if (rightHit.isNotEmpty) {
              final code = rightHit.codeUnitAt(0);
              final firstKoChar = (code >= 0xAC00 && code <= 0xD7A3)
                  ? String.fromCharCode(((code - 0xAC00) ~/ 28) * 28 + 0xAC00)
                  : rightHit[0];
              final koSep = (sep == '、' || sep == ',') ? ', ' : '... ';
              return '${_cleanPunct(parts.prefix)}$firstKoChar$koSep$rightHit${_cleanPunct(parts.suffix)}';
            }
          }
        }
      }
    }

    return null;
  }
}
