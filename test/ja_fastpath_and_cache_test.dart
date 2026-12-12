import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:translation_lab_v2/engines/fastpath_dict_updater.dart';
import 'package:translation_lab_v2/engines/ja_short_cache.dart';
import 'package:translation_lab_v2/engines/llama_jako_engine.dart';
import 'package:translation_lab_v2/engines/pipeline_service.dart';

void main() {
  setUp(() {
    JaDictFastPath.resetForTest();
  });

  group('JaDictFastPath (Layer 0 + Layer 1)', () {
    test('parses bundled assets/dict/ja_fastpath_v1.json cleanly', () {
      final file = File('assets/dict/ja_fastpath_v1.json');
      expect(file.existsSync(), isTrue);
      final raw = file.readAsStringSync();
      expect(JaDictFastPath.applyBundledJson(raw), isTrue);
      expect(JaDictFastPath.activeVersion, '2026.12.12-v1');
      expect(JaDictFastPath.activeEntryCount, greaterThan(1000));

      expect(JaDictFastPath.lookup('えっ…'), '엣...');
      expect(JaDictFastPath.lookup('…えっ!?'), '...엣!?');
      expect(JaDictFastPath.lookup('ウワッ!'), '우와!');
      expect(JaDictFastPath.lookup('うわあああ!'), '우와아!');
      expect(JaDictFastPath.lookup('はぁ…はぁ…'), '하아... 하아...');
      expect(JaDictFastPath.lookup('え、えっ…'), '에, 엣...');
      expect(JaDictFastPath.lookup('ドキドキ'), '두근두근');
      expect(JaDictFastPath.lookup('いただきます'), '잘 먹겠습니다');
      expect(JaDictFastPath.lookup('せーの!'), '하나 둘!');
    });

    test('strictly blocks ambiguous blacklisted terms even with punctuation', () {
      final raw = File('assets/dict/ja_fastpath_v1.json').readAsStringSync();
      JaDictFastPath.applyBundledJson(raw);

      for (final blocked in [
        'いや',
        'いや…',
        'いや!',
        'もう',
        'ちょっと',
        'だめ',
        'ダメ!',
        'やめて…',
        'いいよ',
        'そう',
        'え',
        'あ',
      ]) {
        expect(
          JaDictFastPath.lookup(blocked),
          isNull,
          reason: 'Blacklisted ambiguous phrase "$blocked" must route to LLM',
        );
      }
    });

    test('passes pure punctuation and rejects long/complex sentences', () {
      expect(JaDictFastPath.lookup('！？'), '!?');
      expect(JaDictFastPath.lookup('……'), '...');
      expect(
        JaDictFastPath.lookup('実際はこんなことありえませんよね?'),
        isNull,
      );
      expect(
        JaDictFastPath.lookup('中央政府の者が手を出す'),
        isNull,
      );
    });
  });

  group('JaShortUtteranceCache (Layer 2)', () {
    test('caches short utterances, skips blacklisted/long lines, and persists', () async {
      final tmpDir = await Directory.systemTemp.createTemp('ja_short_cache_test_');
      addTearDown(() async {
        if (await tmpDir.exists()) await tmpDir.delete(recursive: true);
      });
      final backing = File('${tmpDir.path}${Platform.pathSeparator}cache.json');

      final cache = JaShortUtteranceCache.forTest(
        maxEntries: 2,
        backingFile: backing,
      );
      await cache.ensureLoaded();

      cache.put('ほんと？', '정말?');
      cache.put('いや…', '아니...'); // blacklisted -> ignored
      cache.put('これは長すぎる日本語のセリフです', '너무 긴 대사'); // > 10 chars -> ignored
      expect(cache.size, 1);
      expect(cache.lookup('ほんと？'), '정말?');
      expect(cache.lookup('いや…'), isNull);

      // LRU eviction check (maxEntries == 2)
      cache.put('なにこれ', '이게 뭐야');
      cache.put('すごいね', '대단하네');
      expect(cache.size, 2);
      expect(cache.lookup('ほんと？'), isNull); // evicted oldest
      expect(cache.lookup('すごいね'), '대단하네');

      await cache.persistIfDirty();
      expect(await backing.exists(), isTrue);

      // Reload from disk in a fresh instance
      final reloaded = JaShortUtteranceCache.forTest(
        maxEntries: 10,
        backingFile: backing,
      );
      await reloaded.ensureLoaded();
      expect(reloaded.lookup('すごいね'), '대단하네');
    });
  });

  group('FastPathDictUpdater (OTA)', () {
    test('downloads valid OTA JSON, overrides bundled dict, and rejects invalid schema', () async {
      final tmpDir = await Directory.systemTemp.createTemp('ja_ota_test_');
      addTearDown(() async {
        if (await tmpDir.exists()) await tmpDir.delete(recursive: true);
      });

      final otaPayload = jsonEncode({
        'schema_version': 1,
        'dict_version': '2026.12.20-v2',
        'max_core_chars': 8,
        'exact': {'テスト단어': '테스트성공'},
        'stem': {'えっ': '에엣(OTA)'},
        'blacklist': ['いや'],
      });

      final mockClient = MockClient((req) async {
        if (req.url.path.endsWith('bad.json')) {
          return http.Response('{"schema_version": 99}', 200);
        }
        return http.Response.bytes(utf8.encode(otaPayload), 200);
      });

      final badRes = await FastPathDictUpdater.checkAndUpdate(
        remoteUrl: 'https://example.com/bad.json',
        client: mockClient,
        overrideDir: tmpDir,
      );
      expect(badRes.updated, isFalse);
      expect(badRes.reason, 'invalid_schema');

      final okRes = await FastPathDictUpdater.checkAndUpdate(
        remoteUrl: 'https://example.com/ja_fastpath_v2.json',
        client: mockClient,
        overrideDir: tmpDir,
      );
      expect(okRes.updated, isTrue);
      expect(okRes.activeVersion, '2026.12.20-v2');
      expect(JaDictFastPath.lookup('えっ!'), '에엣(OTA)!');

      // Second call with same version is a no-op
      final dupRes = await FastPathDictUpdater.checkAndUpdate(
        remoteUrl: 'https://example.com/ja_fastpath_v2.json',
        client: mockClient,
        overrideDir: tmpDir,
      );
      expect(dupRes.updated, isFalse);
      expect(dupRes.reason, 'up_to_date');
    });
  });

  group('JaTranslationRouter Layer 1 + Layer 2 integration', () {
    test('bypasses LLM for Fast-Path and repeated short utterances', () async {
      final raw = File('assets/dict/ja_fastpath_v1.json').readAsStringSync();
      JaDictFastPath.applyBundledJson(raw);

      final shortCache = JaShortUtteranceCache.forTest();
      final llmCalls = <List<String>>[];

      final router = JaTranslationRouter(
        rustBatchPreprocess: (texts) => [
          for (final t in texts)
            RustDictPreprocessItem(
              normalizedSource: t,
              translatedText: t,
              isResolvedByDictionary: false,
            ),
        ],
        polishKorean: (ko, _) => ko,
        isLlamaInstalled: () async => true,
        llamaTranslate: (texts, _) async {
          llmCalls.add(List<String>.from(texts));
          return LlamaTranslationResponse(
            translations: [for (final t in texts) 'LLM:$t'],
            tier: LlamaTier.tier1,
            modelId: 'hymt-1.6b',
            activeBackend: 'htp',
            offloadedLayers: 32,
            elapsedMs: 10,
            recoveredIndices: const [],
          );
        },
        warmUpMt5: () async {},
        isMt5Installed: () async => false,
        mt5Translate: (_) async => null,
        isFumetoInstalled: () async => false,
        fumetoTranslatePage: (_) async => null,
        isKet5Installed: () async => false,
        ket5Translate: (_) async => null,
        isFirefoxEnKoInstalled: () async => false,
        firefoxEnKoTranslate: (_) async => null,
        onnxNllbTranslate: (_, {required srcLang}) async => null,
        shortCache: shortCache,
      );

      // Page 1: 1 Fast-Path ('えっ…'), 1 short non-dict ('希遊ちゃん'), 1 blacklisted ('いや…')
      final out1 = await router.translateJaBatch(['えっ…', '希遊ちゃん', 'いや…']);
      expect(out1.fastPathHitCount, 1);
      expect(out1.shortCacheHitCount, 0);
      expect(out1.translations[0], '엣...');
      expect(out1.engines[0], 'Rust Dict Fast-Path (0ms)');
      expect(llmCalls.single, ['希遊ちゃん', 'いや…']);

      // Page 2: '希遊ちゃん' should now hit Short Cache (0ms); 'いや…' must still go to LLM!
      final out2 = await router.translateJaBatch(['希遊ちゃん', 'いや…']);
      expect(out2.shortCacheHitCount, 1);
      expect(out2.translations[0], 'LLM:希遊ちゃん');
      expect(out2.engines[0], 'Short Cache (0ms)');
      expect(llmCalls.last, ['いや…']);
    });
  });
}
