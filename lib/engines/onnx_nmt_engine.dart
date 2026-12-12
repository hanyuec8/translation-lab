import 'dart:convert';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:flutter_onnxruntime/flutter_onnxruntime.dart';
import 'package:http/http.dart' as http;
import 'package:path_provider/path_provider.dart';

import '../src/rust/api/ml_ops.dart' as rust_ml;
import '../src/rust/api/ort_advanced.dart' as rust_adv;

class NllbTokenizer {
  final Map<String, int> tokenToId;
  final Map<int, String> idToToken;
  final Map<String, int> mergeRanks;
  final int eosTokenId;
  final int unkTokenId;
  final int maxPieceLen;

  const NllbTokenizer({
    required this.tokenToId,
    required this.idToToken,
    required this.mergeRanks,
    required this.eosTokenId,
    required this.unkTokenId,
    required this.maxPieceLen,
  });

  factory NllbTokenizer.fromJsonString(String jsonStr) {
    final data = jsonDecode(jsonStr) as Map<String, dynamic>;
    final model = data['model'] as Map<String, dynamic>;
    final vocabRaw = model['vocab'];

    final tokenToId = <String, int>{};
    final idToToken = <int, String>{};
    var maxLen = 1;

    if (vocabRaw is Map<String, dynamic>) {
      vocabRaw.forEach((piece, rawId) {
        final id = (rawId as num).toInt();
        tokenToId[piece] = id;
        idToToken[id] = piece;
        if (piece.length > maxLen) maxLen = piece.length;
      });
    } else if (vocabRaw is List<dynamic>) {
      for (var i = 0; i < vocabRaw.length; i++) {
        final piece = (vocabRaw[i] as List<dynamic>)[0].toString();
        tokenToId[piece] = i;
        idToToken[i] = piece;
        if (piece.length > maxLen) maxLen = piece.length;
      }
    }

    final mergeRanks = <String, int>{};
    final mergesRaw = model['merges'] as List<dynamic>? ?? const [];
    for (var i = 0; i < mergesRaw.length; i++) {
      final entry = mergesRaw[i];
      if (entry is String) {
        mergeRanks[entry] = i;
      } else if (entry is List && entry.length >= 2) {
        mergeRanks['${entry[0]} ${entry[1]}'] = i;
      }
    }

    for (final item in (data['added_tokens'] as List<dynamic>? ?? const [])) {
      final m = item as Map<String, dynamic>;
      final content = m['content']?.toString() ?? '';
      final id = (m['id'] as num?)?.toInt();
      if (content.isNotEmpty && id != null) {
        tokenToId[content] = id;
        idToToken[id] = content;
      }
    }

    return NllbTokenizer(
      tokenToId: tokenToId,
      idToToken: idToToken,
      mergeRanks: mergeRanks,
      eosTokenId: tokenToId['</s>'] ?? 2,
      unkTokenId: tokenToId['<unk>'] ?? 3,
      maxPieceLen: maxLen.clamp(1, 32),
    );
  }

  static String nllbLangCode(String lang) {
    switch (lang) {
      case 'ja':
        return 'jpn_Jpan';
      case 'en':
        return 'eng_Latn';
      case 'zh':
        return 'zho_Hans';
      default:
        return 'kor_Hang';
    }
  }

  List<String> _bpeWord(String word) {
    if (word.isEmpty) return const [];
    if (tokenToId.containsKey(word)) return [word];

    final symbols = <String>[];
    for (final rune in word.runes) {
      symbols.add(String.fromCharCode(rune));
    }
    if (symbols.length <= 1 || mergeRanks.isEmpty) return symbols;

    while (symbols.length > 1) {
      var bestRank = 0x7fffffff;
      var bestIdx = -1;
      for (var i = 0; i < symbols.length - 1; i++) {
        final rank = mergeRanks['${symbols[i]} ${symbols[i + 1]}'];
        if (rank != null && rank < bestRank) {
          bestRank = rank;
          bestIdx = i;
        }
      }
      if (bestIdx < 0) break;
      final merged = '${symbols[bestIdx]}${symbols[bestIdx + 1]}';
      symbols[bestIdx] = merged;
      symbols.removeAt(bestIdx + 1);
    }
    return symbols;
  }

  List<int> encode(String text, {required String srcLang}) {
    final langId = tokenToId[nllbLangCode(srcLang)] ?? 256079;
    final trimmed = text.trim();
    if (trimmed.isEmpty) return [langId, eosTokenId];

    final ids = <int>[langId];
    if (mergeRanks.isNotEmpty) {
      final words = trimmed.split(RegExp(r'\s+'));
      for (final w in words) {
        if (w.isEmpty) continue;
        final pieces = _bpeWord('\u2581$w');
        for (final p in pieces) {
          ids.add(tokenToId[p] ?? unkTokenId);
        }
      }
    } else {
      final norm = '\u2581${trimmed.replaceAll(RegExp(r'\s+'), '\u2581')}';
      var idx = 0;
      while (idx < norm.length) {
        var matched = false;
        final endLimit = (idx + maxPieceLen).clamp(idx + 1, norm.length);
        for (var end = endLimit; end > idx; end--) {
          final id = tokenToId[norm.substring(idx, end)];
          if (id != null) {
            ids.add(id);
            idx = end;
            matched = true;
            break;
          }
        }
        if (!matched) {
          ids.add(unkTokenId);
          idx++;
        }
      }
    }
    ids.add(eosTokenId);
    return ids;
  }

  String decode(List<int> ids) {
    final sb = StringBuffer();
    for (final id in ids) {
      final tok = idToToken[id];
      if (tok == null) continue;
      if (tok == '<s>' ||
          tok == '</s>' ||
          tok == '<pad>' ||
          tok == '<unk>' ||
          (tok.contains('_') && tok.length == 8)) {
        continue;
      }
      sb.write(tok);
    }
    return sb.toString().replaceAll('\u2581', ' ').trim();
  }
}

/// 100% 온디바이스 ONNX NMT (`Xenova/nllb-200-distilled-600M` INT8 + KV-cache merged decoder)
class OnnxNmtEngine {
  static final OnnxNmtEngine instance = OnnxNmtEngine._internal();
  OnnxNmtEngine._internal();

  static const String _encoderUrl =
      'https://huggingface.co/Xenova/nllb-200-distilled-600M/resolve/main/onnx/encoder_model_quantized.onnx';
  static const String _decoderMergedUrl =
      'https://huggingface.co/Xenova/nllb-200-distilled-600M/resolve/main/onnx/decoder_model_merged_quantized.onnx';
  static const String _tokenizerUrl =
      'https://huggingface.co/Xenova/nllb-200-distilled-600M/resolve/main/tokenizer.json';

  final OnnxRuntime _ort = OnnxRuntime();
  OrtSession? _encoderSession;
  OrtSession? _decoderSession;
  NllbTokenizer? _tokenizer;
  bool _usesKvCache = false;

  Future<Directory> _modelsDir() async {
    final base = await getApplicationSupportDirectory();
    final dir = Directory('${base.path}/onnx_nmt_v2');
    if (!await dir.exists()) await dir.create(recursive: true);
    return dir;
  }

  Future<bool> isInstalled() async {
    try {
      final dir = await _modelsDir();
      final enc = File('${dir.path}/encoder_model_quantized.onnx');
      final decMerged = File('${dir.path}/decoder_model_merged_quantized.onnx');
      final decLegacy = File('${dir.path}/decoder_model_quantized.onnx');
      final tok = File('${dir.path}/tokenizer.json');
      final hasDec = (await decMerged.exists() && await decMerged.length() > 1024) ||
          (await decLegacy.exists() && await decLegacy.length() > 1024);
      return await enc.exists() &&
          hasDec &&
          await tok.exists() &&
          await enc.length() > 1024;
    } catch (_) {
      return false;
    }
  }

  Future<bool> hasKvCacheDecoder() async {
    try {
      final dir = await _modelsDir();
      final decMerged = File('${dir.path}/decoder_model_merged_quantized.onnx');
      return await decMerged.exists() && await decMerged.length() > 1024;
    } catch (_) {
      return false;
    }
  }

  Future<void> downloadModel({
    void Function(int progress, String stage)? onProgress,
  }) async {
    final dir = await _modelsDir();
    await _downloadFile(
      _tokenizerUrl,
      File('${dir.path}/tokenizer.json'),
      (p) => onProgress?.call(p, 'NLLB 토크나이저'),
    );
    await _downloadFile(
      _encoderUrl,
      File('${dir.path}/encoder_model_quantized.onnx'),
      (p) => onProgress?.call(p, 'NLLB 인코더(415MB)'),
    );
    await _downloadFile(
      _decoderMergedUrl,
      File('${dir.path}/decoder_model_merged_quantized.onnx'),
      (p) => onProgress?.call(p, 'NLLB KV-Cache 디코더(476MB)'),
    );
    // 구버전 비캐시 디코더가 남아 있으면 공간 확보를 위해 정리
    final legacy = File('${dir.path}/decoder_model_quantized.onnx');
    if (await legacy.exists()) await legacy.delete();
  }

  Future<void> deleteModel() async {
    rust_adv.unloadAdvancedOrtModelsSync();
    await _encoderSession?.close();
    await _decoderSession?.close();
    _encoderSession = null;
    _decoderSession = null;
    _tokenizer = null;
    _usesKvCache = false;
    final dir = await _modelsDir();
    if (await dir.exists()) await dir.delete(recursive: true);
  }

  Future<void> _downloadFile(
    String url,
    File target,
    void Function(int progress) onProgress,
  ) async {
    final client = http.Client();
    final tmp = File('${target.path}.part');
    try {
      final streamed = await client.send(http.Request('GET', Uri.parse(url)));
      if (streamed.statusCode != 200) {
        throw HttpException('다운로드 실패 (${streamed.statusCode})');
      }
      final total = streamed.contentLength ?? 0;
      var received = 0;
      final sink = tmp.openWrite();
      await for (final chunk in streamed.stream) {
        sink.add(chunk);
        received += chunk.length;
        if (total > 0) {
          onProgress(((received * 100) / total).round().clamp(0, 100));
        }
      }
      await sink.flush();
      await sink.close();
      if (await target.exists()) await target.delete();
      await tmp.rename(target.path);
    } finally {
      client.close();
      if (await tmp.exists()) await tmp.delete();
    }
  }

  Future<bool> ensureLoaded() async {
    if (_encoderSession != null &&
        _decoderSession != null &&
        _tokenizer != null) {
      return true;
    }
    if (!await isInstalled()) return false;
    try {
      final dir = await _modelsDir();
      _tokenizer = NllbTokenizer.fromJsonString(
        await File('${dir.path}/tokenizer.json').readAsString(),
      );
      _encoderSession = await _ort.createSession(
        '${dir.path}/encoder_model_quantized.onnx',
        options: OrtSessionOptions(
          providers: [OrtProvider.CPU],
          intraOpNumThreads: 4,
        ),
      );
      final decMerged = File('${dir.path}/decoder_model_merged_quantized.onnx');
      final decPath = await decMerged.exists()
          ? decMerged.path
          : '${dir.path}/decoder_model_quantized.onnx';
      _decoderSession = await _ort.createSession(
        decPath,
        options: OrtSessionOptions(
          providers: [OrtProvider.CPU],
          intraOpNumThreads: 4,
        ),
      );
      _usesKvCache = _decoderSession!.inputNames.contains('use_cache_branch');
      return true;
    } catch (e) {
      debugPrint('[OnnxNmtEngine] load error: $e');
      return false;
    }
  }

  Future<List<String>?> translateBatch(
    List<String> lines, {
    required String srcLang,
  }) async {
    if (lines.isEmpty) return const [];
    if (!await isInstalled()) return null;
    // 1순위: 100% Rust 네이티브 NLLB-200 KV-Cache 배치 번역 (MethodChannel 0)
    try {
      final dir = await _modelsDir();
      return await rust_adv.runNllbNmtBatch(
        modelDir: dir.path,
        texts: lines,
        srcLang: srcLang,
        maxNewTokens: 40,
      );
    } catch (e) {
      debugPrint('[OnnxNmtEngine] Rust ORT fallback: $e');
    }
    if (!await ensureLoaded()) return null;
    final out = <String>[];
    for (final line in lines) {
      final res = await _translateSingle(line, srcLang: srcLang);
      if (res == null) return null;
      out.add(res);
    }
    return out;
  }

  int _selectNextToken(
    List<num> flatLogits,
    int offset,
    int vocabSize,
    List<int> generated, {
    required int eosTokenId,
    double repetitionPenalty = 1.25,
  }) {
    final f32 = Float32List(flatLogits.length);
    for (var i = 0; i < flatLogits.length; i++) {
      f32[i] = flatLogits[i].toDouble();
    }
    return rust_ml.selectNextTokenSync(
      logits: f32,
      offset: offset,
      vocabSize: vocabSize,
      generated: Int32List.fromList(generated),
      eosId: eosTokenId,
      startSkip: 2,
      repetitionPenalty: repetitionPenalty,
    );
  }

  Future<String?> _translateSingle(
    String text, {
    required String srcLang,
    int maxNewTokens = 48,
  }) async {
    final tok = _tokenizer!;
    final enc = _encoderSession!;
    final dec = _decoderSession!;

    final inputIds = tok.encode(text, srcLang: srcLang);
    final seqLen = inputIds.length;
    final attnMask = List<int>.filled(seqLen, 1);

    final encInputIds = await OrtValue.fromList(Int64List.fromList(inputIds), [1, seqLen]);
    final encAttnMask = await OrtValue.fromList(Int64List.fromList(attnMask), [1, seqLen]);
    Map<String, OrtValue>? encOutputs;

    try {
      encOutputs = await enc.run({
        'input_ids': encInputIds,
        'attention_mask': encAttnMask,
      });
      final hidden = encOutputs['last_hidden_state'] ?? encOutputs.values.first;
      final korLangId = tok.tokenToId['kor_Hang'] ?? 256098;
      final generated = <int>[tok.eosTokenId, korLangId];

      if (_usesKvCache) {
        await _decodeWithKvCache(
          dec: dec,
          hidden: hidden,
          encAttnMask: encAttnMask,
          generated: generated,
          eosTokenId: tok.eosTokenId,
          maxNewTokens: maxNewTokens,
        );
      } else {
        await _decodeLegacy(
          dec: dec,
          hidden: hidden,
          encAttnMask: encAttnMask,
          generated: generated,
          eosTokenId: tok.eosTokenId,
          maxNewTokens: maxNewTokens,
        );
      }

      return tok.decode(generated);
    } catch (e) {
      debugPrint('[OnnxNmtEngine] translate error: $e');
      return null;
    } finally {
      await encInputIds.dispose();
      await encAttnMask.dispose();
      if (encOutputs != null) {
        for (final v in encOutputs.values) {
          await v.dispose();
        }
      }
    }
  }

  /// KV-cache 기반 O(T) 증분 디코딩 (매 스텝 [1, 1, 256206]만 반환 -> JNI 복사량 ~60배 절감)
  Future<void> _decodeWithKvCache({
    required OrtSession dec,
    required OrtValue hidden,
    required OrtValue encAttnMask,
    required List<int> generated,
    required int eosTokenId,
    required int maxNewTokens,
  }) async {
    final pastNames = dec.inputNames
        .where((n) => n.startsWith('past_key_values.'))
        .toList();
    final decPastCache = <String, OrtValue>{};
    final encPastCache = <String, OrtValue>{};
    OrtValue? emptyKv;

    try {
      emptyKv = await OrtValue.fromList(Float32List(0), [1, 16, 0, 64]);

      for (var step = 0; step < maxNewTokens; step++) {
        final isFirst = step == 0;
        final stepIds = isFirst ? generated : <int>[generated.last];
        final decInputIds = await OrtValue.fromList(
          Int64List.fromList(stepIds),
          [1, stepIds.length],
        );
        final useCacheVal = await OrtValue.fromList(<bool>[!isFirst], [1]);

        final feeds = <String, OrtValue>{
          'input_ids': decInputIds,
          'encoder_attention_mask': encAttnMask,
          'encoder_hidden_states': hidden,
          'use_cache_branch': useCacheVal,
        };
        for (final name in pastNames) {
          if (isFirst) {
            feeds[name] = emptyKv;
          } else if (name.contains('.encoder.')) {
            feeds[name] = encPastCache[name] ?? emptyKv;
          } else {
            feeds[name] = decPastCache[name] ?? emptyKv;
          }
        }

        Map<String, OrtValue>? decOutputs;
        try {
          decOutputs = await dec.run(feeds);
          final logitsVal = decOutputs['logits'] ?? decOutputs.values.first;
          final vocabSize = logitsVal.shape.last;
          final flat = (await logitsVal.asFlattenedList()).cast<num>();
          final offset = (stepIds.length - 1) * vocabSize;

          final bestId = _selectNextToken(
            flat,
            offset,
            vocabSize,
            generated,
            eosTokenId: eosTokenId,
          );
          generated.add(bestId);

          // 다음 스텝을 위한 present -> past_key_values 교체
          await logitsVal.dispose();
          final nextDecCache = <String, OrtValue>{};
          for (final entry in decOutputs.entries) {
            if (entry.key == 'logits') continue;
            if (!entry.key.startsWith('present.')) {
              await entry.value.dispose();
              continue;
            }
            final pastKey = entry.key.replaceFirst('present.', 'past_key_values.');
            if (pastKey.contains('.encoder.')) {
              if (isFirst) {
                encPastCache[pastKey] = entry.value;
              } else {
                await entry.value.dispose();
              }
            } else {
              nextDecCache[pastKey] = entry.value;
            }
          }
          for (final old in decPastCache.values) {
            await old.dispose();
          }
          decPastCache
            ..clear()
            ..addAll(nextDecCache);

          if (bestId == eosTokenId) break;
        } finally {
          await decInputIds.dispose();
          await useCacheVal.dispose();
        }
      }
    } finally {
      await emptyKv?.dispose();
      for (final v in decPastCache.values) {
        await v.dispose();
      }
      for (final v in encPastCache.values) {
        await v.dispose();
      }
    }
  }

  /// 구버전 비캐시 디코더 호환 폴백 (반복 억제 포함)
  Future<void> _decodeLegacy({
    required OrtSession dec,
    required OrtValue hidden,
    required OrtValue encAttnMask,
    required List<int> generated,
    required int eosTokenId,
    required int maxNewTokens,
  }) async {
    for (var step = 0; step < maxNewTokens; step++) {
      final decInputIds = await OrtValue.fromList(
        Int64List.fromList(generated),
        [1, generated.length],
      );
      Map<String, OrtValue>? decOutputs;
      try {
        decOutputs = await dec.run({
          'input_ids': decInputIds,
          'encoder_attention_mask': encAttnMask,
          'encoder_hidden_states': hidden,
        });
        final logitsVal = decOutputs['logits'] ?? decOutputs.values.first;
        final vocabSize = logitsVal.shape.last;
        final flat = (await logitsVal.asFlattenedList()).cast<num>();
        final offset = (generated.length - 1) * vocabSize;

        final bestId = _selectNextToken(
          flat,
          offset,
          vocabSize,
          generated,
          eosTokenId: eosTokenId,
        );
        generated.add(bestId);
        if (bestId == eosTokenId) break;
      } finally {
        await decInputIds.dispose();
        if (decOutputs != null) {
          for (final v in decOutputs.values) {
            await v.dispose();
          }
        }
      }
    }
  }
}
