import 'dart:convert';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:flutter_onnxruntime/flutter_onnxruntime.dart';
import 'package:http/http.dart' as http;
import 'package:path_provider/path_provider.dart';

import '../src/rust/api/ml_ops.dart' as rust_ml;
import '../src/rust/api/ort_runner.dart' as rust_ort;

/// 공통 다운로드 유틸리티
Future<void> _downloadModelFile(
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

Future<OrtSession> _createOptimizedSession(OnnxRuntime ort, String path) async {
  return await ort.createSession(
    path,
    options: OrtSessionOptions(
      providers: [OrtProvider.CPU],
      intraOpNumThreads: 4,
    ),
  );
}

int _selectTokenWithRepetitionGuard(
  List<num> flatLogits,
  int offset,
  int vocabSize,
  List<int> generated, {
  required int eosTokenId,
  int startSkip = 1,
  double repetitionPenalty = 1.2,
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
    startSkip: startSkip,
    repetitionPenalty: repetitionPenalty,
  );
}

/// ─────────────────────────────────────────────────────────────────────────────
/// 1) 일본어 → 한국어 전용 경량 고속 번역기 (`sappho192/ffxiv-ja-ko-translator` INT8)
///    - Encoder: Tohoku Japanese BERT WordPiece (`src_tokenizer/vocab.txt`)
///    - Decoder: KoGPT2 12L/12H/64d, 어휘 51,200개 (NLLB 대비 1/5, KV-Cache INT8)
/// ─────────────────────────────────────────────────────────────────────────────
class JaKoFastNmtEngine {
  static final JaKoFastNmtEngine instance = JaKoFastNmtEngine._internal();
  JaKoFastNmtEngine._internal();

  static const String _base =
      'https://huggingface.co/sappho192/aihub-ja-ko-translator/resolve/main';
  static const String _encUrl = '$_base/onnxq/encoder_model.onnx';
  static const String _decUrl = '$_base/onnxq/decoder_model_merged.onnx';
  static const String _srcVocabUrl = '$_base/src_tokenizer/vocab.txt';
  static const String _trgTokUrl = '$_base/trg_tokenizer/tokenizer.json';

  final OnnxRuntime _ort = OnnxRuntime();
  OrtSession? _enc;
  OrtSession? _dec;
  Map<String, int>? _srcVocab;
  Map<int, String>? _trgIdToTok;
  int _clsId = 2;
  int _sepId = 3;
  int _unkId = 1;

  Future<Directory> _modelsDir() async {
    final base = await getApplicationSupportDirectory();
    final dir = Directory('${base.path}/ja_ko_aihub_v2');
    if (!await dir.exists()) await dir.create(recursive: true);
    return dir;
  }

  Future<bool> isInstalled() async {
    try {
      final dir = await _modelsDir();
      final enc = File('${dir.path}/encoder_model.onnx');
      final dec = File('${dir.path}/decoder_model_merged.onnx');
      final sv = File('${dir.path}/src_vocab.txt');
      final tt = File('${dir.path}/trg_tokenizer.json');
      return await enc.exists() &&
          await dec.exists() &&
          await sv.exists() &&
          await tt.exists() &&
          await enc.length() > 1024 &&
          await dec.length() > 1024;
    } catch (_) {
      return false;
    }
  }

  Future<void> downloadModel({
    void Function(int progress, String stage)? onProgress,
  }) async {
    final dir = await _modelsDir();
    await _downloadModelFile(
      _srcVocabUrl,
      File('${dir.path}/src_vocab.txt'),
      (p) => onProgress?.call(p, 'JA→KO 일본어 사전'),
    );
    await _downloadModelFile(
      _trgTokUrl,
      File('${dir.path}/trg_tokenizer.json'),
      (p) => onProgress?.call(p, 'JA→KO 한국어 토크나이저'),
    );
    await _downloadModelFile(
      _encUrl,
      File('${dir.path}/encoder_model.onnx'),
      (p) => onProgress?.call(p, 'JA→KO 인코더(INT8)'),
    );
    await _downloadModelFile(
      _decUrl,
      File('${dir.path}/decoder_model_merged.onnx'),
      (p) => onProgress?.call(p, 'JA→KO KV 디코더(199MB)'),
    );
  }

  Future<void> deleteModel() async {
    rust_ort.unloadRustOrtModelsSync();
    await _enc?.close();
    await _dec?.close();
    _enc = null;
    _dec = null;
    _srcVocab = null;
    _trgIdToTok = null;
    final dir = await _modelsDir();
    if (await dir.exists()) await dir.delete(recursive: true);
  }

  Future<bool> ensureLoaded() async {
    if (_enc != null && _dec != null && _srcVocab != null && _trgIdToTok != null) {
      return true;
    }
    if (!await isInstalled()) return false;
    try {
      final dir = await _modelsDir();
      final lines = await File('${dir.path}/src_vocab.txt').readAsLines();
      final sv = <String, int>{};
      for (var i = 0; i < lines.length; i++) {
        final tok = lines[i].trim();
        sv[tok] = i;
        if (tok == '[CLS]') _clsId = i;
        if (tok == '[SEP]') _sepId = i;
        if (tok == '[UNK]') _unkId = i;
      }
      _srcVocab = sv;

      final trgJson = jsonDecode(
        await File('${dir.path}/trg_tokenizer.json').readAsString(),
      ) as Map<String, dynamic>;
      final vocabMap = (trgJson['model'] as Map<String, dynamic>)['vocab'] as Map<String, dynamic>;
      final id2t = <int, String>{};
      vocabMap.forEach((k, v) => id2t[(v as num).toInt()] = k);
      for (final item in (trgJson['added_tokens'] as List<dynamic>? ?? const [])) {
        final m = item as Map<String, dynamic>;
        final id = (m['id'] as num?)?.toInt();
        final content = m['content']?.toString() ?? '';
        if (id != null && content.isNotEmpty) id2t[id] = content;
      }
      _trgIdToTok = id2t;

      _enc = await _createOptimizedSession(_ort, '${dir.path}/encoder_model.onnx');
      _dec = await _createOptimizedSession(_ort, '${dir.path}/decoder_model_merged.onnx');
      return true;
    } catch (e) {
      debugPrint('[JaKoFastNmtEngine] load error: $e');
      return false;
    }
  }

  List<int> _encodeJapanese(String text) {
    final vocab = _srcVocab!;
    final s = text.trim();
    final ids = <int>[_clsId];
    var i = 0;
    while (i < s.length) {
      if (s[i].trim().isEmpty) {
        i++;
        continue;
      }
      var matched = false;
      final maxEnd = (i + 12).clamp(i + 1, s.length);
      for (var end = maxEnd; end > i; end--) {
        final sub = s.substring(i, end);
        final id = vocab[sub] ?? (i > 0 ? vocab['##$sub'] : null);
        if (id != null) {
          ids.add(id);
          i = end;
          matched = true;
          break;
        }
      }
      if (!matched) {
        ids.add(_unkId);
        i++;
      }
    }
    ids.add(_sepId);
    return ids;
  }

  String _decodeKorean(List<int> ids) {
    final map = _trgIdToTok!;
    final sb = StringBuffer();
    for (final id in ids) {
      if (id == 0 || id == 1 || id == 2 || id == 3) continue;
      final tok = map[id];
      if (tok == null) continue;
      if (tok.startsWith('<') && tok.endsWith('>')) continue;
      sb.write(tok);
    }
    return sb.toString().replaceAll('\u2581', ' ').replaceAll('Ġ', ' ').trim();
  }

  Future<List<String>?> translateBatch(List<String> lines) async {
    if (lines.isEmpty) return const [];
    if (!await isInstalled()) return null;
    // 1순위: 100% Rust 네이티브 ORT 배치 번역 (MethodChannel 0)
    try {
      final dir = await _modelsDir();
      return await rust_ort.runJaKoNmtBatch(
        modelDir: dir.path,
        texts: lines,
        maxNewTokens: 36,
      );
    } catch (e) {
      debugPrint('[JaKoFastNmtEngine] Rust ORT fallback: $e');
    }
    if (!await ensureLoaded()) return null;
    final out = <String>[];
    for (final line in lines) {
      final res = await _translateSingle(line);
      if (res == null) return null;
      out.add(res);
    }
    return out;
  }

  Future<String?> _translateSingle(String text, {int maxNewTokens = 48}) async {
    final enc = _enc!;
    final dec = _dec!;
    const bosId = 0;
    const eosId = 1;

    final inputIds = _encodeJapanese(text);
    final seqLen = inputIds.length;
    final attnMask = List<int>.filled(seqLen, 1);

    final encIdsVal = await OrtValue.fromList(Int64List.fromList(inputIds), [1, seqLen]);
    final encMaskVal = await OrtValue.fromList(Int64List.fromList(attnMask), [1, seqLen]);
    Map<String, OrtValue>? encOutputs;
    final decPastCache = <String, OrtValue>{};
    final encPastCache = <String, OrtValue>{};
    OrtValue? emptyKv;

    try {
      encOutputs = await enc.run({
        'input_ids': encIdsVal,
        'attention_mask': encMaskVal,
      });
      final hidden = encOutputs['last_hidden_state'] ?? encOutputs.values.first;
      final pastNames = dec.inputNames.where((n) => n.startsWith('past_key_values.')).toList();
      final hasUseCache = dec.inputNames.contains('use_cache_branch');
      emptyKv = await OrtValue.fromList(Float32List(0), [1, 12, 0, 64]);

      final generated = <int>[bosId];
      for (var step = 0; step < maxNewTokens; step++) {
        final isFirst = step == 0;
        final stepIds = <int>[generated.last];
        final decIdsVal = await OrtValue.fromList(Int64List.fromList(stepIds), [1, 1]);
        OrtValue? useCacheVal;
        try {
          final feeds = <String, OrtValue>{
            'input_ids': decIdsVal,
            'encoder_hidden_states': hidden,
          };
          if (dec.inputNames.contains('encoder_attention_mask')) {
            feeds['encoder_attention_mask'] = encMaskVal;
          }
          if (hasUseCache) {
            useCacheVal = await OrtValue.fromList(<bool>[!isFirst], [1]);
            feeds['use_cache_branch'] = useCacheVal;
          }
          for (final name in pastNames) {
            if (isFirst) {
              feeds[name] = emptyKv;
            } else if (name.contains('.encoder.')) {
              feeds[name] = encPastCache[name] ?? emptyKv;
            } else {
              feeds[name] = decPastCache[name] ?? emptyKv;
            }
          }

          final decOutputs = await dec.run(feeds);
          final logitsVal = decOutputs['logits'] ?? decOutputs.values.first;
          final vocabSize = logitsVal.shape.last;
          final flat = (await logitsVal.asFlattenedList()).cast<num>();
          final bestId = _selectTokenWithRepetitionGuard(
            flat,
            flat.length - vocabSize,
            vocabSize,
            generated,
            eosTokenId: eosId,
          );
          generated.add(bestId);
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

          if (bestId == eosId) break;
        } finally {
          await decIdsVal.dispose();
          await useCacheVal?.dispose();
        }
      }
      return _decodeKorean(generated);
    } catch (e) {
      debugPrint('[JaKoFastNmtEngine] translate error: $e');
      return null;
    } finally {
      await emptyKv?.dispose();
      await encIdsVal.dispose();
      await encMaskVal.dispose();
      for (final v in decPastCache.values) {
        await v.dispose();
      }
      for (final v in encPastCache.values) {
        await v.dispose();
      }
      if (encOutputs != null) {
        for (final v in encOutputs.values) {
          await v.dispose();
        }
      }
    }
  }
}

/// ─────────────────────────────────────────────────────────────────────────────
/// 2) 영어 → 한국어 초경량 고속 번역기 (`marcosremar2/firefox-translations-ucast-onnx` en-ko)
///    - Mozilla Firefox Translations v2.1 Bergamot Student INT8 (~45 MB, COMET 0.878)
///    - 4층 SSRU 디코더(dim 384), 어휘 32,001개 (NLLB 대비 1/8, 문장당 25~90ms)
/// ─────────────────────────────────────────────────────────────────────────────
class EnKoFastNmtEngine {
  static final EnKoFastNmtEngine instance = EnKoFastNmtEngine._internal();
  EnKoFastNmtEngine._internal();

  static const String _base =
      'https://huggingface.co/marcosremar2/firefox-translations-ucast-onnx/resolve/main/en-ko';
  static const String _encUrl = '$_base/encoder_model.int8.onnx';
  static const String _decUrl = '$_base/decoder_model_merged.int8.onnx';
  static const String _srcVocabUrl = '$_base/vocab.json';
  static const String _tgtVocabUrl = '$_base/target_vocab.json';

  final OnnxRuntime _ort = OnnxRuntime();
  OrtSession? _enc;
  OrtSession? _dec;
  Map<String, int>? _srcVocab;
  Map<int, String>? _tgtIdToTok;
  int _srcMaxLen = 24;
  int _eosId = 0;
  int _unkId = 1;
  int _padId = 32000;

  Future<Directory> _modelsDir() async {
    final base = await getApplicationSupportDirectory();
    final dir = Directory('${base.path}/en_ko_firefox_v2');
    if (!await dir.exists()) await dir.create(recursive: true);
    return dir;
  }

  Future<bool> isInstalled() async {
    try {
      final dir = await _modelsDir();
      final enc = File('${dir.path}/encoder_model.int8.onnx');
      final dec = File('${dir.path}/decoder_model_merged.int8.onnx');
      final sv = File('${dir.path}/vocab.json');
      final tv = File('${dir.path}/target_vocab.json');
      return await enc.exists() &&
          await dec.exists() &&
          await sv.exists() &&
          await tv.exists() &&
          await enc.length() > 1024 &&
          await dec.length() > 1024;
    } catch (_) {
      return false;
    }
  }

  Future<void> downloadModel({
    void Function(int progress, String stage)? onProgress,
  }) async {
    final dir = await _modelsDir();
    await _downloadModelFile(
      _srcVocabUrl,
      File('${dir.path}/vocab.json'),
      (p) => onProgress?.call(p, 'EN→KO 영어 사전'),
    );
    await _downloadModelFile(
      _tgtVocabUrl,
      File('${dir.path}/target_vocab.json'),
      (p) => onProgress?.call(p, 'EN→KO 한국어 사전'),
    );
    await _downloadModelFile(
      _encUrl,
      File('${dir.path}/encoder_model.int8.onnx'),
      (p) => onProgress?.call(p, 'EN→KO 인코더(INT8)'),
    );
    await _downloadModelFile(
      _decUrl,
      File('${dir.path}/decoder_model_merged.int8.onnx'),
      (p) => onProgress?.call(p, 'EN→KO SSRU 디코더(INT8)'),
    );
  }

  Future<void> deleteModel() async {
    rust_ort.unloadRustOrtModelsSync();
    await _enc?.close();
    await _dec?.close();
    _enc = null;
    _dec = null;
    _srcVocab = null;
    _tgtIdToTok = null;
    final dir = await _modelsDir();
    if (await dir.exists()) await dir.delete(recursive: true);
  }

  Future<bool> ensureLoaded() async {
    if (_enc != null && _dec != null && _srcVocab != null && _tgtIdToTok != null) {
      return true;
    }
    if (!await isInstalled()) return false;
    try {
      final dir = await _modelsDir();
      final svRaw = jsonDecode(
        await File('${dir.path}/vocab.json').readAsString(),
      ) as Map<String, dynamic>;
      final sv = <String, int>{};
      var maxLen = 1;
      svRaw.forEach((k, v) {
        final id = (v as num).toInt();
        sv[k] = id;
        if (k.length > maxLen) maxLen = k.length;
      });
      _srcVocab = sv;
      _srcMaxLen = maxLen.clamp(1, 32);
      _eosId = sv['</s>'] ?? 0;
      _unkId = sv['<unk>'] ?? 1;

      final tvRaw = jsonDecode(
        await File('${dir.path}/target_vocab.json').readAsString(),
      ) as Map<String, dynamic>;
      final id2t = <int, String>{};
      tvRaw.forEach((k, v) {
        final id = (v as num).toInt();
        id2t[id] = k;
        if (k == '<pad>') _padId = id;
      });
      _tgtIdToTok = id2t;

      _enc = await _createOptimizedSession(_ort, '${dir.path}/encoder_model.int8.onnx');
      _dec = await _createOptimizedSession(_ort, '${dir.path}/decoder_model_merged.int8.onnx');
      return true;
    } catch (e) {
      debugPrint('[EnKoFastNmtEngine] load error: $e');
      return false;
    }
  }

  List<int> _encodeEnglish(String text) {
    final vocab = _srcVocab!;
    final norm = '\u2581${text.trim().replaceAll(RegExp(r'\s+'), '\u2581')}';
    final ids = <int>[];
    var idx = 0;
    while (idx < norm.length) {
      var matched = false;
      final endLimit = (idx + _srcMaxLen).clamp(idx + 1, norm.length);
      for (var end = endLimit; end > idx; end--) {
        final id = vocab[norm.substring(idx, end)];
        if (id != null) {
          ids.add(id);
          idx = end;
          matched = true;
          break;
        }
      }
      if (!matched) {
        ids.add(_unkId);
        idx++;
      }
    }
    ids.add(_eosId);
    return ids;
  }

  String _decodeKorean(List<int> ids) {
    final map = _tgtIdToTok!;
    final sb = StringBuffer();
    for (final id in ids) {
      if (id == _eosId || id == _padId || id == _unkId) continue;
      final tok = map[id];
      if (tok == null || tok == '</s>' || tok == '<unk>' || tok == '<pad>') {
        continue;
      }
      sb.write(tok);
    }
    return sb.toString().replaceAll('\u2581', ' ').trim();
  }

  Future<List<String>?> translateBatch(List<String> lines) async {
    if (lines.isEmpty) return const [];
    if (!await isInstalled()) return null;
    // 1순위: 100% Rust 네이티브 ORT 배치 번역 (MethodChannel 0)
    try {
      final dir = await _modelsDir();
      return await rust_ort.runEnKoNmtBatch(
        modelDir: dir.path,
        texts: lines,
        maxNewTokens: 36,
      );
    } catch (e) {
      debugPrint('[EnKoFastNmtEngine] Rust ORT fallback: $e');
    }
    if (!await ensureLoaded()) return null;
    final out = <String>[];
    for (final line in lines) {
      final res = await _translateSingle(line);
      if (res == null) return null;
      out.add(res);
    }
    return out;
  }

  Future<String?> _translateSingle(String text, {int maxNewTokens = 48}) async {
    final enc = _enc!;
    final dec = _dec!;

    final inputIds = _encodeEnglish(text);
    final seqLen = inputIds.length;
    final attnMask = List<int>.filled(seqLen, 1);

    final encIdsVal = await OrtValue.fromList(Int64List.fromList(inputIds), [1, seqLen]);
    final encMaskVal = await OrtValue.fromList(Int64List.fromList(attnMask), [1, seqLen]);
    Map<String, OrtValue>? encOutputs;
    final pastCache = <String, OrtValue>{};
    OrtValue? emptySsru;
    OrtValue? emptyPos;

    try {
      encOutputs = await enc.run({
        'input_ids': encIdsVal,
        'attention_mask': encMaskVal,
      });
      final hidden = encOutputs['last_hidden_state'] ?? encOutputs.values.first;
      final pastNames = dec.inputNames.where((n) => n.startsWith('past_key_values.')).toList();
      final hasUseCache = dec.inputNames.contains('use_cache_branch');
      // Firefox Bergamot SSRU: 0..3은 [1,1,T,384], 마지막 4는 position [1,1,P,1]
      emptySsru = await OrtValue.fromList(Float32List(0), [1, 1, 0, 384]);
      emptyPos = await OrtValue.fromList(Float32List(0), [1, 1, 0, 1]);

      final generated = <int>[_padId];
      for (var step = 0; step < maxNewTokens; step++) {
        final isFirst = step == 0;
        final decIdsVal = await OrtValue.fromList(Int64List.fromList([generated.last]), [1, 1]);
        OrtValue? useCacheVal;
        try {
          final feeds = <String, OrtValue>{
            'input_ids': decIdsVal,
            'encoder_attention_mask': encMaskVal,
            'encoder_hidden_states': hidden,
          };
          if (hasUseCache) {
            useCacheVal = await OrtValue.fromList(<bool>[!isFirst], [1]);
            feeds['use_cache_branch'] = useCacheVal;
          }
          for (final name in pastNames) {
            if (isFirst) {
              feeds[name] = name.startsWith('past_key_values.4.') ? emptyPos : emptySsru;
            } else {
              feeds[name] = pastCache[name] ??
                  (name.startsWith('past_key_values.4.') ? emptyPos : emptySsru);
            }
          }

          final decOutputs = await dec.run(feeds);
          final logitsVal = decOutputs['logits'] ?? decOutputs.values.first;
          final vocabSize = logitsVal.shape.last;
          final flat = (await logitsVal.asFlattenedList()).cast<num>();
          final bestId = _selectTokenWithRepetitionGuard(
            flat,
            flat.length - vocabSize,
            vocabSize,
            generated,
            eosTokenId: _eosId,
          );
          generated.add(bestId);
          await logitsVal.dispose();

          final nextCache = <String, OrtValue>{};
          for (final entry in decOutputs.entries) {
            if (entry.key == 'logits') continue;
            if (!entry.key.startsWith('present.')) {
              await entry.value.dispose();
              continue;
            }
            final pastKey = entry.key.replaceFirst('present.', 'past_key_values.');
            nextCache[pastKey] = entry.value;
          }
          for (final old in pastCache.values) {
            await old.dispose();
          }
          pastCache
            ..clear()
            ..addAll(nextCache);

          if (bestId == _eosId) break;
        } finally {
          await decIdsVal.dispose();
          await useCacheVal?.dispose();
        }
      }
      return _decodeKorean(generated);
    } catch (e) {
      debugPrint('[EnKoFastNmtEngine] translate error: $e');
      return null;
    } finally {
      await emptySsru?.dispose();
      await emptyPos?.dispose();
      await encIdsVal.dispose();
      await encMaskVal.dispose();
      for (final v in pastCache.values) {
        await v.dispose();
      }
      if (encOutputs != null) {
        for (final v in encOutputs.values) {
          await v.dispose();
        }
      }
    }
  }
}
