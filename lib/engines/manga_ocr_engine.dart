import 'dart:convert';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:http/http.dart' as http;
import 'package:path_provider/path_provider.dart';

import '../src/rust/api/ort_runner.dart' as rust_ort;

class MangaOcrTokenizer {
  final Map<int, String> idToToken;
  final int startTokenId;
  final int eosTokenId;

  const MangaOcrTokenizer({
    required this.idToToken,
    this.startTokenId = 2,
    this.eosTokenId = 3,
  });

  factory MangaOcrTokenizer.fromJsonString(String jsonStr) {
    final data = jsonDecode(jsonStr) as Map<String, dynamic>;
    final model = data['model'] as Map<String, dynamic>;
    final vocabRaw = model['vocab'] as Map<String, dynamic>;

    final idToToken = <int, String>{};
    vocabRaw.forEach((piece, rawId) {
      idToToken[(rawId as num).toInt()] = piece;
    });
    return MangaOcrTokenizer(idToToken: idToToken);
  }

  factory MangaOcrTokenizer.fromVocabLines(List<String> lines) {
    final idToToken = <int, String>{};
    var startId = 2;
    var eosId = 3;
    for (var i = 0; i < lines.length; i++) {
      final tok = lines[i].trim();
      idToToken[i] = tok;
      if (tok == '[CLS]') startId = i;
      if (tok == '[SEP]') eosId = i;
    }
    return MangaOcrTokenizer(
      idToToken: idToToken,
      startTokenId: startId,
      eosTokenId: eosId,
    );
  }

  String decode(List<int> ids) {
    final sb = StringBuffer();
    for (final id in ids) {
      if (id == 0 || id == 1 || id == startTokenId || id == eosTokenId || id == 4) {
        continue;
      }
      final tok = idToToken[id];
      if (tok == null || tok.startsWith('<unused')) continue;
      sb.write(tok.startsWith('##') ? tok.substring(2) : tok);
    }
    return sb.toString().trim();
  }
}

/// 일본어 만화 전용 초경량 모바일 OCR (`ogkalu/manga-ocr-mobile`, 64.8 MB)
/// - 100% Rust 네이티브 ONNX Runtime(`ort_runner.rs`)에서 실행:
///   - 고정 KV-Cache [4,1,4,256,64] (2MB)를 Rust 힙에 1회만 할당해 말풍선마다 재사용
///   - 매 토큰 스텝 zero-copy TensorRef + 4KB in-place 슬라이스 업데이트
///   - Flutter MethodChannel 복사/OOM 크래시 완전 제거 + 페이지당 1회 FFI 일괄 추론
class MangaOcrEngine {
  static final MangaOcrEngine instance = MangaOcrEngine._internal();
  MangaOcrEngine._internal();

  static const String _baseUrl =
      'https://huggingface.co/ogkalu/manga-ocr-mobile/resolve/main';
  static const String _encoderUrl = '$_baseUrl/encoder.onnx';
  static const String _decoderInitUrl = '$_baseUrl/decoder_init.onnx';
  static const String _decoderStepUrl = '$_baseUrl/decoder_step.onnx';
  static const String _vocabUrl = '$_baseUrl/vocab.txt';

  Future<Directory> _modelsDir() async {
    final base = await getApplicationSupportDirectory();
    final dir = Directory('${base.path}/manga_ocr_mobile_v2');
    if (!await dir.exists()) await dir.create(recursive: true);
    return dir;
  }

  Future<bool> isInstalled() async {
    try {
      final dir = await _modelsDir();
      final enc = File('${dir.path}/encoder.onnx');
      final decInit = File('${dir.path}/decoder_init.onnx');
      final decStep = File('${dir.path}/decoder_step.onnx');
      final vocab = File('${dir.path}/vocab.txt');
      return await enc.exists() &&
          await decInit.exists() &&
          await decStep.exists() &&
          await vocab.exists() &&
          await enc.length() > 1024 &&
          await decInit.length() > 1024 &&
          await decStep.length() > 1024;
    } catch (_) {
      return false;
    }
  }

  Future<void> downloadModel({
    void Function(int progress, String stage)? onProgress,
  }) async {
    final dir = await _modelsDir();
    await _downloadFile(
      _vocabUrl,
      File('${dir.path}/vocab.txt'),
      (p) => onProgress?.call(p, 'Manga-OCR Mobile 사전'),
    );
    await _downloadFile(
      _encoderUrl,
      File('${dir.path}/encoder.onnx'),
      (p) => onProgress?.call(p, 'Manga-OCR Mobile 인코더(17MB)'),
    );
    await _downloadFile(
      _decoderInitUrl,
      File('${dir.path}/decoder_init.onnx'),
      (p) => onProgress?.call(p, 'Manga-OCR Mobile 초기 디코더(25MB)'),
    );
    await _downloadFile(
      _decoderStepUrl,
      File('${dir.path}/decoder_step.onnx'),
      (p) => onProgress?.call(p, 'Manga-OCR Mobile KV 디코더(23MB)'),
    );
  }

  Future<void> deleteModel() async {
    rust_ort.unloadRustOrtModelsSync();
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
      final req = http.Request('GET', Uri.parse(url));
      final streamed = await client.send(req);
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

  /// 페이지 내 모든 224x224 말풍선 크롭을 Rust 네이티브 ORT에서 1회 FFI로 Zero-Copy 일괄 추론
  Future<List<String>?> recognizeBatchLuma224(
    List<Uint8List> crops224, {
    int maxTokens = 48,
  }) async {
    if (crops224.isEmpty) return const [];
    if (!await isInstalled()) return null;
    try {
      final dir = await _modelsDir();
      return await rust_ort.runMangaOcrMobileBatch(
        modelDir: dir.path,
        crops224: crops224,
        maxTokens: maxTokens,
      );
    } catch (e) {
      debugPrint('[MangaOcrEngine] Rust ORT inference error: $e');
      return null;
    }
  }

  Future<String?> recognizeLuma224(
    Uint8List luma224, {
    int maxTokens = 48,
  }) async {
    if (luma224.length < 224 * 224) return null;
    final res = await recognizeBatchLuma224([luma224], maxTokens: maxTokens);
    if (res == null || res.isEmpty) return null;
    return res.first.isEmpty ? null : res.first;
  }
}
