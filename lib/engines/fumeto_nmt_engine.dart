import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:http/http.dart' as http;
import 'package:path_provider/path_provider.dart';

import '../src/rust/api/ort_advanced.dart' as rust_adv;

/// 만화 전용 페이지 문맥 번역 모델 (`fumetodev/fumetotranslate-manga-ja-translator` INT8, ~448 MB)
/// - Page Mode: 페이지 내 모든 말풍선을 1회 인코딩하여 주어·대명사·화자 문맥을 유지한 채 JA → EN 번역
/// - Beam Search (beam=4) 100% Rust 네이티브 ORT 추론
class FumetoNmtEngine {
  static final FumetoNmtEngine instance = FumetoNmtEngine._internal();
  FumetoNmtEngine._internal();

  static const String _baseUrl =
      'https://huggingface.co/fumetodev/fumetotranslate-manga-ja-translator/resolve/main/int8';
  static const String _metaUrl = '$_baseUrl/meta.json';
  static const String _encVocabUrl = '$_baseUrl/enc-vocab.json';
  static const String _decVocabUrl = '$_baseUrl/dec-vocab.json';
  static const String _encoderUrl = '$_baseUrl/encoder.int8.onnx';
  static const String _decoderUrl = '$_baseUrl/decoder.int8.onnx';

  Future<Directory> _modelsDir() async {
    final base = await getApplicationSupportDirectory();
    final dir = Directory('${base.path}/fumeto_ja_en_int8_v1');
    if (!await dir.exists()) await dir.create(recursive: true);
    return dir;
  }

  Future<bool> isInstalled() async {
    try {
      final dir = await _modelsDir();
      final meta = File('${dir.path}/meta.json');
      final ev = File('${dir.path}/enc-vocab.json');
      final dv = File('${dir.path}/dec-vocab.json');
      final enc = File('${dir.path}/encoder.int8.onnx');
      final dec = File('${dir.path}/decoder.int8.onnx');
      return await meta.exists() &&
          await ev.exists() &&
          await dv.exists() &&
          await enc.exists() &&
          await dec.exists() &&
          await enc.length() > 10 * 1024 * 1024 &&
          await dec.length() > 5 * 1024 * 1024;
    } catch (_) {
      return false;
    }
  }

  Future<void> downloadModel({
    void Function(int progress, String stage)? onProgress,
  }) async {
    final dir = await _modelsDir();
    await _downloadFile(
      _metaUrl,
      File('${dir.path}/meta.json'),
      (p) => onProgress?.call(p, 'Fumeto 설정'),
    );
    await _downloadFile(
      _encVocabUrl,
      File('${dir.path}/enc-vocab.json'),
      (p) => onProgress?.call(p, 'Fumeto 일본어 사전(3.7MB)'),
    );
    await _downloadFile(
      _decVocabUrl,
      File('${dir.path}/dec-vocab.json'),
      (p) => onProgress?.call(p, 'Fumeto 영어 사전'),
    );
    await _downloadFile(
      _encoderUrl,
      File('${dir.path}/encoder.int8.onnx'),
      (p) => onProgress?.call(p, 'Fumeto 인코더(358MB)'),
    );
    await _downloadFile(
      _decoderUrl,
      File('${dir.path}/decoder.int8.onnx'),
      (p) => onProgress?.call(p, 'Fumeto 디코더(90MB)'),
    );
  }

  Future<void> deleteModel() async {
    rust_adv.unloadAdvancedOrtModelsSync();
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

  Future<List<String>?> translatePage(List<String> lines) async {
    if (lines.isEmpty) return const [];
    if (!await isInstalled()) return null;
    try {
      final dir = await _modelsDir();
      return await rust_adv.runFumetoJaEnPage(
        modelDir: dir.path,
        texts: lines,
      );
    } catch (e) {
      debugPrint('[FumetoNmtEngine] Rust ORT error: $e');
      return null;
    }
  }
}
