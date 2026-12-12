import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:http/http.dart' as http;
import 'package:path_provider/path_provider.dart';

import '../src/rust/api/manga_vision.dart' as rust_vision;
import '../src/rust/api/ort_advanced.dart' as rust_adv;

/// 비자기회귀(1-Pass NAR) 초경량·고정확도 일본어 만화 OCR (`muscgab/manga-ocr-nar-small-distil`, 30 MB INT8)
/// - 비율 유지 14x14 패치 그리드 + 1-Pass 추론으로 속도와 한자 인식률을 동시 확보 (100% Rust 실행)
class MangaOcrNarEngine {
  static final MangaOcrNarEngine instance = MangaOcrNarEngine._internal();
  MangaOcrNarEngine._internal();

  static const String _baseUrl =
      'https://huggingface.co/muscgab/manga-ocr-nar-small-distil/resolve/main';
  static const String _vocabUrl = '$_baseUrl/nar_vocabulary_6817.json';
  static const String _modelUrl =
      '$_baseUrl/onnx/manga_ocr_nar_small_distil_int8_u8s8.onnx';

  Future<Directory> _modelsDir() async {
    final base = await getApplicationSupportDirectory();
    final dir = Directory('${base.path}/manga_ocr_nar_small_v1');
    if (!await dir.exists()) await dir.create(recursive: true);
    return dir;
  }

  Future<bool> isInstalled() async {
    try {
      final dir = await _modelsDir();
      final model = File('${dir.path}/manga_ocr_nar_small_distil_int8_u8s8.onnx');
      final vocab = File('${dir.path}/nar_vocabulary_6817.json');
      return await model.exists() &&
          await vocab.exists() &&
          await model.length() > 1024 * 1024;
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
      File('${dir.path}/nar_vocabulary_6817.json'),
      (p) => onProgress?.call(p, 'Manga-OCR NAR 사전'),
    );
    await _downloadFile(
      _modelUrl,
      File('${dir.path}/manga_ocr_nar_small_distil_int8_u8s8.onnx'),
      (p) => onProgress?.call(p, 'Manga-OCR NAR INT8(30MB)'),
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

  Future<List<String>?> recognizePageBoxes({
    required Uint8List lumaBytes,
    required int width,
    required int height,
    required List<rust_vision.TextBoxInput> boxes,
  }) async {
    if (boxes.isEmpty) return const [];
    if (!await isInstalled()) return null;
    try {
      final dir = await _modelsDir();
      return await rust_adv.runMangaOcrNarBatch(
        modelDir: dir.path,
        lumaBytes: lumaBytes,
        width: width,
        height: height,
        boxes: boxes,
      );
    } catch (e) {
      debugPrint('[MangaOcrNarEngine] Rust ORT error: $e');
      return null;
    }
  }
}
