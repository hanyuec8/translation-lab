import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:http/http.dart' as http;
import 'package:path_provider/path_provider.dart';

import '../src/rust/api/ort_advanced.dart' as rust_adv;

/// Tencent 번역 특화 1.8B 온디바이스 모델 (`onnx-community/HY-MT1.5-1.8B-ONNX`, Q4 ~1.41 GB)
/// - 100% Rust 네이티브 ORT에서 페이지 대사 전체를 문맥 유지 번호 배치 번역
class HyMtNmtEngine {
  static final HyMtNmtEngine instance = HyMtNmtEngine._internal();
  HyMtNmtEngine._internal();

  static const String _baseUrl =
      'https://huggingface.co/onnx-community/HY-MT1.5-1.8B-ONNX/resolve/main';
  static const String _tokUrl = '$_baseUrl/tokenizer.json';
  static const String _modelUrl = '$_baseUrl/onnx/model_q4.onnx';
  static const String _dataUrl = '$_baseUrl/onnx/model_q4.onnx_data';

  Future<Directory> _modelsDir() async {
    final base = await getApplicationSupportDirectory();
    final dir = Directory('${base.path}/hymt_15_18b_q4_v1');
    if (!await dir.exists()) await dir.create(recursive: true);
    return dir;
  }

  Future<bool> isInstalled() async {
    try {
      final dir = await _modelsDir();
      final tok = File('${dir.path}/tokenizer.json');
      final model = File('${dir.path}/model_q4.onnx');
      final data = File('${dir.path}/model_q4.onnx_data');
      return await tok.exists() &&
          await model.exists() &&
          await data.exists() &&
          await data.length() > 100 * 1024 * 1024;
    } catch (_) {
      return false;
    }
  }

  Future<void> downloadModel({
    void Function(int progress, String stage)? onProgress,
  }) async {
    final dir = await _modelsDir();
    await _downloadFile(
      _tokUrl,
      File('${dir.path}/tokenizer.json'),
      (p) => onProgress?.call(p, 'HY-MT1.5 토크나이저'),
    );
    await _downloadFile(
      _modelUrl,
      File('${dir.path}/model_q4.onnx'),
      (p) => onProgress?.call(p, 'HY-MT1.5 그래프'),
    );
    await _downloadFile(
      _dataUrl,
      File('${dir.path}/model_q4.onnx_data'),
      (p) => onProgress?.call(p, 'HY-MT1.5 1.8B Q4(1.4GB)'),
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

  Future<List<String>?> translateBatch(
    List<String> lines, {
    int maxNewTokens = 48,
  }) async {
    if (lines.isEmpty) return const [];
    if (!await isInstalled()) return null;
    try {
      final dir = await _modelsDir();
      return await rust_adv.runHymtBatch(
        modelDir: dir.path,
        texts: lines,
        maxNewTokens: maxNewTokens,
      );
    } catch (e) {
      debugPrint('[HyMtNmtEngine] Rust ORT error: $e');
      return null;
    }
  }
}
