import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:path_provider/path_provider.dart';

import '../src/rust/api/ort_advanced.dart' as rust_adv;

/// Stage 2 어휘 축소(32,768) Qwen3-0.6B JA→KO Q4 온디바이스 번역 엔진 (~306 MB, 100% Rust ORT)
class QwenJaKoNmtEngine {
  static final QwenJaKoNmtEngine instance = QwenJaKoNmtEngine._internal();
  QwenJaKoNmtEngine._internal();

  static const String dirName = 'qwen3_jako_q4_v1';

  Future<Directory> _modelsDir() async {
    final base = await getApplicationSupportDirectory();
    final dir = Directory('${base.path}/$dirName');
    if (!await dir.exists()) await dir.create(recursive: true);
    return dir;
  }

  Future<bool> isInstalled() async {
    try {
      final dir = await _modelsDir();
      final tok = File('${dir.path}/tokenizer.json');
      final model = File('${dir.path}/model_q4.onnx');
      return await tok.exists() &&
          await model.exists() &&
          await model.length() > 50 * 1024 * 1024;
    } catch (_) {
      return false;
    }
  }

  Future<List<String>?> translateBatch(
    List<String> lines, {
    int maxNewTokens = 240,
  }) async {
    if (lines.isEmpty) return const [];
    if (!await isInstalled()) return null;
    try {
      final dir = await _modelsDir();
      return await rust_adv.runQwenJakoBatch(
        modelDir: dir.path,
        texts: lines,
        maxNewTokens: maxNewTokens,
      );
    } catch (e) {
      debugPrint('[QwenJaKoNmtEngine] Rust ORT error: $e');
      return null;
    }
  }

  Future<void> deleteModel() async {
    rust_adv.unloadAdvancedOrtModelsSync();
    final dir = await _modelsDir();
    if (await dir.exists()) await dir.delete(recursive: true);
  }
}
