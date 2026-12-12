import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:path_provider/path_provider.dart';

import '../src/rust/api/ort_runner.dart' as rust_ort;

/// Option 3: 어휘 축소(32,768) mT5-base JA→KO INT8 Seq2Seq 엔진 (100% Rust ORT)
class Mt5JaKoNmtEngine {
  static final Mt5JaKoNmtEngine instance = Mt5JaKoNmtEngine._internal();
  Mt5JaKoNmtEngine._internal();

  static const String dirName = 'mt5_jako_int8_v1';
  bool _warmedUp = false;

  Future<Directory> _modelsDir() async {
    final docDir = await getApplicationSupportDirectory();
    return Directory('${docDir.path}/$dirName');
  }

  Future<bool> isInstalled() async {
    try {
      final dir = await _modelsDir();
      final enc = await File('${dir.path}/encoder_model_quantized.onnx').exists();
      final dec = await File('${dir.path}/decoder_model_merged_quantized.onnx').exists();
      final tok = await File('${dir.path}/tokenizer.json').exists();
      return enc && dec && tok;
    } catch (_) {
      return false;
    }
  }

  Future<void> warmUp() async {
    if (_warmedUp) return;
    if (!await isInstalled()) return;
    try {
      final dir = await _modelsDir();
      await rust_ort.runMt5JakoBatch(
        modelDir: dir.path,
        texts: const [],
        maxNewTokens: 1,
      );
      _warmedUp = true;
    } catch (e) {
      debugPrint('[Mt5JaKoNmtEngine] warmUp error: $e');
    }
  }

  Future<List<String>?> translateBatch(List<String> lines) async {
    if (lines.isEmpty) return const [];
    if (!await isInstalled()) return null;
    try {
      final dir = await _modelsDir();
      return await rust_ort.runMt5JakoBatch(
        modelDir: dir.path,
        texts: lines,
        maxNewTokens: 64,
      );
    } catch (e) {
      debugPrint('[Mt5JaKoNmtEngine] Rust ORT error: $e');
      return null;
    }
  }

  Future<void> deleteModel() async {
    _warmedUp = false;
    rust_ort.unloadRustOrtModelsSync();
    final dir = await _modelsDir();
    if (await dir.exists()) {
      await dir.delete(recursive: true);
    }
  }
}
