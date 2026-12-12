import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:path_provider/path_provider.dart';

import '../src/rust/api/ort_runner.dart' as rust_ort;

/// Kaggle 만화 코퍼스로 Fine-Tuned된 ke-t5-base EN→KO INT8 ONNX 엔진 (100% Rust ORT 실행)
class Ket5EnKoEngine {
  static final Ket5EnKoEngine instance = Ket5EnKoEngine._internal();
  Ket5EnKoEngine._internal();

  static const String _dirName = 'en_ko_ket5_v1';

  Future<Directory> _modelsDir() async {
    final docDir = await getApplicationSupportDirectory();
    return Directory('${docDir.path}/$_dirName');
  }

  Future<bool> isInstalled() async {
    final dir = await _modelsDir();
    final enc = await File('${dir.path}/encoder_model_quantized.onnx').exists();
    final dec = await File('${dir.path}/decoder_model_merged_quantized.onnx').exists();
    final tok = await File('${dir.path}/tokenizer.json').exists();
    return enc && dec && tok;
  }

  Future<List<String>?> translateBatch(List<String> lines) async {
    if (lines.isEmpty) return const [];
    if (!await isInstalled()) return null;
    try {
      final dir = await _modelsDir();
      return await rust_ort.runEnKoNmtBatch(
        modelDir: dir.path,
        texts: lines,
        maxNewTokens: 64,
      );
    } catch (e) {
      debugPrint('[Ket5EnKoEngine] Rust ORT error: $e');
      return null;
    }
  }

  Future<void> deleteModel() async {
    rust_ort.unloadRustOrtModelsSync();
    final dir = await _modelsDir();
    if (await dir.exists()) {
      await dir.delete(recursive: true);
    }
  }
}
