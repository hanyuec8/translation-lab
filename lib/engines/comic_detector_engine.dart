import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:flutter_onnxruntime/flutter_onnxruntime.dart';
import 'package:http/http.dart' as http;
import 'package:path_provider/path_provider.dart';

import '../src/rust/api/manga_vision.dart' as rust_vision;
import '../src/rust/api/ml_ops.dart' as rust_ml;
import '../src/rust/api/ort_runner.dart' as rust_ort;

/// 만화 전용 경량 ONNX 말풍선·텍스트 검출기 (`ogkalu/comic-text-and-bubble-detector`, INT8 11.1 MB)
/// - 모든 텐서 변환·필터링·IoU NMS·읽기 순서 정렬 연산은 Rust(`ml_ops.rs`)에서 수행
class ComicDetectorEngine {
  static final ComicDetectorEngine instance = ComicDetectorEngine._internal();
  ComicDetectorEngine._internal();

  static const String _modelUrl =
      'https://huggingface.co/ogkalu/comic-text-and-bubble-detector/resolve/main/detector-v4-s_int8.onnx';
  static const String _modelFilename = 'detector-v4-s_int8.onnx';

  final OnnxRuntime _ort = OnnxRuntime();
  OrtSession? _session;

  Future<Directory> _modelsDir() async {
    final base = await getApplicationSupportDirectory();
    final dir = Directory('${base.path}/comic_detector_v2');
    if (!await dir.exists()) await dir.create(recursive: true);
    return dir;
  }

  Future<bool> isInstalled() async {
    try {
      final dir = await _modelsDir();
      final f = File('${dir.path}/$_modelFilename');
      return await f.exists() && await f.length() > 1024 * 1024;
    } catch (_) {
      return false;
    }
  }

  Future<void> downloadModel({
    void Function(int progress)? onProgress,
  }) async {
    final dir = await _modelsDir();
    final target = File('${dir.path}/$_modelFilename');
    final tmp = File('${target.path}.part');
    final client = http.Client();
    try {
      final streamed = await client.send(http.Request('GET', Uri.parse(_modelUrl)));
      if (streamed.statusCode != 200) {
        throw HttpException('검출 모델 다운로드 실패 (${streamed.statusCode})');
      }
      final total = streamed.contentLength ?? 0;
      var received = 0;
      final sink = tmp.openWrite();
      await for (final chunk in streamed.stream) {
        sink.add(chunk);
        received += chunk.length;
        if (total > 0) {
          onProgress?.call(((received * 100) / total).round().clamp(0, 100));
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

  Future<void> deleteModel() async {
    rust_ort.unloadRustOrtModelsSync();
    await _session?.close();
    _session = null;
    final dir = await _modelsDir();
    if (await dir.exists()) await dir.delete(recursive: true);
  }

  Future<bool> ensureLoaded() async {
    if (_session != null) return true;
    if (!await isInstalled()) return false;
    try {
      final dir = await _modelsDir();
      try {
        _session = await _ort.createSession(
          '${dir.path}/$_modelFilename',
          options: OrtSessionOptions(
            providers: [OrtProvider.XNNPACK, OrtProvider.CPU],
            intraOpNumThreads: 4,
          ),
        );
      } catch (_) {
        _session = await _ort.createSession(
          '${dir.path}/$_modelFilename',
          options: OrtSessionOptions(
            providers: [OrtProvider.CPU],
            intraOpNumThreads: 4,
          ),
        );
      }
      return true;
    } catch (e) {
      debugPrint('[ComicDetectorEngine] load error: $e');
      return false;
    }
  }

  Future<List<rust_vision.TextBoxInput>?> detect({
    required Uint8List rgb640Chw,
    required int targetWidth,
    required int targetHeight,
    required String language,
    double textBubbleThreshold = 0.35,
    double textFreeThreshold = 0.55,
  }) async {
    if (rgb640Chw.length < 3 * 640 * 640) return null;
    if (!await isInstalled()) return null;

    // 1순위: 100% Rust 네이티브 ORT 추론 + 후처리 (MethodChannel 0)
    try {
      final dir = await _modelsDir();
      return await rust_ort.runComicDetector(
        modelPath: '${dir.path}/$_modelFilename',
        rgb640Chw: rgb640Chw,
        targetW: targetWidth,
        targetH: targetHeight,
        language: language,
        textBubbleTh: textBubbleThreshold,
        textFreeTh: textFreeThreshold,
      );
    } catch (e) {
      debugPrint('[ComicDetectorEngine] Rust ORT fallback: $e');
    }

    if (!await ensureLoaded()) return null;

    final session = _session!;
    final imgFloat = rust_ml.prepareDetectorTensorSync(rgb640Chw: rgb640Chw);

    final imagesTensor = await OrtValue.fromList(imgFloat, [1, 3, 640, 640]);
    final sizesTensor = await OrtValue.fromList(
      Int64List.fromList([targetWidth, targetHeight]),
      [1, 2],
    );
    Map<String, OrtValue>? outputs;

    try {
      final inNames = session.inputNames;
      final imgKey = inNames.contains('images') ? 'images' : inNames.first;
      final sizeKey = inNames.contains('orig_target_sizes')
          ? 'orig_target_sizes'
          : (inNames.length > 1 ? inNames[1] : 'orig_target_sizes');

      outputs = await session.run({
        imgKey: imagesTensor,
        sizeKey: sizesTensor,
      });

      final labelsVal = outputs['labels'] ?? outputs.values.elementAt(0);
      final boxesVal = outputs['boxes'] ?? outputs.values.elementAt(1);
      final scoresVal = outputs['scores'] ?? outputs.values.elementAt(2);

      final rawLabels = (await labelsVal.asFlattenedList()).cast<num>();
      final rawBoxes = (await boxesVal.asFlattenedList()).cast<num>();
      final rawScores = (await scoresVal.asFlattenedList()).cast<num>();

      final labelsI32 = Int32List(rawLabels.length);
      for (var i = 0; i < rawLabels.length; i++) {
        labelsI32[i] = rawLabels[i].toInt();
      }
      final boxesF32 = Float32List(rawBoxes.length);
      for (var i = 0; i < rawBoxes.length; i++) {
        boxesF32[i] = rawBoxes[i].toDouble();
      }
      final scoresF32 = Float32List(rawScores.length);
      for (var i = 0; i < rawScores.length; i++) {
        scoresF32[i] = rawScores[i].toDouble();
      }

      return rust_ml.postprocessDetectorBoxesSync(
        labels: labelsI32,
        boxes: boxesF32,
        scores: scoresF32,
        targetW: targetWidth,
        targetH: targetHeight,
        language: language,
        textBubbleTh: textBubbleThreshold,
        textFreeTh: textFreeThreshold,
      );
    } catch (e) {
      debugPrint('[ComicDetectorEngine] detect error: $e');
      return null;
    } finally {
      await imagesTensor.dispose();
      await sizesTensor.dispose();
      if (outputs != null) {
        for (final v in outputs.values) {
          await v.dispose();
        }
      }
    }
  }
}
