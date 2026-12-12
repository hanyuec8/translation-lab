import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:flutter_onnxruntime/flutter_onnxruntime.dart';
import 'package:http/http.dart' as http;
import 'package:path_provider/path_provider.dart';

import '../src/rust/api/manga_vision.dart' as rust_vision;
import '../src/rust/api/ml_ops.dart' as rust_ml;
import '../src/rust/api/ort_advanced.dart' as rust_adv;

class PpOcrSpec {
  final String id;
  final String name;
  final String sizeLabel;
  final String modelUrl;
  final String dictUrl;
  final String modelFilename;
  final String dictFilename;

  const PpOcrSpec({
    required this.id,
    required this.name,
    required this.sizeLabel,
    required this.modelUrl,
    required this.dictUrl,
    required this.modelFilename,
    required this.dictFilename,
  });

  static const PpOcrSpec en = PpOcrSpec(
    id: 'ppocr_v5_en',
    name: '영어 전용: PP-OCRv5 English ONNX',
    sizeLabel: '7.5 MB',
    modelUrl:
        'https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/english/rec.onnx',
    dictUrl:
        'https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/english/dict.txt',
    modelFilename: 'ppocr_v5_en_rec.onnx',
    dictFilename: 'ppocr_v5_en_dict.txt',
  );

  static const PpOcrSpec zh = PpOcrSpec(
    id: 'ppocr_v5_zh',
    name: '중국어 전용: PP-OCRv5 Mobile ZH ONNX',
    sizeLabel: '15.9 MB',
    modelUrl:
        'https://huggingface.co/breezedeus/cnocr-ppocr-ch_PP-OCRv5/resolve/main/ch_PP-OCRv5_rec_infer.onnx',
    dictUrl:
        'https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/chinese/dict.txt',
    modelFilename: 'ppocr_v5_zh_mobile_rec.onnx',
    dictFilename: 'ppocr_v5_zh_dict.txt',
  );

  static const List<PpOcrSpec> all = [en, zh];

  static PpOcrSpec forLanguage(String lang) => lang == 'en' ? en : zh;
}

/// 영어/중국어 전용 PP-OCRv5 ONNX CTC 인식기
/// - 텐서 리사이즈·정규화 및 CTC 디코딩·신뢰도 컷 연산은 100% Rust(`ml_ops.rs`) 수행
class PpOcrV5Engine {
  static final PpOcrV5Engine instance = PpOcrV5Engine._internal();
  PpOcrV5Engine._internal();

  final OnnxRuntime _ort = OnnxRuntime();
  final Map<String, OrtSession> _sessions = {};
  final Map<String, List<String>> _dicts = {};
  final Map<String, int> _inputHeights = {};

  Future<Directory> _modelsDir() async {
    final base = await getApplicationSupportDirectory();
    final dir = Directory('${base.path}/ppocr_v5_v2');
    if (!await dir.exists()) await dir.create(recursive: true);
    return dir;
  }

  Future<bool> isInstalled(PpOcrSpec spec) async {
    try {
      final dir = await _modelsDir();
      final mf = File('${dir.path}/${spec.modelFilename}');
      final df = File('${dir.path}/${spec.dictFilename}');
      return await mf.exists() && await df.exists() && await mf.length() > 1024;
    } catch (_) {
      return false;
    }
  }

  Future<void> downloadModel(
    PpOcrSpec spec, {
    void Function(int progress)? onProgress,
  }) async {
    final dir = await _modelsDir();
    final dictResp = await http.get(Uri.parse(spec.dictUrl));
    if (dictResp.statusCode != 200) {
      throw HttpException('사전 다운로드 실패 (${dictResp.statusCode})');
    }
    await File('${dir.path}/${spec.dictFilename}')
        .writeAsBytes(dictResp.bodyBytes, flush: true);

    final client = http.Client();
    final target = File('${dir.path}/${spec.modelFilename}');
    final tmp = File('${target.path}.part');
    try {
      final streamed = await client.send(http.Request('GET', Uri.parse(spec.modelUrl)));
      if (streamed.statusCode != 200) {
        throw HttpException('모델 다운로드 실패 (${streamed.statusCode})');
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
      if (spec.id == 'ppocr_v5_zh') {
        final legacyServer = File('${dir.path}/ppocr_v5_zh_rec.onnx');
        if (await legacyServer.exists()) {
          await legacyServer.delete();
        }
      }
    } finally {
      client.close();
      if (await tmp.exists()) await tmp.delete();
    }
  }

  Future<void> deleteModel(PpOcrSpec spec) async {
    await _sessions.remove(spec.id)?.close();
    _dicts.remove(spec.id);
    _inputHeights.remove(spec.id);
    try {
      rust_adv.unloadPpocrV5Sync();
    } catch (_) {}
    final dir = await _modelsDir();
    final mf = File('${dir.path}/${spec.modelFilename}');
    final df = File('${dir.path}/${spec.dictFilename}');
    if (await mf.exists()) await mf.delete();
    if (await df.exists()) await df.delete();
  }

  Future<bool> _ensureLoaded(PpOcrSpec spec) async {
    if (_sessions.containsKey(spec.id) && _dicts.containsKey(spec.id)) {
      return true;
    }
    if (!await isInstalled(spec)) return false;
    final dir = await _modelsDir();
    _dicts[spec.id] = await File('${dir.path}/${spec.dictFilename}').readAsLines();
    OrtSession session;
    try {
      session = await _ort.createSession(
        '${dir.path}/${spec.modelFilename}',
        options: OrtSessionOptions(
          providers: [OrtProvider.XNNPACK, OrtProvider.CPU],
          intraOpNumThreads: 4,
        ),
      );
    } catch (_) {
      session = await _ort.createSession(
        '${dir.path}/${spec.modelFilename}',
        options: OrtSessionOptions(
          providers: [OrtProvider.CPU],
          intraOpNumThreads: 4,
        ),
      );
    }
    _sessions[spec.id] = session;

    var targetH = 48;
    try {
      final info = await session.getInputInfo();
      if (info.isNotEmpty) {
        final shape = info.first['shape'];
        if (shape is List && shape.length >= 4 && shape[2] is int) {
          final hVal = shape[2] as int;
          if (hVal == 32 || hVal == 48) targetH = hVal;
        }
      }
    } catch (_) {
      targetH = 48;
    }
    _inputHeights[spec.id] = targetH;
    return true;
  }

  /// 페이지 전체 텍스트 줄을 Rust 네이티브 ORT 배치로 일괄 추론 (줄별 MethodChannel 왕복 제거).
  /// Rust ORT 초기화 실패 환경에서는 기존 flutter_onnxruntime 단건 경로로 자동 폴백한다.
  Future<List<String?>> recognizeLumaLinesBatch({
    required List<rust_vision.CleanedLineCrop> lines,
    required String language,
    double minConfidence = 0.55,
  }) async {
    if (lines.isEmpty) return const [];
    final spec = PpOcrSpec.forLanguage(language);
    if (!await isInstalled(spec)) {
      return List<String?>.filled(lines.length, null);
    }
    final dir = await _modelsDir();
    final modelPath = '${dir.path}/${spec.modelFilename}';
    final dictPath = '${dir.path}/${spec.dictFilename}';
    final targetH = _inputHeights[spec.id] ?? 48;
    try {
      return await rust_adv.runPpocrV5Batch(
        modelPath: modelPath,
        dictPath: dictPath,
        lines: lines,
        targetH: targetH,
        minConfidence: minConfidence,
      );
    } catch (e) {
      debugPrint('[PpOcrV5Engine] native Rust batch fallback: $e');
    }

    final fallback = <String?>[];
    for (final lc in lines) {
      fallback.add(
        await recognizeLumaLine(
          lumaBytes: lc.lumaBytes,
          width: lc.width,
          height: lc.height,
          language: language,
          minConfidence: minConfidence,
        ),
      );
    }
    return fallback;
  }

  Future<String?> recognizeLumaLine({
    required Uint8List lumaBytes,
    required int width,
    required int height,
    required String language,
    double minConfidence = 0.55,
  }) async {
    if (width <= 0 || height <= 0 || lumaBytes.length < width * height) {
      return null;
    }
    final spec = PpOcrSpec.forLanguage(language);
    if (!await _ensureLoaded(spec)) return null;

    final session = _sessions[spec.id]!;
    final dict = _dicts[spec.id]!;
    final targetH = _inputHeights[spec.id] ?? 48;

    final prep = rust_ml.preparePpocrLineTensorSync(
      lumaBytes: lumaBytes,
      width: width,
      height: height,
      targetH: targetH,
    );
    if (prep == null) return null;

    final inputName = session.inputNames.isNotEmpty ? session.inputNames.first : 'x';
    final inputTensor = await OrtValue.fromList(
      prep.data,
      [1, 3, prep.targetH, prep.targetW],
    );
    Map<String, OrtValue>? outputs;
    try {
      outputs = await session.run({inputName: inputTensor});
      if (outputs.isEmpty) return null;
      final outTensor = outputs.values.first;
      final shape = outTensor.shape;
      if (shape.length < 3) return null;
      final raw = (await outTensor.asFlattenedList()).cast<num>();
      final logits = Float32List(raw.length);
      for (var i = 0; i < raw.length; i++) {
        logits[i] = raw[i].toDouble();
      }
      return rust_ml.decodePpocrCtcSync(
        logits: logits,
        seqLen: shape[1],
        numClasses: shape[2],
        dict: dict,
        minConfidence: minConfidence,
      );
    } catch (e) {
      debugPrint('[PpOcrV5Engine] inference error: $e');
      return null;
    } finally {
      await inputTensor.dispose();
      if (outputs != null) {
        for (final v in outputs.values) {
          await v.dispose();
        }
      }
    }
  }

  /// 단위 테스트 호환용 순수 CTC 디코더
  static String decodeCtc(List<num> flatLogits, List<int> shape, List<String> dict) {
    if (shape.length < 3 || flatLogits.isEmpty) return '';
    final seqLen = shape[1];
    final numClasses = shape[2];
    final sb = StringBuffer();
    var prevIdx = 0;
    for (var t = 0; t < seqLen; t++) {
      final offset = t * numClasses;
      var bestIdx = 0;
      var bestVal = flatLogits[offset].toDouble();
      for (var c = 1; c < numClasses; c++) {
        final v = flatLogits[offset + c].toDouble();
        if (v > bestVal) {
          bestVal = v;
          bestIdx = c;
        }
      }
      if (bestIdx != 0 && bestIdx != prevIdx) {
        final dictIdx = bestIdx - 1;
        if (dictIdx >= 0 && dictIdx < dict.length) {
          sb.write(dict[dictIdx]);
        } else if (dictIdx == dict.length) {
          sb.write(' ');
        }
      }
      prevIdx = bestIdx;
    }
    return sb.toString().trim();
  }
}
