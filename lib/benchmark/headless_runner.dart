import 'dart:convert';
import 'package:flutter/services.dart';

import '../engines/pipeline_service.dart';

class BenchmarkSample {
  final String title;
  final String language;
  final String assetPath;

  const BenchmarkSample({
    required this.title,
    required this.language,
    required this.assetPath,
  });

  static const List<BenchmarkSample> all = [
    BenchmarkSample(title: 'JA 1', language: 'ja', assetPath: 'assets/testimage/japanese/Screenshot_20261031_155558.png'),
    BenchmarkSample(title: 'JA 2', language: 'ja', assetPath: 'assets/testimage/japanese/Screenshot_20261031_155659.png'),
    BenchmarkSample(title: 'JA 3', language: 'ja', assetPath: 'assets/testimage/japanese/Screenshot_20261031_155709.png'),
    BenchmarkSample(title: 'CG 1', language: 'ja', assetPath: 'assets/testimage/japanese/artist_cg_01.jpg'),
    BenchmarkSample(title: 'EN 1', language: 'en', assetPath: 'assets/testimage/english/Screenshot_20261031_155442.png'),
    BenchmarkSample(title: 'EN 2', language: 'en', assetPath: 'assets/testimage/english/Screenshot_20261031_155455.png'),
    BenchmarkSample(title: 'EN 3', language: 'en', assetPath: 'assets/testimage/english/Screenshot_20261031_155505.png'),
    BenchmarkSample(title: 'ZH 1', language: 'zh', assetPath: 'assets/testimage/chinese/Screenshot_20261031_155144.png'),
    BenchmarkSample(title: 'ZH 2', language: 'zh', assetPath: 'assets/testimage/chinese/Screenshot_20261031_155147.png'),
    BenchmarkSample(title: 'ZH 3', language: 'zh', assetPath: 'assets/testimage/chinese/Screenshot_20261031_155150.png'),
  ];
}

class HeadlessBenchmarkRunner {
  static Future<String> runAllAsJson({
    void Function(int current, int total, String title)? onProgress,
  }) async {
    final rows = <Map<String, dynamic>>[];
    var sumPre = 0.0;
    var sumDet = 0.0;
    var sumOcr = 0.0;
    var sumTx = 0.0;

    for (var i = 0; i < BenchmarkSample.all.length; i++) {
      final s = BenchmarkSample.all[i];
      onProgress?.call(i + 1, BenchmarkSample.all.length, s.title);
      final data = await rootBundle.load(s.assetPath);
      final bytes = data.buffer.asUint8List(data.offsetInBytes, data.lengthInBytes);
      final report = await PipelineService.instance.processBytes(
        imageBytes: bytes,
        language: s.language,
      );

      sumPre += report.timing.preprocessMs;
      sumDet += report.timing.detectMs;
      sumOcr += report.timing.ocrMs;
      sumTx += report.timing.translateMs;

      rows.add({
        'sample': s.title,
        'language': s.language,
        'detected_boxes': report.detectedRawBoxes,
        'recognized_bubbles': report.bubbles.length,
        'preprocess_ms': double.parse(report.timing.preprocessMs.toStringAsFixed(1)),
        'detect_ms': double.parse(report.timing.detectMs.toStringAsFixed(1)),
        'ocr_ms': double.parse(report.timing.ocrMs.toStringAsFixed(1)),
        'translate_ms': double.parse(report.timing.translateMs.toStringAsFixed(1)),
      });
    }

    final n = BenchmarkSample.all.length;
    return const JsonEncoder.withIndent('  ').convert({
      'avg_preprocess_ms': double.parse((sumPre / n).toStringAsFixed(1)),
      'avg_detect_ms': double.parse((sumDet / n).toStringAsFixed(1)),
      'avg_ocr_ms': double.parse((sumOcr / n).toStringAsFixed(1)),
      'avg_translate_ms': double.parse((sumTx / n).toStringAsFixed(1)),
      'avg_total_ms': double.parse(((sumPre + sumDet + sumOcr + sumTx) / n).toStringAsFixed(1)),
      'samples': rows,
    });
  }
}
