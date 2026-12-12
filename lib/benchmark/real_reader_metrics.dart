import '../engines/pipeline_service.dart';

/// 20p 실사용 테스트의 개별 페이지 측정 레코드
class RealReaderPageRecord {
  final int pageNumber;
  final String assetPath;
  final bool cacheHit;
  final double waitMs;
  final int turnDelayMs;
  final LabPageReport report;

  const RealReaderPageRecord({
    required this.pageNumber,
    required this.assetPath,
    required this.cacheHit,
    required this.waitMs,
    required this.turnDelayMs,
    required this.report,
  });

  Map<String, dynamic> toJson() {
    final t = report.timing;
    return {
      'page': pageNumber,
      'asset': assetPath,
      'cache_hit': cacheHit,
      'wait_ms': _r2(waitMs),
      'turn_delay_ms': turnDelayMs,
      'detected_raw_boxes': report.detectedRawBoxes,
      'translated_bubbles': report.bubbles.length,
      'timing': {
        'preprocess_ms': _r2(t.preprocessMs),
        'detect_ms': _r2(t.detectMs),
        'ocr_ms': _r2(t.ocrMs),
        'translate_ms': _r2(t.translateMs),
        'total_ms': _r2(t.totalMs),
        'first_bubble_ms': t.firstBubbleMs != null ? _r2(t.firstBubbleMs!) : null,
        'wave_count': t.waveCount,
        'recovered_count': t.recoveredCount,
        'used_streaming': t.usedStreaming,
      },
      'resources': {
        'cpu_util_pct': t.cpuUtilPct != null ? _r1(t.cpuUtilPct!) : null,
        'cpu_cores_used': t.cpuCoresUsed != null ? _r2(t.cpuCoresUsed!) : null,
        'cpu_total_cores': t.cpuTotalCores,
        'gpu_busy_pct': t.gpuBusyPct,
        'gpu_clock_mhz': t.gpuClockMhz,
        'active_backend': t.activeBackend,
        'offloaded_layers': t.offloadedLayers,
        'chars_per_sec': t.charsPerSec != null ? _r1(t.charsPerSec!) : null,
        'ram_anon_mb': t.ramAnonMb,
        'ram_rss_mb': t.ramRssMb,
        'resource_summary': t.resourceSummary,
      },
      'bubbles': [
        for (var bi = 0; bi < report.bubbles.length; bi++)
          {
            'index': bi + 1,
            'is_bubble': report.bubbles[bi].visualStyle != BubbleVisualStyle.floatingCg,
            'visual_style': report.bubbles[bi].visualStyle.name,
            'ocr_text': report.bubbles[bi].originalText,
            'translated_text': report.bubbles[bi].translatedText,
            'ocr_engine': report.bubbles[bi].ocrEngine,
            'translator_engine': report.bubbles[bi].translatorEngine,
            'rect': {
              'x': _r4(report.bubbles[bi].normalizedRect.left),
              'y': _r4(report.bubbles[bi].normalizedRect.top),
              'w': _r4(report.bubbles[bi].normalizedRect.width),
              'h': _r4(report.bubbles[bi].normalizedRect.height),
            },
          },
      ],
    };
  }
}

/// 20p 실사용 테스트 전체 집계 및 평균 모델
class RealReaderSummary {
  final int pagesMeasured;
  final int cacheHits;
  final double cacheHitRatePct;
  final int totalDetectedBubbles;
  final int totalTranslatedBubbles;
  final int totalRecoveredCount;

  final double totalWaitMs;
  final double avgWaitMs;
  final double avgPreprocessMs;
  final double avgDetectMs;
  final double avgOcrMs;
  final double avgTranslateMs;
  final double avgTotalPipelineMs;
  final double? avgFirstBubbleMs;

  final double? avgCpuUtilPct;
  final double? avgCpuCoresUsed;
  final int cpuTotalCores;
  final double? avgGpuBusyPct;
  final double? avgGpuClockMhz;
  final double? avgCharsPerSec;
  final double? avgRamAnonMb;
  final int? maxRamAnonMb;
  final double? avgRamRssMb;
  final int? maxRamRssMb;
  final int npuHtpPages;
  final double? avgOffloadedLayers;

  const RealReaderSummary({
    required this.pagesMeasured,
    required this.cacheHits,
    required this.cacheHitRatePct,
    required this.totalDetectedBubbles,
    required this.totalTranslatedBubbles,
    required this.totalRecoveredCount,
    required this.totalWaitMs,
    required this.avgWaitMs,
    required this.avgPreprocessMs,
    required this.avgDetectMs,
    required this.avgOcrMs,
    required this.avgTranslateMs,
    required this.avgTotalPipelineMs,
    required this.avgFirstBubbleMs,
    required this.avgCpuUtilPct,
    required this.avgCpuCoresUsed,
    required this.cpuTotalCores,
    required this.avgGpuBusyPct,
    required this.avgGpuClockMhz,
    required this.avgCharsPerSec,
    required this.avgRamAnonMb,
    required this.maxRamAnonMb,
    required this.avgRamRssMb,
    required this.maxRamRssMb,
    required this.npuHtpPages,
    required this.avgOffloadedLayers,
  });

  factory RealReaderSummary.fromRecords(List<RealReaderPageRecord> records) {
    if (records.isEmpty) {
      return const RealReaderSummary(
        pagesMeasured: 0,
        cacheHits: 0,
        cacheHitRatePct: 0,
        totalDetectedBubbles: 0,
        totalTranslatedBubbles: 0,
        totalRecoveredCount: 0,
        totalWaitMs: 0,
        avgWaitMs: 0,
        avgPreprocessMs: 0,
        avgDetectMs: 0,
        avgOcrMs: 0,
        avgTranslateMs: 0,
        avgTotalPipelineMs: 0,
        avgFirstBubbleMs: null,
        avgCpuUtilPct: null,
        avgCpuCoresUsed: null,
        cpuTotalCores: 0,
        avgGpuBusyPct: null,
        avgGpuClockMhz: null,
        avgCharsPerSec: null,
        avgRamAnonMb: null,
        maxRamAnonMb: null,
        avgRamRssMb: null,
        maxRamRssMb: null,
        npuHtpPages: 0,
        avgOffloadedLayers: null,
      );
    }

    final n = records.length;
    var cacheHits = 0;
    var totalDetected = 0;
    var totalTranslated = 0;
    var totalRecovered = 0;
    var sumWait = 0.0;
    var sumPre = 0.0;
    var sumDet = 0.0;
    var sumOcr = 0.0;
    var sumTx = 0.0;
    var sumTotal = 0.0;

    final firstBubbles = <double>[];
    final cpuUtils = <double>[];
    final cpuCores = <double>[];
    var totalCores = 0;
    final gpuBusys = <double>[];
    final gpuClocks = <double>[];
    final cpsList = <double>[];
    final ramAnons = <int>[];
    final ramRsss = <int>[];
    var npuHtpPages = 0;
    final layersList = <double>[];

    for (final rec in records) {
      if (rec.cacheHit) cacheHits++;
      totalDetected += rec.report.detectedRawBoxes;
      totalTranslated += rec.report.bubbles.length;
      final t = rec.report.timing;
      totalRecovered += t.recoveredCount;
      sumWait += rec.waitMs;
      sumPre += t.preprocessMs;
      sumDet += t.detectMs;
      sumOcr += t.ocrMs;
      sumTx += t.translateMs;
      sumTotal += t.totalMs;

      if (t.firstBubbleMs != null) firstBubbles.add(t.firstBubbleMs!);
      if (t.cpuUtilPct != null) cpuUtils.add(t.cpuUtilPct!);
      if (t.cpuCoresUsed != null) cpuCores.add(t.cpuCoresUsed!);
      if (t.cpuTotalCores > totalCores) totalCores = t.cpuTotalCores;
      if (t.gpuBusyPct != null) gpuBusys.add(t.gpuBusyPct!.toDouble());
      if (t.gpuClockMhz != null) gpuClocks.add(t.gpuClockMhz!.toDouble());
      if (t.charsPerSec != null && t.charsPerSec! > 0) cpsList.add(t.charsPerSec!);
      if (t.ramAnonMb != null) ramAnons.add(t.ramAnonMb!);
      if (t.ramRssMb != null) ramRsss.add(t.ramRssMb!);
      if (t.activeBackend?.toLowerCase() == 'htp') {
        npuHtpPages++;
      }
      if (t.offloadedLayers > 0) layersList.add(t.offloadedLayers.toDouble());
    }

    return RealReaderSummary(
      pagesMeasured: n,
      cacheHits: cacheHits,
      cacheHitRatePct: (cacheHits * 100.0) / n,
      totalDetectedBubbles: totalDetected,
      totalTranslatedBubbles: totalTranslated,
      totalRecoveredCount: totalRecovered,
      totalWaitMs: sumWait,
      avgWaitMs: sumWait / n,
      avgPreprocessMs: sumPre / n,
      avgDetectMs: sumDet / n,
      avgOcrMs: sumOcr / n,
      avgTranslateMs: sumTx / n,
      avgTotalPipelineMs: sumTotal / n,
      avgFirstBubbleMs: _avgOrNull(firstBubbles),
      avgCpuUtilPct: _avgOrNull(cpuUtils),
      avgCpuCoresUsed: _avgOrNull(cpuCores),
      cpuTotalCores: totalCores,
      avgGpuBusyPct: _avgOrNull(gpuBusys),
      avgGpuClockMhz: _avgOrNull(gpuClocks),
      avgCharsPerSec: _avgOrNull(cpsList),
      avgRamAnonMb: ramAnons.isEmpty
          ? null
          : ramAnons.reduce((a, b) => a + b) / ramAnons.length,
      maxRamAnonMb: ramAnons.isEmpty
          ? null
          : ramAnons.reduce((a, b) => a > b ? a : b),
      avgRamRssMb: ramRsss.isEmpty
          ? null
          : ramRsss.reduce((a, b) => a + b) / ramRsss.length,
      maxRamRssMb: ramRsss.isEmpty
          ? null
          : ramRsss.reduce((a, b) => a > b ? a : b),
      npuHtpPages: npuHtpPages,
      avgOffloadedLayers: _avgOrNull(layersList),
    );
  }

  Map<String, dynamic> toJson() => {
        'pages_measured': pagesMeasured,
        'cache_hits': cacheHits,
        'cache_hit_rate_pct': _r1(cacheHitRatePct),
        'total_detected_bubbles': totalDetectedBubbles,
        'total_translated_bubbles': totalTranslatedBubbles,
        'total_recovered_count': totalRecoveredCount,
        'total_wait_s': _r2(totalWaitMs / 1000.0),
        'avg_wait_ms': _r2(avgWaitMs),
        'avg_preprocess_ms': _r2(avgPreprocessMs),
        'avg_detect_ms': _r2(avgDetectMs),
        'avg_ocr_ms': _r2(avgOcrMs),
        'avg_translate_ms': _r2(avgTranslateMs),
        'avg_total_pipeline_ms': _r2(avgTotalPipelineMs),
        'avg_first_bubble_ms':
            avgFirstBubbleMs != null ? _r2(avgFirstBubbleMs!) : null,
        'avg_cpu_util_pct': avgCpuUtilPct != null ? _r1(avgCpuUtilPct!) : null,
        'avg_cpu_cores_used':
            avgCpuCoresUsed != null ? _r2(avgCpuCoresUsed!) : null,
        'cpu_total_cores': cpuTotalCores,
        'avg_gpu_busy_pct': avgGpuBusyPct != null ? _r1(avgGpuBusyPct!) : null,
        'avg_gpu_clock_mhz':
            avgGpuClockMhz != null ? _r1(avgGpuClockMhz!) : null,
        'avg_chars_per_sec': avgCharsPerSec != null ? _r1(avgCharsPerSec!) : null,
        'avg_ram_anon_mb': avgRamAnonMb != null ? _r1(avgRamAnonMb!) : null,
        'max_ram_anon_mb': maxRamAnonMb,
        'avg_ram_rss_mb': avgRamRssMb != null ? _r1(avgRamRssMb!) : null,
        'max_ram_rss_mb': maxRamRssMb,
        'npu_htp_pages': npuHtpPages,
        'avg_offloaded_layers':
            avgOffloadedLayers != null ? _r1(avgOffloadedLayers!) : null,
      };

  static Map<String, dynamic> buildExportPayload({
    required List<RealReaderPageRecord> records,
    required int labPatchVersion,
    required String? tierOverride,
    required String backendOverride,
    required String? lastActiveBackend,
    required int lastOffloadedLayers,
    DateTime? generatedAt,
  }) {
    final sorted = List<RealReaderPageRecord>.from(records)
      ..sort((a, b) => a.pageNumber.compareTo(b.pageNumber));
    final summary = RealReaderSummary.fromRecords(sorted);
    return {
      'generated_at': (generatedAt ?? DateTime.now()).toIso8601String(),
      'lab_patch_version': labPatchVersion,
      'runtime_config': {
        'tier_override': tierOverride ?? 'auto',
        'backend_override': backendOverride,
        'last_active_backend': lastActiveBackend,
        'last_offloaded_layers': lastOffloadedLayers,
      },
      'summary': summary.toJson(),
      'total_pages': sorted.length,
      'pages': [for (final r in sorted) r.toJson()],
    };
  }
}

double? _avgOrNull(List<double> values) {
  if (values.isEmpty) return null;
  var s = 0.0;
  for (final v in values) {
    s += v;
  }
  return s / values.length;
}

double _r1(double v) => double.parse(v.toStringAsFixed(1));
double _r2(double v) => double.parse(v.toStringAsFixed(2));
double _r4(double v) => double.parse(v.toStringAsFixed(4));
