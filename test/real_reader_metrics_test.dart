import 'dart:ui';

import 'package:flutter_test/flutter_test.dart';
import 'package:translation_lab_v2/benchmark/real_reader_metrics.dart';
import 'package:translation_lab_v2/engines/pipeline_service.dart';

void main() {
  test('RealReaderSummary aggregates all main-screen timing & resource averages and builds JSON payload', () {
    final rec1 = RealReaderPageRecord(
      pageNumber: 1,
      assetPath: 'assets/testimage/manga_real/000.webp',
      cacheHit: false,
      waitMs: 1200.0,
      turnDelayMs: 0,
      report: const LabPageReport(
        bubbles: [
          LabBubbleResult(
            normalizedRect: Rect.fromLTWH(0.1, 0.2, 0.3, 0.4),
            originalText: 'おはよう',
            translatedText: '안녕',
            ocrEngine: 'Manga-OCR',
            translatorEngine: 'HY-MT1.5 1.6B (HTP)',
          ),
        ],
        detectedRawBoxes: 2,
        imageWidth: 1000,
        imageHeight: 1400,
        timing: StageTiming(
          preprocessMs: 20,
          detectMs: 100,
          ocrMs: 400,
          translateMs: 1000,
          firstBubbleMs: 600,
          recoveredCount: 1,
          waveCount: 3,
          usedStreaming: true,
          resourceSummary: 'CPU 20%(1.6/8) · GPU 10%,400MHz · NPU HTP(32층 활성) · 60.0 c/s · RAM 260MB(RSS 360MB)',
          cpuUtilPct: 20,
          cpuCoresUsed: 1.6,
          cpuTotalCores: 8,
          gpuBusyPct: 10,
          gpuClockMhz: 400,
          activeBackend: 'htp',
          offloadedLayers: 32,
          charsPerSec: 60.0,
          ramAnonMb: 260,
          ramRssMb: 360,
        ),
      ),
    );

    final rec2 = RealReaderPageRecord(
      pageNumber: 2,
      assetPath: 'assets/testimage/manga_real/001.webp',
      cacheHit: true,
      waitMs: 40.0,
      turnDelayMs: 90,
      report: const LabPageReport(
        bubbles: [
          LabBubbleResult(
            normalizedRect: Rect.fromLTWH(0.2, 0.2, 0.2, 0.2),
            originalText: 'ありがとう',
            translatedText: '고마워',
            ocrEngine: 'Manga-OCR',
            translatorEngine: 'HY-MT1.5 1.6B (HTP)',
          ),
          LabBubbleResult(
            normalizedRect: Rect.fromLTWH(0.5, 0.5, 0.2, 0.2),
            originalText: 'うん',
            translatedText: '응',
            ocrEngine: 'Manga-OCR',
            translatorEngine: 'Fast-Path',
          ),
        ],
        detectedRawBoxes: 2,
        imageWidth: 1000,
        imageHeight: 1400,
        timing: StageTiming(
          preprocessMs: 30,
          detectMs: 140,
          ocrMs: 500,
          translateMs: 1200,
          firstBubbleMs: 800,
          recoveredCount: 0,
          waveCount: 3,
          usedStreaming: true,
          resourceSummary: 'CPU 30%(2.4/8) · GPU 20%,500MHz · NPU HTP(32층 활성) · 80.0 c/s · RAM 300MB(RSS 420MB)',
          cpuUtilPct: 30,
          cpuCoresUsed: 2.4,
          cpuTotalCores: 8,
          gpuBusyPct: 20,
          gpuClockMhz: 500,
          activeBackend: 'htp',
          offloadedLayers: 32,
          charsPerSec: 80.0,
          ramAnonMb: 300,
          ramRssMb: 420,
        ),
      ),
    );

    final payload = RealReaderSummary.buildExportPayload(
      records: [rec2, rec1],
      labPatchVersion: 31,
      tierOverride: 'tier1',
      backendOverride: 'auto',
      lastActiveBackend: 'htp',
      lastOffloadedLayers: 32,
      generatedAt: DateTime.utc(2026, 12, 13, 1, 0, 0),
    );

    final summary = payload['summary'] as Map<String, dynamic>;
    expect(summary['pages_measured'], 2);
    expect(summary['cache_hits'], 1);
    expect(summary['cache_hit_rate_pct'], 50.0);
    expect(summary['total_detected_bubbles'], 4);
    expect(summary['total_translated_bubbles'], 3);
    expect(summary['total_recovered_count'], 1);
    expect(summary['avg_wait_ms'], 620.0);
    expect(summary['avg_preprocess_ms'], 25.0);
    expect(summary['avg_detect_ms'], 120.0);
    expect(summary['avg_ocr_ms'], 450.0);
    expect(summary['avg_translate_ms'], 1100.0);
    expect(summary['avg_first_bubble_ms'], 700.0);
    expect(summary['avg_cpu_util_pct'], 25.0);
    expect(summary['avg_cpu_cores_used'], 2.0);
    expect(summary['avg_gpu_busy_pct'], 15.0);
    expect(summary['avg_gpu_clock_mhz'], 450.0);
    expect(summary['avg_chars_per_sec'], 70.0);
    expect(summary['avg_ram_anon_mb'], 280.0);
    expect(summary['max_ram_anon_mb'], 300);
    expect(summary['avg_ram_rss_mb'], 390.0);
    expect(summary['max_ram_rss_mb'], 420);
    expect(summary['npu_htp_pages'], 2);

    final pages = payload['pages'] as List<dynamic>;
    expect((pages[0] as Map<String, dynamic>)['page'], 1);
    expect((pages[1] as Map<String, dynamic>)['page'], 2);
  });
}
