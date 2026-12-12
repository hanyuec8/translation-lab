import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:path_provider/path_provider.dart';

import '../benchmark/real_reader_metrics.dart';
import '../engines/llama_jako_engine.dart';
import '../engines/pipeline_service.dart';
import 'lab_home_screen.dart';

class RealReaderTestPage extends StatefulWidget {
  const RealReaderTestPage({super.key});

  @override
  State<RealReaderTestPage> createState() => _RealReaderTestPageState();
}

class _RealReaderTestPageState extends State<RealReaderTestPage> {
  static final List<String> _pages = List.generate(
    20,
    (i) => 'assets/testimage/manga_real/${i.toString().padLeft(3, '0')}.webp',
  );

  final math.Random _rng = math.Random();
  final Map<int, RealReaderPageRecord> _recordsByPage = {};

  int _pageIdx = 0;
  bool _loading = false;
  bool _autoRunning = false;
  bool _exporting = false;
  bool _showOriginal = false;
  LabPageReport? _report;
  String _status = '준비됨 · 재생 버튼을 누르면 20p 실사용 테스트를 시작합니다';

  int _testedCount = 0;
  double _sumWaitMs = 0;
  int _lastDelayMs = 0;

  @override
  void initState() {
    super.initState();
    _loadPage(0);
  }

  @override
  void dispose() {
    _autoRunning = false;
    super.dispose();
  }

  /// 50ms ~ 200ms 범위에서 짧은 시간(50~100ms) 쪽으로 살짝 치우친 랜덤 딜레이
  int _nextBiasedDelayMs() {
    final u = _rng.nextDouble();
    return 50 + (u * u * 150).round();
  }

  Future<RealReaderPageRecord?> _loadPage(
    int idx, {
    bool forceRefresh = false,
    int turnDelayMs = 0,
  }) async {
    final path = _pages[idx];
    final wasCached = !forceRefresh && PipelineService.instance.isCached('ja', path);
    if (!wasCached) {
      setState(() {
        _pageIdx = idx;
        _loading = true;
        _report = null;
        _status = 'P${idx + 1}/20 번역 중...';
      });
    } else {
      setState(() {
        _pageIdx = idx;
      });
    }

    final waitWatch = Stopwatch()..start();
    try {
      final data = await rootBundle.load(path);
      final bytes = data.buffer.asUint8List(data.offsetInBytes, data.lengthInBytes);
      final report = await PipelineService.instance.processBytes(
        imageBytes: bytes,
        language: 'ja',
        cacheKey: path,
        forceRefresh: forceRefresh,
        onProgress: (partial) {
          if (!mounted || _pageIdx != idx) return;
          final pt = partial.timing;
          setState(() {
            _report = partial;
            final firstStr = pt.firstBubbleMs != null
                ? ' · 첫표시 ${pt.firstBubbleMs!.toStringAsFixed(0)}ms'
                : '';
            _status =
                'P${idx + 1}/20 · 스트리밍 ${partial.bubbles.length}/${partial.detectedRawBoxes}$firstStr';
          });
        },
      );
      waitWatch.stop();
      if (!mounted || _pageIdx != idx) return null;

      final waitMs = waitWatch.elapsedMicroseconds / 1000.0;
      _testedCount++;
      _sumWaitMs += waitMs;

      final record = RealReaderPageRecord(
        pageNumber: idx + 1,
        assetPath: path,
        cacheHit: wasCached,
        waitMs: waitMs,
        turnDelayMs: turnDelayMs,
        report: report,
      );
      _recordsByPage[idx] = record;

      final t = report.timing;
      setState(() {
        _loading = false;
        _report = report;
        final avgWait = (_sumWaitMs / _testedCount).toStringAsFixed(0);
        final resLine = t.resourceSummary.isNotEmpty ? '\n자원: ${t.resourceSummary}' : '';
        _status =
            'P${idx + 1}/20 (${_recordsByPage.length}/20 수집) · '
            '${wasCached ? "Prefetch" : "실시간"} ${waitMs.toStringAsFixed(0)}ms(평균 ${avgWait}ms) · '
            '말풍선 ${report.bubbles.length}/${report.detectedRawBoxes} · '
            '전처리 ${t.preprocessMs.toStringAsFixed(0)} · 검출 ${t.detectMs.toStringAsFixed(0)} · '
            'OCR ${t.ocrMs.toStringAsFixed(0)} · 번역 ${t.translateMs.toStringAsFixed(0)}ms$resLine';
      });
      unawaited(_prefetchNextPages(idx));
      return record;
    } catch (e) {
      if (!mounted) return null;
      setState(() {
        _loading = false;
        _status = '오류(P${idx + 1}): $e';
      });
      return null;
    }
  }

  Future<void> _prefetchNextPages(int curIdx) async {
    for (final offset in const [1, 2]) {
      final nextIdx = curIdx + offset;
      if (nextIdx >= _pages.length) continue;
      final path = _pages[nextIdx];
      if (PipelineService.instance.isCached('ja', path)) continue;
      try {
        final data = await rootBundle.load(path);
        final bytes = data.buffer.asUint8List(data.offsetInBytes, data.lengthInBytes);
        await PipelineService.instance.prefetchBytes(
          imageBytes: bytes,
          language: 'ja',
          cacheKey: path,
        );
      } catch (_) {}
    }
  }

  Future<void> _toggleAutoRun() async {
    if (_autoRunning) {
      setState(() => _autoRunning = false);
      return;
    }
    PipelineService.instance.clearCache();
    setState(() {
      _autoRunning = true;
      _recordsByPage.clear();
      _pageIdx = 0;
      _testedCount = 0;
      _sumWaitMs = 0;
      _lastDelayMs = 0;
    });

    for (var i = 0; i < _pages.length; i++) {
      if (!mounted || !_autoRunning) break;
      await _loadPage(i, turnDelayMs: i == 0 ? 0 : _lastDelayMs);
      if (!mounted || !_autoRunning) break;
      if (i + 1 < _pages.length) {
        final delayMs = _nextBiasedDelayMs();
        _lastDelayMs = delayMs;
        await Future.delayed(Duration(milliseconds: delayMs));
      }
    }

    if (!mounted) return;
    final summary = RealReaderSummary.fromRecords(_recordsByPage.values.toList());
    final completedAll = _recordsByPage.length == _pages.length;
    setState(() {
      _autoRunning = false;
      _status =
          '20p 테스트 완료 (${summary.pagesMeasured}/20) · 적중 ${summary.cacheHits}/${summary.pagesMeasured} · '
          '평균 대기 ${summary.avgWaitMs.toStringAsFixed(0)}ms · '
          'OCR ${summary.avgOcrMs.toStringAsFixed(0)}ms · 번역 ${summary.avgTranslateMs.toStringAsFixed(0)}ms'
          '${summary.avgCharsPerSec != null ? " · ${summary.avgCharsPerSec!.toStringAsFixed(1)} c/s" : ""}';
    });
    if (completedAll && mounted) {
      await _showSummaryDialog();
    }
  }

  String _formatSummaryText(RealReaderSummary s) {
    final lines = <String>[
      '측정 페이지: ${s.pagesMeasured}/20 (Prefetch 적중 ${s.cacheHits}/${s.pagesMeasured}, ${s.cacheHitRatePct.toStringAsFixed(1)}%)',
      '말풍선 합계: ${s.totalTranslatedBubbles}/${s.totalDetectedBubbles} · 복구 ${s.totalRecoveredCount}건',
      '',
      '[타이밍 평균]',
      '• 체감 대기: ${s.avgWaitMs.toStringAsFixed(1)}ms (총 ${(s.totalWaitMs / 1000).toStringAsFixed(2)}s)',
      '• 전처리: ${s.avgPreprocessMs.toStringAsFixed(1)}ms',
      '• 검출: ${s.avgDetectMs.toStringAsFixed(1)}ms',
      '• OCR: ${s.avgOcrMs.toStringAsFixed(1)}ms',
      '• 번역: ${s.avgTranslateMs.toStringAsFixed(1)}ms',
      '• 파이프라인 합계: ${s.avgTotalPipelineMs.toStringAsFixed(1)}ms',
      if (s.avgFirstBubbleMs != null)
        '• 첫표시(스트리밍): ${s.avgFirstBubbleMs!.toStringAsFixed(1)}ms',
      '',
      '[자원 · 가속기 평균]',
      if (s.avgCpuUtilPct != null)
        '• CPU: ${s.avgCpuUtilPct!.toStringAsFixed(1)}% (${s.avgCpuCoresUsed?.toStringAsFixed(2) ?? "-"} / ${s.cpuTotalCores}코어)',
      if (s.avgGpuBusyPct != null)
        '• GPU: ${s.avgGpuBusyPct!.toStringAsFixed(1)}%${s.avgGpuClockMhz != null ? " (${s.avgGpuClockMhz!.toStringAsFixed(0)}MHz)" : ""}',
      '• NPU HTP 활성: ${s.npuHtpPages}/${s.pagesMeasured}p${s.avgOffloadedLayers != null ? " (평균 ${s.avgOffloadedLayers!.toStringAsFixed(0)}층)" : ""}',
      if (s.avgCharsPerSec != null)
        '• 번역 속도: ${s.avgCharsPerSec!.toStringAsFixed(1)} c/s',
      if (s.avgRamAnonMb != null)
        '• RAM: 평균 ${s.avgRamAnonMb!.toStringAsFixed(0)}MB / 최대 ${s.maxRamAnonMb}MB',
      if (s.avgRamRssMb != null)
        '• RSS: 평균 ${s.avgRamRssMb!.toStringAsFixed(0)}MB / 최대 ${s.maxRamRssMb}MB',
    ];
    return lines.join('\n');
  }

  Future<void> _showSummaryDialog() async {
    if (_recordsByPage.isEmpty) {
      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(content: Text('수집된 페이지가 없습니다. 먼저 20p 테스트를 실행해 주세요.')),
      );
      return;
    }
    final summary = RealReaderSummary.fromRecords(_recordsByPage.values.toList());
    final text = _formatSummaryText(summary);
    await showDialog<void>(
      context: context,
      builder: (ctx) => AlertDialog(
        backgroundColor: const Color(0xFF18181E),
        title: Text(
          '20p 실사용 집계 (${summary.pagesMeasured}/20)',
          style: const TextStyle(fontSize: 15),
        ),
        content: SingleChildScrollView(
          child: SelectableText(
            text,
            style: const TextStyle(fontSize: 12, height: 1.45),
          ),
        ),
        actions: [
          TextButton(
            onPressed: () {
              Navigator.of(ctx).pop();
              _exportJsonReport();
            },
            child: const Text('JSON 내보내기'),
          ),
          TextButton(
            onPressed: () => Navigator.of(ctx).pop(),
            child: const Text('닫기'),
          ),
        ],
      ),
    );
  }

  Future<void> _exportJsonReport() async {
    if (_exporting || _autoRunning) return;
    setState(() {
      _exporting = true;
      _status = '20p JSON 리포트 생성 중 (${_recordsByPage.length}/20)...';
    });

    try {
      // 아직 측정되지 않은 페이지가 있으면 나머지만 마저 측정해 20p 전체 완성
      for (var i = 0; i < _pages.length; i++) {
        if (_recordsByPage.containsKey(i)) continue;
        if (!mounted) return;
        setState(() => _status = '미측정 페이지 수집 중 (${i + 1}/20)...');
        final path = _pages[i];
        final wasCached = PipelineService.instance.isCached('ja', path);
        final waitWatch = Stopwatch()..start();
        final data = await rootBundle.load(path);
        final bytes = data.buffer.asUint8List(data.offsetInBytes, data.lengthInBytes);
        final report = await PipelineService.instance.processBytes(
          imageBytes: bytes,
          language: 'ja',
          cacheKey: path,
          forceRefresh: false,
        );
        waitWatch.stop();
        _recordsByPage[i] = RealReaderPageRecord(
          pageNumber: i + 1,
          assetPath: path,
          cacheHit: wasCached,
          waitMs: waitWatch.elapsedMicroseconds / 1000.0,
          turnDelayMs: 0,
          report: report,
        );
      }

      final llama = LlamaJaKoEngine.instance;
      final records = _recordsByPage.values.toList();
      final payload = RealReaderSummary.buildExportPayload(
        records: records,
        labPatchVersion: kLabPatchVersion,
        tierOverride: llama.tierOverride?.id,
        backendOverride: llama.backendOverride.id,
        lastActiveBackend: llama.lastActiveBackend,
        lastOffloadedLayers: llama.lastOffloadedLayers,
      );
      final summary = RealReaderSummary.fromRecords(records);
      final jsonStr = const JsonEncoder.withIndent('  ').convert(payload);

      final savedPaths = <String>[];
      final supportDir = await getApplicationSupportDirectory();
      final outFile = File('${supportDir.path}/real_reader_20p_report.json');
      await outFile.writeAsString(jsonStr, flush: true);
      savedPaths.add(outFile.path);

      try {
        final extDir = await getExternalStorageDirectory();
        if (extDir != null) {
          final ts = DateTime.now()
              .toIso8601String()
              .replaceAll(':', '')
              .replaceAll('-', '')
              .split('.')
              .first;
          final extFile = File('${extDir.path}/real_reader_20p_$ts.json');
          await extFile.writeAsString(jsonStr, flush: true);
          savedPaths.add(extFile.path);
        }
      } catch (_) {}

      await Clipboard.setData(ClipboardData(text: jsonStr));

      if (!mounted) return;
      setState(() {
        _exporting = false;
        _status = '20p JSON 저장 및 클립보드 복사 완료 (${outFile.path})';
      });
      await showDialog<void>(
        context: context,
        builder: (ctx) => AlertDialog(
          backgroundColor: const Color(0xFF18181E),
          title: const Text('20p JSON 내보내기 완료', style: TextStyle(fontSize: 15)),
          content: SingleChildScrollView(
            child: SelectableText(
              '${_formatSummaryText(summary)}\n\n'
              '[저장 경로 (클립보드 복사됨)]\n${savedPaths.join('\n')}',
              style: const TextStyle(fontSize: 11.5, height: 1.45),
            ),
          ),
          actions: [
            TextButton(
              onPressed: () => Navigator.of(ctx).pop(),
              child: const Text('확인'),
            ),
          ],
        ),
      );
    } catch (e) {
      if (!mounted) return;
      setState(() {
        _exporting = false;
        _status = 'JSON 내보내기 오류: $e';
      });
    }
  }

  @override
  Widget build(BuildContext context) {
    final path = _pages[_pageIdx];
    final bubbles = _report?.bubbles ?? const <LabBubbleResult>[];

    return Scaffold(
      backgroundColor: Colors.black,
      appBar: AppBar(
        backgroundColor: const Color(0xFF121216),
        title: Text(
          '실사용 20p 테스트 · P${_pageIdx + 1}/20 (${_recordsByPage.length}/20)',
          style: const TextStyle(fontSize: 14),
        ),
        actions: [
          IconButton(
            icon: const Icon(Icons.analytics_outlined, color: Colors.lightBlueAccent),
            tooltip: '수집 평균 요약 보기',
            onPressed: (_exporting || _autoRunning) ? null : _showSummaryDialog,
          ),
          IconButton(
            icon: _exporting
                ? const SizedBox(
                    width: 18,
                    height: 18,
                    child: CircularProgressIndicator(strokeWidth: 2),
                  )
                : const Icon(Icons.file_download_outlined, color: Colors.amberAccent),
            tooltip: '20p 결과+평균 JSON 내보내기',
            onPressed: (_exporting || _autoRunning) ? null : _exportJsonReport,
          ),
          IconButton(
            icon: Icon(
              _autoRunning ? Icons.pause_circle_filled : Icons.play_circle_fill,
              color: Colors.tealAccent,
            ),
            tooltip: _autoRunning ? '일시정지' : '20p 자동테스트 시작 (캐시 초기화)',
            onPressed: _exporting ? null : _toggleAutoRun,
          ),
        ],
      ),
      body: Column(
        children: [
          Expanded(
            child: LayoutBuilder(
              builder: (context, constraints) {
                final imgW = (_report?.imageWidth ?? 1).toDouble();
                final imgH = (_report?.imageHeight ?? 1).toDouble();
                final boxW = constraints.maxWidth;
                final boxH = constraints.maxHeight;
                final scale = math.min(boxW / imgW, boxH / imgH);
                final renderW = imgW * scale;
                final renderH = imgH * scale;
                final offsetX = (boxW - renderW) / 2.0;
                final offsetY = (boxH - renderH) / 2.0;

                return Stack(
                  fit: StackFit.expand,
                  children: [
                    Image.asset(path, fit: BoxFit.contain),
                    for (final b in bubbles)
                      ...buildBubbleOverlays(
                        bubble: b,
                        offsetX: offsetX,
                        offsetY: offsetY,
                        renderW: renderW,
                        renderH: renderH,
                        showOriginal: _showOriginal,
                        showBoxes: false,
                      ),
                    if (_loading && bubbles.isEmpty)
                      const Center(child: CircularProgressIndicator())
                    else if (_loading)
                      Positioned(
                        top: 8,
                        right: 8,
                        child: Container(
                          padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
                          decoration: BoxDecoration(
                            color: Colors.black.withValues(alpha: 0.72),
                            borderRadius: BorderRadius.circular(12),
                          ),
                          child: Row(
                            mainAxisSize: MainAxisSize.min,
                            children: [
                              const SizedBox(
                                width: 11,
                                height: 11,
                                child: CircularProgressIndicator(strokeWidth: 1.8),
                              ),
                              const SizedBox(width: 6),
                              Text(
                                '번역 중 ${bubbles.length}/${_report?.detectedRawBoxes ?? 0}',
                                style: const TextStyle(fontSize: 10, color: Colors.tealAccent),
                              ),
                            ],
                          ),
                        ),
                      ),
                  ],
                );
              },
            ),
          ),
          Container(
            color: const Color(0xFF121216),
            padding: const EdgeInsets.fromLTRB(10, 8, 10, 8),
            child: SafeArea(
              top: false,
              child: Column(
                mainAxisSize: MainAxisSize.min,
                children: [
                  Container(
                    width: double.infinity,
                    padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
                    decoration: BoxDecoration(
                      color: const Color(0xFF1B1B22),
                      borderRadius: BorderRadius.circular(8),
                    ),
                    child: Text(
                      _status,
                      style: const TextStyle(fontSize: 11, color: Colors.white70),
                      maxLines: 3,
                      overflow: TextOverflow.ellipsis,
                    ),
                  ),
                  const SizedBox(height: 8),
                  Row(
                    children: [
                      IconButton.filledTonal(
                        onPressed: (!_autoRunning && _pageIdx > 0)
                            ? () => _loadPage(_pageIdx - 1)
                            : null,
                        icon: const Icon(Icons.chevron_left),
                      ),
                      const SizedBox(width: 6),
                      Expanded(
                        child: OutlinedButton(
                          onPressed: () => setState(() => _showOriginal = !_showOriginal),
                          child: Text(_showOriginal ? '원문 보기' : '번역 보기'),
                        ),
                      ),
                      const SizedBox(width: 6),
                      FilledButton.icon(
                        onPressed: _toggleAutoRun,
                        icon: Icon(_autoRunning ? Icons.stop : Icons.play_arrow, size: 18),
                        label: Text(_autoRunning ? '중지' : '20p 자동테스트'),
                      ),
                      const SizedBox(width: 6),
                      IconButton.filledTonal(
                        onPressed: (!_autoRunning && _pageIdx < _pages.length - 1)
                            ? () => _loadPage(_pageIdx + 1)
                            : null,
                        icon: const Icon(Icons.chevron_right),
                      ),
                    ],
                  ),
                ],
              ),
            ),
          ),
        ],
      ),
    );
  }
}
