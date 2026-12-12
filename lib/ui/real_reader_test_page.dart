import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:path_provider/path_provider.dart';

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
  int _pageIdx = 0;
  bool _loading = false;
  bool _autoRunning = false;
  bool _exporting = false;
  bool _showOriginal = false;
  LabPageReport? _report;
  String _status = '준비됨 · 재생 버튼을 누르면 20p 실사용 테스트를 시작합니다';

  int _testedCount = 0;
  int _cacheHits = 0;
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

  Future<void> _loadPage(int idx, {bool forceRefresh = false}) async {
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
      if (!mounted || _pageIdx != idx) return;

      final waitMs = waitWatch.elapsedMicroseconds / 1000.0;
      _testedCount++;
      if (wasCached) _cacheHits++;
      _sumWaitMs += waitMs;

      final t = report.timing;
      setState(() {
        _loading = false;
        _report = report;
        final avgWait = (_sumWaitMs / _testedCount).toStringAsFixed(0);
        final resLine = t.resourceSummary.isNotEmpty ? '\n자원: ${t.resourceSummary}' : '';
        _status =
            'P${idx + 1}/20 · ${wasCached ? "Prefetch 적중" : "실시간"} · '
            '대기 ${waitMs.toStringAsFixed(0)}ms (평균 ${avgWait}ms) · '
            'OCR ${t.ocrMs.toStringAsFixed(0)}ms · 번역 ${t.translateMs.toStringAsFixed(0)}ms'
            '${_lastDelayMs > 0 ? " · 넘김딜레이 ${_lastDelayMs}ms" : ""}$resLine';
      });
      unawaited(_prefetchNextPages(idx));
    } catch (e) {
      if (!mounted) return;
      setState(() {
        _loading = false;
        _status = '오류(P${idx + 1}): $e';
      });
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
    setState(() {
      _autoRunning = true;
      _testedCount = 0;
      _cacheHits = 0;
      _sumWaitMs = 0;
      _lastDelayMs = 0;
    });

    for (var i = _pageIdx; i < _pages.length; i++) {
      if (!mounted || !_autoRunning) break;
      await _loadPage(i);
      if (!mounted || !_autoRunning) break;
      if (i + 1 < _pages.length) {
        final delayMs = _nextBiasedDelayMs();
        _lastDelayMs = delayMs;
        await Future.delayed(Duration(milliseconds: delayMs));
      }
    }

    if (!mounted) return;
    final avgWait = _testedCount > 0 ? (_sumWaitMs / _testedCount).toStringAsFixed(1) : '0';
    setState(() {
      _autoRunning = false;
      _status =
          '20p 테스트 완료 · 적중 $_cacheHits/$_testedCount · '
          '평균 페이지 대기 ${avgWait}ms · 총 ${(_sumWaitMs / 1000).toStringAsFixed(2)}s';
    });
  }

  Future<void> _exportJsonReport() async {
    if (_exporting || _autoRunning) return;
    setState(() {
      _exporting = true;
      _status = '20p JSON 리포트 생성 중 (0/20)...';
    });

    final pageEntries = <Map<String, dynamic>>[];
    try {
      for (var i = 0; i < _pages.length; i++) {
        if (!mounted) return;
        setState(() => _status = '20p JSON 리포트 생성 중 (${i + 1}/20)...');
        final path = _pages[i];
        final data = await rootBundle.load(path);
        final bytes = data.buffer.asUint8List(data.offsetInBytes, data.lengthInBytes);
        final report = await PipelineService.instance.processBytes(
          imageBytes: bytes,
          language: 'ja',
          cacheKey: path,
          forceRefresh: true,
        );
        final t = report.timing;
        pageEntries.add({
          'page': i + 1,
          'asset': path,
          'detected_raw_boxes': report.detectedRawBoxes,
          'timing': {
            'preprocess_ms': double.parse(t.preprocessMs.toStringAsFixed(2)),
            'detect_ms': double.parse(t.detectMs.toStringAsFixed(2)),
            'ocr_ms': double.parse(t.ocrMs.toStringAsFixed(2)),
            'translate_ms': double.parse(t.translateMs.toStringAsFixed(2)),
            'total_ms': double.parse(t.totalMs.toStringAsFixed(2)),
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
                  'x': double.parse(report.bubbles[bi].normalizedRect.left.toStringAsFixed(4)),
                  'y': double.parse(report.bubbles[bi].normalizedRect.top.toStringAsFixed(4)),
                  'w': double.parse(report.bubbles[bi].normalizedRect.width.toStringAsFixed(4)),
                  'h': double.parse(report.bubbles[bi].normalizedRect.height.toStringAsFixed(4)),
                },
              },
          ],
        });
      }

      final payload = {
        'generated_at': DateTime.now().toIso8601String(),
        'total_pages': pageEntries.length,
        'pages': pageEntries,
      };
      final jsonStr = const JsonEncoder.withIndent('  ').convert(payload);
      final supportDir = await getApplicationSupportDirectory();
      final outFile = File('${supportDir.path}/real_reader_20p_report.json');
      await outFile.writeAsString(jsonStr, flush: true);
      await Clipboard.setData(ClipboardData(text: jsonStr));

      if (!mounted) return;
      setState(() {
        _exporting = false;
        _status = 'JSON 저장 및 클립보드 복사 완료 (${outFile.path})';
      });
      await showDialog<void>(
        context: context,
        builder: (ctx) => AlertDialog(
          backgroundColor: const Color(0xFF18181E),
          title: const Text('20p JSON 내보내기 완료', style: TextStyle(fontSize: 15)),
          content: Text(
            '총 ${pageEntries.length}페이지 결과가 저장 및 클립보드에 복사되었습니다.\n\n경로: ${outFile.path}',
            style: const TextStyle(fontSize: 12),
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
          '실사용 20p 테스트 · P${_pageIdx + 1}/20',
          style: const TextStyle(fontSize: 15),
        ),
        actions: [
          IconButton(
            icon: _exporting
                ? const SizedBox(
                    width: 18,
                    height: 18,
                    child: CircularProgressIndicator(strokeWidth: 2),
                  )
                : const Icon(Icons.file_download_outlined, color: Colors.amberAccent),
            tooltip: '20p 결과 JSON 내보내기',
            onPressed: (_exporting || _autoRunning) ? null : _exportJsonReport,
          ),
          IconButton(
            icon: Icon(
              _autoRunning ? Icons.pause_circle_filled : Icons.play_circle_fill,
              color: Colors.tealAccent,
            ),
            tooltip: _autoRunning ? '일시정지' : '0.05~0.2s 랜덤 넘김 시작',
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
                      maxLines: 2,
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
