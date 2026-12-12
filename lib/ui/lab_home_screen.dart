import 'dart:async';
import 'dart:math' as math;
import 'dart:ui' as ui;

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../benchmark/headless_runner.dart';
import '../engines/llama_jako_engine.dart';
import '../engines/mt5_jako_engine.dart';
import '../engines/pipeline_service.dart';
import 'model_manager_sheet.dart';
import 'real_reader_test_page.dart';

/// 패치 수정 시마다 +1 증가 (좌상단 AppBar 표시용)
const int kLabPatchVersion = 32;

class LabHomeScreen extends StatefulWidget {
  const LabHomeScreen({super.key});

  @override
  State<LabHomeScreen> createState() => _LabHomeScreenState();
}

class _LabHomeScreenState extends State<LabHomeScreen> {
  int _index = 0;
  bool _loading = false;
  bool _showOriginal = false;
  bool _showBoxes = false;
  LabPageReport? _report;
  String _status = '준비 중...';
  String _runtimePreset = 'hy_npu';

  @override
  void initState() {
    super.initState();
    Mt5JaKoNmtEngine.instance.warmUp();
    unawaited(_syncPresetAndRunInitial());
  }

  Future<void> _syncPresetAndRunInitial() async {
    final llama = LlamaJaKoEngine.instance;
    await llama.ensureSettingsLoaded();
    if (!mounted) return;
    final tier = llama.tierOverride;
    final backend = llama.backendOverride;
    final syncedPreset = switch ((tier, backend)) {
      (LlamaTier.tier2, LlamaBackend.cpu) => 'qwen3_cpu',
      (LlamaTier.tier2, _) => 'qwen3_npu',
      (_, LlamaBackend.cpu) => 'hy_cpu',
      _ => 'hy_npu',
    };
    setState(() => _runtimePreset = syncedPreset);
    await _runSample(0);
  }

  Future<void> _applyRuntimePreset(String preset) async {
    if (_loading) return;
    setState(() {
      _runtimePreset = preset;
      _loading = true;
      _status = '모델/백엔드 전환 중...';
    });
    final llama = LlamaJaKoEngine.instance;
    await llama.unloadModel();
    PipelineService.instance.clearCache();
    if (preset == 'qwen3_npu') {
      await llama.setTierOverride(LlamaTier.tier2);
      await llama.setBackendOverride(LlamaBackend.auto);
    } else if (preset == 'qwen3_cpu') {
      await llama.setTierOverride(LlamaTier.tier2);
      await llama.setBackendOverride(LlamaBackend.cpu);
    } else if (preset == 'hy_cpu') {
      await llama.setTierOverride(LlamaTier.tier1);
      await llama.setBackendOverride(LlamaBackend.cpu);
    } else {
      await llama.setTierOverride(LlamaTier.tier1);
      await llama.setBackendOverride(LlamaBackend.auto);
    }
    if (!mounted) return;
    await _runSample(_index, forceRefresh: true);
  }

  Future<void> _runSample(int idx, {bool forceRefresh = false}) async {
    final sample = BenchmarkSample.all[idx];
    if (sample.language != 'ja') {
      if (_runtimePreset == 'qwen3_npu') {
        _runtimePreset = 'hy_npu';
      } else if (_runtimePreset == 'qwen3_cpu') {
        _runtimePreset = 'hy_cpu';
      }
    } else if (_runtimePreset == 'hy_cpu') {
      _runtimePreset = 'hy_npu';
      await LlamaJaKoEngine.instance.setTierOverride(LlamaTier.tier1);
      await LlamaJaKoEngine.instance.setBackendOverride(LlamaBackend.auto);
    }
    final wasCached =
        !forceRefresh && PipelineService.instance.isCached(sample.language, sample.assetPath);
    if (!wasCached) {
      setState(() {
        _index = idx;
        _loading = true;
        _report = null;
        _status = '${sample.title} 분석 중...';
      });
    } else {
      setState(() {
        _index = idx;
      });
    }

    try {
      final data = await rootBundle.load(sample.assetPath);
      final bytes = data.buffer.asUint8List(data.offsetInBytes, data.lengthInBytes);
      final report = await PipelineService.instance.processBytes(
        imageBytes: bytes,
        language: sample.language,
        cacheKey: sample.assetPath,
        forceRefresh: forceRefresh,
        onProgress: (partial) {
          if (!mounted || _index != idx) return;
          final pt = partial.timing;
          setState(() {
            _report = partial;
            final firstStr = pt.firstBubbleMs != null
                ? ' · 첫표시 ${pt.firstBubbleMs!.toStringAsFixed(0)}ms'
                : '';
            _status =
                '스트리밍 표시 중 ${partial.bubbles.length}/${partial.detectedRawBoxes}$firstStr · '
                '전처리 ${pt.preprocessMs.toStringAsFixed(0)}ms · '
                '검출 ${pt.detectMs.toStringAsFixed(0)}ms';
          });
        },
      );

      if (!mounted || _index != idx) return;
      final t = report.timing;
      setState(() {
        _loading = false;
        _report = report;
        final prefix = wasCached ? 'Prefetch 즉각 · 말풍선' : '말풍선';
        final resLine = t.resourceSummary.isNotEmpty ? '\n자원: ${t.resourceSummary}' : '';
        _status =
            '$prefix ${report.bubbles.length}/${report.detectedRawBoxes} · '
            '전처리 ${t.preprocessMs.toStringAsFixed(0)}ms · '
            '검출 ${t.detectMs.toStringAsFixed(0)}ms · '
            'OCR ${t.ocrMs.toStringAsFixed(0)}ms · '
            '번역 ${t.translateMs.toStringAsFixed(0)}ms$resLine';
      });
      unawaited(_prefetchNext(idx));
    } catch (e) {
      if (!mounted) return;
      setState(() {
        _loading = false;
        _status = '오류: $e';
      });
    }
  }

  Future<void> _prefetchNext(int curIdx) async {
    for (final offset in const [1, 2]) {
      final nextIdx = (curIdx + offset) % BenchmarkSample.all.length;
      final nextSample = BenchmarkSample.all[nextIdx];
      if (PipelineService.instance.isCached(nextSample.language, nextSample.assetPath)) {
        continue;
      }
      try {
        final data = await rootBundle.load(nextSample.assetPath);
        final bytes = data.buffer.asUint8List(data.offsetInBytes, data.lengthInBytes);
        await PipelineService.instance.prefetchBytes(
          imageBytes: bytes,
          language: nextSample.language,
          cacheKey: nextSample.assetPath,
        );
      } catch (_) {}
    }
  }

  Future<void> _runAllBenchmark() async {
    if (_loading) return;
    final progress = ValueNotifier<String>('9종 벤치마크 준비 중...');
    showDialog(
      context: context,
      barrierDismissible: false,
      builder: (_) => AlertDialog(
        backgroundColor: const Color(0xFF18181E),
        title: Text('${BenchmarkSample.all.length}종 헤드리스 벤치마크', style: const TextStyle(fontSize: 15)),
        content: ValueListenableBuilder<String>(
          valueListenable: progress,
          builder: (_, msg, __) => Text(msg, style: const TextStyle(fontSize: 12)),
        ),
      ),
    );

    try {
      final json = await HeadlessBenchmarkRunner.runAllAsJson(
        onProgress: (cur, tot, title) => progress.value = '[$cur/$tot] $title 처리 중...',
      );
      if (!mounted) return;
      Navigator.of(context, rootNavigator: true).pop();
      showDialog(
        context: context,
        builder: (ctx) => AlertDialog(
          backgroundColor: const Color(0xFF18181E),
          title: const Text('벤치마크 완료', style: TextStyle(fontSize: 15)),
          content: SingleChildScrollView(
            child: Text(json, style: const TextStyle(fontSize: 11, fontFamily: 'monospace')),
          ),
          actions: [
            TextButton(
              onPressed: () {
                Clipboard.setData(ClipboardData(text: json));
                ScaffoldMessenger.of(context).showSnackBar(
                  const SnackBar(content: Text('JSON 복사 완료')),
                );
              },
              child: const Text('복사'),
            ),
            TextButton(
              onPressed: () => Navigator.pop(ctx),
              child: const Text('닫기'),
            ),
          ],
        ),
      );
    } catch (e) {
      if (!mounted) return;
      Navigator.of(context, rootNavigator: true).pop();
      ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text('오류: $e')));
    }
  }

  void _showBubbleList() {
    final bubbles = _report?.bubbles ?? const <LabBubbleResult>[];
    showModalBottomSheet(
      context: context,
      isScrollControlled: true,
      backgroundColor: const Color(0xFF15151A),
      builder: (ctx) => DraggableScrollableSheet(
        expand: false,
        initialChildSize: 0.55,
        builder: (_, ctrl) => ListView.separated(
          controller: ctrl,
          padding: const EdgeInsets.all(16),
          itemCount: bubbles.isEmpty ? 1 : bubbles.length,
          separatorBuilder: (_, __) => const Divider(height: 1, color: Colors.white12),
          itemBuilder: (_, i) {
            if (bubbles.isEmpty) {
              return const Padding(
                padding: EdgeInsets.symmetric(vertical: 24),
                child: Text(
                  '인식된 말풍선이 없습니다. 우측 상단 모델 관리에서 언어별 OCR 모델을 설치하세요.',
                  textAlign: TextAlign.center,
                  style: TextStyle(color: Colors.white60, fontSize: 13),
                ),
              );
            }
            final b = bubbles[i];
            return ListTile(
              dense: true,
              title: Text(b.translatedText, style: const TextStyle(fontSize: 13, fontWeight: FontWeight.w600)),
              subtitle: Text(
                '${b.originalText}\n${b.ocrEngine} · ${b.translatorEngine}',
                style: const TextStyle(fontSize: 11, color: Colors.white54),
              ),
            );
          },
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final sample = BenchmarkSample.all[_index];
    final bubbles = _report?.bubbles ?? const <LabBubbleResult>[];

    return Scaffold(
      backgroundColor: Colors.black,
      appBar: AppBar(
        backgroundColor: const Color(0xFF121216),
        title: Text(
          'Lab v2 p$kLabPatchVersion · ${sample.title}',
          style: const TextStyle(fontSize: 15),
        ),
        actions: [
          IconButton(
            icon: const Icon(Icons.auto_stories_rounded, size: 20, color: Colors.amberAccent),
            tooltip: '실사용 20p 테스트',
            onPressed: () => Navigator.of(context).push(
              MaterialPageRoute(builder: (_) => const RealReaderTestPage()),
            ),
          ),
          IconButton(
            icon: const Icon(Icons.speed, size: 20, color: Colors.tealAccent),
            tooltip: '9종 벤치마크',
            onPressed: _runAllBenchmark,
          ),
          IconButton(
            icon: const Icon(Icons.download_for_offline_outlined, size: 20),
            tooltip: '모델 관리',
            onPressed: () => showModelManagerSheet(
              context: context,
              onUpdated: () => _runSample(_index, forceRefresh: true),
            ),
          ),
          IconButton(
            icon: const Icon(Icons.list_alt_rounded, size: 20),
            tooltip: '말풍선 목록',
            onPressed: _showBubbleList,
          ),
        ],
      ),
      body: Column(
        children: [
          SizedBox(
            height: 40,
            child: ListView.separated(
              scrollDirection: Axis.horizontal,
              padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 5),
              itemCount: BenchmarkSample.all.length,
              separatorBuilder: (_, __) => const SizedBox(width: 6),
              itemBuilder: (_, i) {
                final active = i == _index;
                return ChoiceChip(
                  label: Text(BenchmarkSample.all[i].title),
                  selected: active,
                  visualDensity: VisualDensity.compact,
                  onSelected: (_) => _runSample(i),
                );
              },
            ),
          ),
          SizedBox(
            height: 36,
            child: ListView(
              scrollDirection: Axis.horizontal,
              padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 2),
              children: [
                ChoiceChip(
                  label: const Text('HY-MT1.5 (1.6B) · NPU', style: TextStyle(fontSize: 11)),
                  selected: _runtimePreset == 'hy_npu',
                  visualDensity: VisualDensity.compact,
                  onSelected: (_) => _applyRuntimePreset('hy_npu'),
                ),
                const SizedBox(width: 6),
                if (sample.language == 'ja') ...[
                  ChoiceChip(
                    label: const Text('Qwen3 (0.47B) · NPU', style: TextStyle(fontSize: 11)),
                    selected: _runtimePreset == 'qwen3_npu',
                    visualDensity: VisualDensity.compact,
                    onSelected: (_) => _applyRuntimePreset('qwen3_npu'),
                  ),
                  const SizedBox(width: 6),
                  ChoiceChip(
                    label: const Text('Qwen3 (0.47B) · CPU 전용', style: TextStyle(fontSize: 11)),
                    selected: _runtimePreset == 'qwen3_cpu',
                    visualDensity: VisualDensity.compact,
                    onSelected: (_) => _applyRuntimePreset('qwen3_cpu'),
                  ),
                ] else
                  ChoiceChip(
                    label: const Text('HY-MT1.5 (1.6B) · CPU 전용', style: TextStyle(fontSize: 11)),
                    selected: _runtimePreset == 'hy_cpu',
                    visualDensity: VisualDensity.compact,
                    onSelected: (_) => _applyRuntimePreset('hy_cpu'),
                  ),
              ],
            ),
          ),
          Expanded(
            child: LayoutBuilder(
              builder: (_, constraints) {
                final imgW = (_report?.imageWidth ?? 1).toDouble();
                final imgH = (_report?.imageHeight ?? 1).toDouble();
                final fitted = applyBoxFit(
                  BoxFit.contain,
                  Size(imgW, imgH),
                  constraints.biggest,
                );
                final renderW = fitted.destination.width;
                final renderH = fitted.destination.height;
                final offsetX = (constraints.maxWidth - renderW) / 2.0;
                final offsetY = (constraints.maxHeight - renderH) / 2.0;

                return Stack(
                  fit: StackFit.expand,
                  children: [
                    Image.asset(sample.assetPath, fit: BoxFit.contain),
                    for (final b in bubbles)
                      ...buildBubbleOverlays(
                        bubble: b,
                        offsetX: offsetX,
                        offsetY: offsetY,
                        renderW: renderW,
                        renderH: renderH,
                        showOriginal: _showOriginal,
                        showBoxes: _showBoxes,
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
                        onPressed: _index > 0 ? () => _runSample(_index - 1) : null,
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
                      IconButton.filledTonal(
                        onPressed: () => setState(() => _showBoxes = !_showBoxes),
                        icon: Icon(
                          Icons.crop_free,
                          color: _showBoxes ? Colors.tealAccent : Colors.white70,
                        ),
                      ),
                      const SizedBox(width: 6),
                      IconButton.filledTonal(
                        onPressed: () => _runSample(_index, forceRefresh: true),
                        icon: const Icon(Icons.refresh),
                      ),
                      const SizedBox(width: 6),
                      IconButton.filledTonal(
                        onPressed: _index < BenchmarkSample.all.length - 1
                            ? () => _runSample(_index + 1)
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

List<Widget> buildBubbleOverlays({
  required LabBubbleResult bubble,
  required double offsetX,
  required double offsetY,
  required double renderW,
  required double renderH,
  required bool showOriginal,
  required bool showBoxes,
}) {
  final rawLeft = offsetX + bubble.normalizedRect.left * renderW;
  final rawTop = offsetY + bubble.normalizedRect.top * renderH;
  final rawW = bubble.normalizedRect.width * renderW;
  final rawH = bubble.normalizedRect.height * renderH;

  final padX = math.min(5.0, rawW * 0.12);
  final padY = math.min(4.0, rawH * 0.08);
  final minLeft = offsetX;
  final maxRight = offsetX + renderW;
  final minTop = offsetY;
  final maxBottom = offsetY + renderH;

  final left = (rawLeft - padX).clamp(minLeft, maxRight - 24.0);
  final top = (rawTop - padY).clamp(minTop, maxBottom - 16.0);
  final right = (rawLeft + rawW + padX).clamp(left + 24.0, maxRight);
  final bottom = (rawTop + rawH + padY).clamp(top + 16.0, maxBottom);
  final boxW = right - left;
  final boxH = bottom - top;

  final text = showOriginal ? bubble.originalText : bubble.translatedText;
  final innerW = math.max(16.0, boxW - 6.0);
  final innerH = math.max(12.0, boxH - 6.0);
  final layout = _fitBubbleLayout(text, innerW, innerH);

  final style = bubble.visualStyle;
  final isFloatingCg = style == BubbleVisualStyle.floatingCg;
  final isDarkBubble = style == BubbleVisualStyle.darkBubble;
  final useLightBgText = isFloatingCg && bubble.avgBgLuma >= 165;
  final textColor = useLightBgText
      ? Colors.black
      : ((isFloatingCg || isDarkBubble) ? Colors.white : Colors.black);

  final textChild = FittedBox(
    fit: BoxFit.scaleDown,
    child: ConstrainedBox(
      constraints: BoxConstraints(maxWidth: innerW),
      child: Text(
        layout.text,
        textAlign: TextAlign.center,
        softWrap: true,
        style: TextStyle(
          color: textColor,
          fontSize: layout.fontSize,
          fontWeight: isFloatingCg ? FontWeight.w700 : FontWeight.w600,
          height: 1.12,
          shadows: isFloatingCg
              ? const [
                  Shadow(color: Colors.black, blurRadius: 3.0, offset: Offset(0, 1)),
                  Shadow(color: Colors.black87, blurRadius: 1.5),
                ]
              : null,
        ),
      ),
    ),
  );

  if (isFloatingCg) {
    final bgRects = bubble.lineRects.isNotEmpty
        ? bubble.lineRects
        : [bubble.normalizedRect];
    final adaptiveTint = bubble.bgTintColor;
    return [
      // 1) 뒤 배경: 검출된 문장(줄)별 타이트 박스에만 블러 + 주변 밝기 적응형 틴트 적용
      for (final lr in bgRects)
        Positioned(
          left: (offsetX + lr.left * renderW).clamp(minLeft, maxRight - 4.0),
          top: (offsetY + lr.top * renderH).clamp(minTop, maxBottom - 4.0),
          width: (lr.width * renderW).clamp(4.0, renderW),
          height: (lr.height * renderH).clamp(4.0, renderH),
          child: ClipRRect(
            borderRadius: BorderRadius.circular(4),
            child: BackdropFilter(
              filter: ui.ImageFilter.blur(sigmaX: 8, sigmaY: 8),
              child: Container(
                decoration: BoxDecoration(
                  color: adaptiveTint,
                  border: showBoxes
                      ? Border.all(color: Colors.amberAccent.withValues(alpha: 0.7), width: 0.8)
                      : null,
                ),
              ),
            ),
          ),
        ),
      // 2) 앞 텍스트: 번역된 문장의 위치와 크기는 기존 문단 박스 그대로 가로쓰기
      Positioned(
        left: left,
        top: top,
        width: boxW,
        height: boxH,
        child: Container(
          padding: const EdgeInsets.all(3),
          decoration: BoxDecoration(
            border: showBoxes ? Border.all(color: Colors.tealAccent, width: 1.2) : null,
            borderRadius: BorderRadius.circular(6),
          ),
          alignment: Alignment.center,
          child: textChild,
        ),
      ),
    ];
  }

  return [
    Positioned(
      left: left,
      top: top,
      width: boxW,
      height: boxH,
      child: Container(
        padding: const EdgeInsets.all(3),
        decoration: BoxDecoration(
          color: isDarkBubble
              ? const Color(0xEB141418)
              : Colors.white.withValues(alpha: 0.94),
          border: showBoxes ? Border.all(color: Colors.tealAccent, width: 1.2) : null,
          borderRadius: BorderRadius.circular(5),
        ),
        alignment: Alignment.center,
        child: textChild,
      ),
    ),
  ];
}

/// 공백(어절) 경계를 유지하면서 문자열을 목표 줄 수(`targetLines`)로 균등 분할
String balanceWordsIntoLines(String raw, int targetLines) {
  final normalized = raw.trim().replaceAll(RegExp(r'\s+'), ' ');
  if (normalized.isEmpty || targetLines <= 1) return normalized;
  final words = normalized.split(' ');
  final n = words.length;
  final lines = targetLines.clamp(1, n);
  if (lines <= 1) return normalized;

  final wordLens = [for (final w in words) w.length];
  final totalLen = normalized.length;
  final ideal = (totalLen - (lines - 1)) / lines;

  const inf = 1e18;
  final dp = List.generate(lines + 1, (_) => List<double>.filled(n + 1, inf));
  final parent = List.generate(lines + 1, (_) => List<int>.filled(n + 1, -1));
  dp[0][0] = 0.0;

  for (var l = 1; l <= lines; l++) {
    for (var i = l; i <= n - (lines - l); i++) {
      var lineLen = 0;
      for (var k = i - 1; k >= l - 1; k--) {
        lineLen += wordLens[k] + (k < i - 1 ? 1 : 0);
        if (dp[l - 1][k] >= inf) continue;
        final diff = lineLen - ideal;
        final cost = dp[l - 1][k] + diff * diff;
        if (cost < dp[l][i]) {
          dp[l][i] = cost;
          parent[l][i] = k;
        }
      }
    }
  }

  final splits = <String>[];
  var cur = n;
  for (var l = lines; l >= 1; l--) {
    final prev = parent[l][cur];
    if (prev < 0) return normalized;
    splits.add(words.sublist(prev, cur).join(' '));
    cur = prev;
  }
  return splits.reversed.join('\n');
}

({String text, double fontSize}) _fitBubbleLayout(
  String raw,
  double maxW,
  double maxH,
) {
  final clean = raw.trim().replaceAll(RegExp(r'\s+'), ' ');
  if (clean.isEmpty) return (text: '', fontSize: 10.0);
  final words = clean.split(' ');
  final maxLineCandidates = math.min(words.length, 7);

  final approxLines = (maxH / math.max(12.0, maxW * 0.42)).round().clamp(1, maxLineCandidates);

  for (var fontSize = 12.5; fontSize >= 6.0; fontSize -= 0.5) {
    final lineOrder = <int>[
      for (var d = 0; d < maxLineCandidates; d++) ...[
        if (approxLines + d <= maxLineCandidates) approxLines + d,
        if (d > 0 && approxLines - d >= 1) approxLines - d,
      ],
    ];
    for (final lc in lineOrder) {
      final candidate = balanceWordsIntoLines(clean, lc);
      final tp = TextPainter(
        text: TextSpan(
          text: candidate,
          style: TextStyle(
            fontSize: fontSize,
            fontWeight: FontWeight.w600,
            height: 1.12,
          ),
        ),
        textAlign: TextAlign.center,
        textDirection: TextDirection.ltr,
      )..layout(maxWidth: maxW);

      final renderedLines = tp.computeLineMetrics().length;
      if (renderedLines <= lc && tp.width <= maxW && tp.height <= maxH) {
        return (text: candidate, fontSize: fontSize);
      }
    }
  }

  return (
    text: balanceWordsIntoLines(clean, maxLineCandidates),
    fontSize: 6.0,
  );
}
