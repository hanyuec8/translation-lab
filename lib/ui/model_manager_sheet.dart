import 'package:flutter/material.dart';

import '../engines/comic_detector_engine.dart';
import '../engines/hymt_nmt_engine.dart';
import '../engines/llama_jako_engine.dart';
import '../engines/manga_ocr_nar_engine.dart';
import '../engines/ppocr_v5_engine.dart';
import '../engines/qwen_jako_engine.dart';

Future<void> showModelManagerSheet({
  required BuildContext context,
  required VoidCallback onUpdated,
}) {
  return showModalBottomSheet(
    context: context,
    isScrollControlled: true,
    backgroundColor: const Color(0xFF15151A),
    builder: (ctx) => ModelManagerSheetBody(
      onClose: () {
        Navigator.pop(ctx);
        onUpdated();
      },
    ),
  );
}

class ModelManagerSheetBody extends StatefulWidget {
  final VoidCallback onClose;
  final LlamaJaKoEngine? llamaEngine;
  final Future<({bool qwen, bool hymt})> Function()? legacyChecker;
  final Future<void> Function()? legacyCleaner;

  const ModelManagerSheetBody({
    super.key,
    required this.onClose,
    this.llamaEngine,
    this.legacyChecker,
    this.legacyCleaner,
  });

  @override
  State<ModelManagerSheetBody> createState() => _ModelManagerSheetBodyState();
}

class _ModelManagerSheetBodyState extends State<ModelManagerSheetBody> {
  LlamaJaKoEngine get _llama => widget.llamaEngine ?? LlamaJaKoEngine.instance;

  int? _progress;
  String? _status;
  bool _busy = false;
  bool _isHttpResumed = false;
  String? _shaStatusLabel;
  Color _shaStatusColor = Colors.white60;
  String? _freeSpaceWarning;

  DeviceCapabilityReport? _capability;
  LlamaInstalledModelInfo? _tier1Info;
  LlamaInstalledModelInfo? _tier2Info;
  LlamaBackend _selectedBackend = LlamaBackend.auto;
  LlamaBenchmarkResult? _benchmarkResult;
  bool _hasLegacyQwen = false;
  bool _hasLegacyHymt = false;

  @override
  void initState() {
    super.initState();
    _selectedBackend = _llama.backendOverride;
    _refreshDiagnosticsAndModels();
  }

  Future<void> _refreshDiagnosticsAndModels({bool verifySha = false}) async {
    final cap = await _llama.detectDeviceCapability();
    if (!mounted) return;
    setState(() {
      _capability = cap;
      _selectedBackend = _llama.backendOverride;
    });

    final recommendedSpec = LlamaCatalogSpec.forTier(cap.recommendedTier);
    final results = await Future.wait<Object?>([
      _llama.inspectModel(LlamaTier.tier1, verifySha256: verifySha),
      _llama.inspectModel(LlamaTier.tier2, verifySha256: verifySha),
      _llama.checkDiskSpaceForSize(recommendedSpec.estimatedSizeBytes),
    ]);
    final t1 = results[0] as LlamaInstalledModelInfo;
    final t2 = results[1] as LlamaInstalledModelInfo;
    final space = results[2] as DiskSpaceStatus;

    var legacyQwen = false;
    var legacyHymt = false;
    try {
      if (widget.legacyChecker != null) {
        final res = await widget.legacyChecker!();
        legacyQwen = res.qwen;
        legacyHymt = res.hymt;
      } else {
        legacyQwen = await QwenJaKoNmtEngine.instance.isInstalled();
        legacyHymt = await HyMtNmtEngine.instance.isInstalled();
      }
    } catch (_) {}

    String? spaceWarn;
    if (!space.hasEnoughSpace && space.availableBytes != null) {
      final reqMb = (space.requiredBytes / (1024 * 1024)).ceil();
      final availMb = (space.availableBytes! / (1024 * 1024)).floor();
      spaceWarn =
          '여유 저장 공간 부족 경고: ${recommendedSpec.title} 안전 설치(2배)에 ${reqMb}MB 필요 (현재 ${availMb}MB 남음)';
    }

    if (!mounted) return;
    setState(() {
      _capability = cap;
      _tier1Info = t1;
      _tier2Info = t2;
      _freeSpaceWarning = spaceWarn;
      _hasLegacyQwen = legacyQwen;
      _hasLegacyHymt = legacyHymt;
      _selectedBackend = _llama.backendOverride;
    });
  }

  Future<void> _promptAndInstallLlama(LlamaCatalogSpec spec) async {
    String? manifestUrl = spec.defaultManifestUrl?.trim();
    if (manifestUrl == null || manifestUrl.isEmpty) {
      final ctrl = TextEditingController();
      manifestUrl = await showDialog<String>(
        context: context,
        builder: (dCtx) => AlertDialog(
          backgroundColor: const Color(0xFF1C1C24),
          title: Text('${spec.title} 설치', style: const TextStyle(fontSize: 15)),
          content: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              const Text(
                'model_manifest.json URL을 입력하면 2배 여유 공간 확인, HTTP Range 이어받기, SHA-256 무결성 검증 후 안전하게 설치합니다.',
                style: TextStyle(fontSize: 12, color: Colors.white70),
              ),
              const SizedBox(height: 10),
              TextField(
                controller: ctrl,
                style: const TextStyle(fontSize: 12),
                decoration: const InputDecoration(
                  isDense: true,
                  border: OutlineInputBorder(),
                  hintText: 'https://.../model_manifest.json',
                  labelText: 'Manifest URL',
                ),
              ),
            ],
          ),
          actions: [
            TextButton(
              onPressed: () => Navigator.pop(dCtx),
              child: const Text('취소'),
            ),
            FilledButton(
              onPressed: () => Navigator.pop(dCtx, ctrl.text.trim()),
              child: const Text('다운로드 시작'),
            ),
          ],
        ),
      );
      ctrl.dispose();
    }

    if (manifestUrl == null || manifestUrl.isEmpty) return;

    setState(() {
      _busy = true;
      _progress = 0;
      _isHttpResumed = false;
      _shaStatusLabel = 'SHA-256 검증 대기';
      _shaStatusColor = Colors.white60;
      _status = '${spec.title} 매니페스트 확인 중...';
    });

    try {
      await _llama.downloadFromManifestUrl(
        manifestUrl: manifestUrl,
        fallbackManifestUrl: spec.fallbackManifestUrl,
        onProgress: (p) {
          if (!mounted) return;
          setState(() {
            _progress = p.percent;
            _isHttpResumed = p.isResumed;
            _status = p.message;
            if (p.stage == LlamaDownloadStage.verifyingSha256) {
              _shaStatusLabel = 'SHA-256 검증 중...';
              _shaStatusColor = Colors.amberAccent;
            } else if (p.stage == LlamaDownloadStage.completed) {
              _shaStatusLabel = 'SHA-256 검증 통과';
              _shaStatusColor = Colors.tealAccent;
            }
          });
        },
      );
      await _refreshDiagnosticsAndModels(verifySha: true);
      if (!mounted) return;
      setState(() {
        _busy = false;
        _progress = null;
        _status = '${spec.title} 설치 및 SHA-256 검증 완료';
      });
    } catch (e) {
      if (!mounted) return;
      setState(() {
        _busy = false;
        _progress = null;
        if (e is Sha256VerificationException) {
          _shaStatusLabel = 'SHA-256 검증 실패';
          _shaStatusColor = Colors.redAccent;
        } else if (e is InsufficientDiskSpaceException) {
          _freeSpaceWarning = e.toString();
        }
        _status = '오류: $e';
      });
    }
  }

  Future<void> _verifyInstalledSha(LlamaTier tier) async {
    setState(() {
      _busy = true;
      _shaStatusLabel = 'SHA-256 무결성 검증 중...';
      _shaStatusColor = Colors.amberAccent;
    });
    try {
      final info = await _llama.inspectModel(tier, verifySha256: true);
      await _refreshDiagnosticsAndModels();
      if (!mounted) return;
      setState(() {
        _busy = false;
        if (info.sha256Verified == true) {
          _shaStatusLabel = 'SHA-256 검증 통과';
          _shaStatusColor = Colors.tealAccent;
          _status = '${info.spec.title} SHA-256 무결성 확인 완료';
        } else {
          _shaStatusLabel = 'SHA-256 검증 실패';
          _shaStatusColor = Colors.redAccent;
          _status = '${info.spec.title} SHA-256 불일치 또는 매니페스트 누락';
        }
      });
    } catch (e) {
      if (!mounted) return;
      setState(() {
        _busy = false;
        _shaStatusLabel = 'SHA-256 검증 오류';
        _shaStatusColor = Colors.redAccent;
        _status = '오류: $e';
      });
    }
  }

  Future<void> _runBenchmark() async {
    setState(() {
      _busy = true;
      _status = '실측 벤치마크 실행 중...';
    });
    final res = await _llama.runBenchmarkSample();
    if (!mounted) return;
    setState(() {
      _busy = false;
      _benchmarkResult = res;
      _status = res.message;
    });
  }

  Future<void> _cleanupLegacyOnnx() async {
    setState(() {
      _busy = true;
      _status = '구형 ONNX 모델 정리 중...';
    });
    try {
      if (widget.legacyCleaner != null) {
        await widget.legacyCleaner!();
      } else {
        await QwenJaKoNmtEngine.instance.deleteModel();
        await HyMtNmtEngine.instance.deleteModel();
      }
      await _refreshDiagnosticsAndModels();
      if (!mounted) return;
      setState(() {
        _busy = false;
        _status = '구형 ONNX 모델(Qwen3-0.6B ONNX, HY-MT1.5 ONNX) 정리 완료';
      });
    } catch (e) {
      if (!mounted) return;
      setState(() {
        _busy = false;
        _status = '정리 오류: $e';
      });
    }
  }

  @override
  Widget build(BuildContext context) {
    final cap = _capability;
    return SafeArea(
      child: SingleChildScrollView(
        padding: const EdgeInsets.fromLTRB(16, 16, 16, 24),
        child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Row(
                mainAxisAlignment: MainAxisAlignment.spaceBetween,
                children: [
                  const Text(
                    '온디바이스 모델 관리',
                    style: TextStyle(fontSize: 16, fontWeight: FontWeight.bold),
                  ),
                  IconButton(
                    icon: const Icon(Icons.close, size: 20),
                    onPressed: widget.onClose,
                  ),
                ],
              ),
              if (cap != null) _buildDiagnosticsBanner(cap),
              if (_freeSpaceWarning != null) _buildWarningBanner(_freeSpaceWarning!),
              if (_progress != null) ...[
                const SizedBox(height: 6),
                Row(
                  children: [
                    Expanded(
                      child: LinearProgressIndicator(value: _progress! / 100.0),
                    ),
                    const SizedBox(width: 8),
                    Text(
                      '${_progress!}%${_isHttpResumed ? " (이어받기)" : ""}',
                      style: const TextStyle(fontSize: 11, color: Colors.white70),
                    ),
                  ],
                ),
              ],
              if (_shaStatusLabel != null)
                Padding(
                  padding: const EdgeInsets.only(top: 6),
                  child: Row(
                    children: [
                      Icon(Icons.verified_user_outlined, size: 14, color: _shaStatusColor),
                      const SizedBox(width: 6),
                      Text(
                        _shaStatusLabel!,
                        style: TextStyle(fontSize: 11, color: _shaStatusColor),
                      ),
                    ],
                  ),
                ),
              if (_status != null)
                Padding(
                  padding: const EdgeInsets.only(top: 6, bottom: 6),
                  child: Text(
                    _status!,
                    style: const TextStyle(fontSize: 12, color: Colors.tealAccent),
                  ),
                ),
              const SizedBox(height: 8),
              const Text(
                '일본어 1순위: llama.cpp GGUF 통합 엔진',
                style: TextStyle(fontSize: 12, color: Colors.white60, fontWeight: FontWeight.w600),
              ),
              const SizedBox(height: 6),
              _buildLlamaModelCard(
                spec: LlamaCatalogSpec.tier1,
                info: _tier1Info,
                capability: cap,
              ),
              _buildLlamaModelCard(
                spec: LlamaCatalogSpec.tier2,
                info: _tier2Info,
                capability: cap,
              ),
              const SizedBox(height: 8),
              _buildAdvancedControlsCard(cap),
              const SizedBox(height: 12),
              const Text('말풍선·텍스트 검출 (필수)', style: TextStyle(fontSize: 12, color: Colors.white60)),
              const SizedBox(height: 6),
              _buildModelRow(
                title: '만화 전용: Comic Text & Bubble Detector INT8',
                subtitle: '11.1 MB · 흑백/컬러 말풍선·대사 정밀 검출',
                installedFuture: ComicDetectorEngine.instance.isInstalled(),
                busy: _busy,
                onInstall: () async {
                  setState(() {
                    _busy = true;
                    _progress = 0;
                    _status = '말풍선 검출 모델 다운로드 중...';
                  });
                  try {
                    await ComicDetectorEngine.instance.downloadModel(
                      onProgress: (p) {
                        if (mounted) setState(() => _progress = p);
                      },
                    );
                    if (mounted) {
                      setState(() {
                        _busy = false;
                        _progress = null;
                        _status = '말풍선 검출 모델 설치 완료';
                      });
                    }
                  } catch (e) {
                    if (mounted) {
                      setState(() {
                        _busy = false;
                        _progress = null;
                        _status = '오류: $e';
                      });
                    }
                  }
                },
                onDelete: () async {
                  await ComicDetectorEngine.instance.deleteModel();
                  if (mounted) setState(() => _status = '말풍선 검출 모델 삭제됨');
                },
              ),
              const SizedBox(height: 10),
              const Text('언어별 OCR', style: TextStyle(fontSize: 12, color: Colors.white60)),
              const SizedBox(height: 6),
              _buildModelRow(
                title: '일본어 전용: Manga-OCR NAR-Small INT8 (추천)',
                subtitle: '30 MB · 1-Pass 비자기회귀 비율 유지 패치 (CER 1.7%)',
                installedFuture: MangaOcrNarEngine.instance.isInstalled(),
                busy: _busy,
                onInstall: () async {
                  setState(() {
                    _busy = true;
                    _progress = 0;
                    _status = 'Manga-OCR NAR 다운로드 중...';
                  });
                  try {
                    await MangaOcrNarEngine.instance.downloadModel(
                      onProgress: (p, stage) {
                        if (mounted) {
                          setState(() {
                            _progress = p;
                            _status = '$stage ($p%)';
                          });
                        }
                      },
                    );
                    if (mounted) {
                      setState(() {
                        _busy = false;
                        _progress = null;
                        _status = 'Manga-OCR NAR 설치 완료';
                      });
                    }
                  } catch (e) {
                    if (mounted) {
                      setState(() {
                        _busy = false;
                        _progress = null;
                        _status = '오류: $e';
                      });
                    }
                  }
                },
                onDelete: () async {
                  await MangaOcrNarEngine.instance.deleteModel();
                  if (mounted) setState(() => _status = 'Manga-OCR NAR 삭제됨');
                },
              ),
              for (final spec in PpOcrSpec.all)
                _buildModelRow(
                  title: spec.name,
                  subtitle: '${spec.sizeLabel} · 가로쓰기 고속 CTC',
                  installedFuture: PpOcrV5Engine.instance.isInstalled(spec),
                  busy: _busy,
                  onInstall: () async {
                    setState(() {
                      _busy = true;
                      _progress = 0;
                      _status = '${spec.name} 다운로드 중...';
                    });
                    try {
                      await PpOcrV5Engine.instance.downloadModel(
                        spec,
                        onProgress: (p) {
                          if (mounted) setState(() => _progress = p);
                        },
                      );
                      if (mounted) {
                        setState(() {
                          _busy = false;
                          _progress = null;
                          _status = '${spec.name} 설치 완료';
                        });
                      }
                    } catch (e) {
                      if (mounted) {
                        setState(() {
                          _busy = false;
                          _progress = null;
                          _status = '오류: $e';
                        });
                      }
                    }
                  },
                  onDelete: () async {
                    await PpOcrV5Engine.instance.deleteModel(spec);
                    if (mounted) setState(() => _status = '${spec.name} 삭제됨');
                  },
                ),
            ],
          ),
        ),
    );
  }

  Widget _buildDiagnosticsBanner(DeviceCapabilityReport cap) {
    final ramText = cap.rawProbe.totalRamMb > 0
        ? '${(cap.rawProbe.totalRamMb / 1024.0).toStringAsFixed(1)} GB (${cap.rawProbe.totalRamMb} MB)'
        : '확인 불가';
    final socText = cap.rawProbe.socModel.trim().isEmpty
        ? '알 수 없음'
        : cap.rawProbe.socModel.trim();
    final backendsText = cap.availableBackends.map((b) => b.id.toUpperCase()).join(' / ');

    return Container(
      width: double.infinity,
      margin: const EdgeInsets.only(bottom: 8),
      padding: const EdgeInsets.all(10),
      decoration: BoxDecoration(
        color: const Color(0xFF1E2230),
        borderRadius: BorderRadius.circular(10),
        border: Border.all(color: Colors.tealAccent.withValues(alpha: 0.3)),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              const Icon(Icons.memory, size: 15, color: Colors.tealAccent),
              const SizedBox(width: 6),
              Text(
                '기기 하드웨어 진단 · ${cap.classLabel}',
                style: const TextStyle(
                  fontSize: 12,
                  fontWeight: FontWeight.bold,
                  color: Colors.tealAccent,
                ),
              ),
            ],
          ),
          const SizedBox(height: 4),
          Text(
            'SoC: $socText · RAM: $ramText',
            style: const TextStyle(fontSize: 11, color: Colors.white70),
          ),
          Text(
            '지원 가속기: $backendsText · 기본 추천: ${cap.recommendedTier == LlamaTier.tier1 ? "티어 1 (1.8B)" : "티어 2 (0.6B)"} · ${cap.recommendedBackend.label}',
            style: const TextStyle(fontSize: 11, color: Colors.white70),
          ),
        ],
      ),
    );
  }

  Widget _buildWarningBanner(String message) {
    return Container(
      width: double.infinity,
      margin: const EdgeInsets.only(bottom: 8),
      padding: const EdgeInsets.all(10),
      decoration: BoxDecoration(
        color: const Color(0xFF332018),
        borderRadius: BorderRadius.circular(8),
        border: Border.all(color: Colors.amberAccent.withValues(alpha: 0.5)),
      ),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          const Icon(Icons.warning_amber_rounded, size: 16, color: Colors.amberAccent),
          const SizedBox(width: 8),
          Expanded(
            child: Text(
              message,
              style: const TextStyle(fontSize: 11, color: Colors.amberAccent),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildLlamaModelCard({
    required LlamaCatalogSpec spec,
    required LlamaInstalledModelInfo? info,
    required DeviceCapabilityReport? capability,
  }) {
    final isRecommended = capability?.recommendedTier == spec.tier;
    final isAlternative =
        (capability?.allowsTierSelection ?? false) && !isRecommended;
    final installed = info?.isInstalled ?? false;
    final manifest = info?.manifest;
    final shaOk = info?.sha256Verified;

    return Container(
      margin: const EdgeInsets.only(bottom: 8),
      padding: const EdgeInsets.all(10),
      decoration: BoxDecoration(
        color: const Color(0xFF1C1C24),
        borderRadius: BorderRadius.circular(10),
        border: Border.all(
          color: isRecommended
              ? Colors.tealAccent.withValues(alpha: 0.45)
              : Colors.white12,
        ),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              Expanded(
                child: Text(
                  spec.title,
                  style: const TextStyle(fontSize: 13, fontWeight: FontWeight.w600),
                ),
              ),
              if (isRecommended)
                Container(
                  padding: const EdgeInsets.symmetric(horizontal: 7, vertical: 2),
                  decoration: BoxDecoration(
                    color: Colors.tealAccent.withValues(alpha: 0.16),
                    borderRadius: BorderRadius.circular(6),
                    border: Border.all(color: Colors.tealAccent.withValues(alpha: 0.5)),
                  ),
                  child: const Text(
                    '내 기기 추천',
                    style: TextStyle(
                      fontSize: 10,
                      fontWeight: FontWeight.bold,
                      color: Colors.tealAccent,
                    ),
                  ),
                )
              else if (isAlternative)
                Container(
                  padding: const EdgeInsets.symmetric(horizontal: 7, vertical: 2),
                  decoration: BoxDecoration(
                    color: Colors.white10,
                    borderRadius: BorderRadius.circular(6),
                  ),
                  child: const Text(
                    '경량 선택',
                    style: TextStyle(fontSize: 10, color: Colors.white70),
                  ),
                ),
            ],
          ),
          const SizedBox(height: 3),
          Text(
            spec.subtitle,
            style: const TextStyle(fontSize: 11, color: Colors.white54),
          ),
          if (manifest != null)
            Padding(
              padding: const EdgeInsets.only(top: 4),
              child: Text(
                '매니페스트: ${manifest.modelId} · ${manifest.quantType} · '
                '${(manifest.sizeBytes / (1024 * 1024)).toStringAsFixed(0)} MB · '
                '${shaOk == true ? "SHA-256 통과" : (shaOk == false ? "SHA-256 불일치" : "설치됨")}',
                style: TextStyle(
                  fontSize: 10,
                  color: shaOk == false ? Colors.redAccent : Colors.white70,
                ),
              ),
            ),
          const SizedBox(height: 6),
          Row(
            mainAxisAlignment: MainAxisAlignment.end,
            children: [
              if (installed) ...[
                TextButton(
                  onPressed: _busy ? null : () => _verifyInstalledSha(spec.tier),
                  child: const Text('SHA-256 검증', style: TextStyle(fontSize: 11)),
                ),
                TextButton(
                  onPressed: _busy
                      ? null
                      : () async {
                          await _llama.deleteModel(spec.tier);
                          await _refreshDiagnosticsAndModels();
                          if (mounted) {
                            setState(() => _status = '${spec.title} 삭제됨');
                          }
                        },
                  child: const Text(
                    '삭제',
                    style: TextStyle(color: Colors.redAccent, fontSize: 12),
                  ),
                ),
              ] else
                FilledButton.tonal(
                  onPressed: _busy ? null : () => _promptAndInstallLlama(spec),
                  child: const Text('설치', style: TextStyle(fontSize: 12)),
                ),
            ],
          ),
        ],
      ),
    );
  }

  Widget _buildAdvancedControlsCard(DeviceCapabilityReport? cap) {
    final legacyCount = (_hasLegacyQwen ? 1 : 0) + (_hasLegacyHymt ? 1 : 0);

    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(10),
      decoration: BoxDecoration(
        color: const Color(0xFF1A1A22),
        borderRadius: BorderRadius.circular(10),
        border: Border.all(color: Colors.white12),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          const Text(
            '고급 가속 백엔드 수동 선택 및 진단',
            style: TextStyle(fontSize: 12, fontWeight: FontWeight.w600, color: Colors.white70),
          ),
          const SizedBox(height: 6),
          Wrap(
            spacing: 6,
            runSpacing: 6,
            children: [
              for (final backend in LlamaBackend.values)
                ChoiceChip(
                  label: Text(backend.id.toUpperCase(), style: const TextStyle(fontSize: 11)),
                  selected: _selectedBackend == backend,
                  onSelected: _busy
                      ? null
                      : (selected) async {
                          if (!selected) return;
                          await _llama.setBackendOverride(backend);
                          if (!mounted) return;
                          setState(() {
                            _selectedBackend = backend;
                            _status = '백엔드 설정 변경: ${backend.label}';
                          });
                        },
                ),
            ],
          ),
          if (cap != null &&
              _selectedBackend != LlamaBackend.auto &&
              !cap.availableBackends.contains(_selectedBackend))
            Padding(
              padding: const EdgeInsets.only(top: 4),
              child: Text(
                '주의: 현재 기기에서 ${_selectedBackend.label} 미지원 시 런타임에서 하위 백엔드로 자동 폴백됩니다.',
                style: const TextStyle(fontSize: 10, color: Colors.amberAccent),
              ),
            ),
          const SizedBox(height: 8),
          Wrap(
            spacing: 8,
            runSpacing: 6,
            children: [
              OutlinedButton.icon(
                onPressed: _busy ? null : _runBenchmark,
                icon: const Icon(Icons.speed, size: 15),
                label: const Text('실측 벤치마크 테스트', style: TextStyle(fontSize: 11)),
              ),
              OutlinedButton.icon(
                onPressed: (_busy || legacyCount == 0) ? null : _cleanupLegacyOnnx,
                icon: const Icon(Icons.cleaning_services_outlined, size: 15),
                label: Text(
                  legacyCount > 0
                      ? '구형 ONNX 일괄 정리 ($legacyCount종)'
                      : '구형 ONNX 없음',
                  style: const TextStyle(fontSize: 11),
                ),
              ),
            ],
          ),
          if (_benchmarkResult != null)
            Padding(
              padding: const EdgeInsets.only(top: 6),
              child: Text(
                '벤치마크 결과: ${_benchmarkResult!.message}',
                style: TextStyle(
                  fontSize: 11,
                  color: _benchmarkResult!.success
                      ? Colors.tealAccent
                      : Colors.amberAccent,
                ),
              ),
            ),
        ],
      ),
    );
  }
}

Widget _buildModelRow({
  required String title,
  required String subtitle,
  required Future<bool> installedFuture,
  required bool busy,
  required VoidCallback onInstall,
  required VoidCallback onDelete,
}) {
  return FutureBuilder<bool>(
    future: installedFuture,
    builder: (_, snap) {
      final installed = snap.data ?? false;
      return ListTile(
        dense: true,
        contentPadding: EdgeInsets.zero,
        title: Text(title, style: const TextStyle(fontSize: 13, fontWeight: FontWeight.w600)),
        subtitle: Text(subtitle, style: const TextStyle(fontSize: 11, color: Colors.white54)),
        trailing: installed
            ? TextButton(
                onPressed: busy ? null : onDelete,
                child: const Text('삭제', style: TextStyle(color: Colors.redAccent, fontSize: 12)),
              )
            : FilledButton.tonal(
                onPressed: busy ? null : onInstall,
                child: const Text('설치', style: TextStyle(fontSize: 12)),
              ),
      );
    },
  );
}
