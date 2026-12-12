import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:isolate';
import 'dart:typed_data';

import 'package:flutter/foundation.dart';
import 'package:http/http.dart' as http;
import 'package:path_provider/path_provider.dart';

import '../src/rust/api/device_probe.dart' as frb_probe;
import '../src/rust/api/llama_runner.dart' as frb_llama;
import '../src/rust/frb_generated.dart';

enum LlamaTier {
  tier1('tier1'),
  tier2('tier2');

  final String id;
  const LlamaTier(this.id);

  static LlamaTier fromId(String raw) {
    return raw.trim().toLowerCase() == 'tier1' ? LlamaTier.tier1 : LlamaTier.tier2;
  }
}

enum LlamaBackend {
  auto('auto', '자동 (추천)'),
  htp('htp', 'Hexagon NPU (HTP)'),
  vulkan('vulkan', 'Vulkan GPU'),
  opencl('opencl', 'OpenCL GPU (Adreno)'),
  cpu('cpu', 'ARM CPU');

  final String id;
  final String label;
  const LlamaBackend(this.id, this.label);

  static LlamaBackend fromId(String raw) {
    switch (raw.trim().toLowerCase()) {
      case 'htp':
        return LlamaBackend.htp;
      case 'vulkan':
        return LlamaBackend.vulkan;
      case 'opencl':
        return LlamaBackend.opencl;
      case 'cpu':
        return LlamaBackend.cpu;
      default:
        return LlamaBackend.auto;
    }
  }
}

class PrefetchPreemptedException implements Exception {
  const PrefetchPreemptedException();

  @override
  String toString() => 'PrefetchPreemptedException';
}

enum LlamaRequestPriority {
  foreground('foreground'),
  prefetch('prefetch');

  final String id;
  const LlamaRequestPriority(this.id);
}

enum LlamaPromptFormat { compactPipe, bracket }

enum DeviceTierClass {
  flagshipNpu('플래그십 NPU'),
  midHighGpu('중상급 GPU'),
  standardCpu('일반 / 저사양 CPU');

  final String label;
  const DeviceTierClass(this.label);
}

enum LlamaDownloadStage {
  checkingSpace,
  downloading,
  resuming,
  verifyingSha256,
  finalizing,
  completed,
}

class LlamaDownloadProgress {
  final int receivedBytes;
  final int totalBytes;
  final int percent;
  final LlamaDownloadStage stage;
  final bool isResumed;
  final String message;

  const LlamaDownloadProgress({
    required this.receivedBytes,
    required this.totalBytes,
    required this.percent,
    required this.stage,
    required this.isResumed,
    required this.message,
  });
}

class InsufficientDiskSpaceException implements Exception {
  final int requiredBytes;
  final int availableBytes;

  const InsufficientDiskSpaceException({
    required this.requiredBytes,
    required this.availableBytes,
  });

  @override
  String toString() {
    final reqMb = (requiredBytes / (1024 * 1024)).ceil();
    final availMb = (availableBytes / (1024 * 1024)).floor();
    return '저장 공간 부족: 최소 ${reqMb}MB 필요 (남은 공간 ${availMb}MB)';
  }
}

class Sha256VerificationException implements Exception {
  final String expected;
  final String actual;

  const Sha256VerificationException({
    required this.expected,
    required this.actual,
  });

  @override
  String toString() => 'SHA-256 무결성 검증 실패 (expected: $expected, actual: $actual)';
}

class DiskSpaceStatus {
  final int requiredBytes;
  final int? availableBytes;
  final bool hasEnoughSpace;

  const DiskSpaceStatus({
    required this.requiredBytes,
    required this.availableBytes,
    required this.hasEnoughSpace,
  });
}

class LlamaModelManifest {
  final String modelId;
  final String tier;
  final String archProfile;
  final String promptTemplateVersion;
  final String ggufFilename;
  final int vocabSize;
  final String quantType;
  final int sizeBytes;
  final String sha256;
  final List<String> stopTokens;
  final int maxBatchLines;
  final int maxChunkInputTokens;
  final String? downloadUrl;

  const LlamaModelManifest({
    required this.modelId,
    required this.tier,
    required this.archProfile,
    required this.promptTemplateVersion,
    required this.ggufFilename,
    required this.vocabSize,
    required this.quantType,
    required this.sizeBytes,
    required this.sha256,
    required this.stopTokens,
    required this.maxBatchLines,
    required this.maxChunkInputTokens,
    this.downloadUrl,
  });

  static final RegExp _sha256Pattern = RegExp(r'^[0-9a-f]{64}$');

  static String _requireNonEmptyString(Map<String, dynamic> json, String key) {
    final val = json[key];
    if (val is! String || val.trim().isEmpty) {
      throw FormatException('model_manifest.json 필수 문자열 필드 누락 또는 비어 있음: $key');
    }
    return val.trim();
  }

  static int _requirePositiveInt(Map<String, dynamic> json, String key) {
    final val = json[key];
    if (val is! num || val.toInt() <= 0) {
      throw FormatException('model_manifest.json 필수 양의 정수 필드 누락 또는 잘못됨: $key');
    }
    return val.toInt();
  }

  factory LlamaModelManifest.fromJsonString(String rawJson) {
    final decoded = jsonDecode(rawJson);
    if (decoded is! Map<String, dynamic>) {
      throw const FormatException('model_manifest.json 루트는 JSON 객체여야 합니다');
    }
    return LlamaModelManifest.fromJson(decoded);
  }

  factory LlamaModelManifest.fromJson(Map<String, dynamic> json) {
    final modelId = _requireNonEmptyString(json, 'model_id');
    final tier = _requireNonEmptyString(json, 'tier').toLowerCase();
    if (tier != 'tier1' && tier != 'tier2') {
      throw FormatException('지원되지 않는 tier 값: $tier (tier1 또는 tier2 필요)');
    }

    final archProfile = _requireNonEmptyString(json, 'arch_profile');
    final promptTemplateVersion = _requireNonEmptyString(json, 'prompt_template_version');
    final ggufFilename = _requireNonEmptyString(json, 'gguf_filename');
    if (!ggufFilename.toLowerCase().endsWith('.gguf') ||
        ggufFilename.contains('/') ||
        ggufFilename.contains('\\') ||
        ggufFilename.contains('..')) {
      throw FormatException('잘못된 gguf_filename 형식: $ggufFilename');
    }

    final vocabSize = _requirePositiveInt(json, 'vocab_size');
    final quantType = _requireNonEmptyString(json, 'quant_type');
    final sizeBytes = _requirePositiveInt(json, 'size_bytes');
    final sha256 = _requireNonEmptyString(json, 'sha256').toLowerCase();
    if (!_sha256Pattern.hasMatch(sha256)) {
      throw FormatException('유효하지 않은 sha256 해시 형식: $sha256');
    }

    final rawStops = json['stop_tokens'];
    if (rawStops is! List || rawStops.isEmpty) {
      throw const FormatException('model_manifest.json stop_tokens 배열이 비어 있거나 누락됨');
    }
    final stopTokens = <String>[];
    for (final item in rawStops) {
      if (item is! String || item.isEmpty) {
        throw const FormatException('stop_tokens 항목은 비어 있지 않은 문자열이어야 합니다');
      }
      stopTokens.add(item);
    }

    final maxBatchLines = _requirePositiveInt(json, 'max_batch_lines');
    final maxChunkInputTokens = _requirePositiveInt(json, 'max_chunk_input_tokens');
    final downloadUrlRaw = json['download_url'];
    final downloadUrl = downloadUrlRaw is String && downloadUrlRaw.trim().isNotEmpty
        ? downloadUrlRaw.trim()
        : null;

    return LlamaModelManifest(
      modelId: modelId,
      tier: tier,
      archProfile: archProfile,
      promptTemplateVersion: promptTemplateVersion,
      ggufFilename: ggufFilename,
      vocabSize: vocabSize,
      quantType: quantType,
      sizeBytes: sizeBytes,
      sha256: sha256,
      stopTokens: List<String>.unmodifiable(stopTokens),
      maxBatchLines: maxBatchLines,
      maxChunkInputTokens: maxChunkInputTokens,
      downloadUrl: downloadUrl,
    );
  }

  Map<String, dynamic> toJson() => {
        'model_id': modelId,
        'tier': tier,
        'arch_profile': archProfile,
        'prompt_template_version': promptTemplateVersion,
        'gguf_filename': ggufFilename,
        'vocab_size': vocabSize,
        'quant_type': quantType,
        'size_bytes': sizeBytes,
        'sha256': sha256,
        'stop_tokens': stopTokens,
        'max_batch_lines': maxBatchLines,
        'max_chunk_input_tokens': maxChunkInputTokens,
        if (downloadUrl != null) 'download_url': downloadUrl,
      };

  LlamaTier get tierEnum => LlamaTier.fromId(tier);

  bool get isHtpCompatibleQuant {
    final q = quantType.toUpperCase();
    return q == 'Q4_0' || q == 'IQ4_NL' || q == 'Q8_0';
  }

  LlamaPromptFormat get preferredPromptFormat {
    final v = promptTemplateVersion.toLowerCase();
    if (v.contains('bracket') || v.contains('standard')) {
      return LlamaPromptFormat.bracket;
    }
    return LlamaPromptFormat.compactPipe;
  }
}

class LlamaCatalogSpec {
  final LlamaTier tier;
  final String dirName;
  final String title;
  final String subtitle;
  final String archProfile;
  final String defaultGgufFilename;
  final String defaultQuantType;
  final int estimatedSizeBytes;
  final String? defaultManifestUrl;
  final String? fallbackManifestUrl;

  const LlamaCatalogSpec({
    required this.tier,
    required this.dirName,
    required this.title,
    required this.subtitle,
    required this.archProfile,
    required this.defaultGgufFilename,
    required this.defaultQuantType,
    required this.estimatedSizeBytes,
    this.defaultManifestUrl,
    this.fallbackManifestUrl,
  });

  static const LlamaCatalogSpec tier1 = LlamaCatalogSpec(
    tier: LlamaTier.tier1,
    dirName: 'hymt_15_18b_gguf_v1',
    title: '티어 1: HY-MT1.5-1.6B CJK+EN GGUF',
    subtitle: '약 909 MB (Q4_0 · 49K 어휘 축소) · Hexagon NPU(HTP)/Vulkan GPU 고속 문맥 번역',
    archProfile: 'hymt_v1',
    defaultGgufFilename: 'hy-mt1.5-1.6b-cjk-en-base-q4_0.gguf',
    defaultQuantType: 'Q4_0',
    estimatedSizeBytes: 953261792,
    defaultManifestUrl:
        'https://github.com/hanyuec8/translation-lab/releases/download/models-v1/tier1_model_manifest.json',
    fallbackManifestUrl:
        'https://huggingface.co/hanyuec8/violet-translate-model/resolve/main/tier1/model_manifest.json',
  );

  static const LlamaCatalogSpec tier2 = LlamaCatalogSpec(
    tier: LlamaTier.tier2,
    dirName: 'qwen3_06b_gguf_v1',
    title: '티어 2: Qwen3-0.47B 32K SFT GGUF',
    subtitle: '약 264 MB (Q4_0 · 32K 어휘 축소) · 전 기기 CPU/Vulkan/NPU 호환 초경량 문맥 번역',
    archProfile: 'qwen3_no_think',
    defaultGgufFilename: 'qwen3-0.47b-jako-32k-q4_0.gguf',
    defaultQuantType: 'Q4_0',
    estimatedSizeBytes: 276695968,
    defaultManifestUrl:
        'https://github.com/hanyuec8/translation-lab/releases/download/models-v1/tier2_model_manifest.json',
    fallbackManifestUrl:
        'https://huggingface.co/hanyuec8/violet-translate-model/resolve/main/tier2/model_manifest.json',
  );

  static const List<LlamaCatalogSpec> all = [tier1, tier2];

  static LlamaCatalogSpec forTier(LlamaTier tier) =>
      tier == LlamaTier.tier1 ? tier1 : tier2;
}

class LlamaInstalledModelInfo {
  final LlamaCatalogSpec spec;
  final bool isInstalled;
  final bool hasManifest;
  final bool hasGguf;
  final LlamaModelManifest? manifest;
  final int? ggufActualBytes;
  final bool? sha256Verified;
  final String dirPath;

  const LlamaInstalledModelInfo({
    required this.spec,
    required this.isInstalled,
    required this.hasManifest,
    required this.hasGguf,
    required this.manifest,
    required this.ggufActualBytes,
    required this.sha256Verified,
    required this.dirPath,
  });
}

class LlamaDeviceProbeInfo {
  final String socModel;
  final int totalRamMb;
  final bool supportsHtp;
  final bool supportsVulkan;
  final String recommendedTier;
  final List<String> availableBackends;

  const LlamaDeviceProbeInfo({
    required this.socModel,
    required this.totalRamMb,
    required this.supportsHtp,
    required this.supportsVulkan,
    required this.recommendedTier,
    required this.availableBackends,
  });
}

class DeviceCapabilityReport {
  final LlamaDeviceProbeInfo rawProbe;
  final DeviceTierClass deviceClass;
  final LlamaTier recommendedTier;
  final LlamaBackend recommendedBackend;
  final List<LlamaBackend> availableBackends;
  final bool allowsTierSelection;
  final String diagnosticsSummary;

  const DeviceCapabilityReport({
    required this.rawProbe,
    required this.deviceClass,
    required this.recommendedTier,
    required this.recommendedBackend,
    required this.availableBackends,
    required this.allowsTierSelection,
    required this.diagnosticsSummary,
  });

  String get classLabel => deviceClass.label;
}

class DeviceCapabilityDetector {
  /// 안드로이드 8GB 기기의 커널/모뎀 예약 제외 실측 MemTotal (~7.2GB~8.0GB) 기준
  static const int kMin8GbDeviceRamMb = 7168;
  static const int kMaxLowRamMb = 6144;

  static final RegExp _smModelRegex = RegExp(r'\bSM(\d{4})\b', caseSensitive: false);

  static bool isFlagshipSnapdragonNpu(String socModel) {
    final upper = socModel.trim().toUpperCase();
    if (upper.isEmpty || upper == 'UNKNOWN') return false;

    final match = _smModelRegex.firstMatch(upper);
    if (match != null) {
      final code = int.tryParse(match.group(1)!) ?? 0;
      // SM8550 (8 Gen 2), SM8650 (8 Gen 3), SM8750+ (8 Elite 및 차세대 플래그십)
      if (code == 8550 || code == 8650 || (code >= 8750 && code < 9000)) {
        return true;
      }
      return false;
    }

    return upper.contains('SNAPDRAGON 8 GEN 2') ||
        upper.contains('SNAPDRAGON 8 GEN 3') ||
        upper.contains('SNAPDRAGON 8 ELITE');
  }

  static bool isQualcommSoc(String socModel) {
    final upper = socModel.trim().toUpperCase();
    return upper.contains('SM') ||
        upper.contains('QTI') ||
        upper.contains('QUALCOMM') ||
        upper.contains('SNAPDRAGON');
  }

  static DeviceCapabilityReport evaluate(LlamaDeviceProbeInfo probe) {
    final ramMb = probe.totalRamMb;
    final has8GbPlus = ramMb >= kMin8GbDeviceRamMb;
    final isLowOrStandardRam = ramMb <= 0 || ramMb <= kMaxLowRamMb || !has8GbPlus;

    final DeviceTierClass deviceClass;
    final LlamaTier recommendedTier;
    final LlamaBackend recommendedBackend;
    final List<LlamaBackend> backends = <LlamaBackend>[];
    final bool allowsTierSelection;

    if (isLowOrStandardRam) {
      deviceClass = DeviceTierClass.standardCpu;
      recommendedTier = LlamaTier.tier2;
      recommendedBackend = LlamaBackend.cpu;
      if (probe.supportsVulkan) {
        backends.add(LlamaBackend.vulkan);
      }
      backends.add(LlamaBackend.cpu);
      allowsTierSelection = false;
    } else if (isFlagshipSnapdragonNpu(probe.socModel) && probe.supportsHtp) {
      deviceClass = DeviceTierClass.flagshipNpu;
      recommendedTier = LlamaTier.tier1;
      recommendedBackend = LlamaBackend.htp;
      backends.add(LlamaBackend.htp);
      if (probe.supportsVulkan) {
        backends.add(LlamaBackend.vulkan);
      }
      backends.add(LlamaBackend.cpu);
      allowsTierSelection = false;
    } else if (probe.supportsVulkan) {
      deviceClass = DeviceTierClass.midHighGpu;
      recommendedTier = LlamaTier.tier1;
      recommendedBackend = LlamaBackend.vulkan;
      backends.add(LlamaBackend.vulkan);
      backends.add(LlamaBackend.cpu);
      allowsTierSelection = true;
    } else {
      deviceClass = DeviceTierClass.standardCpu;
      recommendedTier = LlamaTier.tier2;
      recommendedBackend = LlamaBackend.cpu;
      backends.add(LlamaBackend.cpu);
      allowsTierSelection = false;
    }

    final ramGbStr = ramMb > 0 ? '${(ramMb / 1024.0).toStringAsFixed(1)} GB' : '확인 불가';
    final backendNames = backends.map((b) => b.id.toUpperCase()).join(', ');
    final socLabel = probe.socModel.trim().isEmpty ? '알 수 없음' : probe.socModel.trim();
    final summary =
        'SoC: $socLabel · RAM: $ramGbStr · 등급: ${deviceClass.label} · 지원 가속기: $backendNames';

    return DeviceCapabilityReport(
      rawProbe: probe,
      deviceClass: deviceClass,
      recommendedTier: recommendedTier,
      recommendedBackend: recommendedBackend,
      availableBackends: List<LlamaBackend>.unmodifiable(backends),
      allowsTierSelection: allowsTierSelection,
      diagnosticsSummary: summary,
    );
  }
}

class LlamaBatchRequest {
  final String modelDir;
  final String ggufFilename;
  final String profileId;
  final String promptTemplateVersion;
  final List<String> lines;
  final String formattedPrompt;
  final List<String> stopTokens;
  final int maxBatchLines;
  final int maxChunkInputTokens;
  final String backendPref;
  final String priority;
  final int maxNewTokens;
  final int timeoutMs;

  const LlamaBatchRequest({
    required this.modelDir,
    required this.ggufFilename,
    required this.profileId,
    required this.promptTemplateVersion,
    required this.lines,
    required this.formattedPrompt,
    required this.stopTokens,
    required this.maxBatchLines,
    required this.maxChunkInputTokens,
    required this.backendPref,
    required this.priority,
    required this.maxNewTokens,
    required this.timeoutMs,
  });
}

class LlamaBatchResult {
  final List<String> translations;
  final String activeBackend;
  final int offloadedLayers;
  final double elapsedMs;
  final List<int> recoveredIndices;
  final String? errorCode;
  final double? tokensPerSec;

  const LlamaBatchResult({
    required this.translations,
    required this.activeBackend,
    required this.offloadedLayers,
    required this.elapsedMs,
    this.recoveredIndices = const [],
    this.errorCode,
    this.tokensPerSec,
  });

  bool get isSuccess => errorCode == null;
}

class LlamaTranslationResponse {
  final LlamaTier tier;
  final String modelId;
  final List<String> translations;
  final String activeBackend;
  final int offloadedLayers;
  final double elapsedMs;
  final List<int> recoveredIndices;
  final double? tokensPerSec;

  const LlamaTranslationResponse({
    required this.tier,
    required this.modelId,
    required this.translations,
    required this.activeBackend,
    required this.offloadedLayers,
    required this.elapsedMs,
    required this.recoveredIndices,
    this.tokensPerSec,
  });

  String get engineDisplayLabel {
    final prefix = tier == LlamaTier.tier1 ? 'HY-MT1.5 1.6B GGUF' : 'Qwen3-0.47B GGUF';
    return '$prefix (${activeBackend.toUpperCase()})';
  }
}

class LlamaBenchmarkResult {
  final bool success;
  final LlamaTier? tier;
  final String activeBackend;
  final int offloadedLayers;
  final double elapsedMs;
  final double? tokensPerSec;
  final String message;

  const LlamaBenchmarkResult({
    required this.success,
    required this.tier,
    required this.activeBackend,
    required this.offloadedLayers,
    required this.elapsedMs,
    this.tokensPerSec,
    required this.message,
  });
}

/// FRB 바인딩 생성 전후를 연결하는 추상 네이티브 브리지 인터페이스
abstract class LlamaBridge {
  Future<LlamaDeviceProbeInfo> probeDevice();
  Future<LlamaBatchResult> runBatch(LlamaBatchRequest request);
  Future<void> unloadModel();
  Future<void> cancelPrefetch();
  Future<int?> getFreeDiskBytes(String directoryPath);
}

/// 실 Rust FRB (`device_probe.dart` / `llama_runner.dart`) 어댑터 브리지
class FrbLlamaBridge implements LlamaBridge {
  const FrbLlamaBridge();

  static const StubLlamaBridge _fallback = StubLlamaBridge();

  @override
  Future<LlamaDeviceProbeInfo> probeDevice() async {
    if (!RustLib.instance.initialized) {
      return _fallback.probeDevice();
    }
    final info = frb_probe.probeDeviceCapabilitiesSync();
    return LlamaDeviceProbeInfo(
      socModel: info.socModel,
      totalRamMb: info.totalRamMb.toInt(),
      supportsHtp: info.supportsHtp,
      supportsVulkan: info.supportsVulkan,
      recommendedTier: info.recommendedTier,
      availableBackends: info.availableBackends,
    );
  }

  @override
  Future<LlamaBatchResult> runBatch(LlamaBatchRequest request) async {
    if (!RustLib.instance.initialized) {
      return _fallback.runBatch(request);
    }
    final useCompactPrompt =
        request.promptTemplateVersion.toLowerCase().contains('compact') ||
        request.formattedPrompt.contains('<|ja2ko|>');
    final cfg = frb_llama.LlamaInferenceConfig(
      modelDir: request.modelDir,
      ggufFilename: request.ggufFilename.isEmpty ? null : request.ggufFilename,
      profileId: request.profileId,
      backendPref: request.backendPref,
      priority: request.priority,
      nCtx: 512,
      maxNewTokens: request.maxNewTokens,
      timeoutMs: request.timeoutMs,
      maxBatchLines: request.maxBatchLines,
      maxChunkInputTokens: request.maxChunkInputTokens,
      repeatPenalty: 1.06,
      useCompactPrompt: useCompactPrompt,
    );
    final res = await frb_llama.runLlamaJakoBatchConfigured(
      config: cfg,
      lines: request.lines,
    );
    return LlamaBatchResult(
      translations: res.translations,
      activeBackend: res.activeBackend,
      offloadedLayers: res.offloadedLayers,
      elapsedMs: res.elapsedMs,
      recoveredIndices: res.recoveredIndices.toList(growable: false),
      errorCode: res.errorCode.isEmpty ? null : res.errorCode,
    );
  }

  @override
  Future<void> unloadModel() async {
    if (!RustLib.instance.initialized) return;
    frb_llama.unloadLlamaModelSync();
  }

  @override
  Future<void> cancelPrefetch() async {
    // Rust `PreemptiblePriorityQueue`가 foreground 진입 시 1토큰 단위로 prefetch를 자동 선점 중단합니다.
  }

  @override
  Future<int?> getFreeDiskBytes(String directoryPath) =>
      _fallback.getFreeDiskBytes(directoryPath);
}

/// FRB `device_probe.dart` / `llama_runner.dart` 미초기화 환경(유닛 테스트 등)용 스텁 브리지
class StubLlamaBridge implements LlamaBridge {
  const StubLlamaBridge();

  @override
  Future<LlamaDeviceProbeInfo> probeDevice() async {
    var ramMb = 0;
    try {
      if (Platform.isAndroid || Platform.isLinux) {
        final meminfo = File('/proc/meminfo');
        if (await meminfo.exists()) {
          final lines = await meminfo.readAsLines();
          for (final line in lines) {
            if (line.startsWith('MemTotal:')) {
              final m = RegExp(r'(\d+)').firstMatch(line);
              if (m != null) {
                final kb = int.tryParse(m.group(1)!) ?? 0;
                ramMb = kb ~/ 1024;
              }
              break;
            }
          }
        }
      }
    } catch (_) {}

    return LlamaDeviceProbeInfo(
      socModel: 'unknown',
      totalRamMb: ramMb,
      supportsHtp: false,
      supportsVulkan: false,
      recommendedTier: 'tier2',
      availableBackends: const ['cpu'],
    );
  }

  @override
  Future<LlamaBatchResult> runBatch(LlamaBatchRequest request) async {
    return const LlamaBatchResult(
      translations: [],
      activeBackend: 'cpu',
      offloadedLayers: 0,
      elapsedMs: 0,
      errorCode: 'llama_bridge_unavailable',
    );
  }

  @override
  Future<void> unloadModel() async {}

  @override
  Future<void> cancelPrefetch() async {}

  @override
  Future<int?> getFreeDiskBytes(String directoryPath) async {
    try {
      if (Platform.isAndroid || Platform.isLinux || Platform.isMacOS) {
        final res = await Process.run('df', ['-k', directoryPath])
            .timeout(const Duration(seconds: 2));
        if (res.exitCode == 0) {
          final lines = res.stdout.toString().trim().split('\n');
          if (lines.length >= 2) {
            final parts = lines.last.trim().split(RegExp(r'\s+'));
            if (parts.length >= 4) {
              final availKb = int.tryParse(parts[3]);
              if (availKb != null) {
                return availKb * 1024;
              }
            }
          }
        }
      }
    } catch (_) {}
    return null;
  }
}

class LlamaParsedOutput {
  final List<String?> lines;
  final List<int> missingIndices;

  const LlamaParsedOutput({
    required this.lines,
    required this.missingIndices,
  });

  bool get isComplete => missingIndices.isEmpty;
}

class LlamaBatchCodec {
  static final RegExp _thinkTagRegex = RegExp(r'<think>[\s\S]*?</think>', multiLine: true);
  static final RegExp _pipeLineRegex = RegExp(r'^(\d+)\s*\|\s*(.*)$');
  static final RegExp _bracketLineRegex = RegExp(r'^\[(\d+)\]\s*(.*)$');

  static String formatBatchPrompt(
    List<String> lines, {
    LlamaPromptFormat format = LlamaPromptFormat.compactPipe,
  }) {
    if (lines.isEmpty) return '';
    final buf = StringBuffer();
    if (format == LlamaPromptFormat.compactPipe) {
      buf.writeln('<|ja2ko|>');
      for (var i = 0; i < lines.length; i++) {
        final cleaned = lines[i].replaceAll(RegExp(r'\s+'), ' ').trim();
        buf.write('${i + 1}|$cleaned');
        if (i + 1 < lines.length) buf.writeln();
      }
    } else {
      for (var i = 0; i < lines.length; i++) {
        final cleaned = lines[i].replaceAll(RegExp(r'\s+'), ' ').trim();
        buf.write('[${i + 1}] $cleaned');
        if (i + 1 < lines.length) buf.writeln();
      }
    }
    return buf.toString();
  }

  static LlamaParsedOutput parseBatchOutput(String rawOutput, int expectedCount) {
    if (expectedCount <= 0) {
      return const LlamaParsedOutput(lines: [], missingIndices: []);
    }

    final cleanedRaw = rawOutput.replaceAll(_thinkTagRegex, '').trim();
    final parsed = List<String?>.filled(expectedCount, null);

    for (final rawLine in cleanedRaw.split(RegExp(r'\r?\n'))) {
      final line = rawLine.trim();
      if (line.isEmpty) continue;

      final pipeMatch = _pipeLineRegex.firstMatch(line);
      if (pipeMatch != null) {
        final idx = int.tryParse(pipeMatch.group(1)!);
        final text = pipeMatch.group(2)!.trim();
        if (idx != null && idx >= 1 && idx <= expectedCount && text.isNotEmpty) {
          parsed[idx - 1] ??= text;
        }
        continue;
      }

      final bracketMatch = _bracketLineRegex.firstMatch(line);
      if (bracketMatch != null) {
        final idx = int.tryParse(bracketMatch.group(1)!);
        final text = bracketMatch.group(2)!.trim();
        if (idx != null && idx >= 1 && idx <= expectedCount && text.isNotEmpty) {
          parsed[idx - 1] ??= text;
        }
      }
    }

    final missing = <int>[];
    for (var i = 0; i < expectedCount; i++) {
      if (parsed[i] == null || parsed[i]!.trim().isEmpty) {
        missing.add(i);
      }
    }

    return LlamaParsedOutput(
      lines: parsed,
      missingIndices: missing,
    );
  }

  /// CJK/일본어 보수적 토큰 수 추정치 (n_ctx=1024 잘림 방지용)
  static int estimateInputTokens(String line) {
    final trimmed = line.trim();
    if (trimmed.isEmpty) return 4;
    // 번호 마커 및 구분자 오버헤드 포함 보수적 추정
    return (trimmed.runes.length * 1.25).ceil() + 5;
  }

  static List<List<String>> chunkLines(
    List<String> lines, {
    required int maxBatchLines,
    required int maxChunkInputTokens,
  }) {
    if (lines.isEmpty) return const [];
    final maxLines = maxBatchLines > 0 ? maxBatchLines : 8;
    final maxTokens = maxChunkInputTokens > 0 ? maxChunkInputTokens : 350;

    final chunks = <List<String>>[];
    var current = <String>[];
    var currentTokens = 8; // 프롬프트 헤더 여유분

    for (final line in lines) {
      final lineTokens = estimateInputTokens(line);
      final exceedsLines = current.length >= maxLines;
      final exceedsTokens = current.isNotEmpty && (currentTokens + lineTokens > maxTokens);

      if (exceedsLines || exceedsTokens) {
        chunks.add(current);
        current = <String>[];
        currentTokens = 8;
      }
      current.add(line);
      currentTokens += lineTokens;
    }

    if (current.isNotEmpty) {
      chunks.add(current);
    }
    return chunks;
  }
}

/// 외부 패키지 의존 없는 스트리밍 순수 Dart SHA-256 구현 (FIPS 180-4)
class StreamingSha256 {
  static const List<int> _k = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
  ];

  final Uint32List _h = Uint32List.fromList([
    0x6a09e667,
    0xbb67ae85,
    0x3c6ef372,
    0xa54ff53a,
    0x510e527f,
    0x9b05688c,
    0x1f83d9ab,
    0x5be0cd19,
  ]);
  final Uint8List _buffer = Uint8List(64);
  final Uint32List _w = Uint32List(64);
  int _bufferLen = 0;
  int _totalBytes = 0;

  static int _rotr(int x, int n) => ((x >>> n) | (x << (32 - n))) & 0xffffffff;

  void add(List<int> bytes) {
    var offset = 0;
    var remaining = bytes.length;
    _totalBytes += remaining;

    if (_bufferLen > 0) {
      final take = (64 - _bufferLen) < remaining ? (64 - _bufferLen) : remaining;
      _buffer.setRange(_bufferLen, _bufferLen + take, bytes, offset);
      _bufferLen += take;
      offset += take;
      remaining -= take;
      if (_bufferLen == 64) {
        _processBlock(_buffer, 0);
        _bufferLen = 0;
      }
    }

    while (remaining >= 64) {
      _processBlock(bytes, offset);
      offset += 64;
      remaining -= 64;
    }

    if (remaining > 0) {
      _buffer.setRange(0, remaining, bytes, offset);
      _bufferLen = remaining;
    }
  }

  void _processBlock(List<int> data, int offset) {
    for (var i = 0; i < 16; i++) {
      final base = offset + i * 4;
      _w[i] = ((data[base] & 0xff) << 24) |
          ((data[base + 1] & 0xff) << 16) |
          ((data[base + 2] & 0xff) << 8) |
          (data[base + 3] & 0xff);
    }
    for (var i = 16; i < 64; i++) {
      final w15 = _w[i - 15];
      final w2 = _w[i - 2];
      final s0 = _rotr(w15, 7) ^ _rotr(w15, 18) ^ (w15 >>> 3);
      final s1 = _rotr(w2, 17) ^ _rotr(w2, 19) ^ (w2 >>> 10);
      _w[i] = (_w[i - 16] + s0 + _w[i - 7] + s1) & 0xffffffff;
    }

    var a = _h[0];
    var b = _h[1];
    var c = _h[2];
    var d = _h[3];
    var e = _h[4];
    var f = _h[5];
    var g = _h[6];
    var h = _h[7];

    for (var i = 0; i < 64; i++) {
      final s1 = _rotr(e, 6) ^ _rotr(e, 11) ^ _rotr(e, 25);
      final ch = (e & f) ^ ((~e & 0xffffffff) & g);
      final temp1 = (h + s1 + ch + _k[i] + _w[i]) & 0xffffffff;
      final s0 = _rotr(a, 2) ^ _rotr(a, 13) ^ _rotr(a, 22);
      final maj = (a & b) ^ (a & c) ^ (b & c);
      final temp2 = (s0 + maj) & 0xffffffff;

      h = g;
      g = f;
      f = e;
      e = (d + temp1) & 0xffffffff;
      d = c;
      c = b;
      b = a;
      a = (temp1 + temp2) & 0xffffffff;
    }

    _h[0] = (_h[0] + a) & 0xffffffff;
    _h[1] = (_h[1] + b) & 0xffffffff;
    _h[2] = (_h[2] + c) & 0xffffffff;
    _h[3] = (_h[3] + d) & 0xffffffff;
    _h[4] = (_h[4] + e) & 0xffffffff;
    _h[5] = (_h[5] + f) & 0xffffffff;
    _h[6] = (_h[6] + g) & 0xffffffff;
    _h[7] = (_h[7] + h) & 0xffffffff;
  }

  String digestHex() {
    final bitLen = _totalBytes * 8;
    final pad = <int>[0x80];
    final mod = (_bufferLen + 1) % 64;
    final zerosNeeded = mod <= 56 ? (56 - mod) : (64 - mod + 56);
    for (var i = 0; i < zerosNeeded; i++) {
      pad.add(0);
    }
    for (var shift = 56; shift >= 0; shift -= 8) {
      pad.add((bitLen >>> shift) & 0xff);
    }

    final savedBuffer = Uint8List.fromList(_buffer.sublist(0, _bufferLen));
    final savedLen = _bufferLen;
    final savedH = Uint32List.fromList(_h);
    final savedTotal = _totalBytes;

    // 패딩 블록만 직접 처리
    var pos = 0;
    while (pos < pad.length) {
      final take = (64 - _bufferLen) < (pad.length - pos)
          ? (64 - _bufferLen)
          : (pad.length - pos);
      _buffer.setRange(_bufferLen, _bufferLen + take, pad, pos);
      _bufferLen += take;
      pos += take;
      if (_bufferLen == 64) {
        _processBlock(_buffer, 0);
        _bufferLen = 0;
      }
    }

    final out = StringBuffer();
    for (var i = 0; i < 8; i++) {
      out.write(_h[i].toRadixString(16).padLeft(8, '0'));
    }

    // 내부 상태 복구
    _buffer.setRange(0, savedLen, savedBuffer);
    _bufferLen = savedLen;
    _h.setAll(0, savedH);
    _totalBytes = savedTotal;

    return out.toString();
  }

  static Future<String> hashFile(File file) {
    final path = file.path;
    return Isolate.run(() => _hashFilePathSync(path));
  }
}

String _hashFilePathSync(String path) {
  final hasher = StreamingSha256();
  final raf = File(path).openSync(mode: FileMode.read);
  try {
    final buf = Uint8List(1024 * 1024);
    while (true) {
      final n = raf.readIntoSync(buf);
      if (n <= 0) break;
      if (n == buf.length) {
        hasher.add(buf);
      } else {
        hasher.add(Uint8List.sublistView(buf, 0, n));
      }
    }
  } finally {
    raf.closeSync();
  }
  return hasher.digestHex();
}

typedef HttpClientFactory = http.Client Function();

class LlamaJaKoEngine {
  static final LlamaJaKoEngine instance = LlamaJaKoEngine._internal();

  static const int defaultParallelConnections = 6;
  static const int defaultParallelMinBytes = 8 * 1024 * 1024;

  final LlamaBridge _bridge;
  final Future<Directory> Function()? _baseDirProvider;
  final HttpClientFactory _httpClientFactory;

  LlamaJaKoEngine._internal()
      : _bridge = const FrbLlamaBridge(),
        _baseDirProvider = null,
        _httpClientFactory = http.Client.new;

  @visibleForTesting
  LlamaJaKoEngine.forTesting({
    required LlamaBridge bridge,
    required Future<Directory> Function() baseDirProvider,
    HttpClientFactory? httpClientFactory,
  })  : _bridge = bridge,
        _baseDirProvider = baseDirProvider,
        _httpClientFactory = httpClientFactory ?? http.Client.new;

  DeviceCapabilityReport? _cachedCapability;
  LlamaBackend _backendOverride = LlamaBackend.auto;
  LlamaTier? _tierOverride;
  bool _settingsLoaded = false;
  int _activeForegroundOps = 0;
  int _prefetchGeneration = 0;
  Completer<void>? _foregroundIdleCompleter;
  String? lastActiveBackend;
  int lastOffloadedLayers = 0;
  double? lastTokensPerSec;

  LlamaBackend get backendOverride => _backendOverride;
  LlamaTier? get tierOverride => _tierOverride;

  Future<void> ensureSettingsLoaded() => _ensureSettingsLoaded();

  Future<Directory> _getBaseDir() async {
    final provider = _baseDirProvider;
    if (provider != null) {
      return provider();
    }
    return getApplicationSupportDirectory();
  }

  Future<Directory> getModelDir(LlamaTier tier) async {
    final base = await _getBaseDir();
    final spec = LlamaCatalogSpec.forTier(tier);
    final dir = Directory('${base.path}/${spec.dirName}');
    if (Platform.isAndroid &&
        !await File('${dir.path}/${spec.defaultGgufFilename}').exists()) {
      final extDir = Directory(
        '/storage/emulated/0/Android/data/work.nextline.translation_lab_v2/files/${spec.dirName}',
      );
      if (await extDir.exists()) {
        return extDir;
      }
    }
    if (!await dir.exists()) {
      await dir.create(recursive: true);
    }
    return dir;
  }

  Future<File> _settingsFile() async {
    final base = await _getBaseDir();
    return File('${base.path}/llama_jako_settings.json');
  }

  Future<void> _ensureSettingsLoaded() async {
    if (_settingsLoaded) return;
    _settingsLoaded = true;
    try {
      final f = await _settingsFile();
      if (await f.exists()) {
        final json = jsonDecode(await f.readAsString());
        if (json is Map<String, dynamic>) {
          final raw = json['backend_override']?.toString() ?? 'auto';
          _backendOverride = LlamaBackend.fromId(raw);
          final rawTier = json['tier_override']?.toString();
          if (rawTier == 'tier1' || rawTier == 'tier2') {
            _tierOverride = LlamaTier.fromId(rawTier!);
          } else {
            _tierOverride = null;
          }
        }
      }
    } catch (_) {}
  }

  Future<void> _saveSettings() async {
    try {
      final f = await _settingsFile();
      final tmp = File('${f.path}.part');
      await tmp.writeAsString(jsonEncode({
        'backend_override': _backendOverride.id,
        if (_tierOverride != null) 'tier_override': _tierOverride!.id,
      }));
      if (await f.exists()) await f.delete();
      await tmp.rename(f.path);
    } catch (_) {}
  }

  Future<void> setBackendOverride(LlamaBackend backend) async {
    _backendOverride = backend;
    _settingsLoaded = true;
    await _saveSettings();
  }

  Future<void> setTierOverride(LlamaTier? tier) async {
    _tierOverride = tier;
    _settingsLoaded = true;
    await _saveSettings();
  }

  Future<DeviceCapabilityReport> detectDeviceCapability({bool forceRefresh = false}) async {
    if (!forceRefresh && _cachedCapability != null) {
      return _cachedCapability!;
    }
    final probe = await _bridge.probeDevice();
    final report = DeviceCapabilityDetector.evaluate(probe);
    _cachedCapability = report;
    return report;
  }

  final Map<String, ({int mtimeMs, int sizeBytes, LlamaModelManifest manifest})> _manifestCache = {};

  Future<LlamaModelManifest?> _readManifestCached(File manifestFile) async {
    try {
      if (!await manifestFile.exists()) {
        _manifestCache.remove(manifestFile.path);
        return null;
      }
      final stat = await manifestFile.stat();
      final mtimeMs = stat.modified.millisecondsSinceEpoch;
      final sizeBytes = stat.size;
      final cached = _manifestCache[manifestFile.path];
      if (cached != null && cached.mtimeMs == mtimeMs && cached.sizeBytes == sizeBytes) {
        return cached.manifest;
      }
      final parsed = LlamaModelManifest.fromJsonString(await manifestFile.readAsString());
      _manifestCache[manifestFile.path] = (
        mtimeMs: mtimeMs,
        sizeBytes: sizeBytes,
        manifest: parsed,
      );
      return parsed;
    } catch (_) {
      return null;
    }
  }

  Future<LlamaModelManifest?> readInstalledManifest(LlamaTier tier) async {
    try {
      final dir = await getModelDir(tier);
      final manifestFile = File('${dir.path}/model_manifest.json');
      return await _readManifestCached(manifestFile);
    } catch (_) {
      return null;
    }
  }

  Future<LlamaInstalledModelInfo> inspectModel(
    LlamaTier tier, {
    bool verifySha256 = false,
  }) async {
    final spec = LlamaCatalogSpec.forTier(tier);
    final dir = await getModelDir(tier);
    final manifestFile = File('${dir.path}/model_manifest.json');
    final hasManifest = await manifestFile.exists();
    LlamaModelManifest? manifest;
    if (hasManifest) {
      manifest = await _readManifestCached(manifestFile);
    }

    final ggufName = manifest?.ggufFilename ?? spec.defaultGgufFilename;
    final ggufFile = File('${dir.path}/$ggufName');
    final hasGguf = await ggufFile.exists();
    final actualBytes = hasGguf ? await ggufFile.length() : null;

    bool? shaVerified;
    if (verifySha256 && manifest != null && hasGguf) {
      final digest = await StreamingSha256.hashFile(ggufFile);
      shaVerified = digest == manifest.sha256.toLowerCase();
    }

    final isInstalled = manifest != null &&
        hasGguf &&
        actualBytes != null &&
        actualBytes >= manifest.sizeBytes;

    return LlamaInstalledModelInfo(
      spec: spec,
      isInstalled: isInstalled,
      hasManifest: hasManifest,
      hasGguf: hasGguf,
      manifest: manifest,
      ggufActualBytes: actualBytes,
      sha256Verified: shaVerified,
      dirPath: dir.path,
    );
  }

  Future<bool> isTierInstalled(LlamaTier tier) async {
    final info = await inspectModel(tier);
    return info.isInstalled;
  }

  Future<LlamaInstalledModelInfo?> _resolveBestInstalledInfo({
    LlamaTier? preferredTier,
  }) async {
    if (preferredTier != null) {
      final prefInfo = await inspectModel(preferredTier);
      if (prefInfo.isInstalled) return prefInfo;
    }
    final t1Info = await inspectModel(LlamaTier.tier1);
    if (t1Info.isInstalled) return t1Info;
    final t2Info = await inspectModel(LlamaTier.tier2);
    if (t2Info.isInstalled) return t2Info;
    return null;
  }

  Future<LlamaTier?> resolveBestInstalledTier({LlamaTier? preferredTier}) async {
    final info = await _resolveBestInstalledInfo(preferredTier: preferredTier ?? _tierOverride);
    return info?.spec.tier;
  }

  Future<bool> isAnyInstalled() async => (await resolveBestInstalledTier()) != null;

  Future<DiskSpaceStatus> checkDiskSpaceForSize(int modelSizeBytes) async {
    final requiredBytes = modelSizeBytes * 2;
    final base = await _getBaseDir();
    if (!await base.exists()) {
      await base.create(recursive: true);
    }
    final available = await _bridge.getFreeDiskBytes(base.path);
    final enough = available == null || available >= requiredBytes;
    return DiskSpaceStatus(
      requiredBytes: requiredBytes,
      availableBytes: available,
      hasEnoughSpace: enough,
    );
  }

  Future<LlamaModelManifest> downloadFromManifestUrl({
    required String manifestUrl,
    String? fallbackManifestUrl,
    String? ggufUrlOverride,
    void Function(LlamaDownloadProgress progress)? onProgress,
  }) async {
    try {
      return await _downloadFromSingleManifestUrl(
        manifestUrl: manifestUrl,
        ggufUrlOverride: ggufUrlOverride,
        onProgress: onProgress,
      );
    } on InsufficientDiskSpaceException {
      rethrow;
    } catch (_) {
      final fb = fallbackManifestUrl?.trim();
      if (fb == null || fb.isEmpty || fb == manifestUrl.trim()) {
        rethrow;
      }
      return _downloadFromSingleManifestUrl(
        manifestUrl: fb,
        ggufUrlOverride: ggufUrlOverride,
        onProgress: onProgress,
      );
    }
  }

  Future<LlamaModelManifest> _downloadFromSingleManifestUrl({
    required String manifestUrl,
    String? ggufUrlOverride,
    void Function(LlamaDownloadProgress progress)? onProgress,
  }) async {
    final client = _httpClientFactory();
    try {
      final resp = await client.get(Uri.parse(manifestUrl));
      if (resp.statusCode != 200) {
        throw HttpException('model_manifest.json 다운로드 실패 (${resp.statusCode})');
      }
      final manifest = LlamaModelManifest.fromJsonString(utf8.decode(resp.bodyBytes));
      final resolvedGgufUrl = ggufUrlOverride ??
          manifest.downloadUrl ??
          Uri.parse(manifestUrl).resolve(manifest.ggufFilename).toString();
      await downloadWithManifest(
        manifest: manifest,
        ggufUrl: resolvedGgufUrl,
        onProgress: onProgress,
      );
      return manifest;
    } finally {
      client.close();
    }
  }

  /// 2배 여유 공간 사전 확인 -> 병렬/단일 HTTP Range 다운로드(.part) -> 백그라운드 Isolate SHA-256 검증 -> 원자적 이름 변경
  Future<File> downloadWithManifest({
    required LlamaModelManifest manifest,
    required String ggufUrl,
    void Function(LlamaDownloadProgress progress)? onProgress,
    int parallelMinBytes = defaultParallelMinBytes,
    int parallelConnections = defaultParallelConnections,
  }) async {
    final dir = await getModelDir(manifest.tierEnum);
    onProgress?.call(
      LlamaDownloadProgress(
        receivedBytes: 0,
        totalBytes: manifest.sizeBytes,
        percent: 0,
        stage: LlamaDownloadStage.checkingSpace,
        isResumed: false,
        message: '저장 공간 확인 중...',
      ),
    );

    final spaceStatus = await checkDiskSpaceForSize(manifest.sizeBytes);
    if (!spaceStatus.hasEnoughSpace && spaceStatus.availableBytes != null) {
      throw InsufficientDiskSpaceException(
        requiredBytes: spaceStatus.requiredBytes,
        availableBytes: spaceStatus.availableBytes!,
      );
    }

    final targetFile = File('${dir.path}/${manifest.ggufFilename}');
    final partFile = File('${targetFile.path}.part');

    var existingBytes = await partFile.exists() ? await partFile.length() : 0;
    if (existingBytes > manifest.sizeBytes) {
      await partFile.delete();
      existingBytes = 0;
    }

    var needDownload = true;
    if (existingBytes == manifest.sizeBytes) {
      needDownload = false;
    }

    if (needDownload) {
      var downloadedParallel = false;
      if (existingBytes == 0 &&
          manifest.sizeBytes >= parallelMinBytes &&
          parallelConnections > 1) {
        downloadedParallel = await _downloadPartParallel(
          url: ggufUrl,
          partFile: partFile,
          expectedSizeBytes: manifest.sizeBytes,
          parallelConnections: parallelConnections,
          onProgress: onProgress,
        );
      }
      if (!downloadedParallel) {
        await _downloadPartWithRange(
          url: ggufUrl,
          partFile: partFile,
          expectedSizeBytes: manifest.sizeBytes,
          resumeOffset: existingBytes,
          onProgress: onProgress,
        );
      }
    }

    onProgress?.call(
      LlamaDownloadProgress(
        receivedBytes: manifest.sizeBytes,
        totalBytes: manifest.sizeBytes,
        percent: 100,
        stage: LlamaDownloadStage.verifyingSha256,
        isResumed: existingBytes > 0,
        message: 'SHA-256 무결성 검증 중...',
      ),
    );

    final actualSha = await StreamingSha256.hashFile(partFile);
    if (actualSha != manifest.sha256.toLowerCase()) {
      if (await partFile.exists()) {
        await partFile.delete();
      }
      throw Sha256VerificationException(
        expected: manifest.sha256.toLowerCase(),
        actual: actualSha,
      );
    }

    onProgress?.call(
      LlamaDownloadProgress(
        receivedBytes: manifest.sizeBytes,
        totalBytes: manifest.sizeBytes,
        percent: 100,
        stage: LlamaDownloadStage.finalizing,
        isResumed: existingBytes > 0,
        message: '파일 배치 중...',
      ),
    );

    final manifestTmp = File('${dir.path}/model_manifest.json.part');
    final manifestTarget = File('${dir.path}/model_manifest.json');
    await manifestTmp.writeAsString(
      const JsonEncoder.withIndent('  ').convert(manifest.toJson()),
    );
    if (await manifestTarget.exists()) {
      await manifestTarget.delete();
    }
    await manifestTmp.rename(manifestTarget.path);

    if (await targetFile.exists()) {
      await targetFile.delete();
    }
    await partFile.rename(targetFile.path);

    onProgress?.call(
      LlamaDownloadProgress(
        receivedBytes: manifest.sizeBytes,
        totalBytes: manifest.sizeBytes,
        percent: 100,
        stage: LlamaDownloadStage.completed,
        isResumed: existingBytes > 0,
        message: 'SHA-256 검증 및 설치 완료',
      ),
    );
    return targetFile;
  }

  Future<bool> _downloadPartParallel({
    required String url,
    required File partFile,
    required int expectedSizeBytes,
    required int parallelConnections,
    void Function(LlamaDownloadProgress progress)? onProgress,
  }) async {
    String resolvedUrl = url;
    var total = expectedSizeBytes;

    // 1. 경량 GET (Range: bytes=0-0) 프로브로 206 Partial Content 지원 여부 및 최종 리다이렉트 URL 확인
    final probeClient = _httpClientFactory();
    try {
      final probeReq = http.Request('GET', Uri.parse(url))
        ..followRedirects = true
        ..headers[HttpHeaders.rangeHeader] = 'bytes=0-0';
      final probeResp = await probeClient.send(probeReq);
      if (probeResp.statusCode != HttpStatus.partialContent) {
        final sub = probeResp.stream.listen((_) {}, onError: (_) {});
        await sub.cancel();
        return false;
      }
      await probeResp.stream.drain<void>();
      final finalUrl = probeResp.request?.url;
      if (finalUrl != null && finalUrl.toString().isNotEmpty) {
        resolvedUrl = finalUrl.toString();
      }
      if (total <= 0) {
        final contentRange = probeResp.headers[HttpHeaders.contentRangeHeader];
        if (contentRange != null) {
          final slashIdx = contentRange.lastIndexOf('/');
          if (slashIdx != -1) {
            final parsedTotal =
                int.tryParse(contentRange.substring(slashIdx + 1).trim());
            if (parsedTotal != null && parsedTotal > 0) {
              total = parsedTotal;
            }
          }
        }
      }
    } catch (_) {
      return false;
    } finally {
      probeClient.close();
    }

    if (total <= 0) {
      return false;
    }

    // 2. [0, total - 1] 구간을 k개 연속 바이트 범위로 분할
    final workerCount =
        parallelConnections > total ? total : parallelConnections;
    final baseChunkSize = total ~/ workerCount;
    final remainder = total % workerCount;
    final segments = <(int, int)>[];
    var offset = 0;
    for (var i = 0; i < workerCount; i++) {
      final len = baseChunkSize + (i < remainder ? 1 : 0);
      segments.add((offset, offset + len - 1));
      offset += len;
    }

    // 3. partFile 사전 할당 및 병렬 워커 실행
    final raf = await partFile.open(mode: FileMode.write);
    var failed = false;
    var aborted = false;
    try {
      await raf.truncate(total);

      var totalReceived = 0;
      var lastReportedPercent = -1;
      var lastReportMs = 0;
      final stopwatch = Stopwatch()..start();

      void reportProgress({bool force = false}) {
        if (onProgress == null) return;
        final nowMs = stopwatch.elapsedMilliseconds;
        final pct =
            total > 0 ? ((totalReceived * 100) / total).floor().clamp(0, 100) : 0;
        if (!force &&
            pct == lastReportedPercent &&
            (nowMs - lastReportMs) < 250) {
          return;
        }
        lastReportedPercent = pct;
        lastReportMs = nowMs;
        final elapsedSec = nowMs / 1000.0;
        final mbPerSec = elapsedSec > 0.001
            ? (totalReceived / (1024 * 1024)) / elapsedSec
            : 0.0;
        final speedStr = mbPerSec.toStringAsFixed(1);
        final recMb = (totalReceived / (1024 * 1024)).toStringAsFixed(1);
        final totMb = (total / (1024 * 1024)).toStringAsFixed(1);
        onProgress(
          LlamaDownloadProgress(
            receivedBytes: totalReceived,
            totalBytes: total,
            percent: pct,
            stage: LlamaDownloadStage.downloading,
            isResumed: false,
            message:
                '병렬 다운로드 중 ($workerCount연결 · $speedStr MB/s · $recMb / $totMb MB)',
          ),
        );
      }

      const maxRetries = 3;
      Future<void> downloadSegment(int segStart, int segEnd) async {
        var cursor = segStart;
        var attempt = 0;
        while (cursor <= segEnd && !aborted) {
          final client = _httpClientFactory();
          try {
            final req = http.Request('GET', Uri.parse(resolvedUrl))
              ..followRedirects = true
              ..headers[HttpHeaders.rangeHeader] = 'bytes=$cursor-$segEnd';
            final resp = await client.send(req);
            if (resp.statusCode != HttpStatus.partialContent) {
              final sub = resp.stream.listen((_) {}, onError: (_) {});
              await sub.cancel();
              throw HttpException(
                '병렬 Range 응답 오류 (${resp.statusCode}) [bytes=$cursor-$segEnd]',
              );
            }

            await for (final chunk in resp.stream) {
              if (aborted) return;
              if (chunk.isEmpty) continue;
              final remainingInSeg = segEnd - cursor + 1;
              if (chunk.length > remainingInSeg) {
                throw HttpException(
                  '병렬 Range 초과 수신 (${chunk.length} > $remainingInSeg) [bytes=$cursor-$segEnd]',
                );
              }
              raf.setPositionSync(cursor);
              raf.writeFromSync(chunk);
              cursor += chunk.length;
              totalReceived += chunk.length;
              reportProgress();
            }

            if (cursor <= segEnd && !aborted) {
              throw HttpException(
                '병렬 Range 조기 종료 ($cursor <= $segEnd)',
              );
            }
          } catch (_) {
            if (aborted) return;
            attempt++;
            if (attempt > maxRetries) {
              aborted = true;
              rethrow;
            }
            await Future<void>.delayed(Duration(milliseconds: 200 * attempt));
          } finally {
            client.close();
          }
        }
      }

      await Future.wait([
        for (final seg in segments) downloadSegment(seg.$1, seg.$2),
      ]);
      reportProgress(force: true);
    } catch (_) {
      failed = true;
      rethrow;
    } finally {
      try {
        await raf.flush();
      } catch (_) {}
      await raf.close();
      if (failed && await partFile.exists()) {
        await partFile.delete();
      }
    }
    return true;
  }

  Future<void> _downloadPartWithRange({
    required String url,
    required File partFile,
    required int expectedSizeBytes,
    required int resumeOffset,
    void Function(LlamaDownloadProgress progress)? onProgress,
    bool retriedFromZero = false,
  }) async {
    final client = _httpClientFactory();
    IOSink? sink;
    try {
      final request = http.Request('GET', Uri.parse(url));
      if (resumeOffset > 0) {
        request.headers[HttpHeaders.rangeHeader] = 'bytes=$resumeOffset-';
      }
      final streamed = await client.send(request);

      if (streamed.statusCode == HttpStatus.requestedRangeNotSatisfiable &&
          !retriedFromZero) {
        if (await partFile.exists()) {
          await partFile.delete();
        }
        client.close();
        return _downloadPartWithRange(
          url: url,
          partFile: partFile,
          expectedSizeBytes: expectedSizeBytes,
          resumeOffset: 0,
          onProgress: onProgress,
          retriedFromZero: true,
        );
      }

      if (streamed.statusCode != HttpStatus.ok &&
          streamed.statusCode != HttpStatus.partialContent) {
        throw HttpException('GGUF 다운로드 실패 (${streamed.statusCode})');
      }

      final isPartial = streamed.statusCode == HttpStatus.partialContent && resumeOffset > 0;
      var received = isPartial ? resumeOffset : 0;
      var sessionReceived = 0;
      final remainingLength = streamed.contentLength;
      final total = isPartial
          ? (remainingLength != null ? resumeOffset + remainingLength : expectedSizeBytes)
          : (remainingLength != null && remainingLength > 0 ? remainingLength : expectedSizeBytes);

      sink = partFile.openWrite(mode: isPartial ? FileMode.append : FileMode.write);
      var lastReportedPercent = -1;
      var lastReportMs = 0;
      final stopwatch = Stopwatch()..start();

      await for (final chunk in streamed.stream) {
        sink.add(chunk);
        received += chunk.length;
        sessionReceived += chunk.length;
        final pct = total > 0 ? ((received * 100) / total).floor().clamp(0, 100) : 0;
        final nowMs = stopwatch.elapsedMilliseconds;
        if (pct != lastReportedPercent || (nowMs - lastReportMs) >= 250) {
          lastReportedPercent = pct;
          lastReportMs = nowMs;
          final elapsedSec = nowMs / 1000.0;
          final mbPerSec = elapsedSec > 0.001
              ? (sessionReceived / (1024 * 1024)) / elapsedSec
              : 0.0;
          final speedStr = mbPerSec.toStringAsFixed(1);
          final recMb = (received / (1024 * 1024)).toStringAsFixed(1);
          final totMb = (total / (1024 * 1024)).toStringAsFixed(1);
          onProgress?.call(
            LlamaDownloadProgress(
              receivedBytes: received,
              totalBytes: total,
              percent: pct,
              stage: isPartial
                  ? LlamaDownloadStage.resuming
                  : LlamaDownloadStage.downloading,
              isResumed: isPartial,
              message: isPartial
                  ? 'HTTP Range 이어받기 중 ($speedStr MB/s · $recMb / $totMb MB)'
                  : '다운로드 중 ($speedStr MB/s · $recMb / $totMb MB)',
            ),
          );
        }
      }
      await sink.flush();
      await sink.close();
      sink = null;
    } finally {
      await sink?.close();
      client.close();
    }
  }

  Future<void> deleteModel(LlamaTier tier) async {
    await _bridge.unloadModel();
    final dir = await getModelDir(tier);
    if (await dir.exists()) {
      await dir.delete(recursive: true);
    }
  }

  Future<void> unloadModel() => _bridge.unloadModel();

  Future<LlamaTranslationResponse?> translateBatch(
    List<String> lines, {
    LlamaRequestPriority priority = LlamaRequestPriority.foreground,
    LlamaTier? preferredTier,
    String? profileIdOverride,
    int maxNewTokens = 256,
    int timeoutMs = 45000,
  }) async {
    if (lines.isEmpty) {
      final tier = await resolveBestInstalledTier(preferredTier: preferredTier) ??
          LlamaTier.tier2;
      return LlamaTranslationResponse(
        tier: tier,
        modelId: 'empty',
        translations: const [],
        activeBackend: _backendOverride.id,
        offloadedLayers: 0,
        elapsedMs: 0,
        recoveredIndices: const [],
      );
    }

    await _ensureSettingsLoaded();

    final info = await _resolveBestInstalledInfo(preferredTier: preferredTier ?? _tierOverride);
    final manifest = info?.manifest;
    if (info == null || !info.isInstalled || manifest == null) return null;
    final tier = info.spec.tier;

    if (priority == LlamaRequestPriority.foreground) {
      _activeForegroundOps++;
      _prefetchGeneration++;
      _foregroundIdleCompleter ??= Completer<void>();
      try {
        await _bridge.cancelPrefetch();
      } catch (_) {}
    } else {
      final capturedGen = _prefetchGeneration;
      if (_activeForegroundOps > 0 && _foregroundIdleCompleter != null) {
        try {
          await _foregroundIdleCompleter!.future;
        } catch (_) {}
      }
      if (capturedGen != _prefetchGeneration) {
        throw const PrefetchPreemptedException();
      }
    }

    try {
      final chunks = LlamaBatchCodec.chunkLines(
        lines,
        maxBatchLines: manifest.maxBatchLines,
        maxChunkInputTokens: manifest.maxChunkInputTokens,
      );

      final allTranslations = <String>[];
      final allRecovered = <int>[];
      var totalElapsed = 0.0;
      var activeBackend = _backendOverride.id;
      var offloadedLayers = 0;
      var baseOffset = 0;

      for (final chunk in chunks) {
        if (priority == LlamaRequestPriority.prefetch && _activeForegroundOps > 0) {
          throw const PrefetchPreemptedException();
        }

        final prompt = LlamaBatchCodec.formatBatchPrompt(
          chunk,
          format: manifest.preferredPromptFormat,
        );
        final res = await _bridge.runBatch(
          LlamaBatchRequest(
            modelDir: info.dirPath,
            ggufFilename: manifest.ggufFilename,
            profileId: profileIdOverride ?? manifest.archProfile,
            promptTemplateVersion: manifest.promptTemplateVersion,
            lines: chunk,
            formattedPrompt: prompt,
            stopTokens: manifest.stopTokens,
            maxBatchLines: manifest.maxBatchLines,
            maxChunkInputTokens: manifest.maxChunkInputTokens,
            backendPref: _backendOverride.id,
            priority: priority.id,
            maxNewTokens: maxNewTokens,
            timeoutMs: timeoutMs,
          ),
        );

        if (!res.isSuccess || res.translations.length != chunk.length) {
          if (res.errorCode == 'PREEMPTED_BY_FOREGROUND') {
            throw const PrefetchPreemptedException();
          }
          debugPrint('[LlamaJaKoEngine] native batch failed: ${res.errorCode}');
          return null;
        }

        allTranslations.addAll(res.translations);
        for (final idx in res.recoveredIndices) {
          allRecovered.add(baseOffset + idx);
        }
        totalElapsed += res.elapsedMs;
        activeBackend = res.activeBackend;
        offloadedLayers = res.offloadedLayers;
        baseOffset += chunk.length;
      }

      final approxChars = allTranslations.fold<int>(0, (acc, s) => acc + s.runes.length);
      final tokPerSec = totalElapsed > 0 ? (approxChars / (totalElapsed / 1000.0)) : null;
      lastActiveBackend = activeBackend;
      lastOffloadedLayers = offloadedLayers;
      lastTokensPerSec = tokPerSec;

      return LlamaTranslationResponse(
        tier: tier,
        modelId: manifest.modelId,
        translations: allTranslations,
        activeBackend: activeBackend,
        offloadedLayers: offloadedLayers,
        elapsedMs: totalElapsed,
        recoveredIndices: allRecovered,
        tokensPerSec: tokPerSec,
      );
    } finally {
      if (priority == LlamaRequestPriority.foreground) {
        _activeForegroundOps--;
        if (_activeForegroundOps <= 0) {
          _activeForegroundOps = 0;
          final c = _foregroundIdleCompleter;
          _foregroundIdleCompleter = null;
          if (c != null && !c.isCompleted) {
            c.complete();
          }
        }
      }
    }
  }

  Future<LlamaBenchmarkResult> runBenchmarkSample({LlamaTier? tier}) async {
    const sampleLines = [
      'ちょっと待ってよ！',
      '大丈夫、すぐに終わるから。',
      '嘘でしょ…信じられない。',
      'ありがとうね。',
    ];
    final targetTier = await resolveBestInstalledTier(preferredTier: tier);
    if (targetTier == null) {
      return const LlamaBenchmarkResult(
        success: false,
        tier: null,
        activeBackend: 'none',
        offloadedLayers: 0,
        elapsedMs: 0,
        message: '설치된 GGUF 모델(티어 1 또는 티어 2)이 없습니다',
      );
    }

    final watch = Stopwatch()..start();
    final res = await translateBatch(
      sampleLines,
      preferredTier: targetTier,
      priority: LlamaRequestPriority.foreground,
      maxNewTokens: 160,
      timeoutMs: 20000,
    );
    watch.stop();

    if (res == null) {
      return LlamaBenchmarkResult(
        success: false,
        tier: targetTier,
        activeBackend: _backendOverride.id,
        offloadedLayers: 0,
        elapsedMs: watch.elapsedMicroseconds / 1000.0,
        message: '네이티브 llama.cpp 브리지가 아직 연결되지 않았거나 추론에 실패했습니다',
      );
    }

    final elapsedMs = res.elapsedMs > 0 ? res.elapsedMs : watch.elapsedMicroseconds / 1000.0;
    final approxTokens = res.translations.fold<int>(0, (acc, s) => acc + s.runes.length);
    final tokPerSec = elapsedMs > 0 ? (approxTokens / (elapsedMs / 1000.0)) : null;

    return LlamaBenchmarkResult(
      success: true,
      tier: res.tier,
      activeBackend: res.activeBackend,
      offloadedLayers: res.offloadedLayers,
      elapsedMs: elapsedMs,
      tokensPerSec: tokPerSec,
      message:
          '${res.engineDisplayLabel} · 오프로드 ${res.offloadedLayers}층 · '
          '${elapsedMs.toStringAsFixed(0)}ms'
          '${tokPerSec != null ? " (${tokPerSec.toStringAsFixed(1)} tok/s)" : ""}',
    );
  }
}
