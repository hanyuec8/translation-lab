import 'dart:convert';
import 'dart:io';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:translation_lab_v2/engines/llama_jako_engine.dart';
import 'package:translation_lab_v2/engines/pipeline_service.dart';
import 'package:translation_lab_v2/ui/model_manager_sheet.dart';

class _RangeMockHttpClient extends http.BaseClient {
  final Uint8List payload;
  String? lastRangeHeader;

  _RangeMockHttpClient(this.payload);

  @override
  Future<http.StreamedResponse> send(http.BaseRequest request) async {
    lastRangeHeader = request.headers[HttpHeaders.rangeHeader];
    if (lastRangeHeader != null && lastRangeHeader!.startsWith('bytes=')) {
      final start = int.parse(lastRangeHeader!.substring(6).split('-').first);
      final slice = payload.sublist(start);
      return http.StreamedResponse(
        Stream.fromIterable([slice.sublist(0, slice.length ~/ 2), slice.sublist(slice.length ~/ 2)]),
        HttpStatus.partialContent,
        contentLength: slice.length,
        headers: {
          HttpHeaders.contentRangeHeader: 'bytes $start-${payload.length - 1}/${payload.length}',
        },
      );
    }
    return http.StreamedResponse(
      Stream.value(payload),
      HttpStatus.ok,
      contentLength: payload.length,
    );
  }
}

class _ParallelRangeMockHttpClient extends http.BaseClient {
  final Uint8List payload;
  final List<String?> recordedRangeHeaders;
  final List<Uri> recordedUrls;
  final bool supportRange;
  final String? redirectedUrl;
  final int? failOnceAtSegmentIndex;
  final Set<int> _failedSegments;

  _ParallelRangeMockHttpClient(
    this.payload, {
    required this.recordedRangeHeaders,
    required this.recordedUrls,
    this.supportRange = true,
    this.redirectedUrl,
    this.failOnceAtSegmentIndex,
    Set<int>? failedSegments,
  }) : _failedSegments = failedSegments ?? <int>{};

  @override
  Future<http.StreamedResponse> send(http.BaseRequest request) async {
    final rangeHeader = request.headers[HttpHeaders.rangeHeader];
    recordedRangeHeaders.add(rangeHeader);
    recordedUrls.add(request.url);

    if (!supportRange || rangeHeader == null || !rangeHeader.startsWith('bytes=')) {
      return http.StreamedResponse(
        Stream.value(payload),
        HttpStatus.ok,
        contentLength: payload.length,
        request: request,
      );
    }

    final parts = rangeHeader.substring(6).split('-');
    final start = int.parse(parts[0]);
    final end = parts.length > 1 && parts[1].isNotEmpty
        ? int.parse(parts[1])
        : payload.length - 1;
    final slice = payload.sublist(start, end + 1);

    final effectiveRequest = (rangeHeader == 'bytes=0-0' && redirectedUrl != null)
        ? http.Request('GET', Uri.parse(redirectedUrl!))
        : request;

    if (failOnceAtSegmentIndex != null && rangeHeader != 'bytes=0-0') {
      final segIdx = failOnceAtSegmentIndex!;
      final total = payload.length;
      const k = LlamaJaKoEngine.defaultParallelConnections;
      final base = total ~/ k;
      final rem = total % k;
      var segStart = 0;
      for (var i = 0; i < segIdx; i++) {
        segStart += base + (i < rem ? 1 : 0);
      }
      if (start == segStart && !_failedSegments.contains(segIdx)) {
        _failedSegments.add(segIdx);
        final mid = slice.length ~/ 2;
        Stream<List<int>> failingStream() async* {
          yield slice.sublist(0, mid);
          throw const SocketException('Simulated transient mid-segment drop');
        }

        return http.StreamedResponse(
          failingStream(),
          HttpStatus.partialContent,
          contentLength: slice.length,
          headers: {
            HttpHeaders.contentRangeHeader:
                'bytes $start-$end/${payload.length}',
          },
          request: effectiveRequest,
        );
      }
    }

    final mid = slice.length ~/ 2;
    final chunks = slice.length > 1
        ? [slice.sublist(0, mid), slice.sublist(mid)]
        : [slice];
    return http.StreamedResponse(
      Stream.fromIterable(chunks),
      HttpStatus.partialContent,
      contentLength: slice.length,
      headers: {
        HttpHeaders.contentRangeHeader: 'bytes $start-$end/${payload.length}',
      },
      request: effectiveRequest,
    );
  }
}

class _FakeLlamaBridge implements LlamaBridge {
  LlamaDeviceProbeInfo probeResult;
  int? freeDiskBytesResult;
  final List<LlamaBatchRequest> recordedRequests = [];
  int cancelPrefetchCalls = 0;

  _FakeLlamaBridge({
    LlamaDeviceProbeInfo? probeResult,
    this.freeDiskBytesResult = 10 * 1024 * 1024 * 1024,
  }) : probeResult = probeResult ??
            const LlamaDeviceProbeInfo(
              socModel: 'SM8750',
              totalRamMb: 12288,
              supportsHtp: true,
              supportsVulkan: true,
              recommendedTier: 'tier1',
              availableBackends: ['htp', 'vulkan', 'cpu'],
            );

  @override
  Future<void> cancelPrefetch() async {
    cancelPrefetchCalls++;
  }

  @override
  Future<int?> getFreeDiskBytes(String directoryPath) async => freeDiskBytesResult;

  @override
  Future<LlamaDeviceProbeInfo> probeDevice() async => probeResult;

  @override
  Future<LlamaBatchResult> runBatch(LlamaBatchRequest request) async {
    recordedRequests.add(request);
    return LlamaBatchResult(
      translations: [for (final l in request.lines) 'KO:$l'],
      activeBackend: request.backendPref == 'auto' ? 'htp' : request.backendPref,
      offloadedLayers: 29,
      elapsedMs: 42.5,
    );
  }

  @override
  Future<void> unloadModel() async {}
}

String _sha256Hex(List<int> bytes) {
  final hasher = StreamingSha256();
  hasher.add(bytes);
  return hasher.digestHex();
}

Map<String, dynamic> _sampleManifestJson({
  String modelId = 'hymt-1.5-1.8b-cjk-en',
  String tier = 'tier1',
  String archProfile = 'hymt_v1',
  String promptTemplateVersion = 'compact_pipe_v1',
  String ggufFilename = 'hy-mt1.5-1.6b-cjk-en-base-q4_0.gguf',
  int vocabSize = 49152,
  String quantType = 'Q4_0',
  int sizeBytes = 1024,
  String? sha256,
  int maxBatchLines = 8,
  int maxChunkInputTokens = 350,
}) {
  return {
    'model_id': modelId,
    'tier': tier,
    'arch_profile': archProfile,
    'prompt_template_version': promptTemplateVersion,
    'gguf_filename': ggufFilename,
    'vocab_size': vocabSize,
    'quant_type': quantType,
    'size_bytes': sizeBytes,
    'sha256': sha256 ?? ('a' * 64),
    'stop_tokens': ['<｜hy_place▁holder▁no▁2｜>', '</s>'],
    'max_batch_lines': maxBatchLines,
    'max_chunk_input_tokens': maxChunkInputTokens,
  };
}

void main() {
  group('LlamaModelManifest parsing', () {
    test('parses valid Tier 1 and Tier 2 manifests', () {
      final t1 = LlamaModelManifest.fromJsonString(jsonEncode(_sampleManifestJson(
        promptTemplateVersion: 'hymt_v1_compact_ja2ko',
      )));
      expect(t1.modelId, 'hymt-1.5-1.8b-cjk-en');
      expect(t1.tierEnum, LlamaTier.tier1);
      expect(t1.archProfile, 'hymt_v1');
      expect(t1.vocabSize, 49152);
      expect(t1.isHtpCompatibleQuant, isTrue);
      expect(t1.preferredPromptFormat, LlamaPromptFormat.compactPipe);
      expect(t1.maxBatchLines, 8);
      expect(t1.maxChunkInputTokens, 350);

      final t2 = LlamaModelManifest.fromJsonString(
        jsonEncode(
          _sampleManifestJson(
            modelId: 'qwen3-0.6b-jako-32k',
            tier: 'tier2',
            archProfile: 'qwen3_no_think',
            promptTemplateVersion: 'hymt_v1_standard',
            ggufFilename: 'qwen3-0.6b-jako-32k-q4_k_m.gguf',
            vocabSize: 32768,
            quantType: 'Q4_K_M',
          ),
        ),
      );
      expect(t2.tierEnum, LlamaTier.tier2);
      expect(t2.isHtpCompatibleQuant, isFalse);
      expect(t2.preferredPromptFormat, LlamaPromptFormat.bracket);
    });

    test('rejects invalid manifest fields', () {
      final missingField = _sampleManifestJson()..remove('sha256');
      expect(() => LlamaModelManifest.fromJson(missingField), throwsFormatException);

      final badSha = _sampleManifestJson(sha256: 'xyz123');
      expect(() => LlamaModelManifest.fromJson(badSha), throwsFormatException);

      final badTier = _sampleManifestJson(tier: 'tier3');
      expect(() => LlamaModelManifest.fromJson(badTier), throwsFormatException);

      final traversal = _sampleManifestJson(ggufFilename: '../evil.gguf');
      expect(() => LlamaModelManifest.fromJson(traversal), throwsFormatException);

      final badTokens = _sampleManifestJson(maxChunkInputTokens: 0);
      expect(() => LlamaModelManifest.fromJson(badTokens), throwsFormatException);
    });
  });

  group('DeviceCapabilityDetector', () {
    test('detects Flagship NPU (SM8550/8650/8750+ & 8GB+ RAM -> Tier 1 HTP)', () {
      for (final soc in ['SM8550', 'QTI SM8650', 'SM8750', 'SM8850']) {
        final report = DeviceCapabilityDetector.evaluate(
          LlamaDeviceProbeInfo(
            socModel: soc,
            totalRamMb: 7450, // 실기기 8GB MemTotal
            supportsHtp: true,
            supportsVulkan: true,
            recommendedTier: 'tier1',
            availableBackends: const ['htp', 'vulkan', 'cpu'],
          ),
        );
        expect(report.deviceClass, DeviceTierClass.flagshipNpu);
        expect(report.recommendedTier, LlamaTier.tier1);
        expect(report.recommendedBackend, LlamaBackend.htp);
        expect(report.availableBackends, containsAll([LlamaBackend.htp, LlamaBackend.vulkan, LlamaBackend.cpu]));
      }
    });

    test('detects Mid-high non-Qualcomm GPU + Vulkan 1.2+ & 8GB+ -> Tier 1/2 Vulkan', () {
      final report = DeviceCapabilityDetector.evaluate(
        const LlamaDeviceProbeInfo(
          socModel: 'Exynos 2400',
          totalRamMb: 8192,
          supportsHtp: false,
          supportsVulkan: true,
          recommendedTier: 'tier1',
          availableBackends: ['vulkan', 'cpu'],
        ),
      );
      expect(report.deviceClass, DeviceTierClass.midHighGpu);
      expect(report.recommendedTier, LlamaTier.tier1);
      expect(report.allowsTierSelection, isTrue);
      expect(report.recommendedBackend, LlamaBackend.vulkan);
      expect(report.availableBackends, [LlamaBackend.vulkan, LlamaBackend.cpu]);
    });

    test('detects Standard/Low RAM <=6GB -> Tier 2 CPU even on flagship SoC', () {
      final report = DeviceCapabilityDetector.evaluate(
        const LlamaDeviceProbeInfo(
          socModel: 'SM8650',
          totalRamMb: 6144,
          supportsHtp: true,
          supportsVulkan: true,
          recommendedTier: 'tier2',
          availableBackends: ['cpu'],
        ),
      );
      expect(report.deviceClass, DeviceTierClass.standardCpu);
      expect(report.recommendedTier, LlamaTier.tier2);
      expect(report.recommendedBackend, LlamaBackend.cpu);
    });
  });

  group('StreamingSha256 & Safe Downloader', () {
    test('matches standard NIST SHA-256 vectors', () {
      expect(
        _sha256Hex(utf8.encode('')),
        'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
      );
      expect(
        _sha256Hex(utf8.encode('abc')),
        'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad',
      );
      final multiBlock = List<int>.generate(1024, (i) => i % 251);
      final h = StreamingSha256();
      h.add(multiBlock.sublist(0, 100));
      h.add(multiBlock.sublist(100, 500));
      h.add(multiBlock.sublist(500));
      expect(h.digestHex().length, 64);
    });

    test('pre-checks 2x free disk space before download', () async {
      final tmpDir = await Directory.systemTemp.createTemp('llama_space_test_');
      addTearDown(() => tmpDir.delete(recursive: true));

      final payload = Uint8List.fromList(List<int>.generate(2048, (i) => i & 0xff));
      final manifest = LlamaModelManifest.fromJson(
        _sampleManifestJson(
          sizeBytes: payload.length,
          sha256: _sha256Hex(payload),
        ),
      );

      final bridge = _FakeLlamaBridge(freeDiskBytesResult: payload.length * 2 - 1);
      final engine = LlamaJaKoEngine.forTesting(
        bridge: bridge,
        baseDirProvider: () async => tmpDir,
      );

      await expectLater(
        () => engine.downloadWithManifest(
          manifest: manifest,
          ggufUrl: 'http://127.0.0.1:1/unused.gguf',
        ),
        throwsA(isA<InsufficientDiskSpaceException>()),
      );
    });

    test('resumes .part via HTTP Range, verifies SHA-256, and renames atomically', () async {
      final tmpDir = await Directory.systemTemp.createTemp('llama_range_test_');
      addTearDown(() => tmpDir.delete(recursive: true));

      final payload = Uint8List.fromList(List<int>.generate(4096, (i) => (i * 7) & 0xff));
      final splitAt = 1500;
      final sha = _sha256Hex(payload);

      late _RangeMockHttpClient mockClient;
      final bridge = _FakeLlamaBridge(freeDiskBytesResult: 1024 * 1024);
      final engine = LlamaJaKoEngine.forTesting(
        bridge: bridge,
        baseDirProvider: () async => tmpDir,
        httpClientFactory: () {
          mockClient = _RangeMockHttpClient(payload);
          return mockClient;
        },
      );

      final modelDir = await engine.getModelDir(LlamaTier.tier1);
      final partFile = File('${modelDir.path}/${LlamaCatalogSpec.tier1.defaultGgufFilename}.part');
      await partFile.writeAsBytes(payload.sublist(0, splitAt));

      final manifest = LlamaModelManifest.fromJson(
        _sampleManifestJson(sizeBytes: payload.length, sha256: sha),
      );
      final stages = <LlamaDownloadStage>[];
      final outFile = await engine.downloadWithManifest(
        manifest: manifest,
        ggufUrl: 'https://example.invalid/model.gguf',
        onProgress: (p) => stages.add(p.stage),
      );

      expect(mockClient.lastRangeHeader, 'bytes=$splitAt-');
      expect(await outFile.exists(), isTrue);
      expect(await partFile.exists(), isFalse);
      expect(await outFile.readAsBytes(), payload);
      expect(stages, contains(LlamaDownloadStage.resuming));
      expect(stages, contains(LlamaDownloadStage.verifyingSha256));
      expect(stages.last, LlamaDownloadStage.completed);
      expect(await engine.isTierInstalled(LlamaTier.tier1), isTrue);
    });

    test('deletes corrupted .part and throws on SHA-256 mismatch', () async {
      final tmpDir = await Directory.systemTemp.createTemp('llama_sha_fail_');
      addTearDown(() => tmpDir.delete(recursive: true));

      final payload = Uint8List.fromList(List<int>.filled(512, 42));
      final engine = LlamaJaKoEngine.forTesting(
        bridge: _FakeLlamaBridge(freeDiskBytesResult: 1024 * 1024),
        baseDirProvider: () async => tmpDir,
        httpClientFactory: () => _RangeMockHttpClient(payload),
      );

      final manifest = LlamaModelManifest.fromJson(
        _sampleManifestJson(sizeBytes: payload.length, sha256: '0' * 64),
      );

      await expectLater(
        () => engine.downloadWithManifest(
          manifest: manifest,
          ggufUrl: 'https://example.invalid/bad.gguf',
        ),
        throwsA(isA<Sha256VerificationException>()),
      );

      final modelDir = await engine.getModelDir(LlamaTier.tier1);
      expect(await File('${modelDir.path}/${manifest.ggufFilename}').exists(), isFalse);
      expect(await File('${modelDir.path}/${manifest.ggufFilename}.part').exists(), isFalse);
    });

    test('downloads 64 KiB payload in 6 parallel HTTP Range segments and verifies SHA-256', () async {
      final tmpDir = await Directory.systemTemp.createTemp('llama_parallel_6way_');
      addTearDown(() => tmpDir.delete(recursive: true));

      final payload = Uint8List.fromList(
        List<int>.generate(64 * 1024, (i) => (i * 31 + 17) & 0xff),
      );
      final sha = _sha256Hex(payload);
      final recordedRanges = <String?>[];
      final recordedUrls = <Uri>[];
      const cdnUrl = 'https://cdn.example.invalid/direct/model.gguf';

      final engine = LlamaJaKoEngine.forTesting(
        bridge: _FakeLlamaBridge(freeDiskBytesResult: 10 * 1024 * 1024),
        baseDirProvider: () async => tmpDir,
        httpClientFactory: () => _ParallelRangeMockHttpClient(
          payload,
          recordedRangeHeaders: recordedRanges,
          recordedUrls: recordedUrls,
          redirectedUrl: cdnUrl,
        ),
      );

      final manifest = LlamaModelManifest.fromJson(
        _sampleManifestJson(sizeBytes: payload.length, sha256: sha),
      );
      final progressEvents = <LlamaDownloadProgress>[];
      final outFile = await engine.downloadWithManifest(
        manifest: manifest,
        ggufUrl: 'https://huggingface.invalid/resolve/main/model.gguf',
        onProgress: progressEvents.add,
        parallelMinBytes: 1024,
      );

      expect(recordedRanges.first, 'bytes=0-0');
      final workerRanges = recordedRanges.skip(1).toList();
      expect(workerRanges.length, LlamaJaKoEngine.defaultParallelConnections);
      for (final h in workerRanges) {
        expect(h, matches(RegExp(r'^bytes=\d+-\d+$')));
      }
      // Workers hit the redirected CDN URL captured from the probe
      expect(
        recordedUrls.skip(1).every((u) => u.toString() == cdnUrl),
        isTrue,
      );
      expect(await outFile.readAsBytes(), payload);
      expect(
        progressEvents.any(
          (p) => p.message.contains('병렬 다운로드 중 (6연결') && p.message.contains('MB/s'),
        ),
        isTrue,
      );
      expect(progressEvents.any((p) => p.stage == LlamaDownloadStage.verifyingSha256), isTrue);
      expect(progressEvents.last.stage, LlamaDownloadStage.completed);
    });

    test('falls back to single-stream download when server returns 200 OK on Range probe', () async {
      final tmpDir = await Directory.systemTemp.createTemp('llama_parallel_fallback_');
      addTearDown(() => tmpDir.delete(recursive: true));

      final payload = Uint8List.fromList(
        List<int>.generate(16 * 1024, (i) => (i * 13 + 5) & 0xff),
      );
      final sha = _sha256Hex(payload);
      final recordedRanges = <String?>[];
      final recordedUrls = <Uri>[];

      final engine = LlamaJaKoEngine.forTesting(
        bridge: _FakeLlamaBridge(freeDiskBytesResult: 10 * 1024 * 1024),
        baseDirProvider: () async => tmpDir,
        httpClientFactory: () => _ParallelRangeMockHttpClient(
          payload,
          recordedRangeHeaders: recordedRanges,
          recordedUrls: recordedUrls,
          supportRange: false,
        ),
      );

      final manifest = LlamaModelManifest.fromJson(
        _sampleManifestJson(sizeBytes: payload.length, sha256: sha),
      );
      final progressEvents = <LlamaDownloadProgress>[];
      final outFile = await engine.downloadWithManifest(
        manifest: manifest,
        ggufUrl: 'https://example.invalid/no-range.gguf',
        onProgress: progressEvents.add,
        parallelMinBytes: 1024,
      );

      // Probe sent bytes=0-0, got 200 OK, then fell back to single-stream GET without Range
      expect(recordedRanges, ['bytes=0-0', null]);
      expect(await outFile.readAsBytes(), payload);
      expect(
        progressEvents.any((p) => p.message.contains('병렬 다운로드 중')),
        isFalse,
      );
      expect(progressEvents.last.stage, LlamaDownloadStage.completed);
    });

    test('retries transient mid-segment failure in parallel worker and completes cleanly', () async {
      final tmpDir = await Directory.systemTemp.createTemp('llama_parallel_retry_');
      addTearDown(() => tmpDir.delete(recursive: true));

      final payload = Uint8List.fromList(
        List<int>.generate(64 * 1024, (i) => (i * 19 + 3) & 0xff),
      );
      final sha = _sha256Hex(payload);
      final recordedRanges = <String?>[];
      final recordedUrls = <Uri>[];
      final failedSegments = <int>{};

      final engine = LlamaJaKoEngine.forTesting(
        bridge: _FakeLlamaBridge(freeDiskBytesResult: 10 * 1024 * 1024),
        baseDirProvider: () async => tmpDir,
        httpClientFactory: () => _ParallelRangeMockHttpClient(
          payload,
          recordedRangeHeaders: recordedRanges,
          recordedUrls: recordedUrls,
          failOnceAtSegmentIndex: 2,
          failedSegments: failedSegments,
        ),
      );

      final manifest = LlamaModelManifest.fromJson(
        _sampleManifestJson(sizeBytes: payload.length, sha256: sha),
      );
      final outFile = await engine.downloadWithManifest(
        manifest: manifest,
        ggufUrl: 'https://example.invalid/flaky.gguf',
        parallelMinBytes: 1024,
      );

      // 1 probe + 6 initial worker requests + 1 retry from mid-segment cursor = 8 total
      expect(failedSegments, contains(2));
      expect(recordedRanges.length, 8);
      expect(await outFile.readAsBytes(), payload);
    });
  });

  group('LlamaBatchCodec & Engine priority/tiering', () {
    test('formats compact pipe and bracket prompts and parses both formats', () {
      final compact = LlamaBatchCodec.formatBatchPrompt(
        ['おい', '待てよ'],
        format: LlamaPromptFormat.compactPipe,
      );
      expect(compact, '<|ja2ko|>\n1|おい\n2|待てよ');

      final bracket = LlamaBatchCodec.formatBatchPrompt(
        ['おい', '待てよ'],
        format: LlamaPromptFormat.bracket,
      );
      expect(bracket, '[1] おい\n[2] 待てよ');

      final parsedPipe = LlamaBatchCodec.parseBatchOutput('<think>\n\n</think>\n1|어이\n2|기다려', 2);
      expect(parsedPipe.isComplete, isTrue);
      expect(parsedPipe.lines, ['어이', '기다려']);

      final parsedMixed = LlamaBatchCodec.parseBatchOutput('[1] 어이\n[3] 뭐야', 3);
      expect(parsedMixed.isComplete, isFalse);
      expect(parsedMixed.missingIndices, [1]);
    });

    test('chunks batches by both maxBatchLines and maxChunkInputTokens', () {
      final lines = List<String>.generate(10, (i) => 'あ' * 40);
      final chunks = LlamaBatchCodec.chunkLines(
        lines,
        maxBatchLines: 8,
        maxChunkInputTokens: 120,
      );
      expect(chunks.length, greaterThan(2));
      for (final c in chunks) {
        expect(c.length, lessThanOrEqualTo(8));
      }
    });

    test('prefers Tier 1 when both installed, falls back to Tier 2, and cancels prefetch on foreground', () async {
      final tmpDir = await Directory.systemTemp.createTemp('llama_tier_test_');
      addTearDown(() => tmpDir.delete(recursive: true));

      final bridge = _FakeLlamaBridge();
      final engine = LlamaJaKoEngine.forTesting(
        bridge: bridge,
        baseDirProvider: () async => tmpDir,
      );

      Future<void> installStub(LlamaTier tier) async {
        final spec = LlamaCatalogSpec.forTier(tier);
        final dir = await engine.getModelDir(tier);
        final bytes = Uint8List.fromList(List<int>.filled(64, 7));
        await File('${dir.path}/${spec.defaultGgufFilename}').writeAsBytes(bytes);
        await File('${dir.path}/model_manifest.json').writeAsString(
          jsonEncode(
            _sampleManifestJson(
              modelId: 'model-${tier.id}',
              tier: tier.id,
              archProfile: spec.archProfile,
              ggufFilename: spec.defaultGgufFilename,
              sizeBytes: bytes.length,
              sha256: _sha256Hex(bytes),
            ),
          ),
        );
      }

      await installStub(LlamaTier.tier2);
      final resT2 = await engine.translateBatch(
        ['大丈夫？'],
        priority: LlamaRequestPriority.prefetch,
      );
      expect(resT2?.tier, LlamaTier.tier2);
      expect(bridge.recordedRequests.last.priority, 'prefetch');

      await installStub(LlamaTier.tier1);
      final resT1 = await engine.translateBatch(
        ['大丈夫？'],
        priority: LlamaRequestPriority.foreground,
      );
      expect(resT1?.tier, LlamaTier.tier1);
      expect(bridge.cancelPrefetchCalls, 1);
      expect(bridge.recordedRequests.last.priority, 'foreground');
    });
  });

  group('PipelineService JA routing & Fast-Path prefilter', () {
    test('JaDictFastPath resolves short manga interjections and SFX in 0ms without catching full sentences', () {
      expect(JaDictFastPath.lookup('ふふっ'), '후훗');
      expect(JaDictFastPath.lookup('ドキドキ…'), '두근두근...');
      expect(JaDictFastPath.lookup('まさか！？'), '설마!?');
      expect(JaDictFastPath.lookup('！？'), '!?');
      expect(JaDictFastPath.lookup('今日はいい天気ですね'), isNull);
    });

    test('JaTranslationRouter routes 0순위 Dict/FastPath -> 1순위 Llama -> 2순위 Legacy (mT5 -> Fumeto -> Onnx)', () async {
      var llamaCalled = 0;
      var mt5Warmed = 0;
      var mt5Called = 0;
      var fumetoCalled = 0;
      var onnxCalled = 0;

      JaTranslationRouter makeRouter({
        required bool llamaInstalled,
        bool llamaSucceeds = true,
        bool mt5Installed = true,
        bool mt5Succeeds = true,
        bool fumetoInstalled = true,
      }) {
        return JaTranslationRouter(
          rustBatchPreprocess: (texts) => [
            for (final t in texts)
              if (t == 'ありがとうね')
                RustDictPreprocessItem(
                  normalizedSource: t,
                  translatedText: '정말 고마워~',
                  isResolvedByDictionary: true,
                )
              else
                RustDictPreprocessItem(
                  normalizedSource: t,
                  translatedText: t,
                  isResolvedByDictionary: false,
                ),
          ],
          polishKorean: (ko, _) => ko,
          isLlamaInstalled: () async => llamaInstalled,
          llamaTranslate: (texts, priority) async {
            llamaCalled++;
            if (!llamaSucceeds) return null;
            return LlamaTranslationResponse(
              tier: LlamaTier.tier1,
              modelId: 'hymt',
              translations: [for (final t in texts) 'LLAMA:$t'],
              activeBackend: 'htp',
              offloadedLayers: 29,
              elapsedMs: 25,
              recoveredIndices: const [],
            );
          },
          warmUpMt5: () async {
            mt5Warmed++;
          },
          isMt5Installed: () async => mt5Installed,
          mt5Translate: (texts) async {
            mt5Called++;
            if (!mt5Succeeds) return null;
            return [for (final t in texts) 'MT5:$t'];
          },
          isFumetoInstalled: () async => fumetoInstalled,
          fumetoTranslatePage: (lines) async {
            fumetoCalled++;
            return [for (final l in lines) 'EN:$l'];
          },
          isKet5Installed: () async => false,
          ket5Translate: (_) async => null,
          isFirefoxEnKoInstalled: () async => true,
          firefoxEnKoTranslate: (lines) async => [for (final l in lines) 'FUMETO:$l'],
          onnxNllbTranslate: (texts, {required srcLang}) async {
            onnxCalled++;
            return [for (final t in texts) 'ONNX:$t'];
          },
        );
      }

      // Case 1: 0순위 + 1순위 Llama (mT5 warmUp 스킵 확인)
      final r1 = makeRouter(llamaInstalled: true);
      final out1 = await r1.translateJaBatch([
        'ありがとうね', // Rust Dict
        'ドキドキ…', // Dart Fast-Path
        '君の名前は？', // Llama
      ]);
      expect(out1.translations, ['정말 고마워~', '두근두근...', 'LLAMA:君の名前は？']);
      expect(out1.engines, [
        'Rust Dict (0ms)',
        'Rust Dict Fast-Path (0ms)',
        'HY-MT1.5 1.6B GGUF (HTP)',
      ]);
      expect(llamaCalled, 1);
      expect(mt5Warmed, 0);
      expect(mt5Called, 0);

      // Case 2: Llama 미설치 -> 2순위 mT5 폴백
      final r2 = makeRouter(llamaInstalled: false, mt5Installed: true);
      final out2 = await r2.translateJaBatch(['君の名前は？']);
      expect(out2.translations, ['MT5:君の名前は？']);
      expect(out2.engines, ['mT5-base Pruned INT8 (Rust)']);
      expect(mt5Warmed, 1);
      expect(mt5Called, 1);

      // Case 3: Llama 실패 & mT5 실패 -> Fumeto -> Onnx 순서 폴백
      final r3 = makeRouter(
        llamaInstalled: true,
        llamaSucceeds: false,
        mt5Installed: true,
        mt5Succeeds: false,
        fumetoInstalled: true,
      );
      final out3 = await r3.translateJaBatch(['君の名前は？']);
      expect(out3.translations, ['FUMETO:EN:君の名前は？']);
      expect(out3.engines, ['Fumeto Page + Firefox KO']);
      expect(fumetoCalled, 1);
      expect(onnxCalled, 0);

      // Case 4: 모두 미설치 -> OnnxNmtEngine 폴백
      final r4 = makeRouter(
        llamaInstalled: false,
        mt5Installed: false,
        fumetoInstalled: false,
      );
      final out4 = await r4.translateJaBatch(['君の名前は？']);
      expect(out4.translations, ['ONNX:君の名前は？']);
      expect(out4.engines, ['NLLB-200 INT8 (Rust)']);
      expect(onnxCalled, 1);
    });
  });

  group('ModelManagerSheetBody UI', () {
    testWidgets('renders diagnostics banner, recommendation badge, backend toggle, and benchmark button',
        (tester) async {
      late Directory tmpDir;
      late LlamaJaKoEngine engine;

      await tester.runAsync(() async {
        tmpDir = await Directory.systemTemp.createTemp('model_sheet_ui_test_');
        final bridge = _FakeLlamaBridge(
          freeDiskBytesResult: 100 * 1024 * 1024, // < 2x tier1 (920MB) -> space warning
        );
        engine = LlamaJaKoEngine.forTesting(
          bridge: bridge,
          baseDirProvider: () async => tmpDir,
        );

        final dir = await engine.getModelDir(LlamaTier.tier1);
        final bytes = Uint8List.fromList(List<int>.filled(64, 5));
        await File('${dir.path}/${LlamaCatalogSpec.tier1.defaultGgufFilename}')
            .writeAsBytes(bytes);
        await File('${dir.path}/model_manifest.json').writeAsString(
          jsonEncode(
            _sampleManifestJson(
              sizeBytes: bytes.length,
              sha256: _sha256Hex(bytes),
            ),
          ),
        );
      });

      const pathChannel = MethodChannel('plugins.flutter.io/path_provider');
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(pathChannel, (call) async => tmpDir.path);
      addTearDown(() async {
        TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
            .setMockMethodCallHandler(pathChannel, null);
        try {
          await tmpDir.delete(recursive: true);
        } catch (_) {}
      });

      var legacyPresent = true;
      var legacyCleaned = false;
      await tester.pumpWidget(
        MaterialApp(
          theme: ThemeData.dark(),
          home: Scaffold(
            body: ModelManagerSheetBody(
              onClose: () {},
              llamaEngine: engine,
              legacyChecker: () async => (qwen: legacyPresent, hymt: legacyPresent),
              legacyCleaner: () async {
                legacyPresent = false;
                legacyCleaned = true;
              },
            ),
          ),
        ),
      );

      Future<void> pumpUntilFound(Finder finder) async {
        for (var i = 0; i < 40; i++) {
          await tester.runAsync(() => Future<void>.delayed(const Duration(milliseconds: 10)));
          await tester.pump();
          if (finder.evaluate().isNotEmpty) {
            await tester.pumpAndSettle();
            return;
          }
        }
        await tester.pumpAndSettle();
      }

      await pumpUntilFound(find.textContaining('여유 저장 공간 부족 경고'));

      expect(find.textContaining('기기 하드웨어 진단 · 플래그십 NPU'), findsOneWidget);
      expect(find.textContaining('SoC: SM8750'), findsOneWidget);
      expect(find.text('내 기기 추천'), findsOneWidget);
      expect(find.textContaining('여유 저장 공간 부족 경고'), findsOneWidget);
      expect(find.text('HTP'), findsOneWidget);
      expect(find.text('실측 벤치마크 테스트'), findsOneWidget);
      expect(find.text('구형 ONNX 일괄 정리 (2종)'), findsOneWidget);

      await tester.tap(find.text('HTP'));
      await pumpUntilFound(find.textContaining('백엔드 설정 변경'));
      expect(engine.backendOverride, LlamaBackend.htp);

      await tester.ensureVisible(find.text('실측 벤치마크 테스트'));
      await tester.tap(find.text('실측 벤치마크 테스트'));
      await pumpUntilFound(find.textContaining('벤치마크 결과: HY-MT1.5 1.6B GGUF (HTP)'));
      expect(find.textContaining('벤치마크 결과: HY-MT1.5 1.6B GGUF (HTP)'), findsOneWidget);

      await tester.ensureVisible(find.text('구형 ONNX 일괄 정리 (2종)'));
      await tester.tap(find.text('구형 ONNX 일괄 정리 (2종)'));
      await pumpUntilFound(find.text('구형 ONNX 없음'));
      expect(legacyCleaned, isTrue);
      expect(find.text('구형 ONNX 없음'), findsOneWidget);
    });

    test('prefetch preemption throws PrefetchPreemptedException without legacy fallback', () async {
      var legacyCalled = false;
      final router = JaTranslationRouter(
        rustBatchPreprocess: (texts) => [
          for (final t in texts)
            RustDictPreprocessItem(
              normalizedSource: t,
              translatedText: t,
              isResolvedByDictionary: false,
            ),
        ],
        polishKorean: (ko, _) => ko,
        isLlamaInstalled: () async => true,
        llamaTranslate: (texts, priority) async {
          if (priority == LlamaRequestPriority.prefetch) {
            throw const PrefetchPreemptedException();
          }
          return LlamaTranslationResponse(
            tier: LlamaTier.tier1,
            modelId: 'hy-mt1.5-1.8b-q4km',
            translations: texts.map((e) => 'KO:$e').toList(),
            activeBackend: 'htp',
            offloadedLayers: 32,
            elapsedMs: 12.0,
            recoveredIndices: const [],
          );
        },
        isMt5Installed: () async {
          legacyCalled = true;
          return true;
        },
        warmUpMt5: () async {
          legacyCalled = true;
        },
        mt5Translate: (texts) async {
          legacyCalled = true;
          return texts;
        },
        isFumetoInstalled: () async {
          legacyCalled = true;
          return true;
        },
        fumetoTranslatePage: (lines) async {
          legacyCalled = true;
          return lines;
        },
        isKet5Installed: () async => false,
        ket5Translate: (_) async => null,
        isFirefoxEnKoInstalled: () async => false,
        firefoxEnKoTranslate: (_) async => null,
        onnxNllbTranslate: (texts, {required srcLang}) async {
          legacyCalled = true;
          return texts;
        },
      );

      await expectLater(
        () => router.translateJaBatch(
          const ['ちょっと待ってよ！'],
          priority: LlamaRequestPriority.prefetch,
        ),
        throwsA(isA<PrefetchPreemptedException>()),
      );
      expect(legacyCalled, isFalse);
    });
  });
}
