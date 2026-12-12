import 'dart:convert';
import 'dart:io';

import 'package:http/http.dart' as http;
import 'package:path_provider/path_provider.dart';

import 'ja_fast_path.dart';

class FastPathOtaResult {
  final bool updated;
  final String activeVersion;
  final String reason;

  const FastPathOtaResult({
    required this.updated,
    required this.activeVersion,
    required this.reason,
  });
}

/// Manages local OTA dictionary caching and atomic remote updates for `JaDictFastPath`.
class FastPathDictUpdater {
  FastPathDictUpdater._();

  static const int maxDictBytes = 2 * 1024 * 1024; // 2 MB safety cap
  static const String otaFilename = 'ja_fastpath_ota.json';

  static Future<File> _resolveOtaFile(Directory? overrideDir) async {
    final dir = overrideDir ?? await getApplicationSupportDirectory();
    return File('${dir.path}${Platform.pathSeparator}$otaFilename');
  }

  /// Loads bundled asset + any previously downloaded OTA dictionary file.
  static Future<void> initialize({Directory? overrideDir}) async {
    await JaDictFastPath.ensureLoaded();
    try {
      final file = await _resolveOtaFile(overrideDir);
      if (await file.exists()) {
        final stat = await file.stat();
        if (stat.size > 0 && stat.size <= maxDictBytes) {
          final raw = await file.readAsString();
          JaDictFastPath.applyOtaJson(raw);
        }
      }
    } catch (_) {
      // Silently fall back to bundled asset.
    }
  }

  /// Fetches a remote `ja_fastpath_v*.json`, validates schema, saves atomically (`.part` -> rename),
  /// and hot-applies it into `JaDictFastPath`.
  static Future<FastPathOtaResult> checkAndUpdate({
    required String remoteUrl,
    http.Client? client,
    Directory? overrideDir,
    Duration timeout = const Duration(seconds: 8),
  }) async {
    final uri = Uri.tryParse(remoteUrl.trim());
    if (uri == null || (!uri.isScheme('https') && !uri.isScheme('http'))) {
      return FastPathOtaResult(
        updated: false,
        activeVersion: JaDictFastPath.activeVersion,
        reason: 'invalid_url',
      );
    }

    final ownedClient = client == null;
    final httpClient = client ?? http.Client();
    try {
      final resp = await httpClient.get(uri).timeout(timeout);
      if (resp.statusCode != HttpStatus.ok) {
        return FastPathOtaResult(
          updated: false,
          activeVersion: JaDictFastPath.activeVersion,
          reason: 'http_${resp.statusCode}',
        );
      }
      if (resp.bodyBytes.isEmpty || resp.bodyBytes.length > maxDictBytes) {
        return FastPathOtaResult(
          updated: false,
          activeVersion: JaDictFastPath.activeVersion,
          reason: 'invalid_size',
        );
      }

      final raw = utf8.decode(resp.bodyBytes);
      final parsed = JaFastPathDict.tryParseJson(raw);
      if (parsed == null) {
        return FastPathOtaResult(
          updated: false,
          activeVersion: JaDictFastPath.activeVersion,
          reason: 'invalid_schema',
        );
      }

      if (parsed.dictVersion == JaDictFastPath.activeVersion) {
        return FastPathOtaResult(
          updated: false,
          activeVersion: JaDictFastPath.activeVersion,
          reason: 'up_to_date',
        );
      }

      final target = await _resolveOtaFile(overrideDir);
      await target.parent.create(recursive: true);
      final part = File('${target.path}.part');
      await part.writeAsString(raw, flush: true);
      if (await target.exists()) {
        await target.delete();
      }
      await part.rename(target.path);

      JaDictFastPath.applyOtaJson(raw);
      return FastPathOtaResult(
        updated: true,
        activeVersion: parsed.dictVersion,
        reason: 'updated',
      );
    } catch (_) {
      return FastPathOtaResult(
        updated: false,
        activeVersion: JaDictFastPath.activeVersion,
        reason: 'network_or_io_error',
      );
    } finally {
      if (ownedClient) {
        httpClient.close();
      }
    }
  }
}
