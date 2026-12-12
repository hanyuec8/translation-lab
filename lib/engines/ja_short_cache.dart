import 'dart:collection';
import 'dart:convert';
import 'dart:io';

import 'package:path_provider/path_provider.dart';

import 'ja_fast_path.dart';

/// Layer 2 device-local LRU cache for short Japanese utterances (<= 10 normalized chars).
///
/// Reuses previous on-device LLM translations on repeated short lines across pages/sessions
/// in 0ms without hitting the NPU/CPU again.
class JaShortUtteranceCache {
  JaShortUtteranceCache._({
    this.maxEntries = 1000,
    this.maxNormalizedLength = 10,
  });

  static final JaShortUtteranceCache instance = JaShortUtteranceCache._();

  /// Creates an isolated instance (useful for unit tests).
  factory JaShortUtteranceCache.forTest({
    int maxEntries = 200,
    int maxNormalizedLength = 10,
    File? backingFile,
  }) {
    final cache = JaShortUtteranceCache._(
      maxEntries: maxEntries,
      maxNormalizedLength: maxNormalizedLength,
    );
    cache._backingFile = backingFile;
    cache._loaded = backingFile == null;
    return cache;
  }

  final int maxEntries;
  final int maxNormalizedLength;
  final LinkedHashMap<String, String> _lru = LinkedHashMap<String, String>();

  File? _backingFile;
  bool _loaded = false;
  bool _dirty = false;
  int _hits = 0;

  int get size => _lru.length;
  int get hits => _hits;

  static String? _buildKey(
    String rawJa, {
    required String modelScope,
    required int maxNormalizedLength,
  }) {
    final norm = JaDictFastPath.normalizeForLookup(rawJa);
    if (norm.isEmpty || norm.length > maxNormalizedLength) return null;
    // Never cache ambiguous/context-dependent words (always let LLM decide in context)
    if (JaDictFastPath.isBlacklisted(norm)) return null;
    final scope = modelScope.trim().isEmpty ? 'default' : modelScope.trim();
    return '$scope::$norm';
  }

  Future<void> ensureLoaded() async {
    if (_loaded) return;
    _loaded = true;
    try {
      if (_backingFile == null) {
        final dir = await getApplicationSupportDirectory();
        _backingFile = File('${dir.path}${Platform.pathSeparator}ja_short_cache_v1.json');
      }
      final file = _backingFile!;
      if (!await file.exists()) return;
      final raw = await file.readAsString();
      final decoded = jsonDecode(raw);
      if (decoded is Map<String, dynamic> && decoded['entries'] is Map) {
        final entries = decoded['entries'] as Map;
        entries.forEach((k, v) {
          final ks = k.toString();
          final vs = v.toString().trim();
          if (ks.isNotEmpty && vs.isNotEmpty) {
            _lru[ks] = vs;
          }
        });
        while (_lru.length > maxEntries) {
          _lru.remove(_lru.keys.first);
        }
      }
    } catch (_) {
      // Ignore corrupt cache files silently.
    }
  }

  /// Looks up a cached translation for a short utterance.
  String? lookup(String rawJa, {String modelScope = 'default'}) {
    final key = _buildKey(
      rawJa,
      modelScope: modelScope,
      maxNormalizedLength: maxNormalizedLength,
    );
    if (key == null) return null;
    final val = _lru.remove(key);
    if (val == null) return null;
    _lru[key] = val; // refresh LRU recency
    _hits++;
    return val;
  }

  /// Stores a verified LLM translation for a short utterance.
  void put(String rawJa, String translatedKo, {String modelScope = 'default'}) {
    final ko = translatedKo.trim();
    if (ko.isEmpty || ko == rawJa.trim()) return;
    final key = _buildKey(
      rawJa,
      modelScope: modelScope,
      maxNormalizedLength: maxNormalizedLength,
    );
    if (key == null) return;
    _lru.remove(key);
    _lru[key] = ko;
    while (_lru.length > maxEntries) {
      _lru.remove(_lru.keys.first);
    }
    _dirty = true;
  }

  /// Atomically persists the cache to disk if modified.
  Future<void> persistIfDirty() async {
    if (!_dirty) return;
    _dirty = false;
    try {
      if (_backingFile == null) {
        final dir = await getApplicationSupportDirectory();
        _backingFile = File('${dir.path}${Platform.pathSeparator}ja_short_cache_v1.json');
      }
      final file = _backingFile!;
      await file.parent.create(recursive: true);
      final tmp = File('${file.path}.part');
      final payload = jsonEncode({
        'schema_version': 1,
        'entries': _lru,
      });
      await tmp.writeAsString(payload, flush: true);
      if (await file.exists()) {
        await file.delete();
      }
      await tmp.rename(file.path);
    } catch (_) {
      // Non-fatal: cache remains active in memory.
    }
  }

  Future<void> clear() async {
    _lru.clear();
    _hits = 0;
    _dirty = false;
    try {
      if (_backingFile != null && await _backingFile!.exists()) {
        await _backingFile!.delete();
      }
    } catch (_) {}
  }
}
