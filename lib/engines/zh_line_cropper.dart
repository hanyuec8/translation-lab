import 'dart:collection';
import 'dart:typed_data';

import '../src/rust/api/manga_vision.dart' as rust_vision;

/// 중국어(ZH) 말풍선 전용 가로/세로 자동 판별 + 라인 분할기.
///
/// - 세로쓰기(만화) 말풍선은 테두리 아트워크를 제거한 뒤 세로열 단위로 분할하고,
///   오른쪽→왼쪽 읽기 순서로 정렬해 각 세로열을 반시계 90°(`rot90 CCW`) 회전하여
///   `PP-OCRv5 Mobile ZH` 입력 포맷(좌→우 가로줄)으로 변환합니다.
/// - 가로쓰기(웹툰/만화) 말풍선은 기존 가로줄 분할과 동일하게 상→하로 분할합니다.
class ZhLineCropper {
  static const int _borderLumaThreshold = 184;
  static const int _inkLumaThreshold = 165;
  static const int _padX = 12;
  static const int _padY = 4;

  static List<rust_vision.CleanedLineCrop> extractLineCrops({
    required Uint8List lumaBytes,
    required int width,
    required int height,
    required int boxX,
    required int boxY,
    required int boxW,
    required int boxH,
  }) {
    if (width <= 0 || height <= 0 || lumaBytes.length < width * height) {
      return const [];
    }
    final x0 = boxX.clamp(0, width - 1);
    final y0 = boxY.clamp(0, height - 1);
    final x1 = (boxX + boxW).clamp(x0 + 1, width);
    final y1 = (boxY + boxH).clamp(y0 + 1, height);
    final cw = x1 - x0;
    final ch = y1 - y0;

    final crop = Uint8List(cw * ch);
    for (var cy = 0; cy < ch; cy++) {
      final srcRow = (y0 + cy) * width + x0;
      final dstRow = cy * cw;
      crop.setRange(dstRow, dstRow + cw, lumaBytes, srcRow);
    }
    _stripBorderArtworkLuma(crop, cw, ch);

    final rowDark = Int32List(ch);
    final colDark = Int32List(cw);
    for (var cy = 0; cy < ch; cy++) {
      final rowOff = cy * cw;
      var rCnt = 0;
      for (var cx = 0; cx < cw; cx++) {
        if (crop[rowOff + cx] < _inkLumaThreshold) {
          rCnt++;
          colDark[cx]++;
        }
      }
      rowDark[cy] = rCnt;
    }

    final hRuns = _findMergedRuns(rowDark, threshold: 2, minLen: 3, mergeGap: 1);
    final vRuns = _findMergedRuns(colDark, threshold: 2, minLen: 3, mergeGap: 1);

    if (hRuns.isEmpty && vRuns.isEmpty) {
      return [
        rust_vision.CleanedLineCrop(
          width: cw,
          height: ch,
          lumaBytes: crop,
        ),
      ];
    }

    final isVertical = detectVerticalOrientation(
      crop: crop,
      cw: cw,
      ch: ch,
      hRuns: hRuns,
      vRuns: vRuns,
    );

    if (isVertical && vRuns.isNotEmpty) {
      return _extractVerticalColumnsCcw(crop, cw, ch, vRuns);
    }
    if (hRuns.isNotEmpty) {
      return _extractHorizontalRows(crop, cw, ch, hRuns);
    }
    return [
      rust_vision.CleanedLineCrop(
        width: cw,
        height: ch,
        lumaBytes: crop,
      ),
    ];
  }

  /// 투영 히스토그램 기반으로 중국어 말풍선이 세로쓰기인지 판별합니다.
  static bool detectVerticalOrientation({
    required Uint8List crop,
    required int cw,
    required int ch,
    required List<(int, int)> hRuns,
    required List<(int, int)> vRuns,
  }) {
    if (vRuns.isEmpty) return false;
    if (hRuns.isEmpty) return ch > cw;

    final inkW = (vRuns.last.$2 - vRuns.first.$1 + 1).clamp(1, cw);
    final inkH = (hRuns.last.$2 - hRuns.first.$1 + 1).clamp(1, ch);

    // 단일 세로열(또는 단일 가로줄) 케이스
    if (vRuns.length == 1 && hRuns.length == 1) {
      return inkH > inkW * 1.35;
    }

    // 세로열 1개인데 글자 사이 미세한 가로 틈이 여러 개 잡힌 경우 (전형적인 1열 세로쓰기)
    if (vRuns.length == 1 && hRuns.length >= 2) {
      if (inkH > inkW * 1.35) {
        final avgH = _avgRunLength(hRuns);
        // 글자 높이가 폭의 0.45배 이상이면 한 글자씩 세로로 쌓인 1열
        if (avgH >= inkW * 0.45) return true;
      }
      return false;
    }

    // 가로 틈은 없고 세로 틈만 여러 개 있는 경우
    if (hRuns.length == 1 && vRuns.length >= 2) {
      final avgVAspect = _avgVerticalAspect(crop, cw, ch, vRuns);
      return avgVAspect >= 1.35;
    }

    // 다열 세로쓰기 vs 다행 가로쓰기 비교
    final avgVAspect = _avgVerticalAspect(crop, cw, ch, vRuns);
    final avgHAspect = _avgHorizontalAspect(crop, cw, ch, hRuns);

    if (avgVAspect >= 1.45 && avgVAspect >= avgHAspect * 1.10) {
      return true;
    }
    if (inkH > inkW * 1.15 && avgVAspect >= 1.35 && vRuns.length <= hRuns.length) {
      return true;
    }
    return false;
  }

  static double _avgRunLength(List<(int, int)> runs) {
    if (runs.isEmpty) return 0;
    var sum = 0;
    for (final (s, e) in runs) {
      sum += (e - s + 1);
    }
    return sum / runs.length;
  }

  static double _avgVerticalAspect(
    Uint8List crop,
    int cw,
    int ch,
    List<(int, int)> vRuns,
  ) {
    var sum = 0.0;
    var cnt = 0;
    for (final (sx, ex) in vRuns) {
      final colW = (ex - sx + 1).clamp(1, cw);
      var firstY = -1;
      var lastY = 0;
      for (var y = 0; y < ch; y++) {
        final rowOff = y * cw;
        for (var x = sx; x <= ex; x++) {
          if (crop[rowOff + x] < _inkLumaThreshold) {
            if (firstY == -1) firstY = y;
            lastY = y;
            break;
          }
        }
      }
      if (firstY != -1) {
        final colH = (lastY - firstY + 1).clamp(1, ch);
        sum += colH / colW;
        cnt++;
      }
    }
    return cnt == 0 ? 0.0 : sum / cnt;
  }

  static double _avgHorizontalAspect(
    Uint8List crop,
    int cw,
    int ch,
    List<(int, int)> hRuns,
  ) {
    var sum = 0.0;
    var cnt = 0;
    for (final (sy, ey) in hRuns) {
      final rowH = (ey - sy + 1).clamp(1, ch);
      var firstX = -1;
      var lastX = 0;
      for (var x = 0; x < cw; x++) {
        for (var y = sy; y <= ey; y++) {
          if (crop[y * cw + x] < _inkLumaThreshold) {
            if (firstX == -1) firstX = x;
            lastX = x;
            break;
          }
        }
      }
      if (firstX != -1) {
        final rowW = (lastX - firstX + 1).clamp(1, cw);
        sum += rowW / rowH;
        cnt++;
      }
    }
    return cnt == 0 ? 0.0 : sum / cnt;
  }

  static List<rust_vision.CleanedLineCrop> _extractVerticalColumnsCcw(
    Uint8List crop,
    int cw,
    int ch,
    List<(int, int)> vRuns,
  ) {
    final results = <rust_vision.CleanedLineCrop>[];
    // 세로쓰기 중국어 만화는 오른쪽 열부터 왼쪽 열 순서로 읽음
    for (var i = vRuns.length - 1; i >= 0; i--) {
      final (sx, ex) = vRuns[i];
      final lx0 = (sx - 2).clamp(0, cw - 1);
      final lx1 = (ex + 3).clamp(lx0 + 1, cw);
      final lw = lx1 - lx0;

      var firstDark = -1;
      var lastDark = 0;
      for (var cy = 0; cy < ch; cy++) {
        final rowOff = cy * cw;
        for (var cx = lx0; cx < lx1; cx++) {
          if (crop[rowOff + cx] < _inkLumaThreshold) {
            if (firstDark == -1) firstDark = cy;
            lastDark = cy;
            break;
          }
        }
      }
      if (firstDark == -1) continue;

      final ly0 = (firstDark - 2).clamp(0, ch - 1);
      final ly1 = (lastDark + 3).clamp(ly0 + 1, ch);
      final lh = ly1 - ly0;

      // 반시계 90° 회전 (np.rot90(col, k=1)):
      // 원본 (y in 0..lh, x in 0..lw) -> 회전 후 (newY = lw - 1 - x, newX = y), 크기 (rotW = lh, rotH = lw)
      final rotW = lh;
      final rotH = lw;
      final pw = rotW + _padX * 2;
      final ph = rotH + _padY * 2;
      final buf = Uint8List(pw * ph)..fillRange(0, pw * ph, 255);

      for (var y = 0; y < lh; y++) {
        final srcRow = (ly0 + y) * cw + lx0;
        final dstX = _padX + y;
        for (var x = 0; x < lw; x++) {
          final dstY = _padY + (lw - 1 - x);
          buf[dstY * pw + dstX] = crop[srcRow + x];
        }
      }

      results.add(
        rust_vision.CleanedLineCrop(
          width: pw,
          height: ph,
          lumaBytes: buf,
        ),
      );
    }
    return results;
  }

  static List<rust_vision.CleanedLineCrop> _extractHorizontalRows(
    Uint8List crop,
    int cw,
    int ch,
    List<(int, int)> hRuns,
  ) {
    final results = <rust_vision.CleanedLineCrop>[];
    for (final (sy, ey) in hRuns) {
      final ly0 = (sy - 2).clamp(0, ch - 1);
      final ly1 = (ey + 3).clamp(ly0 + 1, ch);
      final lh = ly1 - ly0;

      var firstDark = -1;
      var lastDark = 0;
      for (var cx = 0; cx < cw; cx++) {
        for (var r = ly0; r < ly1; r++) {
          if (crop[r * cw + cx] < _inkLumaThreshold) {
            if (firstDark == -1) firstDark = cx;
            lastDark = cx;
            break;
          }
        }
      }
      final lx0 = firstDark != -1 ? (firstDark - 2).clamp(0, cw - 1) : 0;
      final lx1 = firstDark != -1 ? (lastDark + 3).clamp(lx0 + 1, cw) : cw;
      final tw = (lx1 - lx0).clamp(1, cw);
      final pw = tw + _padX * 2;
      final ph = lh + _padY * 2;
      final buf = Uint8List(pw * ph)..fillRange(0, pw * ph, 255);

      for (var r = 0; r < lh; r++) {
        final srcRow = (ly0 + r) * cw + lx0;
        final dstRow = (_padY + r) * pw + _padX;
        buf.setRange(dstRow, dstRow + tw, crop, srcRow);
      }

      results.add(
        rust_vision.CleanedLineCrop(
          width: pw,
          height: ph,
          lumaBytes: buf,
        ),
      );
    }
    return results;
  }

  static List<(int, int)> _findMergedRuns(
    Int32List counts, {
    required int threshold,
    required int minLen,
    required int mergeGap,
  }) {
    final raw = <(int, int)>[];
    int? start;
    for (var i = 0; i < counts.length; i++) {
      if (counts[i] >= threshold) {
        start ??= i;
      } else if (start != null) {
        if (i - start >= minLen) {
          raw.add((start, i - 1));
        }
        start = null;
      }
    }
    if (start != null && counts.length - start >= minLen) {
      raw.add((start, counts.length - 1));
    }
    if (raw.isEmpty) return const [];
    final merged = <(int, int)>[raw.first];
    for (var i = 1; i < raw.length; i++) {
      final (s, e) = raw[i];
      final last = merged.last;
      if (s <= last.$2 + mergeGap) {
        merged[merged.length - 1] = (last.$1, e);
      } else {
        merged.add((s, e));
      }
    }
    return merged;
  }

  static void _stripBorderArtworkLuma(Uint8List crop, int w, int h) {
    if (w < 6 || h < 6) return;
    final visited = Uint8List(w * h);
    final queue = Queue<int>();

    void seed(int x, int y) {
      final idx = y * w + x;
      if (crop[idx] < _borderLumaThreshold && visited[idx] == 0) {
        visited[idx] = 1;
        queue.add(idx);
      }
    }

    for (var x = 0; x < w; x++) {
      seed(x, 0);
      seed(x, h - 1);
    }
    for (var y = 0; y < h; y++) {
      seed(0, y);
      seed(w - 1, y);
    }

    while (queue.isNotEmpty) {
      final cur = queue.removeFirst();
      crop[cur] = 255;
      final cx = cur % w;
      final cy = cur ~/ w;
      final nyMin = cy > 0 ? cy - 1 : 0;
      final nyMax = cy + 1 < h ? cy + 1 : h - 1;
      final nxMin = cx > 0 ? cx - 1 : 0;
      final nxMax = cx + 1 < w ? cx + 1 : w - 1;
      for (var ny = nyMin; ny <= nyMax; ny++) {
        final row = ny * w;
        for (var nx = nxMin; nx <= nxMax; nx++) {
          final nidx = row + nx;
          if (crop[nidx] < _borderLumaThreshold && visited[nidx] == 0) {
            visited[nidx] = 1;
            queue.add(nidx);
          }
        }
      }
    }
  }
}
