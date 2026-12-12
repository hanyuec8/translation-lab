import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:translation_lab_v2/engines/zh_line_cropper.dart';

void main() {
  group('ZhLineCropper', () {
    test('detects vertical multi-column bubble, rotates 90° CCW, orders RTL', () {
      const w = 80;
      const h = 120;
      final img = Uint8List(w * h)..fillRange(0, w * h, 255);

      // 왼쪽 열 (x=15..27, y=15..95) — 높이 81, 폭 13
      for (var y = 15; y <= 95; y++) {
        for (var x = 15; x <= 27; x++) {
          img[y * w + x] = 20;
        }
      }
      // 오른쪽 열 (x=50..62, y=15..70) — 높이 56, 폭 13 (더 짧음 -> RTL 순서 확인용)
      for (var y = 15; y <= 70; y++) {
        for (var x = 50; x <= 62; x++) {
          img[y * w + x] = 20;
        }
      }

      final crops = ZhLineCropper.extractLineCrops(
        lumaBytes: img,
        width: w,
        height: h,
        boxX: 0,
        boxY: 0,
        boxW: w,
        boxH: h,
      );

      expect(crops.length, 2);
      // 90° 회전 후: 가로 폭이 원래 세로 높이보다 커야 함
      expect(crops[0].width, greaterThan(crops[0].height));
      expect(crops[1].width, greaterThan(crops[1].height));
      // RTL 순서: 오른쪽 열(짧은 열, 높이 56)이 먼저, 왼쪽 열(긴 열, 높이 81)이 나중
      expect(crops[0].width, lessThan(crops[1].width));
    });

    test('detects horizontal multi-line bubble and preserves top-to-bottom order', () {
      const w = 140;
      const h = 70;
      final img = Uint8List(w * h)..fillRange(0, w * h, 255);

      // 위쪽 가로줄 (x=10..80, y=12..24) — 폭 71, 높이 13
      for (var y = 12; y <= 24; y++) {
        for (var x = 10; x <= 80; x++) {
          img[y * w + x] = 20;
        }
      }
      // 아래쪽 가로줄 (x=10..120, y=40..52) — 폭 111, 높이 13
      for (var y = 40; y <= 52; y++) {
        for (var x = 10; x <= 120; x++) {
          img[y * w + x] = 20;
        }
      }

      final crops = ZhLineCropper.extractLineCrops(
        lumaBytes: img,
        width: w,
        height: h,
        boxX: 0,
        boxY: 0,
        boxW: w,
        boxH: h,
      );

      expect(crops.length, 2);
      expect(crops[0].width, greaterThan(crops[0].height));
      expect(crops[1].width, greaterThan(crops[1].height));
      // 상→하 순서: 첫 줄(폭 71)이 둘째 줄(폭 111)보다 좁음
      expect(crops[0].width, lessThan(crops[1].width));
    });

    test('strips dark border artwork before splitting vertical columns', () {
      const w = 70;
      const h = 110;
      final img = Uint8List(w * h)..fillRange(0, w * h, 255);

      // 테두리 선 (외곽 2px)
      for (var x = 0; x < w; x++) {
        img[x] = 0;
        img[(h - 1) * w + x] = 0;
      }
      for (var y = 0; y < h; y++) {
        img[y * w] = 0;
        img[y * w + (w - 1)] = 0;
      }
      // 내부 세로열 2개
      for (var y = 14; y <= 94; y++) {
        for (var x = 14; x <= 24; x++) {
          img[y * w + x] = 10;
        }
        for (var x = 44; x <= 54; x++) {
          img[y * w + x] = 10;
        }
      }

      final crops = ZhLineCropper.extractLineCrops(
        lumaBytes: img,
        width: w,
        height: h,
        boxX: 0,
        boxY: 0,
        boxW: w,
        boxH: h,
      );

      expect(crops.length, 2);
      expect(crops[0].width, greaterThan(crops[0].height));
    });
  });
}
