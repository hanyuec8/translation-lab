import 'package:flutter_test/flutter_test.dart';
import 'package:translation_lab_v2/engines/manga_ocr_engine.dart';
import 'package:translation_lab_v2/engines/onnx_nmt_engine.dart';
import 'package:translation_lab_v2/engines/ppocr_v5_engine.dart';
import 'package:translation_lab_v2/ui/lab_home_screen.dart';

void main() {
  test('MangaOcrTokenizer decodes WordPiece pieces', () {
    const json = '{"model":{"vocab":{"[CLS]":2,"[SEP]":3,"大":10,"##丈":11,"##夫":12}}}';
    final tok = MangaOcrTokenizer.fromJsonString(json);
    expect(tok.decode([2, 10, 11, 12, 3]), '大丈夫');
  });

  test('NllbTokenizer parses BPE dict vocab and decodes Korean', () {
    const json = '''
    {
      "model": {"type": "BPE", "vocab": {"</s>": 2, "<unk>": 3, "▁괜찮아": 100, "▁大丈夫": 200}},
      "added_tokens": [{"id": 256079, "content": "jpn_Jpan"}, {"id": 256098, "content": "kor_Hang"}]
    }
    ''';
    final tok = NllbTokenizer.fromJsonString(json);
    expect(tok.encode('大丈夫', srcLang: 'ja'), [256079, 200, 2]);
    expect(tok.decode([2, 256098, 100, 2]), '괜찮아');
  });

  test('PpOcrV5Engine CTC greedy decoder collapses repeats and blanks', () {
    final dict = ['A', 'B'];
    // shape [1, 4, 3]: blank=0, A=1, B=2 -> [1, 1, 0, 2] => "AB"
    final logits = <num>[
      0.1, 0.9, 0.0,
      0.1, 0.8, 0.0,
      0.9, 0.1, 0.0,
      0.0, 0.1, 0.9,
    ];
    expect(PpOcrV5Engine.decodeCtc(logits, [1, 4, 3], dict), 'AB');
  });

  test('balanceWordsIntoLines wraps on word boundaries without splitting syllables', () {
    const text = '솔직히, 난 전혀 귀찮지 않아.';
    final wrapped = balanceWordsIntoLines(text, 3);
    final lines = wrapped.split('\n');
    expect(lines.length, 3);
    expect(lines.join(' '), text);
    // 각 줄이 공백으로 분리된 완전한 어절인지 검증
    for (final line in lines) {
      expect(line.trim(), isNotEmpty);
    }
  });
}
