// This source code is a part of Project Violet.
// Copyright (C) 2020-2026. violet-team. Licensed under the Apache-2.0 License.

use std::collections::HashSet;

use image::imageops::FilterType;
use image::GrayImage;
use serde::{Deserialize, Serialize};

use crate::api::manga_vision::TextBoxInput;

/// PP-OCRv5 입력 텐서 전처리 결과 (Dart 루프 0)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PpOcrTensorResult {
    pub target_h: u32,
    pub target_w: u32,
    pub data: Vec<f32>,
}

fn box_iou(a: (f32, f32, f32, f32), b: (f32, f32, f32, f32)) -> f32 {
    let ix1 = a.0.max(b.0);
    let iy1 = a.1.max(b.1);
    let ix2 = a.2.min(b.2);
    let iy2 = a.3.min(b.3);
    let iw = (ix2 - ix1).max(0.0);
    let ih = (iy2 - iy1).max(0.0);
    let inter = iw * ih;
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = (a.2 - a.0).max(0.0) * (a.3 - a.1).max(0.0);
    let area_b = (b.2 - b.0).max(0.0) * (b.3 - b.1).max(0.0);
    let union = area_a + area_b - inter;
    if union <= 0.0 {
        0.0
    } else {
        inter / union
    }
}

/// 1) Comic Detector(640x640 RGB CHW u8 -> f32 / 255.0) 텐서 변환
#[flutter_rust_bridge::frb(sync)]
pub fn prepare_detector_tensor_sync(rgb_640_chw: Vec<u8>) -> Vec<f32> {
    rgb_640_chw.into_iter().map(|b| b as f32 / 255.0).collect()
}

/// 2) Comic Detector 출력 후처리 (신뢰도 컷 + 4px 패딩 + IoU NMS + 읽기 순서 정렬)
#[flutter_rust_bridge::frb(sync)]
pub fn postprocess_detector_boxes_sync(
    labels: Vec<i32>,
    boxes: Vec<f32>,
    scores: Vec<f32>,
    target_w: i32,
    target_h: i32,
    language: String,
    text_bubble_th: f32,
    text_free_th: f32,
) -> Vec<TextBoxInput> {
    if target_w <= 0 || target_h <= 0 {
        return Vec::new();
    }
    let count = labels.len().min(scores.len()).min(boxes.len() / 4);
    if count == 0 {
        return Vec::new();
    }

    let tw = target_w as f32;
    let th = target_h as f32;
    let mut cands: Vec<(f32, (f32, f32, f32, f32))> = Vec::new();

    for i in 0..count {
        let label = labels[i];
        let score = scores[i];
        let keep = match label {
            1 => score >= text_bubble_th, // text_bubble
            2 => score >= text_free_th,   // text_free
            _ => false,                   // 0 = bubble container
        };
        if !keep {
            continue;
        }
        let base = i * 4;
        let x1 = (boxes[base] - 4.0).clamp(0.0, tw - 1.0);
        let y1 = (boxes[base + 1] - 4.0).clamp(0.0, th - 1.0);
        let x2 = (boxes[base + 2] + 4.0).clamp(x1 + 1.0, tw);
        let y2 = (boxes[base + 3] + 4.0).clamp(y1 + 1.0, th);
        let bw = x2 - x1;
        let bh = y2 - y1;
        if bw < 8.0 || bh < 8.0 {
            continue;
        }
        if bw > tw * 0.85 && bh > th * 0.85 {
            continue;
        }
        cands.push((score, (x1, y1, x2, y2)));
    }

    cands.sort_by(|a, b| b.0.total_cmp(&a.0));

    let mut kept: Vec<(f32, f32, f32, f32)> = Vec::with_capacity(cands.len());
    for (_, cand) in cands {
        if kept.iter().any(|&k| box_iou(cand, k) > 0.45) {
            continue;
        }
        kept.push(cand);
    }

    let mut result: Vec<TextBoxInput> = kept
        .into_iter()
        .map(|(x1, y1, x2, y2)| {
            let xi = (x1.floor() as i32).clamp(0, target_w - 1);
            let yi = (y1.floor() as i32).clamp(0, target_h - 1);
            let wi = ((x2 - xi as f32).ceil() as i32).clamp(1, target_w - xi);
            let hi = ((y2 - yi as f32).ceil() as i32).clamp(1, target_h - yi);
            TextBoxInput {
                x: xi,
                y: yi,
                width: wi,
                height: hi,
            }
        })
        .collect();

    let rtl = language.eq_ignore_ascii_case("ja");
    let band_h = (target_h / 10).max(80);
    result.sort_by_key(|b| {
        let band = (b.y + b.height / 2) / band_h;
        let cx = b.x + b.width / 2;
        if rtl {
            (band, -cx, b.y)
        } else {
            (band, cx, b.y)
        }
    });

    result
}

/// 3) Manga-OCR 224x224 luma -> [1, 3, 224, 224] f32 (-1.0..1.0) 텐서 변환
#[flutter_rust_bridge::frb(sync)]
pub fn prepare_manga_ocr_tensor_sync(luma_224: Vec<u8>) -> Vec<f32> {
    let plane_len = 224 * 224;
    let mut out = vec![1.0f32; 3 * plane_len];
    let copy_len = luma_224.len().min(plane_len);
    for (i, &px) in luma_224[..copy_len].iter().enumerate() {
        let norm = (px as f32 / 127.5) - 1.0;
        out[i] = norm;
        out[plane_len + i] = norm;
        out[2 * plane_len + i] = norm;
    }
    out
}

/// 4) Manga-OCR Mobile 고정 KV-Cache [4, 1, 4, 256, 64]의 `step` 슬롯 고속 업데이트
///    slice shape: [4, 1, 4, 1, 64] = 1024 floats
#[flutter_rust_bridge::frb(sync)]
pub fn update_manga_ocr_kv_cache_sync(
    mut buf: Vec<f32>,
    slice: Vec<f32>,
    step: u32,
) -> Vec<f32> {
    let step_idx = step as usize;
    if step_idx >= 256 || buf.len() < 4 * 4 * 256 * 64 || slice.len() < 4 * 4 * 64 {
        return buf;
    }
    for layer in 0..4 {
        for head in 0..4 {
            let src_off = (layer * 4 + head) * 64;
            let dst_off = ((layer * 4 + head) * 256 + step_idx) * 64;
            buf[dst_off..dst_off + 64].copy_from_slice(&slice[src_off..src_off + 64]);
        }
    }
    buf
}

/// 5) PP-OCRv5 단일 줄 Luma -> [1, 3, target_h, target_w] 텐서 변환 (32배수 패딩)
#[flutter_rust_bridge::frb(sync)]
pub fn prepare_ppocr_line_tensor_sync(
    luma_bytes: Vec<u8>,
    width: u32,
    height: u32,
    target_h: u32,
) -> Option<PpOcrTensorResult> {
    if width == 0 || height == 0 || target_h == 0 {
        return None;
    }
    let expected = (width as usize).checked_mul(height as usize)?;
    if luma_bytes.len() < expected {
        return None;
    }

    let img = GrayImage::from_raw(width, height, luma_bytes[..expected].to_vec())?;
    let scaled_w = ((width as f64 * target_h as f64) / height as f64)
        .round()
        .clamp(1.0, 1280.0) as u32;
    let target_w = scaled_w.div_ceil(32) * 32;

    let resized = image::imageops::resize(&img, scaled_w, target_h, FilterType::CatmullRom);
    let raw = resized.as_raw();

    let h_us = target_h as usize;
    let w_us = target_w as usize;
    let sw_us = scaled_w as usize;
    let plane = h_us * w_us;
    let mut data = vec![0.0f32; 3 * plane];

    for y in 0..h_us {
        let src_row = y * sw_us;
        let dst_row = y * w_us;
        for x in 0..sw_us {
            let val = (raw[src_row + x] as f32 / 127.5) - 1.0;
            data[dst_row + x] = val;
            data[plane + dst_row + x] = val;
            data[2 * plane + dst_row + x] = val;
        }
    }

    Some(PpOcrTensorResult {
        target_h,
        target_w,
        data,
    })
}

/// 6) PP-OCRv5 CTC 디코딩 + 평균 신뢰도 컷 (슬라이스 기반 내부 구현, 복사 0)
pub(crate) fn decode_ppocr_ctc_slice(
    logits: &[f32],
    seq_len: usize,
    num_classes: usize,
    dict: &[String],
    min_confidence: f64,
) -> Option<String> {
    if seq_len == 0 || num_classes < 2 || logits.len() < seq_len.saturating_mul(num_classes) {
        return None;
    }

    let mut text = String::new();
    let mut prev_idx = 0usize;
    let mut conf_sum = 0.0f64;
    let mut conf_cnt = 0usize;

    for t in 0..seq_len {
        let row = &logits[t * num_classes..(t + 1) * num_classes];
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        let mut row_sum = 0.0f64;
        let mut all_unit = true;

        for (c, &v) in row.iter().enumerate() {
            if !(0.0..=1.001).contains(&v) {
                all_unit = false;
            }
            row_sum += v as f64;
            if v > best_val {
                best_val = v;
                best_idx = c;
            }
        }

        if best_idx > 0 && best_idx != prev_idx {
            let prob = if all_unit && (0.98..=1.02).contains(&row_sum) {
                best_val as f64
            } else {
                let denom: f64 = row
                    .iter()
                    .map(|&v| ((v - best_val) as f64).exp())
                    .sum();
                if denom > 0.0 { 1.0 / denom } else { 0.0 }
            };

            let dict_idx = best_idx - 1;
            if let Some(ch) = dict.get(dict_idx) {
                text.push_str(ch);
                conf_sum += prob;
                conf_cnt += 1;
            } else if dict_idx == dict.len() {
                text.push(' ');
                conf_sum += prob;
                conf_cnt += 1;
            }
        }
        prev_idx = best_idx;
    }

    let trimmed = text.trim();
    if trimmed.is_empty() || conf_cnt == 0 {
        return None;
    }
    let avg_conf = conf_sum / conf_cnt as f64;
    if avg_conf < min_confidence {
        return None;
    }
    Some(trimmed.to_string())
}

/// 6) PP-OCRv5 CTC 디코딩 + 평균 신뢰도 컷 (Dart 루프 0)
#[flutter_rust_bridge::frb(sync)]
pub fn decode_ppocr_ctc_sync(
    logits: Vec<f32>,
    seq_len: u32,
    num_classes: u32,
    dict: Vec<String>,
    min_confidence: f64,
) -> Option<String> {
    decode_ppocr_ctc_slice(
        &logits,
        seq_len as usize,
        num_classes as usize,
        &dict,
        min_confidence,
    )
}

/// 7) 디코더 다음 토큰 선택 (argmax + Repetition Penalty + No-Repeat 3-gram 차단)
#[flutter_rust_bridge::frb(sync)]
pub fn select_next_token_sync(
    logits: Vec<f32>,
    offset: u32,
    vocab_size: u32,
    generated: Vec<i32>,
    eos_id: i32,
    start_skip: u32,
    repetition_penalty: f64,
) -> i32 {
    let off = offset as usize;
    let vs = vocab_size as usize;
    if vs == 0 || off + vs > logits.len() {
        return eos_id;
    }
    let slice = &logits[off..off + vs];
    let skip = start_skip as usize;
    let rep_p = repetition_penalty as f32;

    let mut seen: HashSet<i32> = HashSet::new();
    for &id in generated.iter().skip(skip) {
        seen.insert(id);
    }

    let mut banned: HashSet<i32> = HashSet::new();
    if generated.len() >= skip + 3 {
        let prev2 = generated[generated.len() - 2];
        let prev1 = generated[generated.len() - 1];
        for i in skip..=(generated.len() - 3) {
            if generated[i] == prev2 && generated[i + 1] == prev1 {
                banned.insert(generated[i + 2]);
            }
        }
    }

    let mut best_id = eos_id;
    let mut best_score = f32::NEG_INFINITY;
    for (v, &raw) in slice.iter().enumerate() {
        let vid = v as i32;
        if banned.contains(&vid) {
            continue;
        }
        let mut score = raw;
        if vid != eos_id && rep_p > 1.0 && seen.contains(&vid) {
            score = if score > 0.0 {
                score / rep_p
            } else {
                score * rep_p
            };
        }
        if score > best_score {
            best_score = score;
            best_id = vid;
        }
    }
    best_id
}
