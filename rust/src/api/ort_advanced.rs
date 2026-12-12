// This source code is a part of Project Violet.
// Copyright (C) 2020-2026. violet-team. Licensed under the Apache-2.0 License.
//
// 차세대 100% Rust 네이티브 ONNX 추론 모듈:
// 1) Manga-OCR NAR-Small Distil (29.9 MB INT8, 1-Pass 비자기회귀, 비율 유지 패치 그리드)
// 2) NLLB-200-distilled-600M INT8 KV-Cache (기존 모델 100% Rust 이식, MethodChannel 0)
// 3) HY-MT1.5-1.8B-ONNX Q4 (Tencent 번역 전용 1.8B Causal LM, Byte-level BPE + KV-Cache)
// 4) FumetoTranslate INT8 + Qwen3-0.6B Vocab-Pruned JA->KO Q4 (Byte-level BPE + GQA KV-Cache)

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::{Mutex, OnceLock};

use ort::session::builder::GraphOptimizationLevel;
use ort::session::{Session, SessionInputValue};
use ort::value::{DynValue, Tensor, TensorRef};

use crate::api::manga_vision::{CleanedLineCrop, TextBoxInput};
use crate::api::ml_ops::{decode_ppocr_ctc_slice, prepare_ppocr_line_tensor_sync};

static ADV_ORT_INIT: OnceLock<Result<(), String>> = OnceLock::new();

fn ensure_ort_initialized() -> Result<(), String> {
    ADV_ORT_INIT
        .get_or_init(|| {
            let lib_name = if cfg!(target_os = "android") {
                "libonnxruntime.so"
            } else if cfg!(target_os = "windows") {
                "onnxruntime.dll"
            } else if cfg!(target_os = "macos") {
                "libonnxruntime.dylib"
            } else {
                "libonnxruntime.so"
            };
            ort::init_from(lib_name)
                .commit()
                .map(|_| ())
                .map_err(|e| format!("ORT 동적 로드 실패 ({lib_name}): {e}"))
        })
        .clone()
}

fn build_session(path: &str) -> Result<Session, String> {
    ensure_ort_initialized()?;
    Session::builder()
        .map_err(|e| format!("ORT SessionBuilder 실패: {e}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| format!("ORT 최적화 레벨 실패: {e}"))?
        .with_intra_threads(4)
        .map_err(|e| format!("ORT 스레드 설정 실패: {e}"))?
        .commit_from_file(path)
        .map_err(|e| format!("ONNX 모델 로드 실패 ({path}): {e}"))
}

fn select_next_token(
    logits: &[f32],
    vocab_size: usize,
    generated: &[i64],
    eos_id: i64,
    start_skip: usize,
    repetition_penalty: f32,
) -> i64 {
    if vocab_size == 0 || logits.len() < vocab_size {
        return eos_id;
    }
    let slice = &logits[logits.len() - vocab_size..];

    let mut seen: HashSet<i64> = HashSet::new();
    for &id in generated.iter().skip(start_skip) {
        seen.insert(id);
    }

    let mut banned: HashSet<i64> = HashSet::new();
    if generated.len() >= start_skip + 3 {
        let prev2 = generated[generated.len() - 2];
        let prev1 = generated[generated.len() - 1];
        for i in start_skip..=(generated.len() - 3) {
            if generated[i] == prev2 && generated[i + 1] == prev1 {
                banned.insert(generated[i + 2]);
            }
        }
    }

    let mut best_id = eos_id;
    let mut best_score = f32::NEG_INFINITY;
    for (v, &raw) in slice.iter().enumerate() {
        let vid = v as i64;
        if banned.contains(&vid) {
            continue;
        }
        let mut score = raw;
        if vid != eos_id && repetition_penalty > 1.0 && seen.contains(&vid) {
            score = if score > 0.0 {
                score / repetition_penalty
            } else {
                score * repetition_penalty
            };
        }
        if score > best_score {
            best_score = score;
            best_id = vid;
        }
    }
    best_id
}

// ============================================================================
// 1) Manga-OCR NAR-Small Distil (29.9 MB INT8, 1-Pass Non-Autoregressive)
// ============================================================================

struct MangaOcrNarState {
    dir: String,
    session: Session,
    chars: Vec<String>,
    eos_id: i32,
}

static NAR_STATE: OnceLock<Mutex<Option<MangaOcrNarState>>> = OnceLock::new();

fn nar_mutex() -> &'static Mutex<Option<MangaOcrNarState>> {
    NAR_STATE.get_or_init(|| Mutex::new(None))
}
fn nar_pad_grid(height: usize, width: usize) -> (f64, usize, usize, usize, usize) {
    const BUDGET: usize = 324;
    const PATCH: f64 = 14.0;
    let h = height.max(1) as f64;
    let w = width.max(1) as f64;
    let mut lo = 1e-4_f64;
    let mut hi = 1000.0_f64;
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        let gh = (h * mid / PATCH).ceil() as usize;
        let gw = (w * mid / PATCH).ceil() as usize;
        if gh.saturating_mul(gw) <= BUDGET {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let gh = (h * lo / PATCH).ceil().max(1.0) as usize;
    let gw = (w * lo / PATCH).ceil().max(1.0) as usize;
    let rw = ((w * lo).round() as usize).clamp(1, gw * 14);
    let rh = ((h * lo).round() as usize).clamp(1, gh * 14);
    (lo, gh, gw, rw, rh)
}

fn load_nar_state(model_dir: &str) -> Result<MangaOcrNarState, String> {
    let dir = Path::new(model_dir);
    let vocab_str = std::fs::read_to_string(dir.join("nar_vocabulary_6817.json"))
        .map_err(|e| format!("NAR vocab 읽기 실패: {e}"))?;
    let val: serde_json::Value =
        serde_json::from_str(&vocab_str).map_err(|e| format!("NAR vocab 파싱 실패: {e}"))?;
    let arr = val["characters"]
        .as_array()
        .ok_or_else(|| "NAR vocab characters 누락".to_string())?;
    let mut chars = Vec::with_capacity(arr.len());
    for item in arr {
        chars.push(item.as_str().unwrap_or("").to_string());
    }
    let eos_id = chars.len() as i32;

    let prefer_u8u8 = cfg!(any(target_arch = "x86", target_arch = "x86_64"));
    let u8s8 = dir.join("manga_ocr_nar_small_distil_int8_u8s8.onnx");
    let u8u8 = dir.join("manga_ocr_nar_small_distil_int8_u8u8.onnx");
    let model_path = if prefer_u8u8 && u8u8.exists() {
        u8u8
    } else if u8s8.exists() {
        u8s8
    } else {
        u8u8
    };
    let session = build_session(model_path.to_str().unwrap_or_default())?;

    Ok(MangaOcrNarState {
        dir: model_dir.to_string(),
        session,
        chars,
        eos_id,
    })
}

fn run_single_nar(
    state: &mut MangaOcrNarState,
    luma_bytes: &[u8],
    img_w: usize,
    img_h: usize,
    b: &TextBoxInput,
) -> Result<String, String> {
    let x0 = b.x.clamp(0, img_w as i32 - 1) as usize;
    let y0 = b.y.clamp(0, img_h as i32 - 1) as usize;
    let x1 = (b.x + b.width).clamp(x0 as i32 + 1, img_w as i32) as usize;
    let y1 = (b.y + b.height).clamp(y0 as i32 + 1, img_h as i32) as usize;
    let cw = x1 - x0;
    let ch = y1 - y0;

    let mut crop = vec![255u8; cw * ch];
    for r in 0..ch {
        let srow = (y0 + r) * img_w + x0;
        let drow = r * cw;
        crop[drow..drow + cw].copy_from_slice(&luma_bytes[srow..srow + cw]);
    }
    let gray = image::GrayImage::from_raw(cw as u32, ch as u32, crop)
        .ok_or_else(|| "NAR 크롭 이미지 생성 실패".to_string())?;
    let (_, gh, gw, rw, rh) = nar_pad_grid(ch, cw);
    let resized = image::imageops::resize(
        &gray,
        rw as u32,
        rh as u32,
        image::imageops::FilterType::CatmullRom,
    );
    let small = resized.as_raw();

    let mut border = Vec::with_capacity(2 * rw + 2 * rh);
    border.extend_from_slice(&small[..rw]);
    border.extend_from_slice(&small[(rh - 1) * rw..rh * rw]);
    for y in 0..rh {
        border.push(small[y * rw]);
        border.push(small[y * rw + (rw - 1)]);
    }
    border.sort_unstable();
    let med = if border.is_empty() {
        255u8
    } else {
        border[border.len() / 2]
    };

    let canvas_w = gw * 14;
    let canvas_h = gh * 14;
    let mut canvas = vec![med; canvas_w * canvas_h];
    for y in 0..rh {
        canvas[y * canvas_w..y * canvas_w + rw]
            .copy_from_slice(&small[y * rw..y * rw + rw]);
    }

    const MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
    const STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];

    let n = gh * gw;
    let mut p_data = vec![0.0f32; n * 588];
    let mut r_data = vec![0i32; n];
    let mut c_data = vec![0i32; n];

    for pr in 0..gh {
        for pc in 0..gw {
            let idx = pr * gw + pc;
            r_data[idx] = pr as i32;
            c_data[idx] = pc as i32;
            let dst_patch = &mut p_data[idx * 588..(idx + 1) * 588];
            for ch_idx in 0..3 {
                let mean = MEAN[ch_idx];
                let std_v = STD[ch_idx];
                let ch_off = ch_idx * 196;
                for py in 0..14 {
                    let cy = pr * 14 + py;
                    let crow = cy * canvas_w + pc * 14;
                    let prow = ch_off + py * 14;
                    for px in 0..14 {
                        let norm = (canvas[crow + px] as f32 / 255.0 - mean) / std_v;
                        dst_patch[prow + px] = norm;
                    }
                }
            }
        }
    }

    let h_arr = [gh as i32];
    let w_arr = [gw as i32];
    let p_ref = TensorRef::from_array_view(([n, 588usize], p_data.as_slice()))
        .map_err(|e| format!("NAR P 텐서 실패: {e}"))?;
    let r_ref = TensorRef::from_array_view(([n], r_data.as_slice()))
        .map_err(|e| format!("NAR R 텐서 실패: {e}"))?;
    let c_ref = TensorRef::from_array_view(([n], c_data.as_slice()))
        .map_err(|e| format!("NAR C 텐서 실패: {e}"))?;
    let h_ref = TensorRef::from_array_view(([1usize], h_arr.as_slice()))
        .map_err(|e| format!("NAR H 텐서 실패: {e}"))?;
    let w_ref = TensorRef::from_array_view(([1usize], w_arr.as_slice()))
        .map_err(|e| format!("NAR W 텐서 실패: {e}"))?;

    let out = state
        .session
        .run(ort::inputs![
            "P" => p_ref,
            "R" => r_ref,
            "C" => c_ref,
            "H" => h_ref,
            "W" => w_ref,
        ])
        .map_err(|e| format!("NAR 추론 실패: {e}"))?;

    let mut text = String::new();
    let eos = state.eos_id as i64;
    if let Ok((_, ids64)) = out["ids"].try_extract_tensor::<i64>() {
        for &id in ids64 {
            if id == eos {
                break;
            }
            if id >= 0 {
                if let Some(ch) = state.chars.get(id as usize) {
                    text.push_str(ch);
                }
            }
        }
    } else if let Ok((_, ids32)) = out["ids"].try_extract_tensor::<i32>() {
        for &id in ids32 {
            if id as i64 == eos {
                break;
            }
            if id >= 0 {
                if let Some(ch) = state.chars.get(id as usize) {
                    text.push_str(ch);
                }
            }
        }
    } else {
        return Err("NAR ids 출력 타입 추출 실패: 알 수 없는 텐서 타입".to_string());
    }

    Ok(text.trim().to_string())
}

/// 페이지 내 모든 일본어 말풍선을 비율 유지 패치 그리드 + 1-Pass NAR INT8로 일괄 OCR
pub fn run_manga_ocr_nar_batch(
    model_dir: String,
    luma_bytes: Vec<u8>,
    width: u32,
    height: u32,
    boxes: Vec<TextBoxInput>,
) -> Result<Vec<String>, String> {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || luma_bytes.len() < w * h {
        return Err("NAR 입력 이미지 버퍼 크기 부족".to_string());
    }
    let mut guard = nar_mutex()
        .lock()
        .map_err(|_| "NAR 상태 락 오류".to_string())?;
    let need_load = match guard.as_ref() {
        Some(s) => s.dir != model_dir,
        None => true,
    };
    if need_load {
        *guard = Some(load_nar_state(&model_dir)?);
    }
    let state = guard.as_mut().unwrap();
    let mut out = Vec::with_capacity(boxes.len());
    for b in &boxes {
        out.push(run_single_nar(state, &luma_bytes, w, h, b)?);
    }
    Ok(out)
}

// ============================================================================
// 2) NLLB-200-distilled-600M INT8 KV-Cache (100% Rust 네이티브 이식)
// ============================================================================

struct NllbRustState {
    dir: String,
    encoder: Session,
    decoder: Session,
    dec_past_names: Vec<String>,
    dec_has_use_cache: bool,
    tok_to_id: HashMap<String, i64>,
    id_to_tok: HashMap<i64, String>,
    merge_ranks: HashMap<(String, String), usize>,
    eos_id: i64,
    unk_id: i64,
    kor_id: i64,
}

static NLLB_STATE: OnceLock<Mutex<Option<NllbRustState>>> = OnceLock::new();

fn nllb_mutex() -> &'static Mutex<Option<NllbRustState>> {
    NLLB_STATE.get_or_init(|| Mutex::new(None))
}

fn load_nllb_state(model_dir: &str) -> Result<NllbRustState, String> {
    let dir = Path::new(model_dir);
    let tok_str = std::fs::read_to_string(dir.join("tokenizer.json"))
        .map_err(|e| format!("NLLB tokenizer.json 읽기 실패: {e}"))?;
    let val: serde_json::Value =
        serde_json::from_str(&tok_str).map_err(|e| format!("NLLB tokenizer 파싱 실패: {e}"))?;

    let mut tok_to_id = HashMap::with_capacity(260000);
    let mut id_to_tok = HashMap::with_capacity(260000);
    if let Some(vobj) = val["model"]["vocab"].as_object() {
        for (k, v) in vobj {
            if let Some(id) = v.as_i64() {
                tok_to_id.insert(k.clone(), id);
                id_to_tok.insert(id, k.clone());
            }
        }
    } else if let Some(varr) = val["model"]["vocab"].as_array() {
        for (i, item) in varr.iter().enumerate() {
            if let Some(piece) = item.get(0).and_then(|x| x.as_str()) {
                tok_to_id.insert(piece.to_string(), i as i64);
                id_to_tok.insert(i as i64, piece.to_string());
            }
        }
    }

    let mut merge_ranks = HashMap::new();
    if let Some(merges) = val["model"]["merges"].as_array() {
        for (rank, entry) in merges.iter().enumerate() {
            if let Some(s) = entry.as_str() {
                if let Some((a, b)) = s.split_once(' ') {
                    merge_ranks.insert((a.to_string(), b.to_string()), rank);
                }
            } else if let Some(arr) = entry.as_array() {
                if let (Some(a), Some(b)) = (
                    arr.first().and_then(|x| x.as_str()),
                    arr.get(1).and_then(|x| x.as_str()),
                ) {
                    merge_ranks.insert((a.to_string(), b.to_string()), rank);
                }
            }
        }
    }

    if let Some(added) = val["added_tokens"].as_array() {
        for item in added {
            if let (Some(id), Some(content)) = (
                item.get("id").and_then(|x| x.as_i64()),
                item.get("content").and_then(|x| x.as_str()),
            ) {
                if !content.is_empty() {
                    tok_to_id.insert(content.to_string(), id);
                    id_to_tok.insert(id, content.to_string());
                }
            }
        }
    }

    let eos_id = *tok_to_id.get("</s>").unwrap_or(&2);
    let unk_id = *tok_to_id.get("<unk>").unwrap_or(&3);
    let kor_id = *tok_to_id.get("kor_Hang").unwrap_or(&256098);

    let encoder = build_session(
        dir.join("encoder_model_quantized.onnx")
            .to_str()
            .unwrap_or_default(),
    )?;
    let dec_path = if dir.join("decoder_model_merged_quantized.onnx").exists() {
        dir.join("decoder_model_merged_quantized.onnx")
    } else {
        dir.join("decoder_model_quantized.onnx")
    };
    let decoder = build_session(dec_path.to_str().unwrap_or_default())?;
    let dec_past_names: Vec<String> = decoder
        .inputs
        .iter()
        .map(|i| i.name.clone())
        .filter(|n| n.starts_with("past_key_values."))
        .collect();
    let dec_has_use_cache = decoder.inputs.iter().any(|i| i.name == "use_cache_branch");

    Ok(NllbRustState {
        dir: model_dir.to_string(),
        encoder,
        decoder,
        dec_past_names,
        dec_has_use_cache,
        tok_to_id,
        id_to_tok,
        merge_ranks,
        eos_id,
        unk_id,
        kor_id,
    })
}

fn bpe_encode_word(
    word: &str,
    tok_to_id: &HashMap<String, i64>,
    merge_ranks: &HashMap<(String, String), usize>,
) -> Vec<String> {
    if word.is_empty() {
        return Vec::new();
    }
    if tok_to_id.contains_key(word) {
        return vec![word.to_string()];
    }
    let mut symbols: Vec<String> = word.chars().map(|c| c.to_string()).collect();
    if symbols.len() <= 1 || merge_ranks.is_empty() {
        return symbols;
    }
    while symbols.len() > 1 {
        let mut best_rank = usize::MAX;
        let mut best_idx = None;
        for i in 0..symbols.len() - 1 {
            if let Some(&rank) = merge_ranks.get(&(symbols[i].clone(), symbols[i + 1].clone())) {
                if rank < best_rank {
                    best_rank = rank;
                    best_idx = Some(i);
                }
            }
        }
        let Some(idx) = best_idx else { break };
        let merged = format!("{}{}", symbols[idx], symbols[idx + 1]);
        symbols[idx] = merged;
        symbols.remove(idx + 1);
    }
    symbols
}

fn nllb_encode(state: &NllbRustState, text: &str, src_lang: &str) -> Vec<i64> {
    let lang_code = match src_lang {
        "ja" => "jpn_Jpan",
        "en" => "eng_Latn",
        "zh" => "zho_Hans",
        _ => "kor_Hang",
    };
    let lang_id = *state.tok_to_id.get(lang_code).unwrap_or(&256079);
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return vec![lang_id, state.eos_id];
    }
    let mut ids = vec![lang_id];
    if !state.merge_ranks.is_empty() {
        for w in trimmed.split_whitespace() {
            let mut prefixed = String::with_capacity(w.len() + 3);
            prefixed.push('\u{2581}');
            prefixed.push_str(w);
            for p in bpe_encode_word(&prefixed, &state.tok_to_id, &state.merge_ranks) {
                ids.push(*state.tok_to_id.get(&p).unwrap_or(&state.unk_id));
            }
        }
    } else {
        let mut norm = String::with_capacity(trimmed.len() + 8);
        norm.push('\u{2581}');
        let mut prev_ws = true;
        for ch in trimmed.chars() {
            if ch.is_whitespace() {
                if !prev_ws {
                    norm.push('\u{2581}');
                    prev_ws = true;
                }
            } else {
                norm.push(ch);
                prev_ws = false;
            }
        }
        let chars: Vec<char> = norm.chars().collect();
        let mut idx = 0usize;
        while idx < chars.len() {
            let max_end = (idx + 24).min(chars.len());
            let mut matched = false;
            for end in (idx + 1..=max_end).rev() {
                let sub: String = chars[idx..end].iter().collect();
                if let Some(&id) = state.tok_to_id.get(&sub) {
                    ids.push(id);
                    idx = end;
                    matched = true;
                    break;
                }
            }
            if !matched {
                ids.push(state.unk_id);
                idx += 1;
            }
        }
    }
    ids.push(state.eos_id);
    ids
}

fn nllb_decode(state: &NllbRustState, ids: &[i64]) -> String {
    let mut sb = String::new();
    for &id in ids {
        if let Some(tok) = state.id_to_tok.get(&id) {
            if tok == "<s>"
                || tok == "</s>"
                || tok == "<pad>"
                || tok == "<unk>"
                || (tok.contains('_') && tok.len() == 8)
            {
                continue;
            }
            sb.push_str(tok);
        }
    }
    sb.replace('\u{2581}', " ").trim().to_string()
}

fn translate_nllb_single(
    state: &mut NllbRustState,
    text: &str,
    src_lang: &str,
    max_new_tokens: usize,
) -> Result<String, String> {
    let input_ids = nllb_encode(state, text, src_lang);
    let seq_len = input_ids.len();
    let attn_mask = vec![1i64; seq_len];

    let enc_hidden: DynValue = {
        let ids_ref = TensorRef::from_array_view(([1usize, seq_len], input_ids.as_slice()))
            .map_err(|e| format!("NLLB enc ids 실패: {e}"))?;
        let mask_ref = TensorRef::from_array_view(([1usize, seq_len], attn_mask.as_slice()))
            .map_err(|e| format!("NLLB enc mask 실패: {e}"))?;
        let mut enc_out = state
            .encoder
            .run(ort::inputs![
                "input_ids" => ids_ref,
                "attention_mask" => mask_ref
            ])
            .map_err(|e| format!("NLLB encoder 실행 실패: {e}"))?;
        enc_out
            .remove("last_hidden_state")
            .ok_or_else(|| "NLLB last_hidden_state 누락".to_string())?
    };

    let mut generated = vec![state.eos_id, state.kor_id];
    if !state.dec_has_use_cache {
        return Err("NLLB KV-Cache merged 디코더가 필요합니다".to_string());
    }

    let alloc = ort::memory::Allocator::default();
    let empty_kv = Tensor::<f32>::new(&alloc, [1usize, 16, 0, 64])
        .map_err(|e| format!("NLLB empty_kv 실패: {e}"))?
        .into_dyn();

    let mut dec_past: HashMap<String, DynValue> = HashMap::new();
    let mut enc_past: HashMap<String, DynValue> = HashMap::new();

    for step in 0..max_new_tokens {
        let is_first = step == 0;
        let step_ids: Vec<i64> = if is_first {
            generated.clone()
        } else {
            vec![*generated.last().unwrap_or(&state.eos_id)]
        };
        let use_cache = [!is_first];

        let mut feeds: Vec<(String, SessionInputValue<'_>)> =
            Vec::with_capacity(state.dec_past_names.len() + 4);
        let dec_ids_ref = TensorRef::from_array_view(([1usize, step_ids.len()], step_ids.as_slice()))
            .map_err(|e| format!("NLLB dec ids 실패: {e}"))?;
        let mask_ref = TensorRef::from_array_view(([1usize, seq_len], attn_mask.as_slice()))
            .map_err(|e| format!("NLLB dec mask 실패: {e}"))?;
        let uc_ref = TensorRef::from_array_view(([1usize], use_cache.as_slice()))
            .map_err(|e| format!("NLLB use_cache 실패: {e}"))?;

        feeds.push(("input_ids".to_string(), SessionInputValue::from(dec_ids_ref)));
        feeds.push((
            "encoder_attention_mask".to_string(),
            SessionInputValue::from(mask_ref),
        ));
        feeds.push((
            "encoder_hidden_states".to_string(),
            SessionInputValue::from(&enc_hidden),
        ));
        feeds.push((
            "use_cache_branch".to_string(),
            SessionInputValue::from(uc_ref),
        ));

        for name in &state.dec_past_names {
            let val_ref = if is_first {
                &empty_kv
            } else if name.contains(".encoder.") {
                enc_past.get(name).unwrap_or(&empty_kv)
            } else {
                dec_past.get(name).unwrap_or(&empty_kv)
            };
            feeds.push((name.clone(), SessionInputValue::from(val_ref)));
        }

        let mut dec_out = state
            .decoder
            .run(feeds)
            .map_err(|e| format!("NLLB decoder({step}) 실행 실패: {e}"))?;

        let best_id = {
            let (shape, logits) = dec_out["logits"]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("NLLB logits 추출 실패: {e}"))?;
            let vocab_size = *shape.last().unwrap_or(&0) as usize;
            select_next_token(logits, vocab_size, &generated, state.eos_id, 2, 1.10)
        };
        generated.push(best_id);
        if best_id == state.eos_id {
            break;
        }

        let mut next_dec = HashMap::new();
        for name in &state.dec_past_names {
            let present_key = name.replacen("past_key_values.", "present.", 1);
            if let Some(val) = dec_out.remove(&present_key) {
                if name.contains(".encoder.") {
                    if is_first {
                        enc_past.insert(name.clone(), val);
                    }
                } else {
                    next_dec.insert(name.clone(), val);
                }
            }
        }
        drop(dec_out);
        dec_past = next_dec;
    }

    Ok(nllb_decode(state, &generated))
}

/// 기존 NLLB-200 INT8 KV-Cache를 100% Rust 네이티브에서 일괄 번역 (추가 다운로드 0)
pub fn run_nllb_nmt_batch(
    model_dir: String,
    texts: Vec<String>,
    src_lang: String,
    max_new_tokens: u32,
) -> Result<Vec<String>, String> {
    let mut guard = nllb_mutex()
        .lock()
        .map_err(|_| "NLLB 상태 락 오류".to_string())?;
    let need_load = match guard.as_ref() {
        Some(s) => s.dir != model_dir,
        None => true,
    };
    if need_load {
        *guard = Some(load_nllb_state(&model_dir)?);
    }
    let state = guard.as_mut().unwrap();
    let mut out = Vec::with_capacity(texts.len());
    for t in &texts {
        out.push(translate_nllb_single(
            state,
            t,
            &src_lang,
            max_new_tokens as usize,
        )?);
    }
    Ok(out)
}

// ============================================================================
// 3) HY-MT1.5-1.8B-ONNX Q4 (Tencent 번역 전용 1.8B Causal LM, 100% Rust)
// ============================================================================

struct HyMtState {
    dir: String,
    session: Session,
    past_names: Vec<String>,
    has_position_ids: bool,
    tok_to_id: HashMap<String, i64>,
    id_to_tok: HashMap<i64, String>,
    merge_ranks: HashMap<(String, String), usize>,
    byte_encoder: [char; 256],
    byte_decoder: HashMap<char, u8>,
    bos_id: i64,
    user_id: i64,
    assistant_id: i64,
    eos_ids: Vec<i64>,
}

static HYMT_STATE: OnceLock<Mutex<Option<HyMtState>>> = OnceLock::new();

fn hymt_mutex() -> &'static Mutex<Option<HyMtState>> {
    HYMT_STATE.get_or_init(|| Mutex::new(None))
}

fn gpt2_byte_maps() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    for b in b'!'..=b'~' {
        bs.push(b);
    }
    for b in 0xA1u8..=0xACu8 {
        bs.push(b);
    }
    for b in 0xAEu8..=0xFFu8 {
        bs.push(b);
    }
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut enc = ['\0'; 256];
    let mut dec = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs.into_iter()) {
        let ch = char::from_u32(c).unwrap_or(' ');
        enc[b as usize] = ch;
        dec.insert(ch, b);
    }
    (enc, dec)
}

fn load_hymt_state(model_dir: &str) -> Result<HyMtState, String> {
    let dir = Path::new(model_dir);
    let tok_str = std::fs::read_to_string(dir.join("tokenizer.json"))
        .map_err(|e| format!("HY-MT tokenizer.json 읽기 실패: {e}"))?;
    let val: serde_json::Value =
        serde_json::from_str(&tok_str).map_err(|e| format!("HY-MT tokenizer 파싱 실패: {e}"))?;

    let mut tok_to_id = HashMap::with_capacity(122000);
    let mut id_to_tok = HashMap::with_capacity(122000);
    if let Some(vobj) = val["model"]["vocab"].as_object() {
        for (k, v) in vobj {
            if let Some(id) = v.as_i64() {
                tok_to_id.insert(k.clone(), id);
                id_to_tok.insert(id, k.clone());
            }
        }
    }
    let mut merge_ranks = HashMap::with_capacity(120000);
    if let Some(merges) = val["model"]["merges"].as_array() {
        for (rank, entry) in merges.iter().enumerate() {
            if let Some(s) = entry.as_str() {
                if let Some((a, b)) = s.split_once(' ') {
                    merge_ranks.insert((a.to_string(), b.to_string()), rank);
                }
            } else if let Some(arr) = entry.as_array() {
                if let (Some(a), Some(b)) = (
                    arr.first().and_then(|x| x.as_str()),
                    arr.get(1).and_then(|x| x.as_str()),
                ) {
                    merge_ranks.insert((a.to_string(), b.to_string()), rank);
                }
            }
        }
    }

    if let Some(added) = val["added_tokens"].as_array() {
        for item in added {
            if let (Some(id), Some(content)) = (
                item.get("id").and_then(|x| x.as_i64()),
                item.get("content").and_then(|x| x.as_str()),
            ) {
                if !content.is_empty() {
                    tok_to_id.insert(content.to_string(), id);
                    id_to_tok.insert(id, content.to_string());
                }
            }
        }
    }

    let (byte_encoder, byte_decoder) = gpt2_byte_maps();
    let bos_id = *tok_to_id
        .get("<\u{ff5c}hy_begin\u{2581}of\u{2581}sentence\u{ff5c}>")
        .unwrap_or(&120000);
    let user_id = *tok_to_id.get("<\u{ff5c}hy_User\u{ff5c}>").unwrap_or(&120006);
    let assistant_id = *tok_to_id
        .get("<\u{ff5c}hy_Assistant\u{ff5c}>")
        .unwrap_or(&120007);

    let mut eos_ids = Vec::new();
    for &key in &[
        "<\u{ff5c}hy_place\u{2581}holder\u{2581}no\u{2581}2\u{ff5c}>",
        "<\u{ff5c}hy_end\u{2581}of\u{2581}sentence\u{ff5c}>",
        "<\u{ff5c}hy_EOT\u{ff5c}>",
        "</s>",
        "<|endoftext|>",
    ] {
        if let Some(&id) = tok_to_id.get(key) {
            if !eos_ids.contains(&id) {
                eos_ids.push(id);
            }
        }
    }
    if eos_ids.is_empty() {
        eos_ids.push(120020);
        eos_ids.push(120001);
    }

    let model_path = dir.join("model_q4.onnx");
    let session = build_session(model_path.to_str().unwrap_or_default())?;
    let past_names: Vec<String> = session
        .inputs
        .iter()
        .map(|i| i.name.clone())
        .filter(|n| n.starts_with("past_key_values."))
        .collect();
    let has_position_ids = session.inputs.iter().any(|i| i.name == "position_ids");

    Ok(HyMtState {
        dir: model_dir.to_string(),
        session,
        past_names,
        has_position_ids,
        tok_to_id,
        id_to_tok,
        merge_ranks,
        byte_encoder,
        byte_decoder,
        bos_id,
        user_id,
        assistant_id,
        eos_ids,
    })
}

fn hymt_encode_text(state: &HyMtState, text: &str) -> Vec<i64> {
    if text.is_empty() {
        return Vec::new();
    }
    // Byte-level BPE pre-tokenization preserving spaces/newlines
    let mut chunks: Vec<String> = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch == ' ' && !cur.is_empty() {
            chunks.push(std::mem::take(&mut cur));
            cur.push(ch);
        } else if ch == '\n' {
            if !cur.is_empty() {
                chunks.push(std::mem::take(&mut cur));
            }
            chunks.push("\n".to_string());
        } else {
            cur.push(ch);
        }
    }
    if !cur.is_empty() {
        chunks.push(cur);
    }

    let mut ids = Vec::with_capacity(text.len());
    for chunk in chunks {
        let mapped: String = chunk
            .as_bytes()
            .iter()
            .map(|&b| state.byte_encoder[b as usize])
            .collect();
        for piece in bpe_encode_word(&mapped, &state.tok_to_id, &state.merge_ranks) {
            if let Some(&id) = state.tok_to_id.get(&piece) {
                ids.push(id);
            }
        }
    }
    ids
}

fn hymt_decode_tokens(state: &HyMtState, ids: &[i64]) -> String {
    let mut bytes = Vec::with_capacity(ids.len() * 2);
    for &id in ids {
        if state.eos_ids.contains(&id)
            || id == state.bos_id
            || id == state.user_id
            || id == state.assistant_id
        {
            continue;
        }
        if let Some(tok) = state.id_to_tok.get(&id) {
            if tok.starts_with("<\u{ff5c}") && tok.ends_with("\u{ff5c}>") {
                continue;
            }
            for ch in tok.chars() {
                if let Some(&b) = state.byte_decoder.get(&ch) {
                    bytes.push(b);
                }
            }
        }
    }
    String::from_utf8_lossy(&bytes).trim().to_string()
}

fn hymt_generate(
    state: &mut HyMtState,
    prompt: &str,
    max_new_tokens: usize,
) -> Result<String, String> {
    let mut prompt_ids = Vec::with_capacity(prompt.len() + 4);
    prompt_ids.push(state.bos_id);
    prompt_ids.push(state.user_id);
    prompt_ids.extend(hymt_encode_text(state, prompt));
    prompt_ids.push(state.assistant_id);
    let prompt_len = prompt_ids.len();

    let alloc = ort::memory::Allocator::default();
    let empty_kv = Tensor::<f32>::new(&alloc, [1usize, 4, 0, 128])
        .map_err(|e| format!("HY-MT empty_kv 실패: {e}"))?
        .into_dyn();

    let primary_eos = *state.eos_ids.first().unwrap_or(&120020);
    let mut past_cache: HashMap<String, DynValue> = HashMap::new();
    let mut generated = prompt_ids.clone();

    for step in 0..max_new_tokens {
        let is_first = step == 0;
        let step_ids: Vec<i64> = if is_first {
            prompt_ids.clone()
        } else {
            vec![*generated.last().unwrap_or(&primary_eos)]
        };
        let total_len = prompt_len + step;
        let attn_mask = vec![1i64; total_len];
        let pos_ids: Vec<i64> = if is_first {
            (0..prompt_len as i64).collect()
        } else {
            vec![(total_len - 1) as i64]
        };

        let mut feeds: Vec<(String, SessionInputValue<'_>)> =
            Vec::with_capacity(state.past_names.len() + 3);
        let ids_ref = TensorRef::from_array_view(([1usize, step_ids.len()], step_ids.as_slice()))
            .map_err(|e| format!("HY-MT input_ids 실패: {e}"))?;
        let mask_ref = TensorRef::from_array_view(([1usize, total_len], attn_mask.as_slice()))
            .map_err(|e| format!("HY-MT attention_mask 실패: {e}"))?;
        feeds.push(("input_ids".to_string(), SessionInputValue::from(ids_ref)));
        feeds.push((
            "attention_mask".to_string(),
            SessionInputValue::from(mask_ref),
        ));
        if state.has_position_ids {
            let pos_ref =
                TensorRef::from_array_view(([1usize, pos_ids.len()], pos_ids.as_slice()))
                    .map_err(|e| format!("HY-MT position_ids 실패: {e}"))?;
            feeds.push((
                "position_ids".to_string(),
                SessionInputValue::from(pos_ref),
            ));
        }
        for name in &state.past_names {
            let val_ref = if is_first {
                &empty_kv
            } else {
                past_cache.get(name).unwrap_or(&empty_kv)
            };
            feeds.push((name.clone(), SessionInputValue::from(val_ref)));
        }

        let mut out = state
            .session
            .run(feeds)
            .map_err(|e| format!("HY-MT step({step}) 실행 실패: {e}"))?;

        let best_id = {
            let (shape, logits) = out["logits"]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("HY-MT logits 추출 실패: {e}"))?;
            let vocab_size = *shape.last().unwrap_or(&0) as usize;
            select_next_token(logits, vocab_size, &generated, primary_eos, prompt_len, 1.05)
        };
        generated.push(best_id);
        if state.eos_ids.contains(&best_id) {
            break;
        }

        let mut next_cache = HashMap::with_capacity(state.past_names.len());
        for name in &state.past_names {
            let present_key = name.replacen("past_key_values.", "present.", 1);
            if let Some(val) = out.remove(&present_key) {
                next_cache.insert(name.clone(), val);
            }
        }
        drop(out);
        past_cache = next_cache;
    }

    Ok(hymt_decode_tokens(state, &generated[prompt_len..]))
}

/// HY-MT1.5-1.8B Q4로 페이지 대사 전체를 문맥 유지 번호 배치 번역 (실패 시 단문 폴백)
pub fn run_hymt_batch(
    model_dir: String,
    texts: Vec<String>,
    max_new_tokens: u32,
) -> Result<Vec<String>, String> {
    if texts.is_empty() {
        return Ok(Vec::new());
    }
    let mut guard = hymt_mutex()
        .lock()
        .map_err(|_| "HY-MT 상태 락 오류".to_string())?;
    let need_load = match guard.as_ref() {
        Some(s) => s.dir != model_dir,
        None => true,
    };
    if need_load {
        *guard = Some(load_hymt_state(&model_dir)?);
    }
    let state = guard.as_mut().unwrap();

    if texts.len() > 1 {
        let mut numbered = String::new();
        for (i, t) in texts.iter().enumerate() {
            numbered.push_str(&format!("[{}] {}\n", i + 1, t.trim()));
        }
        let prompt = format!(
            "Translate the following manga dialogue lines into natural Korean, keeping the exact [1], [2], ... numbering and without additional explanation.\n\n{}",
            numbered.trim()
        );
        let budget = (max_new_tokens as usize).max(texts.len() * 24).min(384);
        if let Ok(raw) = hymt_generate(state, &prompt, budget) {
            let mut parsed = vec![String::new(); texts.len()];
            let mut filled = 0usize;
            for line in raw.lines() {
                let s = line.trim();
                if let Some(rest) = s.strip_prefix('[') {
                    if let Some((num_s, body)) = rest.split_once(']') {
                        if let Ok(idx) = num_s.trim().parse::<usize>() {
                            if idx >= 1 && idx <= texts.len() {
                                let clean = body.trim().to_string();
                                if !clean.is_empty() && parsed[idx - 1].is_empty() {
                                    parsed[idx - 1] = clean;
                                    filled += 1;
                                }
                            }
                        }
                    }
                }
            }
            if filled == texts.len() {
                return Ok(parsed);
            }
        }
    }

    // 단문 또는 배치 파싱 누락 시 개별 번역
    let mut out = Vec::with_capacity(texts.len());
    for t in &texts {
        let prompt = format!(
            "Translate the following segment into natural Korean, without additional explanation.\n\n{}",
            t.trim()
        );
        out.push(hymt_generate(state, &prompt, (max_new_tokens as usize).min(64))?);
    }
    Ok(out)
}

// ============================================================================
// 3-B) Qwen3-0.6B 어휘 축소(32,768) JA->KO Q4 (Byte-level BPE + GQA KV-Cache)
// ============================================================================

struct QwenJaKoState {
    dir: String,
    session: Session,
    past_names: Vec<String>,
    has_position_ids: bool,
    kv_heads: usize,
    head_dim: usize,
    tok_to_id: HashMap<String, i64>,
    id_to_tok: HashMap<i64, String>,
    merge_ranks: HashMap<(String, String), usize>,
    byte_encoder: [char; 256],
    byte_decoder: HashMap<char, u8>,
    special_ids: HashSet<i64>,
    im_start_id: i64,
    im_end_id: i64,
    eot_id: i64,
    think_id: i64,
    end_think_id: i64,
}

static QWEN_JAKO_STATE: OnceLock<Mutex<Option<QwenJaKoState>>> = OnceLock::new();
static QWEN_ENKO_STATE: OnceLock<Mutex<Option<QwenJaKoState>>> = OnceLock::new();

fn qwen_jako_mutex() -> &'static Mutex<Option<QwenJaKoState>> {
    QWEN_JAKO_STATE.get_or_init(|| Mutex::new(None))
}

fn qwen_enko_mutex() -> &'static Mutex<Option<QwenJaKoState>> {
    QWEN_ENKO_STATE.get_or_init(|| Mutex::new(None))
}

fn qwen3_pretokenize(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let mut chunks = Vec::new();
    let mut i = 0usize;

    let is_sym = |c: char| !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric();

    while i < n {
        // 1) Contractions: (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if chars[i] == '\'' && i + 1 < n {
            let c1 = chars[i + 1].to_ascii_lowercase();
            let c2 = if i + 2 < n {
                chars[i + 2].to_ascii_lowercase()
            } else {
                '\0'
            };
            if (c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l') {
                chunks.push(chars[i..i + 3].iter().collect());
                i += 3;
                continue;
            }
            if matches!(c1, 's' | 't' | 'm' | 'd') {
                chunks.push(chars[i..i + 2].iter().collect());
                i += 2;
                continue;
            }
        }

        // 2) [^\r\n\p{L}\p{N}]?\p{L}+
        if chars[i].is_alphabetic() {
            let mut j = i + 1;
            while j < n && chars[j].is_alphabetic() {
                j += 1;
            }
            chunks.push(chars[i..j].iter().collect());
            i = j;
            continue;
        }
        if chars[i] != '\r'
            && chars[i] != '\n'
            && !chars[i].is_numeric()
            && i + 1 < n
            && chars[i + 1].is_alphabetic()
        {
            let mut j = i + 2;
            while j < n && chars[j].is_alphabetic() {
                j += 1;
            }
            chunks.push(chars[i..j].iter().collect());
            i = j;
            continue;
        }

        // 3) \p{N}
        if chars[i].is_numeric() {
            chunks.push(chars[i].to_string());
            i += 1;
            continue;
        }

        // 4)  ?[^\s\p{L}\p{N}]+[\r\n]*
        if is_sym(chars[i]) || (chars[i] == ' ' && i + 1 < n && is_sym(chars[i + 1])) {
            let mut j = if chars[i] == ' ' { i + 1 } else { i };
            while j < n && is_sym(chars[j]) {
                j += 1;
            }
            while j < n && (chars[j] == '\r' || chars[j] == '\n') {
                j += 1;
            }
            chunks.push(chars[i..j].iter().collect());
            i = j;
            continue;
        }

        // 5) \s*[\r\n]+ and 6) \s+(?!\S) | \s+
        if chars[i].is_whitespace() {
            let mut j = i;
            let mut last_nl: Option<usize> = None;
            while j < n && chars[j].is_whitespace() {
                if chars[j] == '\r' || chars[j] == '\n' {
                    last_nl = Some(j + 1);
                }
                j += 1;
            }
            if let Some(nl_end) = last_nl {
                chunks.push(chars[i..nl_end].iter().collect());
                i = nl_end;
            } else if j == n || j - i == 1 {
                chunks.push(chars[i..j].iter().collect());
                i = j;
            } else {
                chunks.push(chars[i..j - 1].iter().collect());
                i = j - 1;
            }
            continue;
        }

        chunks.push(chars[i].to_string());
        i += 1;
    }

    chunks
}

fn parse_bpe_vocab_and_merges(
    val: &serde_json::Value,
) -> (
    HashMap<String, i64>,
    HashMap<i64, String>,
    HashMap<(String, String), usize>,
    HashSet<i64>,
) {
    let mut tok_to_id = HashMap::with_capacity(40000);
    let mut id_to_tok = HashMap::with_capacity(40000);
    if let Some(vobj) = val["model"]["vocab"].as_object() {
        for (k, v) in vobj {
            if let Some(id) = v.as_i64() {
                tok_to_id.insert(k.clone(), id);
                id_to_tok.insert(id, k.clone());
            }
        }
    }
    let mut merge_ranks = HashMap::with_capacity(40000);
    if let Some(merges) = val["model"]["merges"].as_array() {
        for (rank, entry) in merges.iter().enumerate() {
            if let Some(s) = entry.as_str() {
                if let Some((a, b)) = s.split_once(' ') {
                    merge_ranks.insert((a.to_string(), b.to_string()), rank);
                }
            } else if let Some(arr) = entry.as_array() {
                if let (Some(a), Some(b)) = (
                    arr.first().and_then(|x| x.as_str()),
                    arr.get(1).and_then(|x| x.as_str()),
                ) {
                    merge_ranks.insert((a.to_string(), b.to_string()), rank);
                }
            }
        }
    }
    let mut special_ids = HashSet::new();
    if let Some(added) = val["added_tokens"].as_array() {
        for item in added {
            if let (Some(id), Some(content)) = (
                item.get("id").and_then(|x| x.as_i64()),
                item.get("content").and_then(|x| x.as_str()),
            ) {
                if !content.is_empty() {
                    tok_to_id.insert(content.to_string(), id);
                    id_to_tok.insert(id, content.to_string());
                    special_ids.insert(id);
                }
            }
        }
    }
    (tok_to_id, id_to_tok, merge_ranks, special_ids)
}

fn load_qwen_jako_state(model_dir: &str) -> Result<QwenJaKoState, String> {
    let dir = Path::new(model_dir);
    let tok_str = std::fs::read_to_string(dir.join("tokenizer.json"))
        .map_err(|e| format!("Qwen3 tokenizer.json 읽기 실패: {e}"))?;
    let val: serde_json::Value =
        serde_json::from_str(&tok_str).map_err(|e| format!("Qwen3 tokenizer 파싱 실패: {e}"))?;

    let (tok_to_id, id_to_tok, merge_ranks, special_ids) = parse_bpe_vocab_and_merges(&val);
    let (byte_encoder, byte_decoder) = gpt2_byte_maps();

    let im_start_id = *tok_to_id
        .get("<|im_start|>")
        .ok_or_else(|| "Qwen3 <|im_start|> 토큰 누락".to_string())?;
    let im_end_id = *tok_to_id
        .get("<|im_end|>")
        .ok_or_else(|| "Qwen3 <|im_end|> 토큰 누락".to_string())?;
    let eot_id = *tok_to_id.get("<|endoftext|>").unwrap_or(&im_end_id);
    let think_id = *tok_to_id
        .get("<think>")
        .ok_or_else(|| "Qwen3 <think> 토큰 누락".to_string())?;
    let end_think_id = *tok_to_id
        .get("</think>")
        .ok_or_else(|| "Qwen3 </think> 토큰 누락".to_string())?;

    let model_path = dir.join("model_q4.onnx");
    let session = build_session(model_path.to_str().unwrap_or_default())?;
    let past_names: Vec<String> = session
        .inputs
        .iter()
        .map(|i| i.name.clone())
        .filter(|n| n.starts_with("past_key_values."))
        .collect();
    let has_position_ids = session.inputs.iter().any(|i| i.name == "position_ids");

    let (kv_heads, head_dim) = session
        .inputs
        .iter()
        .find(|i| i.name.starts_with("past_key_values."))
        .and_then(|i| match &i.input_type {
            ort::value::ValueType::Tensor { shape, .. } if shape.len() >= 4 => {
                let h = usize::try_from(shape[1]).ok().filter(|&v| v > 0).unwrap_or(8);
                let d = usize::try_from(shape[3]).ok().filter(|&v| v > 0).unwrap_or(128);
                Some((h, d))
            }
            _ => None,
        })
        .unwrap_or((8, 128));

    Ok(QwenJaKoState {
        dir: model_dir.to_string(),
        session,
        past_names,
        has_position_ids,
        kv_heads,
        head_dim,
        tok_to_id,
        id_to_tok,
        merge_ranks,
        byte_encoder,
        byte_decoder,
        special_ids,
        im_start_id,
        im_end_id,
        eot_id,
        think_id,
        end_think_id,
    })
}

fn qwen_encode_text(
    text: &str,
    tok_to_id: &HashMap<String, i64>,
    merge_ranks: &HashMap<(String, String), usize>,
    byte_encoder: &[char; 256],
) -> Vec<i64> {
    if text.is_empty() {
        return Vec::new();
    }
    let chunks = qwen3_pretokenize(text);
    let mut ids = Vec::with_capacity(text.len());
    for chunk in chunks {
        let mapped: String = chunk
            .as_bytes()
            .iter()
            .map(|&b| byte_encoder[b as usize])
            .collect();
        for piece in bpe_encode_word(&mapped, tok_to_id, merge_ranks) {
            if let Some(&id) = tok_to_id.get(&piece) {
                ids.push(id);
            }
        }
    }
    ids
}

fn qwen_decode_tokens(state: &QwenJaKoState, ids: &[i64]) -> String {
    let mut bytes = Vec::with_capacity(ids.len() * 2);
    for &id in ids {
        if state.special_ids.contains(&id) {
            continue;
        }
        if let Some(tok) = state.id_to_tok.get(&id) {
            for ch in tok.chars() {
                if let Some(&b) = state.byte_decoder.get(&ch) {
                    bytes.push(b);
                }
            }
        }
    }
    String::from_utf8_lossy(&bytes).trim().to_string()
}

fn qwen_jako_generate(
    state: &mut QwenJaKoState,
    user_text: &str,
    max_new_tokens: usize,
) -> Result<String, String> {
    let mut prompt_ids = Vec::with_capacity(user_text.len() + 16);
    prompt_ids.push(state.im_start_id);
    prompt_ids.extend(qwen_encode_text(
        "user\n",
        &state.tok_to_id,
        &state.merge_ranks,
        &state.byte_encoder,
    ));
    prompt_ids.extend(qwen_encode_text(
        user_text,
        &state.tok_to_id,
        &state.merge_ranks,
        &state.byte_encoder,
    ));
    prompt_ids.push(state.im_end_id);
    prompt_ids.extend(qwen_encode_text(
        "\n",
        &state.tok_to_id,
        &state.merge_ranks,
        &state.byte_encoder,
    ));
    prompt_ids.push(state.im_start_id);
    prompt_ids.extend(qwen_encode_text(
        "assistant\n",
        &state.tok_to_id,
        &state.merge_ranks,
        &state.byte_encoder,
    ));
    prompt_ids.push(state.think_id);
    let two_nl = qwen_encode_text(
        "\n\n",
        &state.tok_to_id,
        &state.merge_ranks,
        &state.byte_encoder,
    );
    prompt_ids.extend(&two_nl);
    prompt_ids.push(state.end_think_id);
    prompt_ids.extend(&two_nl);
    let prompt_len = prompt_ids.len();

    let alloc = ort::memory::Allocator::default();
    let empty_kv = Tensor::<f32>::new(&alloc, [1usize, state.kv_heads, 0, state.head_dim])
        .map_err(|e| format!("Qwen3 empty_kv 실패: {e}"))?
        .into_dyn();

    let mut past_cache: HashMap<String, DynValue> = HashMap::new();
    let mut generated = prompt_ids.clone();

    for step in 0..max_new_tokens {
        let is_first = step == 0;
        let step_ids: Vec<i64> = if is_first {
            prompt_ids.clone()
        } else {
            vec![*generated.last().unwrap_or(&state.im_end_id)]
        };
        let total_len = prompt_len + step;
        let attn_mask = vec![1i64; total_len];
        let pos_ids: Vec<i64> = if is_first {
            (0..prompt_len as i64).collect()
        } else {
            vec![(total_len - 1) as i64]
        };

        let mut feeds: Vec<(String, SessionInputValue<'_>)> =
            Vec::with_capacity(state.past_names.len() + 3);
        let ids_ref = TensorRef::from_array_view(([1usize, step_ids.len()], step_ids.as_slice()))
            .map_err(|e| format!("Qwen3 input_ids 실패: {e}"))?;
        let mask_ref = TensorRef::from_array_view(([1usize, total_len], attn_mask.as_slice()))
            .map_err(|e| format!("Qwen3 attention_mask 실패: {e}"))?;
        feeds.push(("input_ids".to_string(), SessionInputValue::from(ids_ref)));
        feeds.push((
            "attention_mask".to_string(),
            SessionInputValue::from(mask_ref),
        ));
        if state.has_position_ids {
            let pos_ref =
                TensorRef::from_array_view(([1usize, pos_ids.len()], pos_ids.as_slice()))
                    .map_err(|e| format!("Qwen3 position_ids 실패: {e}"))?;
            feeds.push((
                "position_ids".to_string(),
                SessionInputValue::from(pos_ref),
            ));
        }
        for name in &state.past_names {
            let val_ref = if is_first {
                &empty_kv
            } else {
                past_cache.get(name).unwrap_or(&empty_kv)
            };
            feeds.push((name.clone(), SessionInputValue::from(val_ref)));
        }

        let mut out = state
            .session
            .run(feeds)
            .map_err(|e| format!("Qwen3 step({step}) 실행 실패: {e}"))?;

        let best_id = {
            let (shape, logits) = out["logits"]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("Qwen3 logits 추출 실패: {e}"))?;
            let vocab_size = *shape.last().unwrap_or(&0) as usize;
            select_next_token(
                logits,
                vocab_size,
                &generated,
                state.im_end_id,
                prompt_len,
                1.05,
            )
        };
        generated.push(best_id);
        if best_id == state.im_end_id || best_id == state.eot_id {
            break;
        }

        let mut next_cache = HashMap::with_capacity(state.past_names.len());
        for name in &state.past_names {
            let present_key = name.replacen("past_key_values.", "present.", 1);
            if let Some(val) = out.remove(&present_key) {
                next_cache.insert(name.clone(), val);
            }
        }
        drop(out);
        past_cache = next_cache;
    }

    Ok(qwen_decode_tokens(state, &generated[prompt_len..]))
}

fn parse_numbered_batch_lines(raw: &str, count: usize) -> Option<Vec<String>> {
    let mut parsed = vec![String::new(); count];
    let mut filled = 0usize;
    for line in raw.lines() {
        let s = line.trim();
        if let Some(rest) = s.strip_prefix('[') {
            if let Some((num_s, body)) = rest.split_once(']') {
                if let Ok(idx) = num_s.trim().parse::<usize>() {
                    if idx >= 1 && idx <= count {
                        let clean = body.trim().to_string();
                        if !clean.is_empty() && parsed[idx - 1].is_empty() {
                            parsed[idx - 1] = clean;
                            filled += 1;
                        }
                    }
                }
            }
        }
    }
    if filled == count {
        Some(parsed)
    } else {
        None
    }
}

fn run_qwen_block_batch(
    mutex: &'static Mutex<Option<QwenJaKoState>>,
    model_dir: String,
    texts: Vec<String>,
    max_new_tokens: u32,
) -> Result<Vec<String>, String> {
    if texts.is_empty() {
        return Ok(Vec::new());
    }
    let mut guard = mutex
        .lock()
        .map_err(|_| "Qwen3 상태 락 오류".to_string())?;
    let need_load = match guard.as_ref() {
        Some(s) => s.dir != model_dir,
        None => true,
    };
    if need_load {
        *guard = Some(load_qwen_jako_state(&model_dir)?);
    }
    let state = guard.as_mut().unwrap();

    if texts.len() > 1 {
        let mut numbered = String::new();
        for (i, t) in texts.iter().enumerate() {
            numbered.push_str(&format!("[{}] {}\n", i + 1, t.trim()));
        }
        let budget = (max_new_tokens as usize).max(texts.len() * 28).min(384);
        if let Ok(raw) = qwen_jako_generate(state, numbered.trim(), budget) {
            if let Some(parsed) = parse_numbered_batch_lines(&raw, texts.len()) {
                return Ok(parsed);
            }
        }
    }

    let mut out = Vec::with_capacity(texts.len());
    for t in &texts {
        let budget = (max_new_tokens as usize).min(96);
        out.push(qwen_jako_generate(state, t.trim(), budget)?);
    }
    Ok(out)
}

/// Qwen3-0.6B 어휘 축소(32,768) Q4 ONNX로 페이지 대사 전체를 문맥 유지 번호 배치 번역 (실패 시 단문 폴백)
pub fn run_qwen_jako_batch(
    model_dir: String,
    texts: Vec<String>,
    max_new_tokens: u32,
) -> Result<Vec<String>, String> {
    run_qwen_block_batch(qwen_jako_mutex(), model_dir, texts, max_new_tokens)
}

/// Qwen3-0.6B 어휘 축소(32,768) Q4 ONNX로 영어 만화 페이지 대사 전체를 문맥 유지 번호 배치 번역
pub fn run_qwen_enko_batch(
    model_dir: String,
    texts: Vec<String>,
    max_new_tokens: u32,
) -> Result<Vec<String>, String> {
    run_qwen_block_batch(qwen_enko_mutex(), model_dir, texts, max_new_tokens)
}

// ============================================================================
// 4) FumetoTranslate INT8 (fumetodev/fumetotranslate-manga-ja-translator)
//    - ModernBERT-ja-310m 인코더 + 4층 디코더 (448 MB INT8, Page Mode + Beam=4)
// ============================================================================

struct FumetoState {
    dir: String,
    encoder: Session,
    decoder: Session,
    enc_out_names: Vec<String>,
    dec_out_names: Vec<String>,
    cross_names: Vec<String>,
    self_names: Vec<String>,
    enc_vocab: HashMap<String, (i64, f64)>,
    enc_max_chars: usize,
    added_tokens: Vec<(String, i64)>,
    byte_ids: [i64; 256],
    bos_src: i64,
    eos_src: i64,
    sep_id: i64,
    dec_bos: i64,
    dec_eos: i64,
    dec_pad: i64,
    dec_pieces: Vec<String>,
    dec_layers: usize,
    dec_heads: usize,
    dec_dh: usize,
    max_body: usize,
    budget: usize,
    rel_max: i64,
    max_len: usize,
    beam: usize,
}

static FUMETO_STATE: OnceLock<Mutex<Option<FumetoState>>> = OnceLock::new();

fn fumeto_mutex() -> &'static Mutex<Option<FumetoState>> {
    FUMETO_STATE.get_or_init(|| Mutex::new(None))
}

fn load_fumeto_state(model_dir: &str) -> Result<FumetoState, String> {
    let dir = Path::new(model_dir);

    let meta_str = std::fs::read_to_string(dir.join("meta.json"))
        .map_err(|e| format!("Fumeto meta.json 읽기 실패: {e}"))?;
    let meta: serde_json::Value =
        serde_json::from_str(&meta_str).map_err(|e| format!("Fumeto meta 파싱 실패: {e}"))?;
    let cfg = &meta["config"];

    let dec_layers = cfg["dec_layers"].as_u64().unwrap_or(4) as usize;
    let dec_heads = cfg["dec_heads"].as_u64().unwrap_or(12) as usize;
    let dec_dim = cfg["dec_dim"].as_u64().unwrap_or(768) as usize;
    let dec_dh = (dec_dim / dec_heads.max(1)).max(1);
    let sep_id = cfg["sep_id"].as_i64().unwrap_or(4);
    let rel_max = cfg["rel_max"].as_i64().unwrap_or(5);
    let max_src = meta["max_src"].as_u64().unwrap_or(128) as usize;
    let max_body = max_src.saturating_sub(2).max(16);
    let budget = meta["page"]["window_tokens"].as_u64().unwrap_or(256) as usize;
    let max_len = meta["decoding"]["max_len"].as_u64().unwrap_or(128) as usize;
    let beam = meta["decoding"]["beam"].as_u64().unwrap_or(4).max(1) as usize;

    let enc_str = std::fs::read_to_string(dir.join("enc-vocab.json"))
        .map_err(|e| format!("Fumeto enc-vocab.json 읽기 실패: {e}"))?;
    let enc_json: serde_json::Value =
        serde_json::from_str(&enc_str).map_err(|e| format!("Fumeto enc-vocab 파싱 실패: {e}"))?;

    let unk_id = enc_json["unk_id"].as_i64().unwrap_or(0);
    let bos_src = enc_json["bos"].as_i64().unwrap_or(1);
    let eos_src = enc_json["eos"].as_i64().unwrap_or(2);

    let mut enc_vocab = HashMap::with_capacity(110000);
    let mut enc_max_chars = 1usize;
    let mut byte_ids = [unk_id; 256];

    if let Some(arr) = enc_json["vocab"].as_array() {
        for (idx, item) in arr.iter().enumerate() {
            if let Some(piece) = item.get(0).and_then(|v| v.as_str()) {
                let score = item.get(1).and_then(|v| v.as_f64()).unwrap_or(0.0);
                let tid = idx as i64;
                if piece.len() == 6 && piece.starts_with("<0x") && piece.ends_with('>') {
                    if let Ok(b) = u8::from_str_radix(&piece[3..5], 16) {
                        byte_ids[b as usize] = tid;
                    }
                } else if !piece.is_empty() {
                    let clen = piece.chars().count();
                    if clen > enc_max_chars {
                        enc_max_chars = clen;
                    }
                    enc_vocab.insert(piece.to_string(), (tid, score));
                }
            }
        }
    }

    let mut added_tokens = Vec::new();
    if let Some(added) = enc_json["added"].as_object() {
        for (tok, v) in added {
            if let Some(id) = v.as_i64() {
                if !tok.is_empty() {
                    added_tokens.push((tok.clone(), id));
                    let clen = tok.chars().count();
                    if clen > enc_max_chars {
                        enc_max_chars = clen;
                    }
                    enc_vocab.entry(tok.clone()).or_insert((id, -1.0));
                }
            }
        }
    }
    added_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
    let enc_max_chars = enc_max_chars.min(32);

    let dec_str = std::fs::read_to_string(dir.join("dec-vocab.json"))
        .map_err(|e| format!("Fumeto dec-vocab.json 읽기 실패: {e}"))?;
    let dec_json: serde_json::Value =
        serde_json::from_str(&dec_str).map_err(|e| format!("Fumeto dec-vocab 파싱 실패: {e}"))?;

    let dec_pad = dec_json["pad"].as_i64().unwrap_or(0);
    let dec_bos = dec_json["bos"].as_i64().unwrap_or(1);
    let dec_eos = dec_json["eos"].as_i64().unwrap_or(2);
    let dec_pieces: Vec<String> = dec_json["pieces"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .map(|v| v.as_str().unwrap_or("").to_string())
                .collect()
        })
        .unwrap_or_default();

    let enc_path = if dir.join("encoder.int8.onnx").exists() {
        dir.join("encoder.int8.onnx")
    } else {
        dir.join("encoder.onnx")
    };
    let dec_path = if dir.join("decoder.int8.onnx").exists() {
        dir.join("decoder.int8.onnx")
    } else {
        dir.join("decoder.onnx")
    };

    let encoder = build_session(enc_path.to_str().unwrap_or_default())?;
    let decoder = build_session(dec_path.to_str().unwrap_or_default())?;

    let enc_out_names: Vec<String> = encoder.outputs.iter().map(|o| o.name.clone()).collect();
    let dec_out_names: Vec<String> = decoder.outputs.iter().map(|o| o.name.clone()).collect();

    let mut cross_names = Vec::with_capacity(dec_layers * 2);
    let mut self_names = Vec::with_capacity(dec_layers * 2);
    for i in 0..dec_layers {
        cross_names.push(format!("cross_k{i}"));
        cross_names.push(format!("cross_v{i}"));
        self_names.push(format!("self_k{i}"));
        self_names.push(format!("self_v{i}"));
    }

    Ok(FumetoState {
        dir: model_dir.to_string(),
        encoder,
        decoder,
        enc_out_names,
        dec_out_names,
        cross_names,
        self_names,
        enc_vocab,
        enc_max_chars,
        added_tokens,
        byte_ids,
        bos_src,
        eos_src,
        sep_id,
        dec_bos,
        dec_eos,
        dec_pad,
        dec_pieces,
        dec_layers,
        dec_heads,
        dec_dh,
        max_body,
        budget,
        rel_max,
        max_len,
        beam,
    })
}

fn fumeto_unigram_viterbi(
    segment: &str,
    enc_vocab: &HashMap<String, (i64, f64)>,
    max_chars: usize,
    byte_ids: &[i64; 256],
) -> Vec<i64> {
    if segment.is_empty() {
        return Vec::new();
    }
    // Pre-tokenizer: Metaspace (replacement='▁', prepend_scheme='never', split=False)
    let normalized: String = segment
        .chars()
        .map(|c| if c == ' ' { '\u{2581}' } else { c })
        .collect();
    let chars: Vec<char> = normalized.chars().collect();
    let n = chars.len();

    #[derive(Clone, Copy)]
    struct Node {
        score: f64,
        prev: usize,
        id: i64,
        is_fallback: bool,
    }

    let mut dp = vec![
        Node {
            score: f64::NEG_INFINITY,
            prev: 0,
            id: -1,
            is_fallback: false,
        };
        n + 1
    ];
    dp[0].score = 0.0;

    let mut buf = String::with_capacity(64);
    for i in 0..n {
        if dp[i].score == f64::NEG_INFINITY {
            continue;
        }
        let max_end = (i + max_chars).min(n);
        let mut any_match = false;
        buf.clear();
        for j in (i + 1)..=max_end {
            buf.push(chars[j - 1]);
            if let Some(&(tid, sc)) = enc_vocab.get(&buf) {
                let cand = dp[i].score + sc;
                if cand > dp[j].score {
                    dp[j] = Node {
                        score: cand,
                        prev: i,
                        id: tid,
                        is_fallback: false,
                    };
                }
                any_match = true;
            }
        }
        if !any_match {
            let cand = dp[i].score - 100.0;
            if cand > dp[i + 1].score {
                dp[i + 1] = Node {
                    score: cand,
                    prev: i,
                    id: -1,
                    is_fallback: true,
                };
            }
        }
    }

    let mut rev_tokens: Vec<Vec<i64>> = Vec::new();
    let mut cur = n;
    while cur > 0 {
        let node = dp[cur];
        if node.is_fallback {
            let mut bbuf = [0u8; 4];
            let s = chars[node.prev].encode_utf8(&mut bbuf);
            let mut byte_toks = Vec::with_capacity(s.len());
            for &b in s.as_bytes() {
                byte_toks.push(byte_ids[b as usize]);
            }
            rev_tokens.push(byte_toks);
        } else {
            rev_tokens.push(vec![node.id]);
        }
        cur = node.prev;
    }

    let mut out = Vec::with_capacity(n);
    for chunk in rev_tokens.into_iter().rev() {
        out.extend(chunk);
    }
    out
}

fn fumeto_encode_line(state: &FumetoState, text: &str) -> Vec<i64> {
    let mut ids = Vec::new();
    let mut pos = 0usize;
    let bytes = text.as_bytes();
    let mut plain_start = 0usize;

    while pos < bytes.len() {
        let slice = &text[pos..];
        let mut found: Option<(usize, i64)> = None;
        for (tok, tid) in &state.added_tokens {
            if slice.starts_with(tok) {
                found = Some((tok.len(), *tid));
                break;
            }
        }
        if let Some((len, tid)) = found {
            if pos > plain_start {
                ids.extend(fumeto_unigram_viterbi(
                    &text[plain_start..pos],
                    &state.enc_vocab,
                    state.enc_max_chars,
                    &state.byte_ids,
                ));
            }
            ids.push(tid);
            pos += len;
            plain_start = pos;
        } else {
            let ch_len = slice.chars().next().map(|c| c.len_utf8()).unwrap_or(1);
            pos += ch_len;
        }
    }
    if plain_start < text.len() {
        ids.extend(fumeto_unigram_viterbi(
            &text[plain_start..],
            &state.enc_vocab,
            state.enc_max_chars,
            &state.byte_ids,
        ));
    }
    if ids.len() > state.max_body {
        ids.truncate(state.max_body);
    }
    ids
}

fn fumeto_windows(lens: &[usize], budget: usize) -> Vec<(usize, usize, usize, usize)> {
    let n = lens.len();
    if n == 0 {
        return Vec::new();
    }
    let cost: Vec<usize> = lens.iter().map(|&x| x + 1).collect();
    let total_sum: usize = cost.iter().sum();
    if 1 + total_sum <= budget {
        return vec![(0, n, 0, n)];
    }
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < n {
        let mut j = i;
        let mut c = 0usize;
        while j < n && (j == i || c + cost[j] <= budget / 2) {
            c += cost[j];
            j += 1;
        }
        let mut lo = i;
        let mut hi = j;
        let mut tot = c + 1;
        let mut grew = true;
        while grew {
            grew = false;
            if hi < n && tot + cost[hi] <= budget {
                tot += cost[hi];
                hi += 1;
                grew = true;
            }
            if lo > 0 && tot + cost[lo - 1] <= budget {
                tot += cost[lo - 1];
                lo -= 1;
                grew = true;
            }
        }
        out.push((lo, hi, i, j));
        i = j;
    }
    out
}

fn fumeto_decode_tokens(state: &FumetoState, ids: &[i64]) -> String {
    let mut raw_bytes: Vec<u8> = Vec::with_capacity(ids.len() * 4);
    for &id in ids {
        if id == state.dec_pad || id == state.dec_bos || id == state.dec_eos {
            continue;
        }
        if let Some(piece) = state.dec_pieces.get(id as usize) {
            if piece == "<pad>" || piece == "<s>" || piece == "</s>" || piece == "<unk>" {
                continue;
            }
            if piece.len() == 6 && piece.starts_with("<0x") && piece.ends_with('>') {
                if let Ok(b) = u8::from_str_radix(&piece[3..5], 16) {
                    raw_bytes.push(b);
                    continue;
                }
            }
            raw_bytes.extend_from_slice(piece.as_bytes());
        }
    }
    String::from_utf8_lossy(&raw_bytes)
        .replace('\u{2581}', " ")
        .trim()
        .to_string()
}

fn fumeto_beam_decode_window(
    state: &mut FumetoState,
    mem_bias: &DynValue,
    cross_vals: &[DynValue],
    rels: &[Vec<i64>],
) -> Result<Vec<Vec<i64>>, String> {
    let n = rels.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let src_len = rels[0].len();
    let k = state.beam;
    let max_len = state.max_len;
    let alpha = 1.0f64;
    let eos = state.dec_eos;
    let bos = state.dec_bos;
    let h = state.dec_heads;
    let dh = state.dec_dh;

    let mut seqs: Vec<Vec<Vec<i64>>> = vec![vec![Vec::new()]; n];
    let mut scores: Vec<Vec<f64>> = vec![vec![0.0]; n];
    let mut finished: Vec<Vec<(f64, Vec<i64>)>> = vec![Vec::new(); n];
    let mut alive: Vec<usize> = (0..n).collect();

    let alloc = ort::memory::Allocator::default();
    let mut past: Vec<DynValue> = (0..(2 * state.dec_layers))
        .map(|_| {
            Tensor::<f32>::new(&alloc, [n, h, 0, dh])
                .map(|t| t.into_dyn())
                .map_err(|e| format!("Fumeto past init 실패: {e}"))
        })
        .collect::<Result<Vec<_>, _>>()?;

    let mut toks_flat: Vec<i64> = vec![bos; n];
    let mut rel_flat: Vec<i64> = Vec::with_capacity(n * src_len);
    for r in rels {
        rel_flat.extend_from_slice(r);
    }

    for t in 0..max_len {
        let cur_rows = toks_flat.len();
        let pos_arr = [t as i64];

        let mut feeds: Vec<(String, SessionInputValue<'_>)> =
            Vec::with_capacity(4 + state.cross_names.len() + state.self_names.len());

        let tok_ref = TensorRef::from_array_view(([cur_rows, 1usize], toks_flat.as_slice()))
            .map_err(|e| format!("Fumeto token ref 실패: {e}"))?;
        let pos_ref = TensorRef::from_array_view(([1usize], pos_arr.as_slice()))
            .map_err(|e| format!("Fumeto pos ref 실패: {e}"))?;
        let rel_ref = TensorRef::from_array_view(([cur_rows, src_len], rel_flat.as_slice()))
            .map_err(|e| format!("Fumeto rel ref 실패: {e}"))?;

        feeds.push(("token".to_string(), SessionInputValue::from(tok_ref)));
        feeds.push(("pos".to_string(), SessionInputValue::from(pos_ref)));
        feeds.push(("mem_bias".to_string(), SessionInputValue::from(mem_bias)));
        feeds.push(("rel".to_string(), SessionInputValue::from(rel_ref)));

        for (cname, cval) in state.cross_names.iter().zip(cross_vals.iter()) {
            feeds.push((cname.clone(), SessionInputValue::from(cval)));
        }
        for (sname, sval) in state.self_names.iter().zip(past.iter()) {
            feeds.push((sname.clone(), SessionInputValue::from(sval)));
        }

        let mut dec_out = state
            .decoder
            .run(feeds)
            .map_err(|e| format!("Fumeto decoder({t}) 실패: {e}"))?;

        let (vocab_size, log_probs_all) = {
            let logits_name = &state.dec_out_names[0];
            let (shape, raw_logits) = dec_out[logits_name.as_str()]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("Fumeto logits 추출 실패: {e}"))?;
            let v = *shape.last().unwrap_or(&0) as usize;
            if v == 0 || raw_logits.len() < cur_rows * v {
                return Err("Fumeto logits 크기 오류".to_string());
            }
            let mut lp = Vec::with_capacity(cur_rows * v);
            for row in 0..cur_rows {
                let row_slice = &raw_logits[row * v..(row + 1) * v];
                let mut max_val = f64::NEG_INFINITY;
                for &x in row_slice {
                    let xf = x as f64;
                    if xf > max_val {
                        max_val = xf;
                    }
                }
                let mut sum_exp = 0.0f64;
                for &x in row_slice {
                    sum_exp += ((x as f64) - max_val).exp();
                }
                let log_z = max_val + sum_exp.ln();
                for &x in row_slice {
                    lp.push((x as f64) - log_z);
                }
            }
            (v, lp)
        };

        let mut gather: Vec<usize> = Vec::new();
        let mut new_alive: Vec<usize> = Vec::new();
        let mut next_toks: Vec<i64> = Vec::new();
        let mut next_rel: Vec<i64> = Vec::new();

        let mut off = 0usize;
        for &li in &alive {
            let nb = seqs[li].len();
            let mut cands: Vec<(f64, usize, i64)> = Vec::with_capacity(nb * vocab_size);
            for b in 0..nb {
                let base_sc = scores[li][b];
                let row_lp = &log_probs_all[(off + b) * vocab_size..(off + b + 1) * vocab_size];
                for (tk, &lp) in row_lp.iter().enumerate() {
                    cands.push((base_sc + lp, b, tk as i64));
                }
            }
            let top_n = (2 * k).min(cands.len());
            if top_n > 0 && top_n < cands.len() {
                cands.select_nth_unstable_by(top_n - 1, |a, b| {
                    b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal)
                });
                cands.truncate(top_n);
            }
            cands.sort_unstable_by(|a, b| {
                b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal)
            });

            let mut ns: Vec<Vec<i64>> = Vec::with_capacity(k);
            let mut nsc: Vec<f64> = Vec::with_capacity(k);
            let mut src_idx: Vec<usize> = Vec::with_capacity(k);

            for (sc, b, tk) in cands {
                if tk == eos {
                    let denom = ((seqs[li][b].len() + 1).max(1) as f64).powf(alpha);
                    finished[li].push((sc / denom, seqs[li][b].clone()));
                } else {
                    let mut seq = seqs[li][b].clone();
                    seq.push(tk);
                    ns.push(seq);
                    nsc.push(sc);
                    src_idx.push(off + b);
                }
                if ns.len() == k {
                    break;
                }
            }

            let best_fin = finished[li]
                .iter()
                .map(|f| f.0)
                .fold(f64::NEG_INFINITY, f64::max);
            let best_act = nsc.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let cur_denom = ((t + 1).max(1) as f64).powf(alpha);
            let done = finished[li].len() >= k && best_fin >= (best_act / cur_denom);

            seqs[li] = ns;
            scores[li] = nsc;

            if !done && !seqs[li].is_empty() {
                new_alive.push(li);
                gather.extend_from_slice(&src_idx);
                for s in &seqs[li] {
                    next_toks.push(*s.last().unwrap_or(&eos));
                    next_rel.extend_from_slice(&rels[li]);
                }
            }
            off += nb;
        }

        alive = new_alive;
        if alive.is_empty() {
            break;
        }

        let mut next_past = Vec::with_capacity(state.dec_out_names.len().saturating_sub(1));
        for out_name in state.dec_out_names.iter().skip(1) {
            let val = dec_out
                .remove(out_name.as_str())
                .ok_or_else(|| format!("Fumeto self-kv 누락: {out_name}"))?;
            let (shape, data) = val
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("Fumeto kv 추출 실패: {e}"))?;
            let b_total = shape[0].max(1) as usize;
            let row_stride = data.len() / b_total;
            let mut gathered = Vec::with_capacity(gather.len() * row_stride);
            for &gidx in &gather {
                let start = gidx * row_stride;
                gathered.extend_from_slice(&data[start..start + row_stride]);
            }
            let new_shape = [
                gather.len(),
                shape[1] as usize,
                shape[2] as usize,
                shape[3] as usize,
            ];
            let tensor = Tensor::<f32>::from_array((new_shape, gathered))
                .map_err(|e| format!("Fumeto kv 재구성 실패: {e}"))?;
            next_past.push(tensor.into_dyn());
        }
        drop(dec_out);

        past = next_past;
        toks_flat = next_toks;
        rel_flat = next_rel;
    }

    let mut results = Vec::with_capacity(n);
    for li in 0..n {
        if let Some(best) = finished[li]
            .iter()
            .max_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal))
        {
            results.push(best.1.clone());
        } else if !seqs[li].is_empty() {
            let best_idx = scores[li]
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(i, _)| i)
                .unwrap_or(0);
            results.push(seqs[li][best_idx].clone());
        } else {
            results.push(Vec::new());
        }
    }
    Ok(results)
}

/// FumetoTranslate INT8 (Page Mode + Beam=4) 100% Rust 네이티브 일괄 번역 (JA -> EN)
pub fn run_fumeto_ja_en_page(
    model_dir: String,
    texts: Vec<String>,
) -> Result<Vec<String>, String> {
    if texts.is_empty() {
        return Ok(Vec::new());
    }
    let mut guard = fumeto_mutex()
        .lock()
        .map_err(|_| "Fumeto 상태 락 오류".to_string())?;
    let need_load = match guard.as_ref() {
        Some(s) => s.dir != model_dir,
        None => true,
    };
    if need_load {
        *guard = Some(load_fumeto_state(&model_dir)?);
    }
    let state = guard.as_mut().unwrap();

    let mut out = vec![String::new(); texts.len()];
    let mut keep = Vec::new();
    let mut body = Vec::new();
    for (idx, t) in texts.iter().enumerate() {
        if !t.trim().is_empty() {
            keep.push(idx);
            body.push(fumeto_encode_line(state, t));
        }
    }
    if keep.is_empty() {
        return Ok(out);
    }

    let lens: Vec<usize> = body.iter().map(|b| b.len()).collect();
    let wins = fumeto_windows(&lens, state.budget);

    for (lo, hi, tlo, thi) in wins {
        let mut src = vec![state.bos_src];
        let mut seg = vec![0i64];
        for j in lo..hi {
            src.extend_from_slice(&body[j]);
            let sep = if j < hi - 1 {
                state.sep_id
            } else {
                state.eos_src
            };
            src.push(sep);
            for _ in 0..=body[j].len() {
                seg.push((j - lo) as i64);
            }
        }
        if let Some(last) = seg.last_mut() {
            *last = (hi - 1 - lo) as i64;
        }

        let seq_len = src.len();
        let attn_mask = vec![1i64; seq_len];
        let (mem_bias, cross_vals) = {
            let ids_ref = TensorRef::from_array_view(([1usize, seq_len], src.as_slice()))
                .map_err(|e| format!("Fumeto enc ids 실패: {e}"))?;
            let mask_ref = TensorRef::from_array_view(([1usize, seq_len], attn_mask.as_slice()))
                .map_err(|e| format!("Fumeto enc mask 실패: {e}"))?;
            let mut eo = state
                .encoder
                .run(ort::inputs![
                    "input_ids" => ids_ref,
                    "attention_mask" => mask_ref
                ])
                .map_err(|e| format!("Fumeto encoder 실패: {e}"))?;

            let bias_name = &state.enc_out_names[0];
            let bias = eo
                .remove(bias_name.as_str())
                .ok_or_else(|| "Fumeto mem_bias 누락".to_string())?;
            let mut crosses = Vec::with_capacity(state.enc_out_names.len().saturating_sub(1));
            for cname in state.enc_out_names.iter().skip(1) {
                crosses.push(
                    eo.remove(cname.as_str())
                        .ok_or_else(|| format!("Fumeto cross 누락: {cname}"))?,
                );
            }
            (bias, crosses)
        };

        let r_max = state.rel_max;
        let mut rels = Vec::with_capacity(thi - tlo);
        for t in tlo..thi {
            let target_rel = (t - lo) as i64;
            let row: Vec<i64> = seg
                .iter()
                .map(|&s| (s - target_rel).clamp(-r_max, r_max) + r_max)
                .collect();
            rels.push(row);
        }

        let hyps = fumeto_beam_decode_window(state, &mem_bias, &cross_vals, &rels)?;
        for (t, hyp) in (tlo..thi).zip(hyps.into_iter()) {
            out[keep[t]] = fumeto_decode_tokens(state, &hyp);
        }
    }

    Ok(out)
}

struct PpOcrV5State {
    model_path: String,
    dict_path: String,
    session: Session,
    input_name: String,
    output_name: String,
    dict: Vec<String>,
}

static PPOCR_STATE: OnceLock<Mutex<Option<PpOcrV5State>>> = OnceLock::new();

fn ppocr_mutex() -> &'static Mutex<Option<PpOcrV5State>> {
    PPOCR_STATE.get_or_init(|| Mutex::new(None))
}

/// 5) PP-OCRv5 (EN/ZH) 네이티브 Rust 배치 추론 (줄별 MethodChannel 왕복 0)
pub fn run_ppocr_v5_batch(
    model_path: String,
    dict_path: String,
    lines: Vec<CleanedLineCrop>,
    target_h: u32,
    min_confidence: f64,
) -> Result<Vec<Option<String>>, String> {
    if lines.is_empty() {
        return Ok(Vec::new());
    }
    let eff_h = if target_h == 0 { 48 } else { target_h };
    let mut guard = ppocr_mutex()
        .lock()
        .map_err(|_| "PP-OCRv5 뮤텍스 잠금 실패".to_string())?;
    let need_load = match guard.as_ref() {
        Some(s) => s.model_path != model_path || s.dict_path != dict_path,
        None => true,
    };
    if need_load {
        *guard = None;
        let dict_raw = std::fs::read_to_string(&dict_path)
            .map_err(|e| format!("PP-OCRv5 사전 읽기 실패 ({dict_path}): {e}"))?;
        let dict: Vec<String> = dict_raw
            .lines()
            .map(|l| l.trim_end_matches('\r').to_string())
            .collect();
        let session = build_session(&model_path)?;
        let input_name = session
            .inputs
            .first()
            .map(|i| i.name.clone())
            .unwrap_or_else(|| "x".to_string());
        let output_name = session
            .outputs
            .first()
            .map(|o| o.name.clone())
            .unwrap_or_else(|| "fetch_name_0".to_string());
        *guard = Some(PpOcrV5State {
            model_path,
            dict_path,
            session,
            input_name,
            output_name,
            dict,
        });
    }
    let state = guard
        .as_mut()
        .ok_or_else(|| "PP-OCRv5 세션 초기화 실패".to_string())?;

    let mut results = Vec::with_capacity(lines.len());
    for line in lines {
        let Some(prep) =
            prepare_ppocr_line_tensor_sync(line.luma_bytes, line.width, line.height, eff_h)
        else {
            results.push(None);
            continue;
        };
        let x_ref = TensorRef::from_array_view((
            [1usize, 3usize, prep.target_h as usize, prep.target_w as usize],
            prep.data.as_slice(),
        ))
        .map_err(|e| format!("PP-OCRv5 입력 텐서 실패: {e}"))?;

        let out = state
            .session
            .run(ort::inputs![state.input_name.as_str() => x_ref])
            .map_err(|e| format!("PP-OCRv5 추론 실패: {e}"))?;

        let (shape, logits) = out[state.output_name.as_str()]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("PP-OCRv5 출력 텐서 추출 실패: {e}"))?;
        if shape.len() < 3 {
            results.push(None);
            continue;
        }
        let seq_len = shape[1].max(0) as usize;
        let num_classes = shape[2].max(0) as usize;
        let text = decode_ppocr_ctc_slice(
            logits,
            seq_len,
            num_classes,
            &state.dict,
            min_confidence,
        );
        results.push(text);
    }
    Ok(results)
}

#[flutter_rust_bridge::frb(sync)]
pub fn unload_ppocr_v5_sync() {
    if let Ok(mut g) = ppocr_mutex().lock() {
        *g = None;
    }
}

#[flutter_rust_bridge::frb(sync)]
pub fn unload_advanced_ort_models_sync() {
    if let Ok(mut g) = nar_mutex().lock() {
        *g = None;
    }
    if let Ok(mut g) = nllb_mutex().lock() {
        *g = None;
    }
    if let Ok(mut g) = hymt_mutex().lock() {
        *g = None;
    }
    if let Ok(mut g) = qwen_jako_mutex().lock() {
        *g = None;
    }
    if let Ok(mut g) = qwen_enko_mutex().lock() {
        *g = None;
    }
    if let Ok(mut g) = fumeto_mutex().lock() {
        *g = None;
    }
    if let Ok(mut g) = ppocr_mutex().lock() {
        *g = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_nar_pad_grid_respects_budget() {
        let (_, gh, gw, rw, rh) = nar_pad_grid(320, 96);
        assert!(gh * gw <= 324);
        assert!(rw <= gw * 14 && rh <= gh * 14);
        assert!(gh > gw);
    }

    #[test]
    fn test_gpt2_byte_maps_roundtrip() {
        let (enc, dec) = gpt2_byte_maps();
        let sample = "안녕하세요! 日本語 테스트";
        let mapped: String = sample.as_bytes().iter().map(|&b| enc[b as usize]).collect();
        let back: Vec<u8> = mapped.chars().map(|c| dec[&c]).collect();
        assert_eq!(String::from_utf8(back).unwrap(), sample);
    }

    #[test]
    fn test_fumeto_unigram_viterbi_and_windows() {
        let mut vocab = HashMap::new();
        vocab.insert("お".to_string(), (10, -2.0));
        vocab.insert("は".to_string(), (11, -2.0));
        vocab.insert("おはよう".to_string(), (12, -1.0));
        vocab.insert("\u{2581}!".to_string(), (13, -1.5));
        let mut byte_ids = [0i64; 256];
        for b in 0..=255u8 {
            byte_ids[b as usize] = 1000 + b as i64;
        }
        let ids = fumeto_unigram_viterbi("おはよう !", &vocab, 8, &byte_ids);
        assert_eq!(ids, vec![12, 13]);

        let wins = fumeto_windows(&[100, 100, 100], 256);
        assert_eq!(wins, vec![(0, 2, 0, 1), (1, 3, 1, 2), (1, 3, 2, 3)]);
    }

    #[test]
    fn test_qwen3_pretokenize_and_bpe() {
        assert_eq!(
            qwen3_pretokenize("[1] えぇっ!? "),
            vec!["[", "1", "]", " えぇっ", "!?", " "]
        );
        assert_eq!(qwen3_pretokenize("\n\n  user\n"), vec!["\n\n", " ", " user", "\n"]);

        let tok_path = Path::new("../tools/jako_manga_stage2/qwen3_jako_q4/tokenizer.json");
        if tok_path.exists() {
            let tok_str = std::fs::read_to_string(tok_path).unwrap();
            let val: serde_json::Value = serde_json::from_str(&tok_str).unwrap();
            let (tok_to_id, _id_to_tok, merge_ranks, _special) = parse_bpe_vocab_and_merges(&val);
            let (byte_enc, _byte_dec) = gpt2_byte_maps();
            let ids = qwen_encode_text(
                "[1] えぇっ!? こ、これって漫画だからですよね?",
                &tok_to_id,
                &merge_ranks,
                &byte_enc,
            );
            assert_eq!(
                ids,
                vec![
                    58, 16, 60, 220, 24518, 29447, 24234, 24506, 220, 21814, 5323, 24964, 24813,
                    27323, 29530, 29950, 30
                ]
            );
        }
    }
}
