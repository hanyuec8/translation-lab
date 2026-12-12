// This source code is a part of Project Violet.
// Copyright (C) 2020-2026. violet-team. Licensed under the Apache-2.0 License.
//
// 100% Rust 네이티브 ONNX Runtime 추론 엔진 (`ort` load-dynamic).
// - APK에 이미 내장된 `libonnxruntime.so`를 동적 로드하여 Flutter MethodChannel 직렬화·
//   2MB/step KV-Cache 복사·OOM 크래시를 완전히 제거합니다.
// - Manga-OCR Mobile 고정 KV-Cache([4,1,4,256,64])는 Rust 힙 버퍼 2MB를 1회만 할당하고
//   매 스텝 zero-copy TensorRef + 4KB in-place 슬라이스 업데이트로 추론합니다.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::{Mutex, OnceLock};

use ort::session::{Session, SessionInputValue};
use ort::value::{DynValue, Tensor, TensorRef};

use crate::api::manga_vision::TextBoxInput;
use crate::api::ml_ops::postprocess_detector_boxes_sync;

static ORT_INIT: OnceLock<Result<(), String>> = OnceLock::new();

fn ensure_ort_initialized() -> Result<(), String> {
    ORT_INIT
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

fn build_fast_session(path: &str) -> Result<Session, String> {
    ensure_ort_initialized()?;
    Session::builder()
        .map_err(|e| format!("ORT SessionBuilder 생성 실패: {e}"))?
        .with_optimization_level(ort::session::builder::GraphOptimizationLevel::Level3)
        .map_err(|e| format!("ORT 최적화 레벨 설정 실패: {e}"))?
        .with_intra_threads(4)
        .map_err(|e| format!("ORT 스레드 설정 실패: {e}"))?
        .commit_from_file(path)
        .map_err(|e| format!("ONNX 모델 로드 실패 ({path}): {e}"))
}

fn select_next_token_slice(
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

    if repetition_penalty <= 1.0 && generated.len() < start_skip + 2 {
        let mut best_id = eos_id;
        let mut best_score = f32::NEG_INFINITY;
        for (v, &score) in slice.iter().enumerate() {
            if score > best_score {
                best_score = score;
                best_id = v as i64;
            }
        }
        return best_id;
    }

    let mut seen: HashSet<i64> = HashSet::new();
    if repetition_penalty > 1.0 {
        for &id in generated.iter().skip(start_skip) {
            seen.insert(id);
        }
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
// 1) Manga-OCR Mobile INT8 (ogkalu/manga-ocr-mobile, 100% Rust KV-Cache)
// ============================================================================

struct MangaOcrState {
    dir: String,
    encoder: Session,
    decoder_init: Session,
    decoder_step: Session,
    id_to_tok: HashMap<i64, String>,
    start_id: i64,
    eos_id: i64,
    self_k_buf: Vec<f32>,
    self_v_buf: Vec<f32>,
    img_buf: Vec<f32>,
}

static MANGA_OCR_STATE: OnceLock<Mutex<Option<MangaOcrState>>> = OnceLock::new();

fn manga_ocr_mutex() -> &'static Mutex<Option<MangaOcrState>> {
    MANGA_OCR_STATE.get_or_init(|| Mutex::new(None))
}

fn load_manga_ocr_state(model_dir: &str) -> Result<MangaOcrState, String> {
    let dir = Path::new(model_dir);
    let vocab_str = std::fs::read_to_string(dir.join("vocab.txt"))
        .map_err(|e| format!("vocab.txt 읽기 실패: {e}"))?;

    let mut id_to_tok = HashMap::with_capacity(10000);
    let mut start_id = 2i64;
    let mut eos_id = 3i64;
    for (idx, line) in vocab_str.lines().enumerate() {
        let tok = line.trim().to_string();
        if tok == "[CLS]" {
            start_id = idx as i64;
        } else if tok == "[SEP]" {
            eos_id = idx as i64;
        }
        id_to_tok.insert(idx as i64, tok);
    }

    let encoder = build_fast_session(dir.join("encoder.onnx").to_str().unwrap_or_default())?;
    let decoder_init =
        build_fast_session(dir.join("decoder_init.onnx").to_str().unwrap_or_default())?;
    let decoder_step =
        build_fast_session(dir.join("decoder_step.onnx").to_str().unwrap_or_default())?;

    Ok(MangaOcrState {
        dir: model_dir.to_string(),
        encoder,
        decoder_init,
        decoder_step,
        id_to_tok,
        start_id,
        eos_id,
        self_k_buf: vec![0.0f32; 4 * 4 * 256 * 64],
        self_v_buf: vec![0.0f32; 4 * 4 * 256 * 64],
        img_buf: vec![1.0f32; 3 * 224 * 224],
    })
}

fn write_kv_slice_in_place(buf: &mut [f32], slice: &[f32], step: usize) {
    if step >= 256 || buf.len() < 4 * 4 * 256 * 64 || slice.len() < 4 * 4 * 64 {
        return;
    }
    for layer in 0..4 {
        for head in 0..4 {
            let src_off = (layer * 4 + head) * 64;
            let dst_off = ((layer * 4 + head) * 256 + step) * 64;
            buf[dst_off..dst_off + 64].copy_from_slice(&slice[src_off..src_off + 64]);
        }
    }
}

fn decode_manga_ocr_tokens(state: &MangaOcrState, ids: &[i64]) -> String {
    let mut sb = String::new();
    for &id in ids {
        if id == 0 || id == 1 || id == 4 || id == state.start_id || id == state.eos_id {
            continue;
        }
        if let Some(tok) = state.id_to_tok.get(&id) {
            if tok.starts_with("<unused") {
                continue;
            }
            if let Some(rest) = tok.strip_prefix("##") {
                sb.push_str(rest);
            } else {
                sb.push_str(tok);
            }
        }
    }
    sb.trim().to_string()
}

fn run_single_manga_ocr(
    state: &mut MangaOcrState,
    crop_224: &[u8],
    max_tokens: usize,
) -> Result<String, String> {
    if crop_224.is_empty() || max_tokens == 0 {
        return Ok(String::new());
    }
    let plane_len = 224 * 224;
    if state.img_buf.len() != 3 * plane_len {
        state.img_buf.resize(3 * plane_len, 1.0);
    } else {
        state.img_buf.fill(1.0);
    }
    let copy_len = crop_224.len().min(plane_len);
    for (i, &px) in crop_224[..copy_len].iter().enumerate() {
        let norm = (px as f32 / 127.5) - 1.0;
        state.img_buf[i] = norm;
        state.img_buf[plane_len + i] = norm;
        state.img_buf[2 * plane_len + i] = norm;
    }

    let enc_hidden: DynValue = {
        let in_name = state
            .encoder
            .inputs
            .first()
            .map(|i| i.name.clone())
            .unwrap_or_else(|| "serving_default_args_0:0".to_string());
        let out_name = state
            .encoder
            .outputs
            .first()
            .map(|o| o.name.clone())
            .unwrap_or_else(|| "StatefulPartitionedCall:0".to_string());
        let img_ref = TensorRef::from_array_view(([1usize, 3, 224, 224], state.img_buf.as_slice()))
            .map_err(|e| format!("인코더 텐서 생성 실패: {e}"))?;
        let mut enc_out = state
            .encoder
            .run(ort::inputs![in_name.as_str() => img_ref])
            .map_err(|e| format!("인코더 실행 실패: {e}"))?;
        if let Some(v) = enc_out.remove(&out_name) {
            v
        } else if let Some(v) = enc_out.remove("StatefulPartitionedCall:0") {
            v
        } else if let Some(v) = enc_out.remove("last_hidden_state") {
            v
        } else {
            return Err("인코더 출력 누락".to_string());
        }
    };

    state.self_k_buf.fill(0.0);
    state.self_v_buf.fill(0.0);
    let mut generated = vec![state.start_id];

    let (cross_k, cross_v, first_id) = {
        let start_arr = [state.start_id];
        let ids_ref = TensorRef::from_array_view(([1usize, 1], start_arr.as_slice()))
            .map_err(|e| format!("init input_ids 생성 실패: {e}"))?;
        let mut init_out = state
            .decoder_init
            .run(ort::inputs![
                "encoder_hidden_states" => &enc_hidden,
                "input_ids" => ids_ref
            ])
            .map_err(|e| format!("decoder_init 실행 실패: {e}"))?;

        let best_id = {
            let (shape, logits) = init_out["logits"]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("init logits 추출 실패: {e}"))?;
            let vocab_size = *shape.last().unwrap_or(&0) as usize;
            select_next_token_slice(logits, vocab_size, &generated, state.eos_id, 1, 1.0)
        };
        {
            let (_, sk) = init_out["self_k"]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("self_k 추출 실패: {e}"))?;
            write_kv_slice_in_place(&mut state.self_k_buf, sk, 0);
        }
        {
            let (_, sv) = init_out["self_v"]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("self_v 추출 실패: {e}"))?;
            write_kv_slice_in_place(&mut state.self_v_buf, sv, 0);
        }
        let cross_k = init_out
            .remove("cross_k")
            .ok_or_else(|| "cross_k 누락".to_string())?;
        let cross_v = init_out
            .remove("cross_v")
            .ok_or_else(|| "cross_v 누락".to_string())?;
        (cross_k, cross_v, best_id)
    };

    generated.push(first_id);
    if first_id != state.eos_id {
        let step_cap = max_tokens.min(255);
        for step in 1..step_cap {
            let cur_id = [*generated.last().unwrap_or(&state.eos_id)];
            let pos_arr = [step as i64];

            let ids_ref = TensorRef::from_array_view(([1usize, 1], cur_id.as_slice()))
                .map_err(|e| format!("step input_ids 실패: {e}"))?;
            let pos_ref = TensorRef::from_array_view(([1usize, 1], pos_arr.as_slice()))
                .map_err(|e| format!("step position_ids 실패: {e}"))?;
            let sk_ref = TensorRef::from_array_view((
                [4usize, 1, 4, 256, 64],
                state.self_k_buf.as_slice(),
            ))
            .map_err(|e| format!("self_k_cache ref 실패: {e}"))?;
            let sv_ref = TensorRef::from_array_view((
                [4usize, 1, 4, 256, 64],
                state.self_v_buf.as_slice(),
            ))
            .map_err(|e| format!("self_v_cache ref 실패: {e}"))?;

            let step_out = state
                .decoder_step
                .run(ort::inputs![
                    "encoder_hidden_states" => &enc_hidden,
                    "input_ids" => ids_ref,
                    "position_ids" => pos_ref,
                    "self_k_cache" => sk_ref,
                    "self_v_cache" => sv_ref,
                    "cross_k_cache" => &cross_k,
                    "cross_v_cache" => &cross_v,
                ])
                .map_err(|e| format!("decoder_step({step}) 실행 실패: {e}"))?;

            let best_id = {
                let (shape, logits) = step_out["logits"]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| format!("step logits 추출 실패: {e}"))?;
                let vocab_size = *shape.last().unwrap_or(&0) as usize;
                select_next_token_slice(logits, vocab_size, &generated, state.eos_id, 1, 1.0)
            };
            {
                let (_, s) = step_out["self_k_slice"]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| format!("self_k_slice 추출 실패: {e}"))?;
                write_kv_slice_in_place(&mut state.self_k_buf, s, step);
            }
            {
                let (_, s) = step_out["self_v_slice"]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| format!("self_v_slice 추출 실패: {e}"))?;
                write_kv_slice_in_place(&mut state.self_v_buf, s, step);
            }
            drop(step_out);

            generated.push(best_id);
            if best_id == state.eos_id {
                break;
            }
        }
    }

    Ok(decode_manga_ocr_tokens(state, &generated))
}

/// 페이지 내 모든 일본어 말풍선 224x224 크롭을 단 1회의 Rust FFI 호출로 Zero-Copy 일괄 OCR (Rust 워커 스레드)
pub fn run_manga_ocr_mobile_batch(
    model_dir: String,
    crops_224: Vec<Vec<u8>>,
    max_tokens: u32,
) -> Result<Vec<String>, String> {
    let mut guard = manga_ocr_mutex()
        .lock()
        .map_err(|_| "Manga-OCR 상태 락 오류".to_string())?;
    let need_load = match guard.as_ref() {
        Some(s) => s.dir != model_dir,
        None => true,
    };
    if need_load {
        *guard = Some(load_manga_ocr_state(&model_dir)?);
    }
    let state = guard.as_mut().unwrap();
    let mut results = Vec::with_capacity(crops_224.len());
    for crop in &crops_224 {
        results.push(run_single_manga_ocr(state, crop, max_tokens as usize)?);
    }
    Ok(results)
}

// ============================================================================
// 2) Comic Detector v4-s INT8 (100% Rust 추론 + 후처리)
// ============================================================================

struct ComicDetectorState {
    path: String,
    session: Session,
    img_buf: Vec<f32>,
}

static DETECTOR_STATE: OnceLock<Mutex<Option<ComicDetectorState>>> = OnceLock::new();

fn detector_mutex() -> &'static Mutex<Option<ComicDetectorState>> {
    DETECTOR_STATE.get_or_init(|| Mutex::new(None))
}

pub fn run_comic_detector(
    model_path: String,
    rgb_640_chw: Vec<u8>,
    target_w: i32,
    target_h: i32,
    language: String,
    text_bubble_th: f32,
    text_free_th: f32,
) -> Result<Vec<TextBoxInput>, String> {
    let needed = 3 * 640 * 640;
    if rgb_640_chw.len() < needed {
        return Err("Detector 입력 버퍼 크기 부족".to_string());
    }

    let mut guard = detector_mutex()
        .lock()
        .map_err(|_| "Detector 상태 락 오류".to_string())?;
    let need_load = match guard.as_ref() {
        Some(s) => s.path != model_path,
        None => true,
    };
    if need_load {
        let session = build_fast_session(&model_path)?;
        *guard = Some(ComicDetectorState {
            path: model_path.clone(),
            session,
            img_buf: vec![0.0f32; needed],
        });
    }
    let state = guard.as_mut().unwrap();

    for (dst, &src) in state.img_buf.iter_mut().zip(rgb_640_chw[..needed].iter()) {
        *dst = src as f32 / 255.0;
    }

    let size_arr = [target_w as i64, target_h as i64];
    let img_ref = TensorRef::from_array_view(([1usize, 3, 640, 640], state.img_buf.as_slice()))
        .map_err(|e| format!("Detector 입력 텐서 실패: {e}"))?;
    let size_ref = TensorRef::from_array_view(([1usize, 2], size_arr.as_slice()))
        .map_err(|e| format!("Detector 크기 텐서 실패: {e}"))?;

    let in_img = state
        .session
        .inputs
        .iter()
        .find(|i| i.name == "images")
        .or_else(|| state.session.inputs.first())
        .map(|i| i.name.clone())
        .unwrap_or_else(|| "images".to_string());
    let in_size = state
        .session
        .inputs
        .iter()
        .find(|i| i.name == "orig_target_sizes")
        .or_else(|| state.session.inputs.get(1))
        .map(|i| i.name.clone())
        .unwrap_or_else(|| "orig_target_sizes".to_string());

    let out = state
        .session
        .run(ort::inputs![
            in_img.as_str() => img_ref,
            in_size.as_str() => size_ref
        ])
        .map_err(|e| format!("Detector 실행 실패: {e}"))?;

    let labels: Vec<i32> = if let Ok((_, l64)) = out["labels"].try_extract_tensor::<i64>() {
        l64.iter().map(|&v| v as i32).collect()
    } else if let Ok((_, l32)) = out["labels"].try_extract_tensor::<i32>() {
        l32.to_vec()
    } else {
        return Err("Detector labels 추출 실패: 알 수 없는 텐서 타입".to_string());
    };
    let boxes: Vec<f32> = out["boxes"]
        .try_extract_tensor::<f32>()
        .map_err(|e| format!("Detector boxes 추출 실패: {e}"))?
        .1
        .to_vec();
    let scores: Vec<f32> = out["scores"]
        .try_extract_tensor::<f32>()
        .map_err(|e| format!("Detector scores 추출 실패: {e}"))?
        .1
        .to_vec();

    Ok(postprocess_detector_boxes_sync(
        labels,
        boxes,
        scores,
        target_w,
        target_h,
        language,
        text_bubble_th,
        text_free_th,
    ))
}

// ============================================================================
// 3) EN -> KO Fast NMT (Firefox Bergamot Student INT8 SSRU, 100% Rust)
// ============================================================================

enum EnKoBackend {
    FirefoxSpm {
        src_vocab: HashMap<String, i64>,
    },
    KeT5Unigram {
        enc_vocab: HashMap<String, (i64, f64)>,
        max_tok_chars: usize,
        unk_score: f64,
        num_heads: usize,
        head_dim: usize,
    },
}

struct EnKoNmtState {
    dir: String,
    encoder: Session,
    decoder: Session,
    /// (past_name, present_name, is_encoder_kv)
    dec_past_entries: Vec<(String, String, bool)>,
    dec_has_use_cache: bool,
    tgt_id_to_tok: HashMap<i64, String>,
    eos_id: i64,
    pad_id: i64,
    unk_id: i64,
    backend: EnKoBackend,
}

static EN_KO_STATE: OnceLock<Mutex<Option<EnKoNmtState>>> = OnceLock::new();
static MT5_JAKO_STATE: OnceLock<Mutex<Option<EnKoNmtState>>> = OnceLock::new();

fn en_ko_mutex() -> &'static Mutex<Option<EnKoNmtState>> {
    EN_KO_STATE.get_or_init(|| Mutex::new(None))
}

fn mt5_jako_mutex() -> &'static Mutex<Option<EnKoNmtState>> {
    MT5_JAKO_STATE.get_or_init(|| Mutex::new(None))
}

fn load_ket5_tokenizer_json(
    tok_json_str: &str,
) -> Result<(HashMap<String, (i64, f64)>, HashMap<i64, String>, usize, f64, i64, i64, i64), String> {
    let val: serde_json::Value = serde_json::from_str(tok_json_str)
        .map_err(|e| format!("ke-t5 tokenizer.json 파싱 실패: {e}"))?;
    let vocab_arr = val["model"]["vocab"]
        .as_array()
        .ok_or_else(|| "ke-t5 tokenizer.json model.vocab 배열 누락".to_string())?;

    let mut enc_vocab = HashMap::with_capacity(vocab_arr.len());
    let mut id_to_tok = HashMap::with_capacity(vocab_arr.len() + 128);
    let mut max_tok_chars = 1usize;
    let mut min_score = 0.0f64;

    for (idx, item) in vocab_arr.iter().enumerate() {
        let piece = item
            .get(0)
            .and_then(|x| x.as_str())
            .ok_or_else(|| format!("ke-t5 vocab[{idx}] 토큰 누락"))?;
        let score = item.get(1).and_then(|x| x.as_f64()).unwrap_or(-20.0);
        if score < min_score {
            min_score = score;
        }
        let id = idx as i64;
        max_tok_chars = max_tok_chars.max(piece.chars().count());
        enc_vocab.insert(piece.to_string(), (id, score));
        id_to_tok.insert(id, piece.to_string());
    }

    if let Some(added) = val["added_tokens"].as_array() {
        for item in added {
            if let (Some(id), Some(content)) = (
                item.get("id").and_then(|x| x.as_i64()),
                item.get("content").and_then(|x| x.as_str()),
            ) {
                id_to_tok.insert(id, content.to_string());
            }
        }
    }

    let pad_id = enc_vocab.get("<pad>").map(|v| v.0).unwrap_or(0);
    let eos_id = enc_vocab.get("</s>").map(|v| v.0).unwrap_or(1);
    let unk_id = val["model"]["unk_id"]
        .as_i64()
        .unwrap_or_else(|| enc_vocab.get("<unk>").map(|v| v.0).unwrap_or(2));
    let unk_score = min_score - 10.0;

    Ok((
        enc_vocab,
        id_to_tok,
        max_tok_chars.clamp(1, 64),
        unk_score,
        eos_id,
        pad_id,
        unk_id,
    ))
}

fn load_en_ko_state(model_dir: &str) -> Result<EnKoNmtState, String> {
    let dir = Path::new(model_dir);
    let enc_path = [
        "encoder_model_quantized.onnx",
        "encoder_model.int8.onnx",
        "encoder_model.onnx",
    ]
    .iter()
    .map(|f| dir.join(f))
    .find(|p| p.exists())
    .unwrap_or_else(|| dir.join("encoder_model.int8.onnx"));

    let dec_path = [
        "decoder_model_merged_quantized.onnx",
        "decoder_model_merged.int8.onnx",
        "decoder_model_merged.onnx",
    ]
    .iter()
    .map(|f| dir.join(f))
    .find(|p| p.exists())
    .unwrap_or_else(|| dir.join("decoder_model_merged.int8.onnx"));

    let tok_json_path = dir.join("tokenizer.json");
    if tok_json_path.exists() {
        let tok_str = std::fs::read_to_string(&tok_json_path)
            .map_err(|e| format!("ke-t5 tokenizer.json 읽기 실패: {e}"))?;
        let (enc_vocab, tgt_id_to_tok, max_tok_chars, unk_score, tok_eos, tok_pad, unk_id) =
            load_ket5_tokenizer_json(&tok_str)?;

        let mut num_heads = 12usize;
        let mut head_dim = 64usize;
        let mut eos_id = tok_eos;
        let mut pad_id = tok_pad;
        if let Ok(cfg_str) = std::fs::read_to_string(dir.join("config.json")) {
            if let Ok(cfg) = serde_json::from_str::<serde_json::Value>(&cfg_str) {
                if let Some(h) = cfg["num_heads"].as_u64() {
                    num_heads = h.max(1) as usize;
                }
                if let Some(d) = cfg["d_kv"].as_u64() {
                    head_dim = d.max(1) as usize;
                }
                if let Some(e) = cfg["eos_token_id"].as_i64() {
                    eos_id = e;
                }
                if let Some(s) = cfg["decoder_start_token_id"].as_i64() {
                    pad_id = s;
                }
            }
        }

        let encoder = build_fast_session(enc_path.to_str().unwrap_or_default())?;
        let decoder = build_fast_session(dec_path.to_str().unwrap_or_default())?;
        let dec_past_entries: Vec<(String, String, bool)> = decoder
            .inputs
            .iter()
            .filter(|i| i.name.starts_with("past_key_values."))
            .map(|i| {
                let past = i.name.clone();
                let present = past.replacen("past_key_values.", "present.", 1);
                let is_enc = past.contains(".encoder.");
                (past, present, is_enc)
            })
            .collect();
        let dec_has_use_cache = decoder.inputs.iter().any(|i| i.name == "use_cache_branch");

        return Ok(EnKoNmtState {
            dir: model_dir.to_string(),
            encoder,
            decoder,
            dec_past_entries,
            dec_has_use_cache,
            tgt_id_to_tok,
            eos_id,
            pad_id,
            unk_id,
            backend: EnKoBackend::KeT5Unigram {
                enc_vocab,
                max_tok_chars,
                unk_score,
                num_heads,
                head_dim,
            },
        });
    }

    let sv_str = std::fs::read_to_string(dir.join("vocab.json"))
        .map_err(|e| format!("EN vocab.json 읽기 실패: {e}"))?;
    let sv_json: HashMap<String, i64> =
        serde_json::from_str(&sv_str).map_err(|e| format!("EN vocab.json 파싱 실패: {e}"))?;

    let tv_str = std::fs::read_to_string(dir.join("target_vocab.json"))
        .map_err(|e| format!("KO target_vocab.json 읽기 실패: {e}"))?;
    let tv_json: HashMap<String, i64> =
        serde_json::from_str(&tv_str).map_err(|e| format!("target_vocab.json 파싱 실패: {e}"))?;

    let eos_id = *sv_json.get("</s>").unwrap_or(&0);
    let unk_id = *sv_json.get("<unk>").unwrap_or(&1);
    let pad_id = *sv_json
        .get("<pad>")
        .unwrap_or(&(sv_json.len().max(32000) as i64));

    let mut tgt_id_to_tok = HashMap::with_capacity(tv_json.len());
    for (k, v) in tv_json {
        tgt_id_to_tok.insert(v, k);
    }

    let encoder = build_fast_session(enc_path.to_str().unwrap_or_default())?;
    let decoder = build_fast_session(dec_path.to_str().unwrap_or_default())?;
    let dec_past_entries: Vec<(String, String, bool)> = decoder
        .inputs
        .iter()
        .filter(|i| i.name.starts_with("past_key_values."))
        .map(|i| {
            let past = i.name.clone();
            let present = past.replacen("past_key_values.", "present.", 1);
            let is_enc = past.contains(".encoder.");
            (past, present, is_enc)
        })
        .collect();
    let dec_has_use_cache = decoder.inputs.iter().any(|i| i.name == "use_cache_branch");

    Ok(EnKoNmtState {
        dir: model_dir.to_string(),
        encoder,
        decoder,
        dec_past_entries,
        dec_has_use_cache,
        tgt_id_to_tok,
        eos_id,
        pad_id,
        unk_id,
        backend: EnKoBackend::FirefoxSpm { src_vocab: sv_json },
    })
}

fn normalize_ket5_text(text: &str) -> String {
    let mut base = String::with_capacity(text.len());
    let mut dot_run = 0usize;
    let flush_dots = |run: usize, dst: &mut String| {
        if run == 1 {
            dst.push('.');
        } else if run >= 2 {
            dst.push_str("...");
        }
    };

    for ch in text.trim().chars() {
        if ch == '.' {
            dot_run += 1;
            continue;
        }
        if dot_run > 0 {
            flush_dots(dot_run, &mut base);
            dot_run = 0;
        }
        match ch {
            '\u{2022}' => base.push(' '),
            '\u{2026}' => base.push_str("..."),
            '\u{3000}' => base.push(' '),
            '\u{301C}' => base.push('~'),
            '\u{FF01}'..='\u{FF5E}' => {
                if let Some(ascii) = char::from_u32(ch as u32 - 0xFEE0) {
                    base.push(ascii);
                }
            }
            _ => base.push(ch),
        }
    }
    if dot_run > 0 {
        flush_dots(dot_run, &mut base);
    }

    // 영문 만화 식자(ALL CAPS)는 ke-t5 대소문자 토크나이저에서 과분절되므로 Sentence case로 정규화
    let mut upper = 0usize;
    let mut lower = 0usize;
    for ch in base.chars() {
        if ch.is_ascii_uppercase() {
            upper += 1;
        } else if ch.is_ascii_lowercase() {
            lower += 1;
        }
    }
    let alpha_total = upper + lower;
    if alpha_total < 2 || upper * 100 < alpha_total * 70 {
        return base;
    }

    let chars: Vec<char> = base.chars().collect();
    let mut out = String::with_capacity(base.len());
    let mut seen_any_alpha = false;
    let mut cap_next = true;
    let mut pending_break = false;

    for i in 0..chars.len() {
        let ch = chars[i];
        if ch.is_ascii_alphabetic() {
            let prev_alpha = i > 0 && chars[i - 1].is_ascii_alphabetic();
            let is_pronoun_i = !prev_alpha
                && ch.eq_ignore_ascii_case(&'i')
                && match chars.get(i + 1) {
                    None => true,
                    Some(&next) if !next.is_ascii_alphabetic() && next != '\'' && next != '\u{2019}' => true,
                    Some(&next) if next == '\'' || next == '\u{2019}' => {
                        let tail1 = chars.get(i + 2).map(|c| c.to_ascii_lowercase());
                        let tail2 = chars.get(i + 3).map(|c| c.to_ascii_lowercase());
                        let tail3_alpha = chars.get(i + 4).is_some_and(|c| c.is_ascii_alphabetic());
                        matches!(
                            (tail1, tail2),
                            (Some('m' | 'd'), next_c) if !next_c.is_some_and(|c| c.is_ascii_alphabetic())
                        ) || (matches!((tail1, tail2), (Some('l'), Some('l')) | (Some('v'), Some('e'))) && !tail3_alpha)
                    }
                    _ => false,
                };

            if is_pronoun_i || cap_next {
                out.push(ch.to_ascii_uppercase());
            } else {
                out.push(ch.to_ascii_lowercase());
            }
            seen_any_alpha = true;
            cap_next = false;
            pending_break = false;
        } else {
            out.push(ch);
            if ch == '!' || ch == '?' {
                pending_break = true;
            } else if ch == '.' {
                let prev_dot = i > 0 && chars[i - 1] == '.';
                let next_dot = chars.get(i + 1) == Some(&'.');
                pending_break = !prev_dot && !next_dot;
            } else if ch.is_whitespace() {
                if !seen_any_alpha || pending_break {
                    cap_next = true;
                }
            } else if ch != '"' && ch != '\'' && ch != '(' && ch != '[' && ch != '-' {
                pending_break = false;
            }
        }
    }
    out
}

fn encode_ket5_unigram(
    enc_vocab: &HashMap<String, (i64, f64)>,
    max_tok_chars: usize,
    unk_score: f64,
    unk_id: i64,
    eos_id: i64,
    text: &str,
) -> Vec<i64> {
    encode_unigram_with_norm(enc_vocab, max_tok_chars, unk_score, unk_id, eos_id, text, true)
}

fn encode_unigram_with_norm(
    enc_vocab: &HashMap<String, (i64, f64)>,
    max_tok_chars: usize,
    unk_score: f64,
    unk_id: i64,
    eos_id: i64,
    text: &str,
    normalize_en: bool,
) -> Vec<i64> {
    let norm = if normalize_en {
        normalize_ket5_text(text)
    } else {
        text.split_whitespace().collect::<Vec<_>>().join(" ")
    };
    if norm.is_empty() {
        return vec![eos_id];
    }

    let mut ids = Vec::with_capacity(norm.len() / 3 + 4);
    let mut buf = String::with_capacity(64);
    if normalize_en {
        for word in norm.split_whitespace() {
            let mut chars = Vec::with_capacity(word.chars().count() + 1);
            chars.push('\u{2581}');
            chars.extend(word.chars());
            let n = chars.len();

            let mut dp = vec![(f64::NEG_INFINITY, 0usize, -1i64); n + 1];
            dp[0] = (0.0, 0, -1);
            for i in 0..n {
                if dp[i].0 == f64::NEG_INFINITY {
                    continue;
                }
                let max_end = (i + max_tok_chars).min(n);
                let mut matched = false;
                buf.clear();
                for j in (i + 1)..=max_end {
                    buf.push(chars[j - 1]);
                    if let Some(&(tid, sc)) = enc_vocab.get(&buf) {
                        let cand = dp[i].0 + sc;
                        if cand > dp[j].0 {
                            dp[j] = (cand, i, tid);
                        }
                        matched = true;
                    }
                }
                if !matched {
                    let cand = dp[i].0 + unk_score;
                    if cand > dp[i + 1].0 {
                        dp[i + 1] = (cand, i, unk_id);
                    }
                }
            }

            let mut rev = Vec::with_capacity(n);
            let mut cur = n;
            while cur > 0 {
                rev.push(dp[cur].2);
                cur = dp[cur].1;
            }
            ids.extend(rev.into_iter().rev());
        }
    } else {
        // 일본어(SentencePiece Unigram): 문장 전체에 선두 ▁만 붙이고 공백만 ▁로 치환해 단일 Viterbi DP 수행
        let mut chars = Vec::with_capacity(norm.chars().count() + 1);
        chars.push('\u{2581}');
        for ch in norm.chars() {
            chars.push(if ch == ' ' { '\u{2581}' } else { ch });
        }
        let n = chars.len();
        let mut dp = vec![(f64::NEG_INFINITY, 0usize, -1i64); n + 1];
        dp[0] = (0.0, 0, -1);
        for i in 0..n {
            if dp[i].0 == f64::NEG_INFINITY {
                continue;
            }
            let max_end = (i + max_tok_chars).min(n);
            let mut matched = false;
            buf.clear();
            for j in (i + 1)..=max_end {
                buf.push(chars[j - 1]);
                if let Some(&(tid, sc)) = enc_vocab.get(&buf) {
                    let cand = dp[i].0 + sc;
                    if cand > dp[j].0 {
                        dp[j] = (cand, i, tid);
                    }
                    matched = true;
                }
            }
            if !matched {
                let cand = dp[i].0 + unk_score;
                if cand > dp[i + 1].0 {
                    dp[i + 1] = (cand, i, unk_id);
                }
            }
        }
        let mut rev = Vec::with_capacity(n);
        let mut cur = n;
        while cur > 0 {
            rev.push(dp[cur].2);
            cur = dp[cur].1;
        }
        ids.extend(rev.into_iter().rev());
    }
    ids.truncate(255);
    ids.push(eos_id);
    ids
}

fn encode_en_spm(src_vocab: &HashMap<String, i64>, unk_id: i64, eos_id: i64, text: &str) -> Vec<i64> {
    let mut norm = String::with_capacity(text.len() + 8);
    norm.push('\u{2581}');
    let mut prev_ws = true;
    for ch in text.trim().chars() {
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
    let mut ids = Vec::with_capacity(chars.len() + 2);
    let mut i = 0usize;
    while i < chars.len() {
        let max_end = (i + 20).min(chars.len());
        let mut matched = false;
        for end in (i + 1..=max_end).rev() {
            let sub: String = chars[i..end].iter().collect();
            if let Some(&id) = src_vocab.get(&sub) {
                ids.push(id);
                i = end;
                matched = true;
                break;
            }
        }
        if !matched {
            ids.push(unk_id);
            i += 1;
        }
    }
    ids.push(eos_id);
    ids
}

fn decode_en_ko_tokens(state: &EnKoNmtState, ids: &[i64]) -> String {
    let mut sb = String::new();
    for &id in ids {
        if id == state.eos_id || id == state.pad_id || id == state.unk_id {
            continue;
        }
        if let Some(tok) = state.tgt_id_to_tok.get(&id) {
            if (tok.starts_with('<') && tok.ends_with('>'))
                || (tok.starts_with("__") && tok.ends_with("__"))
            {
                continue;
            }
            sb.push_str(tok);
        }
    }
    sb.replace('\u{2581}', " ").trim().to_string()
}

fn translate_en_ko_single(
    state: &mut EnKoNmtState,
    text: &str,
    max_new_tokens: usize,
    normalize_en: bool,
) -> Result<String, String> {
    let input_ids = match &state.backend {
        EnKoBackend::FirefoxSpm { src_vocab } => {
            encode_en_spm(src_vocab, state.unk_id, state.eos_id, text)
        }
        EnKoBackend::KeT5Unigram {
            enc_vocab,
            max_tok_chars,
            unk_score,
            ..
        } => encode_unigram_with_norm(
            enc_vocab,
            *max_tok_chars,
            *unk_score,
            state.unk_id,
            state.eos_id,
            text,
            normalize_en,
        ),
    };
    let seq_len = input_ids.len();
    let attn_mask = vec![1i64; seq_len];

    let enc_hidden: DynValue = {
        let ids_ref = TensorRef::from_array_view(([1usize, seq_len], input_ids.as_slice()))
            .map_err(|e| format!("EN enc ids 실패: {e}"))?;
        let mask_ref = TensorRef::from_array_view(([1usize, seq_len], attn_mask.as_slice()))
            .map_err(|e| format!("EN enc mask 실패: {e}"))?;
        let mut enc_out = state
            .encoder
            .run(ort::inputs![
                "input_ids" => ids_ref,
                "attention_mask" => mask_ref
            ])
            .map_err(|e| format!("EN encoder 실행 실패: {e}"))?;
        enc_out
            .remove("last_hidden_state")
            .ok_or_else(|| "EN last_hidden_state 누락".to_string())?
    };

    let alloc = ort::memory::Allocator::default();
    let (is_ket5, rep_penalty, empty_a, empty_b) = match &state.backend {
        EnKoBackend::FirefoxSpm { .. } => (
            false,
            1.2f32,
            Tensor::<f32>::new(&alloc, [1usize, 1, 0, 384])
                .map_err(|e| format!("empty_ssru 실패: {e}"))?
                .into_dyn(),
            Tensor::<f32>::new(&alloc, [1usize, 1, 0, 1])
                .map_err(|e| format!("empty_pos 실패: {e}"))?
                .into_dyn(),
        ),
        EnKoBackend::KeT5Unigram {
            num_heads,
            head_dim,
            ..
        } => {
            let empty_kv = Tensor::<f32>::new(&alloc, [1usize, *num_heads, 0, *head_dim])
                .map_err(|e| format!("ke-t5 empty_kv 실패: {e}"))?
                .into_dyn();
            let empty_unused = Tensor::<f32>::new(&alloc, [1usize, 1, 0, 1])
                .map_err(|e| format!("empty_unused 실패: {e}"))?
                .into_dyn();
            (true, 1.12f32, empty_kv, empty_unused)
        }
    };

    let mut dec_past: HashMap<String, DynValue> = HashMap::new();
    let mut enc_past: HashMap<String, DynValue> = HashMap::new();
    let mut generated = vec![state.pad_id];

    for step in 0..max_new_tokens {
        let is_first = step == 0;
        let dec_id = [*generated.last().unwrap_or(&state.eos_id)];
        let use_cache = [!is_first];

        let mut feeds: Vec<(&str, SessionInputValue<'_>)> =
            Vec::with_capacity(state.dec_past_entries.len() + 4);
        let dec_ids_ref = TensorRef::from_array_view(([1usize, 1], dec_id.as_slice()))
            .map_err(|e| format!("EN dec ids 실패: {e}"))?;
        let mask_ref = TensorRef::from_array_view(([1usize, seq_len], attn_mask.as_slice()))
            .map_err(|e| format!("EN dec mask 실패: {e}"))?;

        feeds.push(("input_ids", SessionInputValue::from(dec_ids_ref)));
        feeds.push((
            "encoder_attention_mask",
            SessionInputValue::from(mask_ref),
        ));
        feeds.push((
            "encoder_hidden_states",
            SessionInputValue::from(&enc_hidden),
        ));
        if state.dec_has_use_cache {
            let uc_ref = TensorRef::from_array_view(([1usize], use_cache.as_slice()))
                .map_err(|e| format!("use_cache_branch 실패: {e}"))?;
            feeds.push((
                "use_cache_branch",
                SessionInputValue::from(uc_ref),
            ));
        }
        for (name, _, is_enc) in &state.dec_past_entries {
            let val_ref = if is_ket5 {
                if is_first {
                    &empty_a
                } else if *is_enc {
                    enc_past.get(name.as_str()).unwrap_or(&empty_a)
                } else {
                    dec_past.get(name.as_str()).unwrap_or(&empty_a)
                }
            } else if is_first {
                if name.starts_with("past_key_values.4.") {
                    &empty_b
                } else {
                    &empty_a
                }
            } else if let Some(v) = dec_past.get(name.as_str()) {
                v
            } else if name.starts_with("past_key_values.4.") {
                &empty_b
            } else {
                &empty_a
            };
            feeds.push((name.as_str(), SessionInputValue::from(val_ref)));
        }

        let mut dec_out = state
            .decoder
            .run(feeds)
            .map_err(|e| format!("EN decoder({step}) 실행 실패: {e}"))?;

        let best_id = {
            let (shape, logits) = dec_out["logits"]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("EN logits 추출 실패: {e}"))?;
            let vocab_size = *shape.last().unwrap_or(&0) as usize;
            select_next_token_slice(logits, vocab_size, &generated, state.eos_id, 1, rep_penalty)
        };
        generated.push(best_id);
        if best_id == state.eos_id {
            break;
        }

        let mut next_cache: HashMap<String, DynValue> =
            HashMap::with_capacity(state.dec_past_entries.len());
        for (name, present_key, is_enc) in &state.dec_past_entries {
            if let Some(val) = dec_out.remove(present_key.as_str()) {
                if is_ket5 && *is_enc {
                    if is_first {
                        enc_past.insert(name.clone(), val);
                    }
                } else {
                    next_cache.insert(name.clone(), val);
                }
            }
        }
        drop(dec_out);
        dec_past = next_cache;
    }

    Ok(decode_en_ko_tokens(state, &generated))
}

pub fn run_en_ko_nmt_batch(
    model_dir: String,
    texts: Vec<String>,
    max_new_tokens: u32,
) -> Result<Vec<String>, String> {
    let mut guard = en_ko_mutex()
        .lock()
        .map_err(|_| "EN-KO NMT 상태 락 오류".to_string())?;
    let need_load = match guard.as_ref() {
        Some(s) => s.dir != model_dir,
        None => true,
    };
    if need_load {
        *guard = Some(load_en_ko_state(&model_dir)?);
    }
    let state = guard.as_mut().unwrap();
    let mut out = Vec::with_capacity(texts.len());
    for t in &texts {
        out.push(translate_en_ko_single(state, t, max_new_tokens as usize, true)?);
    }
    Ok(out)
}

/// Option 3: 어휘 축소(32,768) mT5-base JA->KO INT8 일괄 번역 (100% Rust ORT)
pub fn run_mt5_jako_batch(
    model_dir: String,
    texts: Vec<String>,
    max_new_tokens: u32,
) -> Result<Vec<String>, String> {
    let mut guard = mt5_jako_mutex()
        .lock()
        .map_err(|_| "mT5 JA-KO 상태 락 오류".to_string())?;
    let need_load = match guard.as_ref() {
        Some(s) => s.dir != model_dir,
        None => true,
    };
    if need_load {
        *guard = Some(load_en_ko_state(&model_dir)?);
    }
    let state = guard.as_mut().unwrap();
    let mut out = Vec::with_capacity(texts.len());
    for t in &texts {
        out.push(translate_en_ko_single(state, t, max_new_tokens as usize, false)?);
    }
    Ok(out)
}

// ============================================================================
// 4) JA -> KO Fast NMT (`sappho192/ffxiv-ja-ko-translator` INT8, 100% Rust)
// ============================================================================

struct JaKoNmtState {
    dir: String,
    encoder: Session,
    decoder: Session,
    dec_past_names: Vec<String>,
    dec_has_use_cache: bool,
    dec_has_enc_mask: bool,
    src_vocab: HashMap<String, i64>,
    cls_id: i64,
    sep_id: i64,
    unk_id: i64,
    trg_id_to_tok: HashMap<i64, String>,
}

static JA_KO_STATE: OnceLock<Mutex<Option<JaKoNmtState>>> = OnceLock::new();

fn ja_ko_mutex() -> &'static Mutex<Option<JaKoNmtState>> {
    JA_KO_STATE.get_or_init(|| Mutex::new(None))
}

fn load_ja_ko_state(model_dir: &str) -> Result<JaKoNmtState, String> {
    let dir = Path::new(model_dir);
    let sv_str = std::fs::read_to_string(dir.join("src_vocab.txt"))
        .map_err(|e| format!("JA src_vocab.txt 읽기 실패: {e}"))?;

    let mut src_vocab = HashMap::with_capacity(32768);
    let mut cls_id = 2i64;
    let mut sep_id = 3i64;
    let mut unk_id = 1i64;
    for (idx, line) in sv_str.lines().enumerate() {
        let tok = line.trim().to_string();
        if tok == "[CLS]" {
            cls_id = idx as i64;
        } else if tok == "[SEP]" {
            sep_id = idx as i64;
        } else if tok == "[UNK]" {
            unk_id = idx as i64;
        }
        src_vocab.insert(tok, idx as i64);
    }

    let trg_str = std::fs::read_to_string(dir.join("trg_tokenizer.json"))
        .map_err(|e| format!("JA trg_tokenizer.json 읽기 실패: {e}"))?;
    let trg_val: serde_json::Value = serde_json::from_str(&trg_str)
        .map_err(|e| format!("JA trg_tokenizer.json 파싱 실패: {e}"))?;

    let mut trg_id_to_tok = HashMap::with_capacity(52000);
    if let Some(vobj) = trg_val["model"]["vocab"].as_object() {
        for (k, v) in vobj {
            if let Some(id) = v.as_i64() {
                trg_id_to_tok.insert(id, k.clone());
            }
        }
    }
    if let Some(added) = trg_val["added_tokens"].as_array() {
        for item in added {
            if let (Some(id), Some(content)) = (
                item.get("id").and_then(|x| x.as_i64()),
                item.get("content").and_then(|x| x.as_str()),
            ) {
                if !content.is_empty() {
                    trg_id_to_tok.insert(id, content.to_string());
                }
            }
        }
    }

    let encoder = build_fast_session(
        dir.join("encoder_model.onnx")
            .to_str()
            .unwrap_or_default(),
    )?;
    let decoder = build_fast_session(
        dir.join("decoder_model_merged.onnx")
            .to_str()
            .unwrap_or_default(),
    )?;
    let dec_past_names: Vec<String> = decoder
        .inputs
        .iter()
        .map(|i| i.name.clone())
        .filter(|n| n.starts_with("past_key_values."))
        .collect();
    let dec_has_use_cache = decoder.inputs.iter().any(|i| i.name == "use_cache_branch");
    let dec_has_enc_mask = decoder
        .inputs
        .iter()
        .any(|i| i.name == "encoder_attention_mask");

    Ok(JaKoNmtState {
        dir: model_dir.to_string(),
        encoder,
        decoder,
        dec_past_names,
        dec_has_use_cache,
        dec_has_enc_mask,
        src_vocab,
        cls_id,
        sep_id,
        unk_id,
        trg_id_to_tok,
    })
}

fn ja_script_group(ch: char) -> u8 {
    let c = ch as u32;
    if (0x4E00..=0x9FFF).contains(&c) || (0x3400..=0x4DBF).contains(&c) {
        1 // Kanji
    } else if (0x30A0..=0x30FF).contains(&c) {
        2 // Katakana
    } else if ch.is_ascii_alphanumeric() {
        3 // ASCII
    } else {
        0 // Hiragana / Punctuation (MeCab에서 대부분 독립 형태소)
    }
}

fn encode_ja_wp(state: &JaKoNmtState, text: &str) -> Vec<i64> {
    // Tohoku BERT는 일반 문어/구어 한자·히라가나 기준이라 만화 가타카나 구어체 보정
    let normalized = text
        .trim()
        .replace("ホント", "本当")
        .replace("ほんと", "本当")
        .replace("マジで", "本気で")
        .replace("ダメ", "駄目");
    let chars: Vec<char> = normalized.chars().collect();
    let mut ids = Vec::with_capacity(chars.len() + 2);
    ids.push(state.cls_id);

    let mut i = 0usize;
    while i < chars.len() {
        if chars[i].is_whitespace() {
            i += 1;
            continue;
        }
        let grp = ja_script_group(chars[i]);
        if grp == 0 {
            let max_end = (i + 10).min(chars.len());
            let mut matched = false;
            for end in (i + 1..=max_end).rev() {
                let sub: String = chars[i..end].iter().collect();
                if let Some(&id) = state.src_vocab.get(&sub) {
                    ids.push(id);
                    i = end;
                    matched = true;
                    break;
                }
            }
            if !matched {
                ids.push(state.unk_id);
                i += 1;
            }
            continue;
        }

        // 동일한 문자군(한자/가타카나/영문)을 WordPiece 최장 일치로 분해
        let mut run_end = i + 1;
        while run_end < chars.len() && ja_script_group(chars[run_end]) == grp {
            run_end += 1;
        }
        let mut pos = i;
        while pos < run_end {
            let max_end = (pos + 12).min(run_end);
            let mut matched = false;
            for end in (pos + 1..=max_end).rev() {
                let piece: String = chars[pos..end].iter().collect();
                let key = if pos == i {
                    piece
                } else {
                    format!("##{piece}")
                };
                if let Some(&id) = state.src_vocab.get(&key) {
                    ids.push(id);
                    pos = end;
                    matched = true;
                    break;
                }
            }
            if !matched {
                let single: String = std::iter::once(chars[pos]).collect();
                let fallback = state.src_vocab.get(&single).copied().unwrap_or(state.unk_id);
                ids.push(fallback);
                pos += 1;
            }
        }
        i = run_end;
    }

    ids.push(state.sep_id);
    ids
}

fn decode_ja_ko_tokens(state: &JaKoNmtState, ids: &[i64]) -> String {
    let mut sb = String::new();
    for &id in ids {
        if id == 0 || id == 1 || id == 2 || id == 3 {
            continue;
        }
        if let Some(tok) = state.trg_id_to_tok.get(&id) {
            if tok.starts_with('<') && tok.ends_with('>') {
                continue;
            }
            sb.push_str(tok);
        }
    }
    sb.replace('\u{2581}', " ").replace('Ġ', " ").trim().to_string()
}

fn translate_ja_ko_single(
    state: &mut JaKoNmtState,
    text: &str,
    max_new_tokens: usize,
) -> Result<String, String> {
    const BOS_ID: i64 = 0;
    const EOS_ID: i64 = 1;

    let input_ids = encode_ja_wp(state, text);
    let seq_len = input_ids.len();
    let attn_mask = vec![1i64; seq_len];

    let enc_hidden: DynValue = {
        let ids_ref = TensorRef::from_array_view(([1usize, seq_len], input_ids.as_slice()))
            .map_err(|e| format!("JA enc ids 실패: {e}"))?;
        let mask_ref = TensorRef::from_array_view(([1usize, seq_len], attn_mask.as_slice()))
            .map_err(|e| format!("JA enc mask 실패: {e}"))?;
        let mut enc_out = state
            .encoder
            .run(ort::inputs![
                "input_ids" => ids_ref,
                "attention_mask" => mask_ref
            ])
            .map_err(|e| format!("JA encoder 실행 실패: {e}"))?;
        enc_out
            .remove("last_hidden_state")
            .ok_or_else(|| "JA last_hidden_state 누락".to_string())?
    };

    let alloc = ort::memory::Allocator::default();
    let empty_kv = Tensor::<f32>::new(&alloc, [1usize, 12, 0, 64])
        .map_err(|e| format!("JA empty_kv 실패: {e}"))?
        .into_dyn();

    let mut dec_past_cache: HashMap<String, DynValue> = HashMap::new();
    let mut enc_past_cache: HashMap<String, DynValue> = HashMap::new();
    let mut generated = vec![BOS_ID];

    for step in 0..max_new_tokens {
        let is_first = step == 0;
        let dec_id = [*generated.last().unwrap_or(&EOS_ID)];
        let use_cache = [!is_first];

        let mut feeds: Vec<(String, SessionInputValue<'_>)> =
            Vec::with_capacity(state.dec_past_names.len() + 4);
        let dec_ids_ref = TensorRef::from_array_view(([1usize, 1], dec_id.as_slice()))
            .map_err(|e| format!("JA dec ids 실패: {e}"))?;
        feeds.push(("input_ids".to_string(), SessionInputValue::from(dec_ids_ref)));
        feeds.push((
            "encoder_hidden_states".to_string(),
            SessionInputValue::from(&enc_hidden),
        ));
        if state.dec_has_enc_mask {
            let mask_ref = TensorRef::from_array_view(([1usize, seq_len], attn_mask.as_slice()))
                .map_err(|e| format!("JA dec mask 실패: {e}"))?;
            feeds.push((
                "encoder_attention_mask".to_string(),
                SessionInputValue::from(mask_ref),
            ));
        }
        if state.dec_has_use_cache {
            let uc_ref = TensorRef::from_array_view(([1usize], use_cache.as_slice()))
                .map_err(|e| format!("JA use_cache 실패: {e}"))?;
            feeds.push((
                "use_cache_branch".to_string(),
                SessionInputValue::from(uc_ref),
            ));
        }
        for name in &state.dec_past_names {
            let val_ref = if is_first {
                &empty_kv
            } else if name.contains(".encoder.") {
                enc_past_cache.get(name).unwrap_or(&empty_kv)
            } else {
                dec_past_cache.get(name).unwrap_or(&empty_kv)
            };
            feeds.push((name.clone(), SessionInputValue::from(val_ref)));
        }

        let mut dec_out = state
            .decoder
            .run(feeds)
            .map_err(|e| format!("JA decoder({step}) 실행 실패: {e}"))?;

        let best_id = {
            let (shape, logits) = dec_out["logits"]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("JA logits 추출 실패: {e}"))?;
            let vocab_size = *shape.last().unwrap_or(&0) as usize;
            select_next_token_slice(logits, vocab_size, &generated, EOS_ID, 1, 1.2)
        };
        generated.push(best_id);
        if best_id == EOS_ID {
            break;
        }

        let mut next_dec: HashMap<String, DynValue> = HashMap::new();
        for name in &state.dec_past_names {
            let present_key = name.replacen("past_key_values.", "present.", 1);
            if let Some(val) = dec_out.remove(&present_key) {
                if name.contains(".encoder.") {
                    if is_first {
                        enc_past_cache.insert(name.clone(), val);
                    }
                } else {
                    next_dec.insert(name.clone(), val);
                }
            }
        }
        drop(dec_out);
        dec_past_cache = next_dec;
    }

    Ok(decode_ja_ko_tokens(state, &generated))
}

pub fn run_ja_ko_nmt_batch(
    model_dir: String,
    texts: Vec<String>,
    max_new_tokens: u32,
) -> Result<Vec<String>, String> {
    let mut guard = ja_ko_mutex()
        .lock()
        .map_err(|_| "JA-KO NMT 상태 락 오류".to_string())?;
    let need_load = match guard.as_ref() {
        Some(s) => s.dir != model_dir,
        None => true,
    };
    if need_load {
        *guard = Some(load_ja_ko_state(&model_dir)?);
    }
    let state = guard.as_mut().unwrap();
    let mut out = Vec::with_capacity(texts.len());
    for t in &texts {
        out.push(translate_ja_ko_single(state, t, max_new_tokens as usize)?);
    }
    Ok(out)
}

/// 모델 삭제 시 Rust 측 캐시된 ONNX 세션을 모두 해제
#[flutter_rust_bridge::frb(sync)]
pub fn unload_rust_ort_models_sync() {
    if let Ok(mut g) = manga_ocr_mutex().lock() {
        *g = None;
    }
    if let Ok(mut g) = detector_mutex().lock() {
        *g = None;
    }
    if let Ok(mut g) = en_ko_mutex().lock() {
        *g = None;
    }
    if let Ok(mut g) = mt5_jako_mutex().lock() {
        *g = None;
    }
    if let Ok(mut g) = ja_ko_mutex().lock() {
        *g = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ket5_unigram_encode_and_real_tokenizer_if_present() {
        assert_eq!(normalize_ket5_text("  Wait… Hｅllo！　 "), "Wait... Hello!");
        assert_eq!(
            normalize_ket5_text("DOES THIS.. BOTHER YOU?"),
            "Does this... bother you?"
        );
        assert_eq!(
            normalize_ket5_text("..UM, I'M REALLY SORRY. REALLY? YES!"),
            "...Um, I'm really sorry. Really? Yes!"
        );
        assert_eq!(
            normalize_ket5_text("WAIT- DOES THAT REALLY BOTHER YOU AT ALL?"),
            "Wait- does that really bother you at all?"
        );
        assert_eq!(
            normalize_ket5_text("I'LL GO. AND I KNOW I'VE FAILED."),
            "I'll go. And I know I've failed."
        );
        // 일반 대소문자 문장(Fumeto 출력 등)은 원형 보존
        assert_eq!(
            normalize_ket5_text("Wait, what?! You're telling me this is real?"),
            "Wait, what?! You're telling me this is real?"
        );

        let synthetic = r#"{
            "added_tokens": [{"id": 0, "content": "<pad>"}, {"id": 1, "content": "</s>"}, {"id": 2, "content": "<unk>"}],
            "model": {
                "type": "Unigram",
                "unk_id": 2,
                "vocab": [["<pad>", 0.0], ["</s>", 0.0], ["<unk>", 0.0], ["\u2581Wait", -3.0], ["...", -4.0], ["\u2581okay", -3.5], ["?", -2.0]]
            }
        }"#;
        let (vocab, _, max_c, unk_sc, eos, _, unk) =
            load_ket5_tokenizer_json(synthetic).expect("synthetic ket5 tokenizer parse");
        let ids = encode_ket5_unigram(&vocab, max_c, unk_sc, unk, eos, "Wait… okay?");
        assert_eq!(ids, vec![3, 4, 5, 6, 1]);

        let real_tok = Path::new("../tools/enko_manga_training/output/enko_manga_int8/tokenizer.json");
        if real_tok.exists() {
            let raw = std::fs::read_to_string(real_tok).unwrap();
            let (rv, _, rmax, runk_sc, reos, _, runk) = load_ket5_tokenizer_json(&raw).unwrap();
            let real_ids = encode_ket5_unigram(
                &rv,
                rmax,
                runk_sc,
                runk,
                reos,
                "Wait, what?! You're telling me this is real?",
            );
            assert_eq!(
                real_ids,
                vec![44098, 4, 282, 28535, 988, 17, 244, 10576, 612, 110, 43, 1493, 85, 1]
            );
        }
    }
}
