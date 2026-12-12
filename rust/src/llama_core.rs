// This source code is a part of Project Violet.
// Copyright (C) 2020-2026. violet-team. Licensed under the Apache-2.0 License.
//
// `llama.cpp` 단일 네이티브 런타임 FFI 래퍼 (`dlopen` 동적 로드 기반).
// - `libloading`으로 `libllama_violet_shim.so` / `libllama.so`를 동적 로드하여 `libc++_shared.so` 및
//   `ort` 정적 링크 충돌을 방지하고 Hexagon DSP용 `ADSP_LIBRARY_PATH`를 자동 설정합니다.
// - 3단 백엔드 폴백(htp -> vulkan -> cpu) + Crash Guard(`attempting=<backend>` 영속화 및 1토큰 더미 검증)
// - 단일 모델 상주, `n_ctx`(기본 512 / 최대 1024), 유휴 60초 언로드 훅, KV 프리픽스 캐싱,
//   포그라운드 우선순위 선점형 직렬 큐(1토큰 내 prefetch 즉시 중단), 배치 청크 분할 및 단문 복구.

use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, CString, c_char, c_void};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::device_probe_core::discover_native_lib_dir;

pub(crate) use crate::api::llama_runner::{LlamaBatchResult, LlamaInferenceConfig};

pub(crate) const DEFAULT_N_CTX: u32 = 512;
const MAX_N_CTX: u32 = 1024;
pub(crate) const DEFAULT_MAX_BATCH_LINES: u32 = 8;
const MAX_ALLOWED_BATCH_LINES: u32 = 10;
pub(crate) const DEFAULT_MAX_CHUNK_INPUT_TOKENS: u32 = 350;
pub(crate) const DEFAULT_REPEAT_PENALTY: f32 = 1.06;
pub(crate) const DEFAULT_IDLE_UNLOAD_MS: u64 = 60_000;
const CRASH_GUARD_FILENAME: &str = "llama_crash_guard.json";

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct CrashGuardState {
    pub(crate) attempting: Option<String>,
    pub(crate) blacklisted_backends: Vec<String>,
    last_error: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
struct PartialModelManifest {
    gguf_filename: Option<String>,
    arch_profile: Option<String>,
    quant_type: Option<String>,
    max_batch_lines: Option<u32>,
    max_chunk_input_tokens: Option<u32>,
    draft_gguf_filename: Option<String>,
    draft_max_tokens: Option<u32>,
}

const DEFAULT_SPEC_DRAFT_TOKENS: usize = 4;

// ============================================================================
// 1) 백엔드 추상화 트레이트 & libloading C-ABI 래퍼
// ============================================================================

pub(crate) trait LlamaModelInstance: Send {
    fn active_backend(&self) -> &str;
    fn offloaded_layers(&self) -> i32;
    fn set_abort_flag(&mut self, abort_flag: Option<&AtomicI32>);
    fn tokenize(&self, text: &str, add_special: bool, parse_special: bool) -> Result<Vec<i32>, String>;
    fn token_to_piece_bytes(&self, token: i32) -> Result<Vec<u8>, String>;
    fn eos_token(&self) -> i32;
    fn is_eog(&self, token: i32) -> bool;
    fn kv_clear(&mut self, pos_min: i32) -> Result<(), String>;
    fn decode(&mut self, tokens: &[i32], pos_start: i32, logits_last_only: bool) -> Result<bool, String>;
    fn sample_greedy(&mut self, recent_tokens: &[i32], repeat_penalty: f32) -> Result<i32, String>;
    fn supports_sample_greedy_ith(&self) -> bool {
        false
    }
    fn sample_greedy_ith(
        &mut self,
        batch_idx: i32,
        recent_tokens: &[i32],
        repeat_penalty: f32,
    ) -> Result<i32, String> {
        if batch_idx == -1 {
            self.sample_greedy(recent_tokens, repeat_penalty)
        } else {
            Err("sample_greedy_ith not supported by backend".to_string())
        }
    }
}

pub(crate) trait LlamaBackendLoader: Send + Sync {
    fn load_model(
        &self,
        model_path: &Path,
        backend_pref: &str,
        n_gpu_layers: i32,
        n_ctx: u32,
        n_threads: i32,
    ) -> Result<Box<dyn LlamaModelInstance>, String>;
}

struct NativeShimLibrary {
    _dep_libs: Vec<libloading::Library>,
    _lib: libloading::Library,
    load_model_fn: ShimLoadModelFn,
    free_model_fn: ShimFreeModelFn,
    set_abort_flag_fn: Option<ShimSetAbortFlagFn>,
    tokenize_fn: ShimTokenizeFn,
    token_to_piece_fn: ShimTokenToPieceFn,
    eos_token_fn: Option<ShimTokenQueryFn>,
    is_eog_fn: Option<ShimIsEogFn>,
    kv_clear_fn: ShimKvClearFn,
    decode_fn: ShimDecodeFn,
    sample_greedy_fn: ShimSampleGreedyFn,
    sample_greedy_ith_fn: Option<ShimSampleGreedyIthFn>,
}

// Safety: `libloading::Library` holds an OS module handle (`HMODULE`/`dlopen` handle)
// and functions are synchronized through our single-session mutex.
unsafe impl Send for NativeShimLibrary {}
unsafe impl Sync for NativeShimLibrary {}

type ShimApiVersionFn = unsafe extern "C" fn() -> i32;
type ShimBackendInitFn = unsafe extern "C" fn(*const c_char, *const c_char) -> i32;
type ShimLoadModelFn = unsafe extern "C" fn(
    *const c_char,
    *const c_char,
    i32,
    i32,
    i32,
    *mut i32,
    *mut c_char,
    i32,
    *mut c_char,
    i32,
) -> *mut c_void;
type ShimFreeModelFn = unsafe extern "C" fn(*mut c_void);
type ShimSetAbortFlagFn = unsafe extern "C" fn(*mut c_void, *const AtomicI32);
type ShimTokenizeFn =
    unsafe extern "C" fn(*mut c_void, *const c_char, i32, i32, *mut i32, i32) -> i32;
type ShimTokenToPieceFn = unsafe extern "C" fn(*mut c_void, i32, *mut c_char, i32) -> i32;
type ShimTokenQueryFn = unsafe extern "C" fn(*mut c_void) -> i32;
type ShimIsEogFn = unsafe extern "C" fn(*mut c_void, i32) -> i32;
type ShimKvClearFn = unsafe extern "C" fn(*mut c_void, i32) -> i32;
type ShimDecodeFn = unsafe extern "C" fn(*mut c_void, *const i32, i32, i32, i32) -> i32;
type ShimSampleGreedyFn = unsafe extern "C" fn(*mut c_void, *const i32, i32, f32) -> i32;
type ShimSampleGreedyIthFn = unsafe extern "C" fn(*mut c_void, i32, *const i32, i32, f32) -> i32;

static NATIVE_SHIM: OnceLock<Result<NativeShimLibrary, String>> = OnceLock::new();

pub fn build_adsp_library_path(native_lib_dir: Option<&Path>) -> String {
    let mut parts: Vec<String> = Vec::new();
    if let Some(dir) = native_lib_dir {
        let s = dir.to_string_lossy().to_string();
        if !s.is_empty() {
            parts.push(s);
        }
    }
    for std_dir in [
        "/vendor/lib/rfsa/adsp",
        "/vendor/dsp/cdsp",
        "/system/lib/rfsa/adsp",
        "/system/vendor/lib/rfsa/adsp",
    ] {
        if !parts.iter().any(|p| p == std_dir) {
            parts.push(std_dir.to_string());
        }
    }
    if let Ok(existing) = std::env::var("ADSP_LIBRARY_PATH") {
        for seg in existing.split(';').filter(|s| !s.trim().is_empty()) {
            if !parts.iter().any(|p| p == seg) {
                parts.push(seg.to_string());
            }
        }
    }
    parts.join(";")
}

fn shim_lib_filename() -> &'static str {
    if cfg!(target_os = "windows") {
        "llama_violet_shim.dll"
    } else if cfg!(target_os = "macos") {
        "libllama_violet_shim.dylib"
    } else {
        "libllama_violet_shim.so"
    }
}

fn ensure_native_shim_loaded(model_dir: Option<&Path>) -> Result<&'static NativeShimLibrary, String> {
    let res = NATIVE_SHIM.get_or_init(|| {
        let native_dir = discover_native_lib_dir();
        let adsp_path = build_adsp_library_path(native_dir.as_deref());
        if !adsp_path.is_empty() {
            std::env::set_var("ADSP_LIBRARY_PATH", &adsp_path);
            std::env::set_var("CDSP_LIBRARY_PATH", &adsp_path);
        }
        // Hexagon HTP 최저 지연 튜닝: FastRPC 폴링 활성화(1) + 최고 클럭(burst)
        if std::env::var_os("GGML_HEXAGON_OPPOLL").is_none() {
            std::env::set_var("GGML_HEXAGON_OPPOLL", "1");
        }
        if std::env::var_os("GGML_HEXAGON_POWER_MODE").is_none() {
            std::env::set_var("GGML_HEXAGON_POWER_MODE", "burst");
        }

        let mut search_dirs: Vec<PathBuf> = Vec::new();
        if let Some(ref d) = native_dir {
            search_dirs.push(d.clone());
        }
        if let Some(d) = model_dir {
            search_dirs.push(d.to_path_buf());
        }

        let mut dep_libs = Vec::new();
        if !cfg!(target_os = "windows") {
            for dep in ["libc++_shared.so", "libggml-base.so", "libggml.so", "libllama.so"] {
                if let Some(loaded) = try_load_library_from_dirs(dep, &search_dirs) {
                    dep_libs.push(loaded);
                }
            }
        }

        let shim_name = shim_lib_filename();
        let shim_lib = try_load_library_from_dirs(shim_name, &search_dirs).ok_or_else(|| {
            let has_raw_llama = search_dirs.iter().any(|d| d.join("libllama.so").exists());
            if has_raw_llama {
                format!(
                    "NATIVE_SHIM_MISSING: found libllama.so but {shim_name} is missing; build with tools/android_llama_build"
                )
            } else {
                format!(
                    "NATIVE_LIB_MISSING: failed to dlopen {shim_name} (searched nativeLibraryDir and LD_LIBRARY_PATH)"
                )
            }
        })?;

        let (
            load_model_fn,
            free_model_fn,
            set_abort_flag_fn,
            tokenize_fn,
            token_to_piece_fn,
            eos_token_fn,
            is_eog_fn,
            kv_clear_fn,
            decode_fn,
            sample_greedy_fn,
            sample_greedy_ith_fn,
        ) = unsafe {
            let api_ver: libloading::Symbol<ShimApiVersionFn> = shim_lib
                .get(b"violet_llama_api_version\0")
                .map_err(|e| format!("violet_llama_api_version 심볼 누락: {e}"))?;
            let ver = api_ver();
            if ver != 1 {
                return Err(format!("Unsupported violet_llama_shim API version: {ver}"));
            }

            let backend_init: libloading::Symbol<ShimBackendInitFn> = shim_lib
                .get(b"violet_llama_backend_init\0")
                .map_err(|e| format!("violet_llama_backend_init 심볼 누락: {e}"))?;
            let backend_dir_c = CString::new(
                native_dir
                    .as_ref()
                    .map(|p| p.to_string_lossy().to_string())
                    .unwrap_or_default(),
            )
            .unwrap_or_default();
            let adsp_c = CString::new(adsp_path).unwrap_or_default();
            let rc = backend_init(backend_dir_c.as_ptr(), adsp_c.as_ptr());
            if rc != 0 {
                return Err(format!("violet_llama_backend_init 실패 (code={rc})"));
            }

            let load_model_fn: ShimLoadModelFn = *shim_lib
                .get::<ShimLoadModelFn>(b"violet_llama_load_model\0")
                .map_err(|e| format!("load_model 심볼 오류: {e}"))?;
            let free_model_fn: ShimFreeModelFn = *shim_lib
                .get::<ShimFreeModelFn>(b"violet_llama_free_model\0")
                .map_err(|e| format!("free_model 심볼 오류: {e}"))?;
            let set_abort_flag_fn: Option<ShimSetAbortFlagFn> = shim_lib
                .get::<ShimSetAbortFlagFn>(b"violet_llama_set_abort_flag\0")
                .ok()
                .map(|s| *s);
            let tokenize_fn: ShimTokenizeFn = *shim_lib
                .get::<ShimTokenizeFn>(b"violet_llama_tokenize\0")
                .map_err(|e| format!("tokenize 심볼 오류: {e}"))?;
            let token_to_piece_fn: ShimTokenToPieceFn = *shim_lib
                .get::<ShimTokenToPieceFn>(b"violet_llama_token_to_piece\0")
                .map_err(|e| format!("token_to_piece 심볼 오류: {e}"))?;
            let eos_token_fn: Option<ShimTokenQueryFn> = shim_lib
                .get::<ShimTokenQueryFn>(b"violet_llama_eos_token\0")
                .ok()
                .map(|s| *s);
            let is_eog_fn: Option<ShimIsEogFn> = shim_lib
                .get::<ShimIsEogFn>(b"violet_llama_is_eog\0")
                .ok()
                .map(|s| *s);
            let kv_clear_fn: ShimKvClearFn = *shim_lib
                .get::<ShimKvClearFn>(b"violet_llama_kv_clear\0")
                .map_err(|e| format!("kv_clear 심볼 오류: {e}"))?;
            let decode_fn: ShimDecodeFn = *shim_lib
                .get::<ShimDecodeFn>(b"violet_llama_decode\0")
                .map_err(|e| format!("decode 심볼 오류: {e}"))?;
            let sample_greedy_fn: ShimSampleGreedyFn = *shim_lib
                .get::<ShimSampleGreedyFn>(b"violet_llama_sample_greedy\0")
                .map_err(|e| format!("sample_greedy 심볼 오류: {e}"))?;
            let sample_greedy_ith_fn: Option<ShimSampleGreedyIthFn> = shim_lib
                .get::<ShimSampleGreedyIthFn>(b"violet_llama_sample_greedy_ith\0")
                .ok()
                .map(|s| *s);

            (
                load_model_fn,
                free_model_fn,
                set_abort_flag_fn,
                tokenize_fn,
                token_to_piece_fn,
                eos_token_fn,
                is_eog_fn,
                kv_clear_fn,
                decode_fn,
                sample_greedy_fn,
                sample_greedy_ith_fn,
            )
        };

        Ok(NativeShimLibrary {
            _dep_libs: dep_libs,
            _lib: shim_lib,
            load_model_fn,
            free_model_fn,
            set_abort_flag_fn,
            tokenize_fn,
            token_to_piece_fn,
            eos_token_fn,
            is_eog_fn,
            kv_clear_fn,
            decode_fn,
            sample_greedy_fn,
            sample_greedy_ith_fn,
        })
    });

    res.as_ref().map_err(|e| e.clone())
}

fn try_load_library_from_dirs(name: &str, dirs: &[PathBuf]) -> Option<libloading::Library> {
    for dir in dirs {
        let candidate = dir.join(name);
        if candidate.exists() {
            if let Ok(lib) = unsafe { libloading::Library::new(&candidate) } {
                return Some(lib);
            }
        }
    }
    unsafe { libloading::Library::new(name).ok() }
}

struct NativeShimModel {
    shim: &'static NativeShimLibrary,
    handle: *mut c_void,
    active_backend: String,
    offloaded_layers: i32,
}

unsafe impl Send for NativeShimModel {}

impl Drop for NativeShimModel {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { (self.shim.free_model_fn)(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

impl LlamaModelInstance for NativeShimModel {
    fn active_backend(&self) -> &str {
        &self.active_backend
    }

    fn offloaded_layers(&self) -> i32 {
        self.offloaded_layers
    }

    fn set_abort_flag(&mut self, abort_flag: Option<&AtomicI32>) {
        if let Some(sym) = self.shim.set_abort_flag_fn {
            let ptr = abort_flag.map_or(std::ptr::null(), |f| f as *const AtomicI32);
            unsafe { sym(self.handle, ptr) };
        }
    }

    fn tokenize(&self, text: &str, add_special: bool, parse_special: bool) -> Result<Vec<i32>, String> {
        let sym = self.shim.tokenize_fn;
        let ctext = CString::new(text).map_err(|_| "토크나이즈 입력에 NULL 바이트 포함".to_string())?;
        let needed = unsafe {
            sym(
                self.handle,
                ctext.as_ptr(),
                if add_special { 1 } else { 0 },
                if parse_special { 1 } else { 0 },
                std::ptr::null_mut(),
                0,
            )
        };
        if needed < 0 {
            return Err(format!("tokenize 길이 계산 실패 (code={needed})"));
        }
        if needed == 0 {
            return Ok(Vec::new());
        }
        let mut buf = vec![0i32; needed as usize];
        let written = unsafe {
            sym(
                self.handle,
                ctext.as_ptr(),
                if add_special { 1 } else { 0 },
                if parse_special { 1 } else { 0 },
                buf.as_mut_ptr(),
                buf.len() as i32,
            )
        };
        if written < 0 {
            return Err(format!("tokenize 실패 (code={written})"));
        }
        buf.truncate(written as usize);
        Ok(buf)
    }

    fn token_to_piece_bytes(&self, token: i32) -> Result<Vec<u8>, String> {
        let sym = self.shim.token_to_piece_fn;
        let mut buf = vec![0u8; 256];
        let n = unsafe { sym(self.handle, token, buf.as_mut_ptr() as *mut c_char, buf.len() as i32) };
        if n < 0 {
            let need = (-n) as usize;
            if need > buf.len() && need <= 4096 {
                buf.resize(need, 0);
                let n2 = unsafe {
                    sym(self.handle, token, buf.as_mut_ptr() as *mut c_char, buf.len() as i32)
                };
                if n2 < 0 {
                    return Ok(Vec::new());
                }
                buf.truncate(n2 as usize);
                return Ok(buf);
            }
            return Ok(Vec::new());
        }
        buf.truncate(n as usize);
        Ok(buf)
    }

    fn eos_token(&self) -> i32 {
        match self.shim.eos_token_fn {
            Some(sym) => unsafe { sym(self.handle) },
            None => -1,
        }
    }

    fn is_eog(&self, token: i32) -> bool {
        match self.shim.is_eog_fn {
            Some(sym) => unsafe { sym(self.handle, token) != 0 },
            None => false,
        }
    }

    fn kv_clear(&mut self, pos_min: i32) -> Result<(), String> {
        let rc = unsafe { (self.shim.kv_clear_fn)(self.handle, pos_min) };
        if rc != 0 {
            Err(format!("kv_clear({pos_min}) 실패 (code={rc})"))
        } else {
            Ok(())
        }
    }

    fn decode(&mut self, tokens: &[i32], pos_start: i32, logits_last_only: bool) -> Result<bool, String> {
        if tokens.is_empty() {
            return Ok(true);
        }
        let rc = unsafe {
            (self.shim.decode_fn)(
                self.handle,
                tokens.as_ptr(),
                tokens.len() as i32,
                pos_start,
                if logits_last_only { 1 } else { 0 },
            )
        };
        match rc {
            0 => Ok(true),
            1 => Ok(false), // Aborted / preempted
            other => Err(format!("llama_decode 실패 (code={other})")),
        }
    }

    fn sample_greedy(&mut self, recent_tokens: &[i32], repeat_penalty: f32) -> Result<i32, String> {
        let tok = unsafe {
            (self.shim.sample_greedy_fn)(
                self.handle,
                if recent_tokens.is_empty() {
                    std::ptr::null()
                } else {
                    recent_tokens.as_ptr()
                },
                recent_tokens.len() as i32,
                repeat_penalty,
            )
        };
        if tok < 0 {
            Err(format!("sample_greedy 실패 (code={tok})"))
        } else {
            Ok(tok)
        }
    }

    fn supports_sample_greedy_ith(&self) -> bool {
        self.shim.sample_greedy_ith_fn.is_some()
    }

    fn sample_greedy_ith(
        &mut self,
        batch_idx: i32,
        recent_tokens: &[i32],
        repeat_penalty: f32,
    ) -> Result<i32, String> {
        let sym = self
            .shim
            .sample_greedy_ith_fn
            .ok_or_else(|| "violet_llama_sample_greedy_ith 심볼 미지원".to_string())?;
        let tok = unsafe {
            sym(
                self.handle,
                batch_idx,
                if recent_tokens.is_empty() {
                    std::ptr::null()
                } else {
                    recent_tokens.as_ptr()
                },
                recent_tokens.len() as i32,
                repeat_penalty,
            )
        };
        if tok < 0 {
            Err(format!("sample_greedy_ith({batch_idx}) 실패 (code={tok})"))
        } else {
            Ok(tok)
        }
    }
}

pub(crate) struct NativeShimLoader {}

impl LlamaBackendLoader for NativeShimLoader {
    fn load_model(
        &self,
        model_path: &Path,
        backend_pref: &str,
        n_gpu_layers: i32,
        n_ctx: u32,
        n_threads: i32,
    ) -> Result<Box<dyn LlamaModelInstance>, String> {
        let shim = ensure_native_shim_loaded(model_path.parent())?;
        let sym = shim.load_model_fn;
        let path_c = CString::new(model_path.to_string_lossy().as_ref())
            .map_err(|_| "모델 경로에 NULL 바이트 포함".to_string())?;
        let backend_c = CString::new(backend_pref).unwrap_or_default();
        let mut offloaded_layers: i32 = 0;
        let mut active_buf = [0u8; 64];
        let mut err_buf = [0u8; 512];

        let handle = unsafe {
            sym(
                path_c.as_ptr(),
                backend_c.as_ptr(),
                n_gpu_layers,
                n_ctx as i32,
                n_threads,
                &mut offloaded_layers,
                active_buf.as_mut_ptr() as *mut c_char,
                active_buf.len() as i32,
                err_buf.as_mut_ptr() as *mut c_char,
                err_buf.len() as i32,
            )
        };
        if handle.is_null() {
            let err_msg = unsafe {
                CStr::from_ptr(err_buf.as_ptr() as *const c_char)
                    .to_string_lossy()
                    .trim()
                    .to_string()
            };
            return Err(if err_msg.is_empty() {
                format!("모델 로드 실패 (backend={backend_pref})")
            } else {
                err_msg
            });
        }

        let active_backend = unsafe {
            CStr::from_ptr(active_buf.as_ptr() as *const c_char)
                .to_string_lossy()
                .trim()
                .to_string()
        };

        Ok(Box::new(NativeShimModel {
            shim,
            handle,
            active_backend: if active_backend.is_empty() {
                backend_pref.to_string()
            } else {
                active_backend
            },
            offloaded_layers,
        }))
    }
}

// ============================================================================
// 2) 단일 모델 상주 세션, KV 프리픽스 캐싱, 유휴 60초 언로드 훅, 선점형 큐
// ============================================================================

pub(crate) struct LlamaSessionState {
    pub(crate) model_path: PathBuf,
    pub(crate) profile_id: String,
    pub(crate) requested_backend_pref: String,
    pub(crate) n_ctx: u32,
    pub(crate) backend: Box<dyn LlamaModelInstance>,
    pub(crate) cached_prefix_key: String,
    pub(crate) cached_prefix_tokens: Vec<i32>,
    pub(crate) draft_backend: Option<Box<dyn LlamaModelInstance>>,
    pub(crate) draft_cached_prefix_key: String,
    pub(crate) draft_max_tokens: usize,
}

struct PriorityQueueInner {
    busy: bool,
    active_is_prefetch: bool,
    waiting_foreground: usize,
}

struct PreemptiblePriorityQueue {
    inner: Mutex<PriorityQueueInner>,
    cv: Condvar,
    prefetch_abort_flag: AtomicI32,
    foreground_abort_flag: AtomicI32,
}

impl PreemptiblePriorityQueue {
    fn new() -> Self {
        Self {
            inner: Mutex::new(PriorityQueueInner {
                busy: false,
                active_is_prefetch: false,
                waiting_foreground: 0,
            }),
            cv: Condvar::new(),
            prefetch_abort_flag: AtomicI32::new(0),
            foreground_abort_flag: AtomicI32::new(0),
        }
    }

    fn acquire(&self, is_prefetch: bool) -> Result<PriorityGuard<'_>, &'static str> {
        let mut guard = self.inner.lock().map_err(|_| "QUEUE_LOCK_POISONED")?;
        if !is_prefetch {
            guard.waiting_foreground += 1;
            if guard.busy && guard.active_is_prefetch {
                // 포그라운드 요청이 도착하면 실행 중인 prefetch를 1토큰 내 즉시 중단
                self.prefetch_abort_flag.store(1, Ordering::Release);
            }
            while guard.busy {
                guard = self.cv.wait(guard).map_err(|_| "QUEUE_LOCK_POISONED")?;
            }
            guard.waiting_foreground -= 1;
            guard.busy = true;
            guard.active_is_prefetch = false;
            self.foreground_abort_flag.store(0, Ordering::Release);
            Ok(PriorityGuard { queue: self })
        } else {
            if guard.waiting_foreground > 0 {
                return Err("PREEMPTED_BY_FOREGROUND");
            }
            while guard.busy {
                if guard.waiting_foreground > 0 {
                    return Err("PREEMPTED_BY_FOREGROUND");
                }
                guard = self.cv.wait(guard).map_err(|_| "QUEUE_LOCK_POISONED")?;
            }
            if guard.waiting_foreground > 0 {
                return Err("PREEMPTED_BY_FOREGROUND");
            }
            guard.busy = true;
            guard.active_is_prefetch = true;
            self.prefetch_abort_flag.store(0, Ordering::Release);
            Ok(PriorityGuard { queue: self })
        }
    }

    fn abort_flag_for(&self, is_prefetch: bool) -> &AtomicI32 {
        if is_prefetch {
            &self.prefetch_abort_flag
        } else {
            &self.foreground_abort_flag
        }
    }
}

struct PriorityGuard<'a> {
    queue: &'a PreemptiblePriorityQueue,
}

impl Drop for PriorityGuard<'_> {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.queue.inner.lock() {
            guard.busy = false;
            guard.active_is_prefetch = false;
            self.queue.cv.notify_all();
        }
    }
}

pub(crate) struct RunnerRuntime {
    pub(crate) session: Mutex<Option<LlamaSessionState>>,
    queue: PreemptiblePriorityQueue,
    pub(crate) last_used_ms: AtomicU64,
    active_inference_count: AtomicUsize,
    watchdog_started: AtomicBool,
}

impl RunnerRuntime {
    fn new() -> Self {
        Self {
            session: Mutex::new(None),
            queue: PreemptiblePriorityQueue::new(),
            last_used_ms: AtomicU64::new(0),
            active_inference_count: AtomicUsize::new(0),
            watchdog_started: AtomicBool::new(false),
        }
    }

    fn touch_activity(&self) {
        self.last_used_ms.store(now_epoch_ms(), Ordering::Release);
    }

    pub(crate) fn ensure_idle_watchdog(&'static self) {
        if self
            .watchdog_started
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            let _ = std::thread::Builder::new()
                .name("llama-idle-watchdog".to_string())
                .spawn(move || loop {
                    std::thread::sleep(Duration::from_secs(10));
                    let _ = self.unload_if_idle(DEFAULT_IDLE_UNLOAD_MS);
                });
        }
    }

    pub(crate) fn unload_now(&self) -> bool {
        if let Ok(mut guard) = self.session.lock() {
            let had = guard.is_some();
            *guard = None;
            return had;
        }
        false
    }

    pub(crate) fn unload_if_idle(&self, idle_ms: u64) -> bool {
        if self.active_inference_count.load(Ordering::Acquire) > 0 {
            return false;
        }
        let last = self.last_used_ms.load(Ordering::Acquire);
        if last == 0 {
            return false;
        }
        let elapsed = now_epoch_ms().saturating_sub(last);
        if elapsed < idle_ms {
            return false;
        }
        if let Ok(mut guard) = self.session.try_lock() {
            if guard.is_some() && self.active_inference_count.load(Ordering::Acquire) == 0 {
                *guard = None;
                return true;
            }
        }
        false
    }
}

static GLOBAL_RUNTIME: OnceLock<RunnerRuntime> = OnceLock::new();

pub(crate) fn global_runtime() -> &'static RunnerRuntime {
    GLOBAL_RUNTIME.get_or_init(RunnerRuntime::new)
}

pub(crate) fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

// ============================================================================
// 3) Crash Guard (`attempting=<backend>` 영속화 + 1토큰 더미 검증 + 블랙리스트)
// ============================================================================

pub(crate) fn crash_guard_path(state_dir: &Path) -> PathBuf {
    state_dir.join(CRASH_GUARD_FILENAME)
}

pub(crate) fn read_crash_guard(state_dir: &Path) -> CrashGuardState {
    let path = crash_guard_path(state_dir);
    let Ok(raw) = std::fs::read_to_string(&path) else {
        return CrashGuardState::default();
    };
    serde_json::from_str(&raw).unwrap_or_default()
}

fn write_crash_guard(state_dir: &Path, state: &CrashGuardState) -> Result<(), String> {
    let path = crash_guard_path(state_dir);
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let json = serde_json::to_string_pretty(state)
        .map_err(|e| format!("Crash Guard 직렬화 실패: {e}"))?;
    std::fs::write(&path, json).map_err(|e| format!("Crash Guard 저장 실패: {e}"))
}

fn promote_interrupted_attempt_to_blacklist(state: &mut CrashGuardState) -> bool {
    if let Some(prev) = state.attempting.take() {
        if prev != "cpu" && !state.blacklisted_backends.iter().any(|b| b == &prev) {
            state.blacklisted_backends.push(prev.clone());
        }
        state.last_error = Some(format!(
            "Previous process crashed during initialization/dummy eval on backend '{prev}'"
        ));
        return true;
    }
    false
}

fn is_htp_quant_compatible(quant_type: Option<&str>, model_path: &Path) -> bool {
    let q = quant_type
        .map(|s| s.to_ascii_uppercase())
        .unwrap_or_default();
    let fname = model_path
        .file_name()
        .map(|s| s.to_string_lossy().to_ascii_uppercase())
        .unwrap_or_default();
    if q.contains("Q4_K") || q.contains("Q5_K") || q.contains("Q6_K") || q.contains("Q3_K") {
        return false;
    }
    if fname.contains("Q4_K") || fname.contains("Q5_K") || fname.contains("Q6_K") || fname.contains("Q3_K") {
        return false;
    }
    true
}

fn resolve_backend_candidates(
    backend_pref: &str,
    supports_htp: bool,
    supports_vulkan: bool,
    htp_quant_ok: bool,
    blacklisted: &[String],
) -> Vec<String> {
    let pref = backend_pref.trim().to_ascii_lowercase();
    let is_blocked = |b: &str| blacklisted.iter().any(|x| x.eq_ignore_ascii_case(b));

    let mut order = Vec::new();
    match pref.as_str() {
        "htp" => {
            if !is_blocked("htp") && htp_quant_ok {
                order.push("htp".to_string());
            }
            if supports_vulkan && !is_blocked("vulkan") {
                order.push("vulkan".to_string());
            }
            order.push("cpu".to_string());
        }
        "vulkan" => {
            if !is_blocked("vulkan") {
                order.push("vulkan".to_string());
            }
            order.push("cpu".to_string());
        }
        "cpu" => {
            order.push("cpu".to_string());
        }
        _ => {
            // auto: HTP0 -> Vulkan -> CPU
            if supports_htp && htp_quant_ok && !is_blocked("htp") {
                order.push("htp".to_string());
            }
            if supports_vulkan && !is_blocked("vulkan") {
                order.push("vulkan".to_string());
            }
            order.push("cpu".to_string());
        }
    }
    order
}

fn run_one_token_dummy_eval(model: &mut dyn LlamaModelInstance) -> Result<(), String> {
    model.kv_clear(0)?;
    let dummy_tokens = match model.tokenize("あ", false, false) {
        Ok(toks) if !toks.is_empty() => vec![toks[0]],
        _ => {
            let eos = model.eos_token();
            if eos >= 0 {
                vec![eos]
            } else {
                vec![1]
            }
        }
    };
    let ok = model.decode(&dummy_tokens, 0, true)?;
    if !ok {
        return Err("1-token dummy eval aborted".to_string());
    }
    let _ = model.sample_greedy(&[], 1.0)?;
    model.kv_clear(0)?;
    Ok(())
}

fn load_model_with_fallback(
    loader: &dyn LlamaBackendLoader,
    model_path: &Path,
    state_dir: &Path,
    backend_pref: &str,
    n_ctx: u32,
    supports_htp: bool,
    supports_vulkan: bool,
    quant_type: Option<&str>,
    crash_before_dummy_eval: Option<&str>,
) -> Result<(Box<dyn LlamaModelInstance>, CrashGuardState), String> {
    let mut cg = read_crash_guard(state_dir);
    if promote_interrupted_attempt_to_blacklist(&mut cg) {
        let _ = write_crash_guard(state_dir, &cg);
    }

    let htp_quant_ok = is_htp_quant_compatible(quant_type, model_path);
    let mut candidates = resolve_backend_candidates(
        backend_pref,
        supports_htp,
        supports_vulkan,
        htp_quant_ok,
        &cg.blacklisted_backends,
    );
    // Vulkan이 실패하거나 미탑재된 Snapdragon 기기에서는 Adreno OpenCL 백엔드도 CPU 직전에 시도
    let pref_l = backend_pref.trim().to_ascii_lowercase();
    if (pref_l == "auto" || pref_l == "vulkan" || pref_l == "opencl" || pref_l == "htp")
        && !cg.blacklisted_backends.iter().any(|x| x.eq_ignore_ascii_case("opencl"))
        && !candidates.iter().any(|x| x == "opencl")
    {
        if let Some(cpu_pos) = candidates.iter().position(|x| x == "cpu") {
            candidates.insert(cpu_pos, "opencl".to_string());
        } else {
            candidates.push("opencl".to_string());
        }
    }

    let mut errors = Vec::new();
    for backend in candidates {
        if backend != "cpu" {
            cg.attempting = Some(backend.clone());
            let _ = write_crash_guard(state_dir, &cg);
        }

        let n_gpu_layers = if backend == "cpu" { 0 } else { 99 };
        let avail_cores = std::thread::available_parallelism()
            .map(|n| n.get() as i32)
            .unwrap_or(4);
        let n_threads = if backend == "cpu" {
            avail_cores.saturating_sub(2).clamp(4, 6)
        } else {
            avail_cores.clamp(2, 4)
        };

        match loader.load_model(model_path, &backend, n_gpu_layers, n_ctx, n_threads) {
            Ok(mut inst) => {
                // 테스트용 크래시 시뮬레이션 훅
                if crash_before_dummy_eval == Some(backend.as_str()) {
                    return Err(format!("SIMULATED_CRASH_BEFORE_DUMMY_EVAL:{backend}"));
                }

                match run_one_token_dummy_eval(inst.as_mut()) {
                    Ok(()) => {
                        cg.attempting = None;
                        let _ = write_crash_guard(state_dir, &cg);
                        return Ok((inst, cg));
                    }
                    Err(e) => {
                        errors.push(format!("{backend} dummy eval failed: {e}"));
                        if backend != "cpu" && !cg.blacklisted_backends.contains(&backend) {
                            cg.blacklisted_backends.push(backend.clone());
                        }
                        cg.attempting = None;
                        cg.last_error = Some(e);
                        let _ = write_crash_guard(state_dir, &cg);
                    }
                }
            }
            Err(e) => {
                errors.push(format!("{backend} load failed: {e}"));
                let missing_dev = e.contains("Requested backend device not loaded");
                if backend != "cpu" && !missing_dev && !cg.blacklisted_backends.contains(&backend) {
                    cg.blacklisted_backends.push(backend.clone());
                }
                cg.attempting = None;
                cg.last_error = Some(e);
                let _ = write_crash_guard(state_dir, &cg);
            }
        }
    }

    Err(format!("All backends failed: {}", errors.join(" | ")))
}

// ============================================================================
// 4) 프롬프트 프로파일, KV 프리픽스 캐싱, 배치 청크 분할, 파서 & 단문 복구
// ============================================================================

#[derive(Debug, Clone)]
struct PromptSpec {
    prefix_key: String,
    prefix: String,
    suffix_tail: String,
    compact_delimiter: bool,
    single_line_raw: bool,
    stop_markers: Vec<String>,
}

fn build_prompt_spec(profile_id: &str, use_compact_prompt: bool) -> PromptSpec {
    let pid = profile_id.trim().to_ascii_lowercase();
    let is_compact = use_compact_prompt || pid.contains("compact");
    let is_hymt = pid.starts_with("hymt");

    if is_hymt {
        let hymt_stops = vec![
            "<｜hy_place▁holder▁no▁2｜>".to_string(),
            "<|hy_place_holder_no_2|>".to_string(),
            "< | hy_place_holder_no_2 | >".to_string(),
            "<｜hy_end▁of▁sentence｜>".to_string(),
            "<｜hy_User｜>".to_string(),
            "<｜hy_Assistant｜>".to_string(),
        ];
        if pid.contains("official_single") {
            PromptSpec {
                prefix_key: "hymt_official_single_v1".to_string(),
                prefix: "<｜hy_begin▁of▁sentence｜><｜hy_User｜>Translate the following segment into Korean, without additional explanation.\n\n".to_string(),
                suffix_tail: "<｜hy_Assistant｜>".to_string(),
                compact_delimiter: false,
                single_line_raw: true,
                stop_markers: hymt_stops,
            }
        } else if is_compact {
            PromptSpec {
                prefix_key: "hymt_compact_v1".to_string(),
                prefix: "<｜hy_begin▁of▁sentence｜><｜hy_User｜><|ja2ko|>\n".to_string(),
                suffix_tail: "<｜hy_Assistant｜>".to_string(),
                compact_delimiter: true,
                single_line_raw: false,
                stop_markers: hymt_stops,
            }
        } else {
            PromptSpec {
                prefix_key: "hymt_v1".to_string(),
                prefix: "<｜hy_begin▁of▁sentence｜><｜hy_User｜>Translate the following Japanese manga dialogue into natural Korean.\n".to_string(),
                suffix_tail: "<｜hy_Assistant｜>".to_string(),
                compact_delimiter: false,
                single_line_raw: false,
                stop_markers: hymt_stops,
            }
        }
    } else if is_compact {
        PromptSpec {
            prefix_key: "qwen3_compact_v1".to_string(),
            prefix: "<|im_start|>user\n<|ja2ko|>\n".to_string(),
            suffix_tail: "<|im_end|>\n<|im_start|>assistant\n".to_string(),
            compact_delimiter: true,
            single_line_raw: false,
            stop_markers: vec!["<|im_end|>".to_string(), "<|endoftext|>".to_string()],
        }
    } else {
        PromptSpec {
            prefix_key: "qwen3_no_think_v1".to_string(),
            prefix: "<|im_start|>user\nTranslate the following Japanese manga dialogue lines into natural colloquial Korean (preserving 반말/존댓말 tone). Output ONLY numbered lines [1]..[N] with no explanation.\n".to_string(),
            suffix_tail: "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n".to_string(),
            compact_delimiter: false,
            single_line_raw: false,
            stop_markers: vec!["<|im_end|>".to_string(), "<|endoftext|>".to_string()],
        }
    }
}

fn format_numbered_lines(lines: &[String], compact: bool) -> String {
    let mut parts = Vec::with_capacity(lines.len());
    for (idx, line) in lines.iter().enumerate() {
        let cleaned = line.replace(['\r', '\n'], " ");
        let trimmed = cleaned.trim();
        if compact {
            parts.push(format!("{}|{trimmed}", idx + 1));
        } else {
            parts.push(format!("[{}] {trimmed}", idx + 1));
        }
    }
    parts.join("\n")
}

pub fn estimate_line_tokens_heuristic(line: &str) -> usize {
    // CJK/가나 문자는 보통 1~1.5토큰, ASCII는 ~4자당 1토큰 + 마커 오버헤드 5토큰
    let mut units = 0usize;
    for ch in line.chars() {
        if ch.is_ascii() {
            units += 1;
        } else {
            units += 4;
        }
    }
    (units / 3).max(1) + 5
}

pub fn chunk_lines_by_limits<F>(
    lines: &[String],
    max_batch_lines: usize,
    max_chunk_input_tokens: usize,
    mut token_counter: F,
) -> Vec<Vec<usize>>
where
    F: FnMut(&str) -> usize,
{
    let max_lines = max_batch_lines.clamp(1, MAX_ALLOWED_BATCH_LINES as usize);
    let max_tokens = max_chunk_input_tokens.max(32);

    let mut chunks = Vec::new();
    let mut cur = Vec::new();
    let mut cur_tokens = 0usize;

    for (idx, line) in lines.iter().enumerate() {
        let line_tokens = token_counter(line).max(1);
        let would_exceed_lines = cur.len() >= max_lines;
        let would_exceed_tokens = !cur.is_empty() && (cur_tokens + line_tokens > max_tokens);
        if would_exceed_lines || would_exceed_tokens {
            chunks.push(std::mem::take(&mut cur));
            cur_tokens = 0;
        }
        cur.push(idx);
        cur_tokens += line_tokens;
    }
    if !cur.is_empty() {
        chunks.push(cur);
    }
    chunks
}

fn strip_think_tags(raw: &str) -> String {
    let mut s = raw.trim().to_string();
    if let Some(start) = s.find("<think>") {
        if let Some(end) = s.find("</think>") {
            if end >= start {
                let before = &s[..start];
                let after = &s[end + "</think>".len()..];
                s = format!("{before}{after}").trim().to_string();
            }
        }
    }
    s
}

/// `[1] 텍스트` 및 `1| 텍스트` 포맷 모두를 파싱 (누락 시 None 슬롯 유지)
pub fn parse_batch_lines_flexible(raw_output: &str, expected_count: usize) -> Vec<Option<String>> {
    let cleaned = strip_think_tags(raw_output);
    let mut parsed: Vec<Option<String>> = vec![None; expected_count];

    for line in cleaned.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix('[') {
            if let Some((num_s, body)) = rest.split_once(']') {
                if let Ok(idx) = num_s.trim().parse::<usize>() {
                    if idx >= 1 && idx <= expected_count {
                        let text = body.trim().to_string();
                        if !text.is_empty() && parsed[idx - 1].is_none() {
                            parsed[idx - 1] = Some(text);
                        }
                    }
                }
            }
            continue;
        }
        if let Some((num_s, body)) = trimmed.split_once('|') {
            if !num_s.is_empty() && num_s.trim().chars().all(|c| c.is_ascii_digit()) {
                if let Ok(idx) = num_s.trim().parse::<usize>() {
                    if idx >= 1 && idx <= expected_count {
                        let text = body.trim().to_string();
                        if !text.is_empty() && parsed[idx - 1].is_none() {
                            parsed[idx - 1] = Some(text);
                        }
                    }
                }
            }
        }
    }

    parsed
}

fn count_japanese_kana(s: &str) -> usize {
    s.chars()
        .filter(|&c| ('\u{3040}'..='\u{309F}').contains(&c) || ('\u{30A0}'..='\u{30FF}').contains(&c))
        .count()
}

fn is_collapsed_repetition(s: &str) -> bool {
    let chars: Vec<char> = s.chars().collect();
    if chars.len() < 12 {
        return false;
    }
    let mut run = 1usize;
    for w in chars.windows(2) {
        if w[0] == w[1] && !w[0].is_whitespace() {
            run += 1;
            if run >= 8 {
                return true;
            }
        } else {
            run = 1;
        }
    }
    false
}

/// 누락/붕괴/중복 붕괴/가나 잔존 인덱스 탐지 (0-based chunk local indices)
pub fn find_indices_needing_recovery(
    sources: &[String],
    parsed: &[Option<String>],
) -> Vec<usize> {
    let mut bad = HashSet::new();
    let mut seen_outputs: HashMap<String, Vec<usize>> = HashMap::new();

    for (i, item) in parsed.iter().enumerate() {
        let Some(text) = item else {
            bad.insert(i);
            continue;
        };
        let t = text.trim();
        if t.is_empty() || is_collapsed_repetition(t) {
            bad.insert(i);
            continue;
        }
        if count_japanese_kana(t) >= 3 && count_japanese_kana(&sources[i]) > 0 {
            bad.insert(i);
            continue;
        }
        if t.chars().count() >= 2 {
            seen_outputs.entry(t.to_string()).or_default().push(i);
        }
    }

    // 서로 다른 원문인데 동일 번역문으로 붕괴된 경우 복구 대상에 포함
    for (_out, idxs) in seen_outputs {
        if idxs.len() >= 2 {
            let distinct_sources: HashSet<&str> =
                idxs.iter().map(|&i| sources[i].trim()).collect();
            if distinct_sources.len() >= 2 {
                for i in idxs {
                    bad.insert(i);
                }
            }
        }
    }

    let mut sorted: Vec<usize> = bad.into_iter().collect();
    sorted.sort_unstable();
    sorted
}

fn check_stop_marker_truncation(
    output_bytes: &[u8],
    piece_bytes: &[u8],
    stop_markers: &[String],
) -> Option<String> {
    if !(piece_bytes.contains(&b'<') || piece_bytes.contains(&b'>') || piece_bytes.contains(&b'|')) {
        return None;
    }
    let tail_start = output_bytes.len().saturating_sub(64);
    let cur_tail = String::from_utf8_lossy(&output_bytes[tail_start..]);
    let mut hit_rel = false;
    for marker in stop_markers {
        if cur_tail.contains(marker.as_str()) {
            hit_rel = true;
            break;
        }
    }
    if !hit_rel {
        return None;
    }
    let full = String::from_utf8_lossy(output_bytes);
    let mut hit_stop_pos: Option<usize> = None;
    for marker in stop_markers {
        if let Some(stop_pos) = full.find(marker.as_str()) {
            hit_stop_pos = Some(hit_stop_pos.map_or(stop_pos, |prev| prev.min(stop_pos)));
        }
    }
    hit_stop_pos.map(|stop_pos| full[..stop_pos].to_string())
}

fn generate_speculative_with_kv_prefix_cache(
    session: &mut LlamaSessionState,
    spec: &PromptSpec,
    suffix_body: &str,
    max_new_tokens: usize,
    repeat_penalty: f32,
    timeout_ms: u64,
    abort_flag: &AtomicI32,
) -> Result<(String, bool), String> {
    let draft_max_tokens = session.draft_max_tokens.clamp(1, 8);
    let target = &mut session.backend;
    let draft = session
        .draft_backend
        .as_mut()
        .ok_or_else(|| "draft_backend missing".to_string())?;

    target.set_abort_flag(Some(abort_flag));
    draft.set_abort_flag(Some(abort_flag));

    // 1) KV 프리픽스 캐싱 (타깃 + 드래프트 동시 동기화)
    let prefix_len = if session.cached_prefix_key == spec.prefix_key
        && !session.cached_prefix_tokens.is_empty()
    {
        let len = session.cached_prefix_tokens.len();
        target.kv_clear(len as i32)?;
        if session.draft_cached_prefix_key == spec.prefix_key {
            draft.kv_clear(len as i32)?;
        } else {
            draft.kv_clear(0)?;
            let ok = draft.decode(&session.cached_prefix_tokens, 0, false)?;
            if !ok {
                target.set_abort_flag(None);
                draft.set_abort_flag(None);
                return Err("PREEMPTED_BY_FOREGROUND".to_string());
            }
            session.draft_cached_prefix_key = spec.prefix_key.clone();
        }
        len
    } else {
        target.kv_clear(0)?;
        draft.kv_clear(0)?;
        let prefix_tokens = target.tokenize(&spec.prefix, false, true)?;
        if prefix_tokens.len() >= session.n_ctx as usize {
            target.set_abort_flag(None);
            draft.set_abort_flag(None);
            return Err("KV prefix exceeds n_ctx".to_string());
        }
        let ok_t = target.decode(&prefix_tokens, 0, false)?;
        if !ok_t {
            target.set_abort_flag(None);
            draft.set_abort_flag(None);
            return Err("PREEMPTED_BY_FOREGROUND".to_string());
        }
        let ok_d = draft.decode(&prefix_tokens, 0, false)?;
        if !ok_d {
            target.set_abort_flag(None);
            draft.set_abort_flag(None);
            return Err("PREEMPTED_BY_FOREGROUND".to_string());
        }
        session.cached_prefix_key = spec.prefix_key.clone();
        session.draft_cached_prefix_key = spec.prefix_key.clone();
        session.cached_prefix_tokens = prefix_tokens;
        session.cached_prefix_tokens.len()
    };

    // 2) 동적 서픽스 토크나이징 및 타깃+드래프트 프리필
    let full_suffix = format!("{suffix_body}{}", spec.suffix_tail);
    let suffix_tokens = target.tokenize(&full_suffix, false, true)?;
    if prefix_len + suffix_tokens.len() >= session.n_ctx as usize {
        target.set_abort_flag(None);
        draft.set_abort_flag(None);
        return Err(format!(
            "Prompt tokens ({}) exceed n_ctx ({})",
            prefix_len + suffix_tokens.len(),
            session.n_ctx
        ));
    }

    if !target.decode(&suffix_tokens, prefix_len as i32, true)? {
        target.set_abort_flag(None);
        draft.set_abort_flag(None);
        return Err("PREEMPTED_BY_FOREGROUND".to_string());
    }
    if !draft.decode(&suffix_tokens, prefix_len as i32, true)? {
        target.set_abort_flag(None);
        draft.set_abort_flag(None);
        return Err("PREEMPTED_BY_FOREGROUND".to_string());
    }

    let mut pos = (prefix_len + suffix_tokens.len()) as i32;
    let remaining_ctx = (session.n_ctx as i32 - pos).max(0) as usize;
    let budget = max_new_tokens.min(remaining_ctx);

    let eos = target.eos_token();
    let mut stop_token_ids: HashSet<i32> = HashSet::new();
    for marker in &spec.stop_markers {
        if let Ok(toks) = target.tokenize(marker, false, true) {
            if toks.len() == 1 {
                stop_token_ids.insert(toks[0]);
            }
        }
    }

    let mut generated_tokens: Vec<i32> = Vec::with_capacity(budget);
    let mut output_bytes: Vec<u8> = Vec::with_capacity(budget * 4);
    let start = Instant::now();
    let mut preempted = false;

    if budget == 0 {
        target.set_abort_flag(None);
        draft.set_abort_flag(None);
        return Ok((String::new(), false));
    }

    // 첫 토큰은 타깃 프리필 로짓에서 즉시 샘플링 (품질 100% 동일)
    let first_tok = target.sample_greedy(&generated_tokens, repeat_penalty)?;
    if first_tok == eos || target.is_eog(first_tok) || stop_token_ids.contains(&first_tok) {
        target.set_abort_flag(None);
        draft.set_abort_flag(None);
        return Ok((String::new(), false));
    }
    let first_bytes = target.token_to_piece_bytes(first_tok)?;
    output_bytes.extend_from_slice(&first_bytes);
    generated_tokens.push(first_tok);
    if let Some(truncated) = check_stop_marker_truncation(&output_bytes, &first_bytes, &spec.stop_markers) {
        target.set_abort_flag(None);
        draft.set_abort_flag(None);
        return Ok((truncated, false));
    }

    let mut pending_tok = first_tok;

    // 3) 무손실 Greedy Speculative Decoding 루프
    while generated_tokens.len() < budget {
        if abort_flag.load(Ordering::Acquire) != 0 {
            preempted = true;
            break;
        }
        if timeout_ms > 0 && start.elapsed().as_millis() as u64 >= timeout_ms {
            target.set_abort_flag(None);
            draft.set_abort_flag(None);
            return Err("TIMEOUT".to_string());
        }

        let ctx_room = (session.n_ctx as i32 - pos - 1).max(0) as usize;
        let rem_budget = budget - generated_tokens.len();
        let k = draft_max_tokens.min(rem_budget).min(ctx_room);
        if k == 0 {
            break;
        }

        // 3a) 드래프트 모델이 최대 k개 토큰 제안 (CPU 초고속 추론)
        if !draft.decode(&[pending_tok], pos, true)? {
            preempted = true;
            break;
        }
        let mut draft_tokens: Vec<i32> = Vec::with_capacity(k);
        let mut sim_recent = generated_tokens.clone();
        for step in 0..k {
            let d_tok = draft.sample_greedy(&sim_recent, repeat_penalty)?;
            draft_tokens.push(d_tok);
            sim_recent.push(d_tok);
            if d_tok == eos || target.is_eog(d_tok) || stop_token_ids.contains(&d_tok) {
                break;
            }
            if step + 1 < k {
                if !draft.decode(&[d_tok], pos + 1 + step as i32, true)? {
                    preempted = true;
                    break;
                }
            }
        }
        if preempted {
            break;
        }

        // 3b) 타깃 모델이 [pending_tok, d_0, ..., d_{m-1}] 전체를 단 1회 배치 호출로 검증
        let m = draft_tokens.len();
        let mut verify_batch: Vec<i32> = Vec::with_capacity(1 + m);
        verify_batch.push(pending_tok);
        verify_batch.extend_from_slice(&draft_tokens);
        if !target.decode(&verify_batch, pos, false)? {
            preempted = true;
            break;
        }

        // 3c) 배치 인덱스 0..m 순차 검증 (타깃 greedy와 수학적으로 100% 동일)
        let mut all_matched = true;
        let mut accepted_count = 0usize;
        let mut next_pending: Option<i32> = None;
        let mut hit_stop = false;

        for j in 0..m {
            let t_tok = target.sample_greedy_ith(j as i32, &generated_tokens, repeat_penalty)?;
            if t_tok == draft_tokens[j] {
                if t_tok == eos || target.is_eog(t_tok) || stop_token_ids.contains(&t_tok) {
                    hit_stop = true;
                    all_matched = false;
                    break;
                }
                let piece_bytes = target.token_to_piece_bytes(t_tok)?;
                output_bytes.extend_from_slice(&piece_bytes);
                generated_tokens.push(t_tok);
                accepted_count += 1;
                if let Some(truncated) =
                    check_stop_marker_truncation(&output_bytes, &piece_bytes, &spec.stop_markers)
                {
                    target.set_abort_flag(None);
                    draft.set_abort_flag(None);
                    return Ok((truncated, preempted));
                }
            } else {
                all_matched = false;
                if t_tok == eos || target.is_eog(t_tok) || stop_token_ids.contains(&t_tok) {
                    hit_stop = true;
                    break;
                }
                let piece_bytes = target.token_to_piece_bytes(t_tok)?;
                output_bytes.extend_from_slice(&piece_bytes);
                generated_tokens.push(t_tok);
                if let Some(truncated) =
                    check_stop_marker_truncation(&output_bytes, &piece_bytes, &spec.stop_markers)
                {
                    target.set_abort_flag(None);
                    draft.set_abort_flag(None);
                    return Ok((truncated, preempted));
                }
                next_pending = Some(t_tok);
                break;
            }
        }

        if hit_stop {
            break;
        }

        if all_matched {
            if generated_tokens.len() >= budget {
                break;
            }
            // 전부 채택 -> 보너스 (m+1)번째 토큰도 타깃 로짓에서 무료 획득
            let bonus_tok = target.sample_greedy_ith(m as i32, &generated_tokens, repeat_penalty)?;
            if bonus_tok == eos || target.is_eog(bonus_tok) || stop_token_ids.contains(&bonus_tok) {
                break;
            }
            let piece_bytes = target.token_to_piece_bytes(bonus_tok)?;
            output_bytes.extend_from_slice(&piece_bytes);
            generated_tokens.push(bonus_tok);
            if let Some(truncated) =
                check_stop_marker_truncation(&output_bytes, &piece_bytes, &spec.stop_markers)
            {
                target.set_abort_flag(None);
                draft.set_abort_flag(None);
                return Ok((truncated, preempted));
            }
            // 드래프트 KV에 마지막 d_{m-1} 반영하여 타깃 KV [0..pos+1+m)과 정확히 일치
            if !draft.decode(&[draft_tokens[m - 1]], pos + m as i32, false)? {
                preempted = true;
                break;
            }
            pos += (1 + m) as i32;
            pending_tok = bonus_tok;
        } else if let Some(corrected) = next_pending {
            // 불일치 시 타깃·드래프트 양쪽 KV를 [0..pos+1+accepted_count)로 정확히 롤백
            let new_pos = pos + 1 + accepted_count as i32;
            target.kv_clear(new_pos)?;
            draft.kv_clear(new_pos)?;
            pos = new_pos;
            pending_tok = corrected;
        } else {
            break;
        }
    }

    target.set_abort_flag(None);
    draft.set_abort_flag(None);
    let mut output_text = String::from_utf8_lossy(&output_bytes).into_owned();
    for marker in &spec.stop_markers {
        if let Some(stop_pos) = output_text.find(marker.as_str()) {
            output_text.truncate(stop_pos);
        }
    }
    Ok((output_text, preempted))
}

fn generate_with_kv_prefix_cache(
    session: &mut LlamaSessionState,
    spec: &PromptSpec,
    suffix_body: &str,
    max_new_tokens: usize,
    repeat_penalty: f32,
    timeout_ms: u64,
    abort_flag: &AtomicI32,
) -> Result<(String, bool), String> {
    if session.draft_backend.is_some() && session.backend.supports_sample_greedy_ith() {
        return generate_speculative_with_kv_prefix_cache(
            session,
            spec,
            suffix_body,
            max_new_tokens,
            repeat_penalty,
            timeout_ms,
            abort_flag,
        );
    }
    session.backend.set_abort_flag(Some(abort_flag));

    // 1) KV 프리픽스 캐싱: 동일 프리픽스면 기존 KV [0..prefix_len) 유지, 이후만 초기화
    let prefix_len = if session.cached_prefix_key == spec.prefix_key
        && !session.cached_prefix_tokens.is_empty()
    {
        let len = session.cached_prefix_tokens.len();
        session.backend.kv_clear(len as i32)?;
        len
    } else {
        session.backend.kv_clear(0)?;
        let prefix_tokens = session.backend.tokenize(&spec.prefix, false, true)?;
        if prefix_tokens.len() >= session.n_ctx as usize {
            return Err("KV prefix exceeds n_ctx".to_string());
        }
        let ok = session.backend.decode(&prefix_tokens, 0, false)?;
        if !ok {
            return Err("PREEMPTED_BY_FOREGROUND".to_string());
        }
        session.cached_prefix_key = spec.prefix_key.clone();
        session.cached_prefix_tokens = prefix_tokens;
        session.cached_prefix_tokens.len()
    };

    // 2) 동적 서픽스 토크나이징 및 n_ctx 경계 확인
    let full_suffix = format!("{suffix_body}{}", spec.suffix_tail);
    let suffix_tokens = session.backend.tokenize(&full_suffix, false, true)?;
    if prefix_len + suffix_tokens.len() >= session.n_ctx as usize {
        return Err(format!(
            "Prompt tokens ({}) exceed n_ctx ({})",
            prefix_len + suffix_tokens.len(),
            session.n_ctx
        ));
    }

    let ok = session
        .backend
        .decode(&suffix_tokens, prefix_len as i32, true)?;
    if !ok {
        return Err("PREEMPTED_BY_FOREGROUND".to_string());
    }

    let mut pos = (prefix_len + suffix_tokens.len()) as i32;
    let remaining_ctx = (session.n_ctx as i32 - pos).max(0) as usize;
    let budget = max_new_tokens.min(remaining_ctx);

    let eos = session.backend.eos_token();
    let mut stop_token_ids: HashSet<i32> = HashSet::new();
    for marker in &spec.stop_markers {
        if let Ok(toks) = session.backend.tokenize(marker, false, true) {
            if toks.len() == 1 {
                stop_token_ids.insert(toks[0]);
            }
        }
    }

    let mut generated_tokens: Vec<i32> = Vec::with_capacity(budget);
    let mut output_bytes: Vec<u8> = Vec::with_capacity(budget * 4);
    let start = Instant::now();
    let mut preempted = false;

    for _ in 0..budget {
        if abort_flag.load(Ordering::Acquire) != 0 {
            preempted = true;
            break;
        }
        if timeout_ms > 0 && start.elapsed().as_millis() as u64 >= timeout_ms {
            session.backend.set_abort_flag(None);
            return Err("TIMEOUT".to_string());
        }

        let next_tok = session
            .backend
            .sample_greedy(&generated_tokens, repeat_penalty)?;
        if next_tok == eos
            || session.backend.is_eog(next_tok)
            || stop_token_ids.contains(&next_tok)
        {
            break;
        }
        let piece_bytes = session.backend.token_to_piece_bytes(next_tok)?;
        output_bytes.extend_from_slice(&piece_bytes);
        generated_tokens.push(next_tok);

        if piece_bytes.contains(&b'<') || piece_bytes.contains(&b'>') || piece_bytes.contains(&b'|') {
            let tail_start = output_bytes.len().saturating_sub(64);
            let cur_tail = String::from_utf8_lossy(&output_bytes[tail_start..]);
            let mut hit_rel: Option<usize> = None;
            for marker in &spec.stop_markers {
                if let Some(rel_pos) = cur_tail.find(marker.as_str()) {
                    hit_rel = Some(hit_rel.map_or(rel_pos, |prev| prev.min(rel_pos)));
                }
            }
            if hit_rel.is_some() {
                let full = String::from_utf8_lossy(&output_bytes);
                let mut hit_stop_pos: Option<usize> = None;
                for marker in &spec.stop_markers {
                    if let Some(stop_pos) = full.find(marker.as_str()) {
                        hit_stop_pos = Some(hit_stop_pos.map_or(stop_pos, |prev| prev.min(stop_pos)));
                    }
                }
                if let Some(stop_pos) = hit_stop_pos {
                    let truncated = full[..stop_pos].to_string();
                    session.backend.set_abort_flag(None);
                    return Ok((truncated, preempted));
                }
            }
        }

        let ok = session.backend.decode(&[next_tok], pos, true)?;
        if !ok {
            preempted = true;
            break;
        }
        pos += 1;
    }

    session.backend.set_abort_flag(None);
    let mut output_text = String::from_utf8_lossy(&output_bytes).into_owned();
    for marker in &spec.stop_markers {
        if let Some(stop_pos) = output_text.find(marker.as_str()) {
            output_text.truncate(stop_pos);
        }
    }
    Ok((output_text, preempted))
}

fn clean_single_line_output(raw: &str, compact: bool) -> String {
    let parsed = parse_batch_lines_flexible(raw, 1);
    if let Some(Some(first)) = parsed.into_iter().next() {
        return first;
    }
    let cleaned = strip_think_tags(raw);
    let line = cleaned
        .lines()
        .map(|l| l.trim())
        .find(|l| !l.is_empty())
        .unwrap_or("")
        .to_string();
    if compact {
        if let Some((_, body)) = line.split_once('|') {
            return body.trim().to_string();
        }
    }
    line
}

fn resolve_gguf_and_manifest(
    model_dir: &Path,
    explicit_filename: Option<&str>,
) -> Result<(PathBuf, PartialModelManifest), String> {
    let manifest_path = model_dir.join("model_manifest.json");
    let manifest: PartialModelManifest = std::fs::read_to_string(&manifest_path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default();

    if let Some(name) = explicit_filename.filter(|s| !s.trim().is_empty()) {
        let p = model_dir.join(name);
        if p.exists() {
            return Ok((p, manifest));
        }
        return Err(format!("GGUF 파일을 찾을 수 없습니다: {}", p.display()));
    }

    if let Some(ref name) = manifest.gguf_filename {
        let p = model_dir.join(name);
        if p.exists() {
            return Ok((p, manifest));
        }
    }

    if let Ok(entries) = std::fs::read_dir(model_dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.extension().and_then(|s| s.to_str()) == Some("gguf") {
                let fname = p
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if fname == "draft.gguf" || fname.contains("-draft-") || fname.contains("_draft_") {
                    continue;
                }
                return Ok((p, manifest));
            }
        }
    }

    Err(format!(
        "모델 디렉터리에서 GGUF 파일을 찾지 못했습니다: {}",
        model_dir.display()
    ))
}

fn resolve_draft_gguf_path(
    model_dir: &Path,
    target_model_path: &Path,
    manifest: &PartialModelManifest,
) -> Option<PathBuf> {
    if let Some(ref name) = manifest.draft_gguf_filename {
        let trimmed = name.trim();
        if !trimmed.is_empty() {
            let p = model_dir.join(trimmed);
            if p.exists() && p != target_model_path {
                return Some(p);
            }
        }
    }
    let default_draft = model_dir.join("draft.gguf");
    if default_draft.exists() && default_draft != target_model_path {
        return Some(default_draft);
    }
    if let Ok(entries) = std::fs::read_dir(model_dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p == target_model_path || p.extension().and_then(|s| s.to_str()) != Some("gguf") {
                continue;
            }
            let fname = p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if fname.contains("-draft-") || fname.contains("_draft_") {
                return Some(p);
            }
        }
    }
    None
}

// ============================================================================
// 5) 오케스트레이션 코어 (테스트 가능하도록 loader 주입 지원)
// ============================================================================

pub(crate) fn execute_batch_internal(
    runtime: &RunnerRuntime,
    loader: &dyn LlamaBackendLoader,
    config: &LlamaInferenceConfig,
    lines: &[String],
    supports_htp: bool,
    supports_vulkan: bool,
) -> LlamaBatchResult {
    let start = Instant::now();
    if lines.is_empty() {
        return LlamaBatchResult {
            translations: Vec::new(),
            active_backend: "none".to_string(),
            offloaded_layers: 0,
            elapsed_ms: 0.0,
            recovered_indices: Vec::new(),
            error_code: String::new(),
        };
    }

    let is_prefetch = config.priority.trim().eq_ignore_ascii_case("prefetch");
    let _queue_guard = match runtime.queue.acquire(is_prefetch) {
        Ok(g) => g,
        Err(code) => {
            return LlamaBatchResult {
                translations: lines.to_vec(),
                active_backend: "none".to_string(),
                offloaded_layers: 0,
                elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
                recovered_indices: Vec::new(),
                error_code: code.to_string(),
            };
        }
    };

    runtime.active_inference_count.fetch_add(1, Ordering::AcqRel);
    runtime.touch_activity();

    let res = execute_batch_locked(
        runtime,
        loader,
        config,
        lines,
        supports_htp,
        supports_vulkan,
        is_prefetch,
        start,
    );

    runtime.touch_activity();
    runtime.active_inference_count.fetch_sub(1, Ordering::AcqRel);
    res
}

fn execute_batch_locked(
    runtime: &RunnerRuntime,
    loader: &dyn LlamaBackendLoader,
    config: &LlamaInferenceConfig,
    lines: &[String],
    supports_htp: bool,
    supports_vulkan: bool,
    is_prefetch: bool,
    start: Instant,
) -> LlamaBatchResult {
    let model_dir = Path::new(&config.model_dir);
    let (model_path, manifest) =
        match resolve_gguf_and_manifest(model_dir, config.gguf_filename.as_deref()) {
            Ok(v) => v,
            Err(e) => {
                return LlamaBatchResult {
                    translations: lines.to_vec(),
                    active_backend: "none".to_string(),
                    offloaded_layers: 0,
                    elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
                    recovered_indices: Vec::new(),
                    error_code: format!("MODEL_NOT_FOUND: {e}"),
                };
            }
        };

    let n_ctx = if config.n_ctx == 0 {
        DEFAULT_N_CTX
    } else {
        config.n_ctx.clamp(256, MAX_N_CTX)
    };
    let effective_profile = if config.profile_id.trim().is_empty() {
        manifest
            .arch_profile
            .clone()
            .unwrap_or_else(|| "hymt_v1".to_string())
    } else {
        config.profile_id.clone()
    };

    let mut session_guard = match runtime.session.lock() {
        Ok(g) => g,
        Err(_) => {
            return LlamaBatchResult {
                translations: lines.to_vec(),
                active_backend: "none".to_string(),
                offloaded_layers: 0,
                elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
                recovered_indices: Vec::new(),
                error_code: "SESSION_LOCK_POISONED".to_string(),
            };
        }
    };

    let req_pref = {
        let trimmed = config.backend_pref.trim().to_ascii_lowercase();
        if trimmed.is_empty() {
            "auto".to_string()
        } else {
            trimmed
        }
    };

    let need_reload = match session_guard.as_ref() {
        Some(s) => {
            s.model_path != model_path
                || s.n_ctx != n_ctx
                || (req_pref != "auto" && s.requested_backend_pref != req_pref)
        }
        None => true,
    };

    if need_reload {
        // 단일 모델 상주 원칙: 기존 세션 완전 해제 후 로드
        *session_guard = None;
        let (inst, _cg) = match load_model_with_fallback(
            loader,
            &model_path,
            model_dir,
            &config.backend_pref,
            n_ctx,
            supports_htp,
            supports_vulkan,
            manifest.quant_type.as_deref(),
            None,
        ) {
            Ok(v) => v,
            Err(e) => {
                return LlamaBatchResult {
                    translations: lines.to_vec(),
                    active_backend: "none".to_string(),
                    offloaded_layers: 0,
                    elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
                    recovered_indices: Vec::new(),
                    error_code: e,
                };
            }
        };

        let draft_max_tokens = manifest
            .draft_max_tokens
            .map(|v| v as usize)
            .unwrap_or(DEFAULT_SPEC_DRAFT_TOKENS)
            .clamp(1, 8);
        let draft_backend = if inst.supports_sample_greedy_ith() {
            resolve_draft_gguf_path(model_dir, &model_path, &manifest).and_then(|draft_path| {
                loader.load_model(&draft_path, "cpu", 0, n_ctx, 4).ok()
            })
        } else {
            None
        };

        *session_guard = Some(LlamaSessionState {
            model_path: model_path.clone(),
            profile_id: effective_profile.clone(),
            requested_backend_pref: req_pref,
            n_ctx,
            backend: inst,
            cached_prefix_key: String::new(),
            cached_prefix_tokens: Vec::new(),
            draft_backend,
            draft_cached_prefix_key: String::new(),
            draft_max_tokens,
        });
    }

    let session = session_guard.as_mut().unwrap();
    session.profile_id = effective_profile.clone();

    let spec = build_prompt_spec(&effective_profile, config.use_compact_prompt);
    let max_batch_lines = if spec.single_line_raw {
        1
    } else if config.max_batch_lines > 0 {
        config.max_batch_lines as usize
    } else {
        manifest.max_batch_lines.unwrap_or(DEFAULT_MAX_BATCH_LINES) as usize
    };
    let max_chunk_tokens = if config.max_chunk_input_tokens > 0 {
        config.max_chunk_input_tokens
    } else {
        manifest
            .max_chunk_input_tokens
            .unwrap_or(DEFAULT_MAX_CHUNK_INPUT_TOKENS)
    } as usize;
    let repeat_penalty = if config.repeat_penalty > 1.0 {
        config.repeat_penalty.clamp(1.0, 1.3)
    } else {
        DEFAULT_REPEAT_PENALTY
    };

    let chunks = chunk_lines_by_limits(lines, max_batch_lines, max_chunk_tokens, |line| {
        session
            .backend
            .tokenize(line, false, false)
            .map(|t| t.len() + 4)
            .unwrap_or_else(|_| estimate_line_tokens_heuristic(line))
    });

    let abort_flag = runtime.queue.abort_flag_for(is_prefetch);
    let mut out_translations = lines.to_vec();
    let mut recovered_indices: Vec<u32> = Vec::new();
    let mut error_code = String::new();
    let total_timeout = config.timeout_ms as u64;

    for chunk_indices in chunks {
        if abort_flag.load(Ordering::Acquire) != 0 {
            error_code = "PREEMPTED_BY_FOREGROUND".to_string();
            break;
        }
        let elapsed_so_far = start.elapsed().as_millis() as u64;
        if total_timeout > 0 && elapsed_so_far >= total_timeout {
            error_code = "TIMEOUT".to_string();
            break;
        }
        let rem_timeout = if total_timeout > 0 {
            total_timeout - elapsed_so_far
        } else {
            0
        };

        let chunk_sources: Vec<String> = chunk_indices.iter().map(|&i| lines[i].clone()).collect();
        let batch_budget = if spec.single_line_raw {
            let char_cap = (chunk_sources[0].chars().count() * 2 + 16).clamp(32, 80);
            let requested = if config.max_new_tokens > 0 {
                config.max_new_tokens as usize
            } else {
                char_cap
            };
            requested.min(char_cap)
        } else if config.max_new_tokens > 0 {
            config.max_new_tokens as usize
        } else {
            (chunk_sources.len() * 32).clamp(96, 384)
        };

        let suffix_body = if spec.single_line_raw {
            chunk_sources[0].replace(['\r', '\n'], " ").trim().to_string()
        } else {
            format_numbered_lines(&chunk_sources, spec.compact_delimiter)
        };
        let (raw_out, preempted) = match generate_with_kv_prefix_cache(
            session,
            &spec,
            &suffix_body,
            batch_budget,
            repeat_penalty,
            rem_timeout,
            abort_flag,
        ) {
            Ok(v) => v,
            Err(e) => {
                error_code = e;
                break;
            }
        };

        if preempted {
            error_code = "PREEMPTED_BY_FOREGROUND".to_string();
            break;
        }

        let mut parsed = if spec.single_line_raw {
            let cleaned = strip_think_tags(&raw_out).trim().to_string();
            vec![if cleaned.is_empty() { None } else { Some(cleaned) }]
        } else {
            parse_batch_lines_flexible(&raw_out, chunk_sources.len())
        };
        let bad_local_indices = if spec.single_line_raw {
            Vec::new()
        } else {
            find_indices_needing_recovery(&chunk_sources, &parsed)
        };

        for local_idx in bad_local_indices {
            if abort_flag.load(Ordering::Acquire) != 0 {
                error_code = "PREEMPTED_BY_FOREGROUND".to_string();
                break;
            }
            let elapsed_rec = start.elapsed().as_millis() as u64;
            if total_timeout > 0 && elapsed_rec >= total_timeout {
                error_code = "TIMEOUT".to_string();
                break;
            }
            let rec_rem_timeout = if total_timeout > 0 {
                total_timeout - elapsed_rec
            } else {
                0
            };
            let single_src = vec![chunk_sources[local_idx].clone()];
            let single_body = format_numbered_lines(&single_src, spec.compact_delimiter);
            let single_budget = batch_budget.min(96).max(32);
            if let Ok((single_raw, single_preempted)) = generate_with_kv_prefix_cache(
                session,
                &spec,
                &single_body,
                single_budget,
                repeat_penalty,
                rec_rem_timeout,
                abort_flag,
            ) {
                if single_preempted {
                    error_code = "PREEMPTED_BY_FOREGROUND".to_string();
                    break;
                }
                let recovered_text = clean_single_line_output(&single_raw, spec.compact_delimiter);
                if !recovered_text.is_empty() {
                    parsed[local_idx] = Some(recovered_text);
                    recovered_indices.push(chunk_indices[local_idx] as u32);
                }
            }
        }

        for (local_idx, orig_idx) in chunk_indices.iter().enumerate() {
            if let Some(Some(t)) = parsed.get(local_idx) {
                out_translations[*orig_idx] = t.clone();
            }
        }

        if !error_code.is_empty() {
            break;
        }
    }

    LlamaBatchResult {
        translations: out_translations,
        active_backend: session.backend.active_backend().to_string(),
        offloaded_layers: session.backend.offloaded_layers(),
        elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
        recovered_indices,
        error_code,
    }
}


// ============================================================================
// 7) 단위 테스트 (Crash Guard, KV 프리픽스 캐싱, 선점형 큐, 청크/단문 복구)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;

    struct MockStats {
        decode_calls: AtomicUsize,
        prefix_decodes: AtomicUsize,
        kv_clears: Vec<i32>,
    }

    struct MockModel {
        backend: String,
        offloaded: i32,
        abort_ptr: Option<*const AtomicI32>,
        stats: Arc<Mutex<MockStats>>,
        prompt_text_seen: String,
        step_sleep_ms: u64,
        simulate_collapse_on_batch: bool,
        vocab: Vec<String>,
        output_queue: Vec<i32>,
        out_cursor: usize,
    }

    unsafe impl Send for MockModel {}

    impl MockModel {
        fn new(
            backend: &str,
            stats: Arc<Mutex<MockStats>>,
            step_sleep_ms: u64,
            simulate_collapse_on_batch: bool,
        ) -> Self {
            // Token 0 = EOS, 1 = "あ", 2.. = pieces
            Self {
                backend: backend.to_string(),
                offloaded: if backend == "cpu" { 0 } else { 28 },
                abort_ptr: None,
                stats,
                prompt_text_seen: String::new(),
                step_sleep_ms,
                simulate_collapse_on_batch,
                vocab: vec![
                    "<eos>".to_string(),
                    "あ".to_string(),
                    "[1] 안녕\n".to_string(),
                    "[2] 고마워\n".to_string(),
                    "[1] 복구됨\n".to_string(),
                    "1| 안녕\n".to_string(),
                    "2| 고마워\n".to_string(),
                ],
                output_queue: Vec::new(),
                out_cursor: 0,
            }
        }
    }

    impl LlamaModelInstance for MockModel {
        fn active_backend(&self) -> &str {
            &self.backend
        }

        fn offloaded_layers(&self) -> i32 {
            self.offloaded
        }

        fn set_abort_flag(&mut self, abort_flag: Option<&AtomicI32>) {
            self.abort_ptr = abort_flag.map(|f| f as *const AtomicI32);
        }

        fn tokenize(&self, text: &str, _add_special: bool, _parse_special: bool) -> Result<Vec<i32>, String> {
            let count = text.chars().count().clamp(1, 32);
            let mut toks: Vec<i32> = (0..count).map(|i| 100 + i as i32).collect();
            if text.contains("[2]") || text.contains("2|") {
                toks[0] = 999; // marker: multi-line batch prompt
            }
            Ok(toks)
        }

        fn token_to_piece_bytes(&self, token: i32) -> Result<Vec<u8>, String> {
            Ok(self
                .vocab
                .get(token as usize)
                .map(|s| s.as_bytes().to_vec())
                .unwrap_or_default())
        }

        fn eos_token(&self) -> i32 {
            0
        }

        fn is_eog(&self, token: i32) -> bool {
            token == 0
        }

        fn kv_clear(&mut self, pos_min: i32) -> Result<(), String> {
            self.stats.lock().unwrap().kv_clears.push(pos_min);
            self.prompt_text_seen.clear();
            Ok(())
        }

        fn decode(&mut self, tokens: &[i32], pos_start: i32, logits_last_only: bool) -> Result<bool, String> {
            if self.step_sleep_ms > 0 {
                std::thread::sleep(Duration::from_millis(self.step_sleep_ms));
            }
            if let Some(ptr) = self.abort_ptr {
                let aborted = unsafe { (*ptr).load(Ordering::Acquire) != 0 };
                if aborted {
                    return Ok(false);
                }
            }
            let st = self.stats.lock().unwrap();
            st.decode_calls.fetch_add(1, Ordering::Relaxed);
            if pos_start == 0 && !logits_last_only && tokens.len() > 1 {
                st.prefix_decodes.fetch_add(1, Ordering::Relaxed);
            }
            if logits_last_only && tokens.len() > 1 {
                // Batch or single prompt suffix decode: configure synthetic output tokens
                self.out_cursor = 0;
                if tokens.len() == 1 {
                    self.output_queue = vec![0];
                } else if self.simulate_collapse_on_batch && tokens[0] == 999 {
                    // Simulate missing [2] in multi-line batch!
                    self.output_queue = vec![2, 0];
                } else if self.simulate_collapse_on_batch {
                    // Single line recovery
                    self.output_queue = vec![4, 0];
                } else {
                    self.output_queue = vec![2, 3, 0];
                }
            }
            Ok(true)
        }

        fn sample_greedy(&mut self, _recent_tokens: &[i32], _repeat_penalty: f32) -> Result<i32, String> {
            if self.out_cursor < self.output_queue.len() {
                let tok = self.output_queue[self.out_cursor];
                self.out_cursor += 1;
                Ok(tok)
            } else {
                Ok(0)
            }
        }
    }

    struct MockLoader {
        fail_backends: Vec<String>,
        stats: Arc<Mutex<MockStats>>,
        step_sleep_ms: u64,
        simulate_collapse_on_batch: bool,
    }

    impl LlamaBackendLoader for MockLoader {
        fn load_model(
            &self,
            _model_path: &Path,
            backend_pref: &str,
            _n_gpu_layers: i32,
            _n_ctx: u32,
            _n_threads: i32,
        ) -> Result<Box<dyn LlamaModelInstance>, String> {
            if self.fail_backends.iter().any(|b| b == backend_pref) {
                return Err(format!("mock load error on {backend_pref}"));
            }
            Ok(Box::new(MockModel::new(
                backend_pref,
                Arc::clone(&self.stats),
                self.step_sleep_ms,
                self.simulate_collapse_on_batch,
            )))
        }
    }

    fn temp_model_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "violet_llama_test_{name}_{}",
            now_epoch_ms()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("test_q4_0.gguf"), b"GGUF").unwrap();
        dir
    }

    #[test]
    fn test_chunk_lines_and_flexible_parsers() {
        let lines: Vec<String> = (0..12).map(|i| format!("おはよう{i}")).collect();
        // 1) max_batch_lines = 8
        let chunks = chunk_lines_by_limits(&lines, 8, 350, |_| 10);
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].len(), 8);
        assert_eq!(chunks[1].len(), 4);

        // 2) max_chunk_input_tokens = 350 forces smaller chunk on long lines
        let chunks_tok = chunk_lines_by_limits(&lines, 10, 350, |_| 120);
        assert_eq!(chunks_tok.len(), 6);
        assert_eq!(chunks_tok[0], vec![0, 1]);

        // 3) Both [1] and 1| delimiters + <think> stripping
        let parsed_bracket = parse_batch_lines_flexible("<think>\n</think>\n[1] 안녕\n[2] 잘 자", 2);
        assert_eq!(parsed_bracket, vec![Some("안녕".to_string()), Some("잘 자".to_string())]);

        let parsed_pipe = parse_batch_lines_flexible("1| 오케이\n2| 알겠어", 2);
        assert_eq!(parsed_pipe, vec![Some("오케이".to_string()), Some("알겠어".to_string())]);

        // 4) Collapse / missing / kana leak detection
        let sources = vec![
            "おはよう".to_string(),
            "ありがとう".to_string(),
            "行こう".to_string(),
            "バカ".to_string(),
        ];
        let partial = vec![
            Some("안녕".to_string()),
            None,                                  // missing
            Some("ああああああああああああ".to_string()), // repetition collapse + kana leak
            Some("안녕".to_string()),              // duplicate output for different source
        ];
        let bad = find_indices_needing_recovery(&sources, &partial);
        assert_eq!(bad, vec![0, 1, 2, 3]);
    }

    #[test]
    fn test_crash_guard_blacklist_and_3_tier_fallback() {
        let dir = temp_model_dir("crash_guard");
        let stats = Arc::new(Mutex::new(MockStats {
            decode_calls: AtomicUsize::new(0),
            prefix_decodes: AtomicUsize::new(0),
            kv_clears: Vec::new(),
        }));
        let loader = MockLoader {
            fail_backends: Vec::new(),
            stats,
            step_sleep_ms: 0,
            simulate_collapse_on_batch: false,
        };

        // Simulate crash during HTP init before 1-token dummy eval cleared attempting flag
        let model_path = dir.join("test_q4_0.gguf");
        let sim_err = load_model_with_fallback(
            &loader,
            &model_path,
            &dir,
            "auto",
            512,
            true,
            true,
            Some("Q4_0"),
            Some("htp"),
        );
        assert!(sim_err.is_err());
        let persisted = read_crash_guard(&dir);
        assert_eq!(persisted.attempting.as_deref(), Some("htp"));

        // Next run must detect attempting="htp", blacklist "htp", and fall back to "vulkan"
        let (inst, cg_after) = load_model_with_fallback(
            &loader,
            &model_path,
            &dir,
            "auto",
            512,
            true,
            true,
            Some("Q4_0"),
            None,
        )
        .expect("should fall back to vulkan");
        assert_eq!(inst.active_backend(), "vulkan");
        assert!(cg_after.attempting.is_none());
        assert!(cg_after.blacklisted_backends.contains(&"htp".to_string()));

        // Q4_K_M must skip HTP automatically without trying HTP
        let k_m_order = resolve_backend_candidates("auto", true, true, false, &[]);
        assert_eq!(k_m_order, vec!["vulkan".to_string(), "cpu".to_string()]);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_kv_prefix_cache_reused_across_pages_and_single_line_recovery() {
        let dir = temp_model_dir("kv_prefix");
        let stats = Arc::new(Mutex::new(MockStats {
            decode_calls: AtomicUsize::new(0),
            prefix_decodes: AtomicUsize::new(0),
            kv_clears: Vec::new(),
        }));
        let loader = MockLoader {
            fail_backends: vec!["htp".to_string()],
            stats: Arc::clone(&stats),
            step_sleep_ms: 0,
            simulate_collapse_on_batch: true,
        };
        let runtime = RunnerRuntime::new();
        let cfg = LlamaInferenceConfig {
            model_dir: dir.to_string_lossy().to_string(),
            gguf_filename: None,
            profile_id: "hymt_v1".to_string(),
            backend_pref: "auto".to_string(),
            priority: "foreground".to_string(),
            n_ctx: 512,
            max_new_tokens: 128,
            timeout_ms: 5000,
            max_batch_lines: 8,
            max_chunk_input_tokens: 350,
            repeat_penalty: 1.06,
            use_compact_prompt: false,
        };

        // Page 1: prefix decoded ONCE, index 1 missing in batch -> recovered via single line
        let res1 = execute_batch_internal(
            &runtime,
            &loader,
            &cfg,
            &["おはよう".to_string(), "ありがとう".to_string()],
            false,
            true,
        );
        assert_eq!(res1.active_backend, "vulkan");
        assert_eq!(res1.offloaded_layers, 28);
        assert_eq!(res1.recovered_indices, vec![1]);
        assert_eq!(res1.translations, vec!["안녕", "복구됨"]);
        assert_eq!(stats.lock().unwrap().prefix_decodes.load(Ordering::Relaxed), 1);

        // Page 2: same profile -> KV prefix MUST be reused (prefix_decodes stays 1)
        let _res2 = execute_batch_internal(
            &runtime,
            &loader,
            &cfg,
            &["行こう".to_string(), "待って".to_string()],
            false,
            true,
        );
        assert_eq!(stats.lock().unwrap().prefix_decodes.load(Ordering::Relaxed), 1);

        // Idle unload test
        runtime.last_used_ms.store(1, Ordering::Release);
        assert!(runtime.unload_if_idle(10));
        assert!(!runtime.unload_now());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_foreground_preempts_active_prefetch_within_one_token() {
        let dir = temp_model_dir("preempt");
        let stats = Arc::new(Mutex::new(MockStats {
            decode_calls: AtomicUsize::new(0),
            prefix_decodes: AtomicUsize::new(0),
            kv_clears: Vec::new(),
        }));
        let loader = Arc::new(MockLoader {
            fail_backends: Vec::new(),
            stats,
            step_sleep_ms: 25,
            simulate_collapse_on_batch: false,
        });
        let runtime = Arc::new(RunnerRuntime::new());

        let prefetch_cfg = LlamaInferenceConfig {
            model_dir: dir.to_string_lossy().to_string(),
            gguf_filename: None,
            profile_id: "qwen3_compact".to_string(),
            backend_pref: "cpu".to_string(),
            priority: "prefetch".to_string(),
            n_ctx: 512,
            max_new_tokens: 128,
            timeout_ms: 5000,
            max_batch_lines: 8,
            max_chunk_input_tokens: 350,
            repeat_penalty: 1.06,
            use_compact_prompt: true,
        };
        let mut fg_cfg = prefetch_cfg.clone();
        fg_cfg.priority = "foreground".to_string();

        let rt_bg = Arc::clone(&runtime);
        let ld_bg = Arc::clone(&loader);
        let bg_handle = std::thread::spawn(move || {
            execute_batch_internal(
                &rt_bg,
                ld_bg.as_ref(),
                &prefetch_cfg,
                &["A".to_string(), "B".to_string()],
                false,
                false,
            )
        });

        // Wait briefly so prefetch enters decode, then launch foreground
        std::thread::sleep(Duration::from_millis(35));
        let fg_res = execute_batch_internal(
            &runtime,
            loader.as_ref(),
            &fg_cfg,
            &["C".to_string(), "D".to_string()],
            false,
            false,
        );
        let bg_res = bg_handle.join().unwrap();

        assert_eq!(bg_res.error_code, "PREEMPTED_BY_FOREGROUND");
        assert!(fg_res.error_code.is_empty());
        assert_eq!(fg_res.active_backend, "cpu");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_hymt_official_single_prompt_spec_and_execution() {
        let spec = build_prompt_spec("hymt_official_single", false);
        assert!(spec.single_line_raw);
        assert!(!spec.compact_delimiter);
        assert!(spec.prefix.contains("Translate the following segment into Korean, without additional explanation.\n\n"));
        assert_eq!(spec.suffix_tail, "<｜hy_Assistant｜>");

        let dir = temp_model_dir("official_single");
        let stats = Arc::new(Mutex::new(MockStats {
            decode_calls: AtomicUsize::new(0),
            prefix_decodes: AtomicUsize::new(0),
            kv_clears: Vec::new(),
        }));
        let loader = MockLoader {
            fail_backends: vec!["htp".to_string()],
            stats: Arc::clone(&stats),
            step_sleep_ms: 0,
            simulate_collapse_on_batch: true,
        };
        let runtime = RunnerRuntime::new();
        let cfg = LlamaInferenceConfig {
            model_dir: dir.to_string_lossy().to_string(),
            gguf_filename: None,
            profile_id: "hymt_official_single".to_string(),
            backend_pref: "cpu".to_string(),
            priority: "foreground".to_string(),
            n_ctx: 512,
            max_new_tokens: 96,
            timeout_ms: 5000,
            max_batch_lines: 8,
            max_chunk_input_tokens: 350,
            repeat_penalty: 1.06,
            use_compact_prompt: false,
        };

        let res = execute_batch_internal(
            &runtime,
            &loader,
            &cfg,
            &["おはよう".to_string(), "ありがとう".to_string()],
            false,
            false,
        );
        assert!(res.error_code.is_empty());
        // Single-line raw preserves output verbatim without stripping or numbered recovery
        assert_eq!(res.translations, vec!["[1] 복구됨", "[1] 복구됨"]);
        assert!(res.recovered_indices.is_empty());
        // Prefix decoded exactly ONCE across both single-line inferences
        assert_eq!(stats.lock().unwrap().prefix_decodes.load(Ordering::Relaxed), 1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    struct SpecMockModel {
        vocab: Vec<String>,
        /// Maps KV token sequence length (after prompt) -> predicted next token
        predictions: Vec<i32>,
        prompt_len: usize,
        kv_len: usize,
        last_batch_positions: Vec<usize>,
        decode_calls: Arc<AtomicUsize>,
    }

    impl SpecMockModel {
        fn new(predictions: Vec<i32>, decode_calls: Arc<AtomicUsize>) -> Self {
            Self {
                vocab: vec![
                    "<eos>".to_string(),
                    "안".to_string(),
                    "녕".to_string(),
                    "하".to_string(),
                    "세".to_string(),
                    "요".to_string(),
                    "!".to_string(),
                    "틀".to_string(),
                ],
                predictions,
                prompt_len: 0,
                kv_len: 0,
                last_batch_positions: Vec::new(),
                decode_calls,
            }
        }
    }

    impl LlamaModelInstance for SpecMockModel {
        fn active_backend(&self) -> &str {
            "mock"
        }
        fn offloaded_layers(&self) -> i32 {
            0
        }
        fn set_abort_flag(&mut self, _abort_flag: Option<&AtomicI32>) {}
        fn tokenize(&self, text: &str, _add_special: bool, _parse_special: bool) -> Result<Vec<i32>, String> {
            let n = text.chars().count().clamp(1, 8);
            Ok((0..n).map(|i| 100 + i as i32).collect())
        }
        fn token_to_piece_bytes(&self, token: i32) -> Result<Vec<u8>, String> {
            Ok(self
                .vocab
                .get(token as usize)
                .map(|s| s.as_bytes().to_vec())
                .unwrap_or_default())
        }
        fn eos_token(&self) -> i32 {
            0
        }
        fn is_eog(&self, token: i32) -> bool {
            token == 0
        }
        fn kv_clear(&mut self, pos_min: i32) -> Result<(), String> {
            self.kv_len = (pos_min.max(0) as usize).min(self.kv_len);
            Ok(())
        }
        fn decode(&mut self, tokens: &[i32], pos_start: i32, logits_last_only: bool) -> Result<bool, String> {
            self.decode_calls.fetch_add(1, Ordering::Relaxed);
            if pos_start > 0 && logits_last_only && tokens.len() > 1 {
                self.prompt_len = pos_start as usize + tokens.len();
            }
            self.kv_len = pos_start as usize + tokens.len();
            self.last_batch_positions = (0..tokens.len())
                .map(|i| pos_start as usize + i + 1)
                .collect();
            Ok(true)
        }
        fn sample_greedy(&mut self, _recent_tokens: &[i32], _repeat_penalty: f32) -> Result<i32, String> {
            let gen_idx = self.kv_len.saturating_sub(self.prompt_len);
            Ok(self.predictions.get(gen_idx).copied().unwrap_or(0))
        }
        fn supports_sample_greedy_ith(&self) -> bool {
            true
        }
        fn sample_greedy_ith(
            &mut self,
            batch_idx: i32,
            _recent_tokens: &[i32],
            _repeat_penalty: f32,
        ) -> Result<i32, String> {
            let pos_after = if batch_idx < 0 {
                self.kv_len
            } else {
                self.last_batch_positions[batch_idx as usize]
            };
            let gen_idx = pos_after.saturating_sub(self.prompt_len);
            Ok(self.predictions.get(gen_idx).copied().unwrap_or(0))
        }
    }

    #[test]
    fn test_speculative_decoding_matches_target_bit_for_bit_on_full_and_partial_accept() {
        let spec = build_prompt_spec("hymt_official_single", false);
        let abort = AtomicI32::new(0);
        // Target sequence: "안녕하세요!" -> [1, 2, 3, 4, 5, 6, 0]
        let target_seq = vec![1, 2, 3, 4, 5, 6, 0];

        // Case 1: Perfect draft (100% match) -> should decode far fewer target calls than 7
        let target_calls_full = Arc::new(AtomicUsize::new(0));
        let draft_calls_full = Arc::new(AtomicUsize::new(0));
        let mut session_full = LlamaSessionState {
            model_path: PathBuf::from("target.gguf"),
            profile_id: "hymt_official_single".to_string(),
            requested_backend_pref: "cpu".to_string(),
            n_ctx: 512,
            backend: Box::new(SpecMockModel::new(target_seq.clone(), Arc::clone(&target_calls_full))),
            cached_prefix_key: String::new(),
            cached_prefix_tokens: Vec::new(),
            draft_backend: Some(Box::new(SpecMockModel::new(
                target_seq.clone(),
                Arc::clone(&draft_calls_full),
            ))),
            draft_cached_prefix_key: String::new(),
            draft_max_tokens: 4,
        };
        let (out_full, preempted) = generate_with_kv_prefix_cache(
            &mut session_full,
            &spec,
            "こんにちは",
            32,
            1.0,
            5000,
            &abort,
        )
        .unwrap();
        assert!(!preempted);
        assert_eq!(out_full, "안녕하세요!");
        // Prefix (1) + suffix (1) + 2 verify passes = 4 total target decodes (vs 8 without spec!)
        assert!(target_calls_full.load(Ordering::Relaxed) <= 4);

        // Case 2: Partially wrong draft (diverges at gen_idx=2 and gen_idx=4) -> output STILL 100% identical
        let target_calls_part = Arc::new(AtomicUsize::new(0));
        let draft_calls_part = Arc::new(AtomicUsize::new(0));
        let noisy_draft_seq = vec![1, 2, 7, 4, 7, 6, 0];
        let mut session_part = LlamaSessionState {
            model_path: PathBuf::from("target.gguf"),
            profile_id: "hymt_official_single".to_string(),
            requested_backend_pref: "cpu".to_string(),
            n_ctx: 512,
            backend: Box::new(SpecMockModel::new(target_seq.clone(), Arc::clone(&target_calls_part))),
            cached_prefix_key: String::new(),
            cached_prefix_tokens: Vec::new(),
            draft_backend: Some(Box::new(SpecMockModel::new(
                noisy_draft_seq,
                Arc::clone(&draft_calls_part),
            ))),
            draft_cached_prefix_key: String::new(),
            draft_max_tokens: 4,
        };
        let (out_part, preempted_part) = generate_with_kv_prefix_cache(
            &mut session_part,
            &spec,
            "こんにちは",
            32,
            1.0,
            5000,
            &abort,
        )
        .unwrap();
        assert!(!preempted_part);
        assert_eq!(out_part, "안녕하세요!");
    }
}
