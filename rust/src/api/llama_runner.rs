// This source code is a part of Project Violet.
// Copyright (C) 2020-2026. violet-team. Licensed under the Apache-2.0 License.
//
// `llama.cpp` 단일 네이티브 런타임 FFI 래퍼 (`dlopen` 동적 로드 기반).
// - `libloading`으로 `libllama_violet_shim.so` / `libllama.so`를 동적 로드하여 `libc++_shared.so` 및
//   `ort` 정적 링크 충돌을 방지하고 Hexagon DSP용 `ADSP_LIBRARY_PATH`를 자동 설정합니다.
// - 3단 백엔드 폴백(htp -> vulkan -> cpu) + Crash Guard(`attempting=<backend>` 영속화 및 1토큰 더미 검증)
// - 단일 모델 상주, `n_ctx`(기본 512 / 최대 1024), 유휴 60초 언로드 훅, KV 프리픽스 캐싱,
//   포그라운드 우선순위 선점형 직렬 큐(1토큰 내 prefetch 즉시 중단), 배치 청크 분할 및 단문 복구.


use std::path::Path;
use std::sync::OnceLock;
use std::sync::atomic::Ordering;

use serde::{Deserialize, Serialize};

use crate::api::device_probe::{DeviceCapabilityInfo, probe_device_capabilities_sync};
use crate::llama_core::{
    CrashGuardState, DEFAULT_IDLE_UNLOAD_MS, DEFAULT_MAX_BATCH_LINES,
    DEFAULT_MAX_CHUNK_INPUT_TOKENS, DEFAULT_N_CTX, DEFAULT_REPEAT_PENALTY, NativeShimLoader,
    crash_guard_path, execute_batch_internal, global_runtime, now_epoch_ms, read_crash_guard,
};

/// `llama.cpp` 배치 번역 결과 (FRB 직렬화 계약)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlamaBatchResult {
    pub translations: Vec<String>,
    pub active_backend: String,
    pub offloaded_layers: i32,
    pub elapsed_ms: f64,
    pub recovered_indices: Vec<u32>,
    pub error_code: String,
}

/// 확장 설정이 포함된 배치 추론 요청
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlamaInferenceConfig {
    pub model_dir: String,
    pub gguf_filename: Option<String>,
    pub profile_id: String,
    pub backend_pref: String,
    pub priority: String,
    pub n_ctx: u32,
    pub max_new_tokens: u32,
    pub timeout_ms: u32,
    pub max_batch_lines: u32,
    pub max_chunk_input_tokens: u32,
    pub repeat_penalty: f32,
    pub use_compact_prompt: bool,
}

/// 현재 상주 세션 및 Crash Guard 상태 스냅샷
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlamaRunnerStatus {
    pub is_loaded: bool,
    pub model_path: String,
    pub active_backend: String,
    pub offloaded_layers: i32,
    pub n_ctx: u32,
    pub cached_prefix_tokens: u32,
    pub idle_ms: u64,
    pub blacklisted_backends: Vec<String>,
    pub attempting_backend: Option<String>,
}


// ============================================================================
// 6) Flutter Rust Bridge 공개 API
// ============================================================================

/// 페이지 단위 만화 대사 번역 (Plan Section 3.2 표준 계약)
pub fn run_llama_jako_batch(
    model_dir: String,
    profile_id: String,
    lines: Vec<String>,
    backend_pref: String,
    priority: String,
    max_new_tokens: u32,
    timeout_ms: u32,
) -> LlamaBatchResult {
    let config = LlamaInferenceConfig {
        model_dir,
        gguf_filename: None,
        profile_id,
        backend_pref,
        priority,
        n_ctx: DEFAULT_N_CTX,
        max_new_tokens,
        timeout_ms,
        max_batch_lines: DEFAULT_MAX_BATCH_LINES,
        max_chunk_input_tokens: DEFAULT_MAX_CHUNK_INPUT_TOKENS,
        repeat_penalty: DEFAULT_REPEAT_PENALTY,
        use_compact_prompt: false,
    };
    run_llama_jako_batch_configured(config, lines)
}

static CACHED_DEVICE_CAPS: OnceLock<DeviceCapabilityInfo> = OnceLock::new();

/// 세부 파라미터(`n_ctx`, `use_compact_prompt`, 청크 상한 등) 지정 배치 번역
pub fn run_llama_jako_batch_configured(
    config: LlamaInferenceConfig,
    lines: Vec<String>,
) -> LlamaBatchResult {
    let runtime = global_runtime();
    runtime.ensure_idle_watchdog();
    let caps = CACHED_DEVICE_CAPS.get_or_init(probe_device_capabilities_sync);
    let loader = NativeShimLoader {};
    execute_batch_internal(
        runtime,
        &loader,
        &config,
        &lines,
        caps.supports_htp,
        caps.supports_vulkan,
    )
}

/// 현재 상주 중인 `llama.cpp` 모델 및 KV 캐시 즉시 해제
#[flutter_rust_bridge::frb(sync)]
pub fn unload_llama_model_sync() -> bool {
    global_runtime().unload_now()
}

/// 유휴 시간이 `idle_ms`(기본 60,000ms) 이상 경과한 경우 모델 안전 언로드
#[flutter_rust_bridge::frb(sync)]
pub fn unload_llama_if_idle_sync(idle_ms: u64) -> bool {
    let threshold = if idle_ms == 0 {
        DEFAULT_IDLE_UNLOAD_MS
    } else {
        idle_ms
    };
    global_runtime().unload_if_idle(threshold)
}

/// 앱 백그라운드 전환 훅 (`AppLifecycleState.paused`/`inactive` 시 호출)
#[flutter_rust_bridge::frb(sync)]
pub fn notify_llama_app_background_sync() -> bool {
    global_runtime().unload_if_idle(DEFAULT_IDLE_UNLOAD_MS)
}

/// 현재 런타임 및 Crash Guard 상태 조회
#[flutter_rust_bridge::frb(sync)]
pub fn get_llama_runner_status_sync(state_dir: String) -> LlamaRunnerStatus {
    let runtime = global_runtime();
    let cg = if state_dir.trim().is_empty() {
        CrashGuardState::default()
    } else {
        read_crash_guard(Path::new(&state_dir))
    };

    let last = runtime.last_used_ms.load(Ordering::Acquire);
    let idle_ms = if last == 0 {
        0
    } else {
        now_epoch_ms().saturating_sub(last)
    };

    if let Ok(guard) = runtime.session.lock() {
        if let Some(ref s) = *guard {
            return LlamaRunnerStatus {
                is_loaded: true,
                model_path: s.model_path.to_string_lossy().to_string(),
                active_backend: s.backend.active_backend().to_string(),
                offloaded_layers: s.backend.offloaded_layers(),
                n_ctx: s.n_ctx,
                cached_prefix_tokens: s.cached_prefix_tokens.len() as u32,
                idle_ms,
                blacklisted_backends: cg.blacklisted_backends,
                attempting_backend: cg.attempting,
            };
        }
    }

    LlamaRunnerStatus {
        is_loaded: false,
        model_path: String::new(),
        active_backend: "none".to_string(),
        offloaded_layers: 0,
        n_ctx: 0,
        cached_prefix_tokens: 0,
        idle_ms,
        blacklisted_backends: cg.blacklisted_backends,
        attempting_backend: cg.attempting,
    }
}

/// Crash Guard 블랙리스트 초기화
#[flutter_rust_bridge::frb(sync)]
pub fn reset_llama_crash_guard_sync(state_dir: String) -> bool {
    let path = crash_guard_path(Path::new(&state_dir));
    if path.exists() {
        std::fs::remove_file(path).is_ok()
    } else {
        true
    }
}

