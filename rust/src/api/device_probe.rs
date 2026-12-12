// This source code is a part of Project Violet.
// Copyright (C) 2020-2026. violet-team. Licensed under the Apache-2.0 License.
//
// 기기 하드웨어(SoC, RAM, Hexagon DSP, Vulkan 1.2+, ARM dotprod/i8mm) 자동 판별 모듈.

use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

use crate::device_probe_core::probe_device_capabilities_uncached;

/// 기기 하드웨어 역량 및 추천 번역 티어/백엔드 진단 결과
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DeviceCapabilityInfo {
    pub soc_model: String,
    pub soc_manufacturer: String,
    pub hardware_platform: String,
    pub total_ram_mb: u64,
    pub supports_htp: bool,
    pub htp_generation: String,
    pub supports_vulkan: bool,
    pub vulkan_api_version: String,
    pub vulkan_device_name: String,
    pub supports_dotprod: bool,
    pub supports_i8mm: bool,
    pub recommended_tier: String,
    pub recommended_backend: String,
    pub available_backends: Vec<String>,
    pub diagnostic_note: String,
}

static DEVICE_CAPABILITY_CACHE: OnceLock<DeviceCapabilityInfo> = OnceLock::new();

/// 기기 하드웨어 역량 조회 (프로세스당 1회 캐싱)
#[flutter_rust_bridge::frb(sync)]
pub fn probe_device_capabilities_sync() -> DeviceCapabilityInfo {
    DEVICE_CAPABILITY_CACHE
        .get_or_init(probe_device_capabilities_uncached)
        .clone()
}

/// 캐시를 우회해 기기 역량을 즉시 재측정 (네이티브 라이브러리 동적 설치 직후 진단용)
#[flutter_rust_bridge::frb(sync)]
pub fn refresh_device_capabilities_sync() -> DeviceCapabilityInfo {
    probe_device_capabilities_uncached()
}

