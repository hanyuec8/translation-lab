// This source code is a part of Project Violet.
// Copyright (C) 2020-2026. violet-team. Licensed under the Apache-2.0 License.
//
// 기기 하드웨어(SoC, RAM, Hexagon DSP, Vulkan 1.2+, ARM dotprod/i8mm) 자동 판별 모듈.
// - 앱 최초 진입 시 1회 캐싱되어 티어 1(HY-MT1.5-1.8B) vs 티어 2(Qwen3-0.6B) 및
//   기본 가속 백엔드(htp -> vulkan -> cpu) 라우팅 기준을 제공합니다.

use std::ffi::{CStr, c_char, c_void};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

const TIER1_MIN_RAM_MB: u64 = 6800; // Android 8GB 기기의 MemTotal 실측치(~7,300~7,700 MB) 반영
const VK_API_VERSION_1_2: u32 = (1 << 22) | (2 << 12);

/// 기기 하드웨어 역량 및 추천 번역 티어/백엔드 진단 결과
pub(crate) use crate::api::device_probe::DeviceCapabilityInfo;

pub(crate) fn probe_device_capabilities_uncached() -> DeviceCapabilityInfo {
    let sys = read_system_identity();
    let total_ram_mb = read_total_ram_mb();
    let native_lib_dir = discover_native_lib_dir();

    let htp_gen = classify_snapdragon_htp_gen(&sys.soc_model, &sys.hardware_platform)
        .unwrap_or_default();
    let has_dsp_libs = check_hexagon_dsp_available(native_lib_dir.as_deref());
    let supports_htp = !htp_gen.is_empty() && has_dsp_libs;

    let vk = probe_vulkan_1_2();
    let supports_vulkan = vk.supports_1_2;

    let (recommended_tier, recommended_backend, available_backends, note) =
        recommend_tier_and_backends(
            &sys.soc_model,
            total_ram_mb,
            supports_htp,
            &htp_gen,
            has_dsp_libs,
            supports_vulkan,
            &vk.api_version,
        );

    DeviceCapabilityInfo {
        soc_model: sys.soc_model,
        soc_manufacturer: sys.soc_manufacturer,
        hardware_platform: sys.hardware_platform,
        total_ram_mb,
        supports_htp,
        htp_generation: htp_gen,
        supports_vulkan,
        vulkan_api_version: vk.api_version,
        vulkan_device_name: vk.device_name,
        supports_dotprod: sys.supports_dotprod,
        supports_i8mm: sys.supports_i8mm,
        recommended_tier,
        recommended_backend,
        available_backends,
        diagnostic_note: note,
    }
}

struct SystemIdentity {
    soc_model: String,
    soc_manufacturer: String,
    hardware_platform: String,
    supports_dotprod: bool,
    supports_i8mm: bool,
}

#[derive(Default)]
struct VulkanProbeResult {
    supports_1_2: bool,
    api_version: String,
    device_name: String,
}

fn read_system_identity() -> SystemIdentity {
    let mut soc_model = get_android_prop("ro.soc.model");
    let mut soc_manufacturer = get_android_prop("ro.soc.manufacturer");
    let mut hardware_platform = get_android_prop("ro.board.platform");
    if hardware_platform.is_empty() {
        hardware_platform = get_android_prop("ro.hardware");
    }

    let cpuinfo = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let parsed_cpu = parse_cpuinfo(&cpuinfo);

    if soc_model.is_empty() {
        soc_model = get_android_prop("ro.hardware.chipname");
    }
    if soc_model.is_empty() {
        soc_model = parsed_cpu.hardware;
    }
    if soc_model.is_empty() {
        soc_model = std::env::var("PROCESSOR_IDENTIFIER")
            .unwrap_or_else(|_| std::env::consts::ARCH.to_string());
    }
    if soc_manufacturer.is_empty() {
        soc_manufacturer = infer_soc_manufacturer(&soc_model, &hardware_platform);
    }

    #[allow(unused_mut)]
    let mut supports_dotprod = parsed_cpu.supports_dotprod;
    #[allow(unused_mut)]
    let mut supports_i8mm = parsed_cpu.supports_i8mm;
    #[cfg(all(target_os = "android", target_arch = "aarch64"))]
    {
        let (hw_dot, hw_i8mm) = read_aarch64_hwcap_flags();
        supports_dotprod |= hw_dot;
        supports_i8mm |= hw_i8mm;
    }

    SystemIdentity {
        soc_model,
        soc_manufacturer,
        hardware_platform,
        supports_dotprod,
        supports_i8mm,
    }
}

#[derive(Default, PartialEq, Eq)]
struct ParsedCpuInfo {
    hardware: String,
    supports_dotprod: bool,
    supports_i8mm: bool,
}

fn parse_cpuinfo(content: &str) -> ParsedCpuInfo {
    let mut out = ParsedCpuInfo::default();
    for line in content.lines() {
        let Some((k, v)) = line.split_once(':') else {
            continue;
        };
        let key = k.trim().to_ascii_lowercase();
        let val = v.trim();
        if (key == "hardware" || key == "model name") && out.hardware.is_empty() && !val.is_empty()
        {
            out.hardware = val.to_string();
        } else if key == "features" || key == "flags" {
            for feat in val.split_whitespace() {
                if feat.eq_ignore_ascii_case("asimddp") {
                    out.supports_dotprod = true;
                } else if feat.eq_ignore_ascii_case("i8mm") {
                    out.supports_i8mm = true;
                }
            }
        }
    }
    out
}

#[cfg(all(target_os = "android", target_arch = "aarch64"))]
fn read_aarch64_hwcap_flags() -> (bool, bool) {
    // AT_HWCAP = 16, AT_HWCAP2 = 26 on Linux/Android
    // HWCAP_ASIMDDP = 1 << 20, HWCAP2_I8MM = 1 << 13
    unsafe {
        let hwcap = libc::getauxval(16);
        let hwcap2 = libc::getauxval(26);
        ((hwcap & (1 << 20)) != 0, (hwcap2 & (1 << 13)) != 0)
    }
}

fn get_android_prop(name: &str) -> String {
    #[cfg(target_os = "android")]
    {
        if let Some(val) = query_android_system_property(name) {
            if !val.is_empty() {
                return val;
            }
        }
        if let Ok(output) = std::process::Command::new("getprop").arg(name).output() {
            if output.status.success() {
                let s = String::from_utf8_lossy(&output.stdout).trim().to_string();
                if !s.is_empty() {
                    return s;
                }
            }
        }
    }
    let _ = name;
    String::new()
}

#[cfg(target_os = "android")]
fn query_android_system_property(name: &str) -> Option<String> {
    use std::ffi::CString;
    type SysPropGetFn = unsafe extern "C" fn(*const c_char, *mut c_char) -> i32;

    let cname = CString::new(name).ok()?;
    let sym_name = b"__system_property_get\0";
    unsafe {
        let ptr = libc::dlsym(libc::RTLD_DEFAULT, sym_name.as_ptr() as *const c_char);
        if ptr.is_null() {
            return None;
        }
        let func: SysPropGetFn = std::mem::transmute(ptr);
        let mut buf = [0u8; 128];
        let len = func(cname.as_ptr(), buf.as_mut_ptr() as *mut c_char);
        if len <= 0 {
            return None;
        }
        let n = (len as usize).min(buf.len() - 1);
        Some(String::from_utf8_lossy(&buf[..n]).trim().to_string())
    }
}

fn infer_soc_manufacturer(soc_model: &str, platform: &str) -> String {
    let combined = format!("{soc_model} {platform}").to_ascii_lowercase();
    if combined.contains("sm8")
        || combined.contains("sm7")
        || combined.contains("qcom")
        || combined.contains("qualcomm")
        || combined.contains("kalama")
        || combined.contains("pineapple")
        || combined.contains("sun")
    {
        "Qualcomm".to_string()
    } else if combined.contains("exynos") || combined.contains("s5e") || combined.contains("erd") {
        "Samsung".to_string()
    } else if combined.contains("mt6") || combined.contains("dimensity") || combined.contains("mediatek") {
        "MediaTek".to_string()
    } else if combined.contains("tensor") || combined.contains("gs") {
        "Google".to_string()
    } else {
        "Unknown".to_string()
    }
}

fn read_total_ram_mb() -> u64 {
    if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
        if let Some(mb) = parse_meminfo_total_mb(&meminfo) {
            return mb;
        }
    }
    #[cfg(target_os = "windows")]
    {
        if let Some(mb) = read_windows_total_ram_mb() {
            return mb;
        }
    }
    0
}

fn parse_meminfo_total_mb(content: &str) -> Option<u64> {
    for line in content.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            let kb_str = rest.split_whitespace().next()?;
            if let Ok(kb) = kb_str.parse::<u64>() {
                return Some(kb / 1024);
            }
        }
    }
    None
}

#[cfg(target_os = "windows")]
fn read_windows_total_ram_mb() -> Option<u64> {
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }

    type GlobalMemoryStatusExFn = unsafe extern "system" fn(*mut MemoryStatusEx) -> i32;

    let lib = unsafe { libloading::Library::new("kernel32.dll").ok()? };
    let func: libloading::Symbol<GlobalMemoryStatusExFn> =
        unsafe { lib.get(b"GlobalMemoryStatusEx\0").ok()? };

    let mut status = MemoryStatusEx {
        dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };
    let ok = unsafe { func(&mut status) };
    if ok != 0 && status.ull_total_phys > 0 {
        Some(status.ull_total_phys / (1024 * 1024))
    } else {
        None
    }
}

/// 앱 자신의 `nativeLibraryDir` 경로를 `/proc/self/maps`에서 추출
pub(crate) fn discover_native_lib_dir() -> Option<PathBuf> {
    let maps = std::fs::read_to_string("/proc/self/maps").ok()?;
    for line in maps.lines() {
        let Some(path_part) = line.split_whitespace().last() else {
            continue;
        };
        if !path_part.starts_with('/') {
            continue;
        }
        if path_part.contains("librust_lib_translation_lab_v2.so")
            || path_part.contains("libllama")
            || path_part.contains("libflutter.so")
        {
            if let Some(parent) = Path::new(path_part).parent() {
                return Some(parent.to_path_buf());
            }
        }
    }
    None
}

/// Snapdragon 8 Gen 2 (`SM8550`) / 8 Gen 3 (`SM8650`) / 8 Elite (`SM8750`) 이상 판별
pub(crate) fn classify_snapdragon_htp_gen(soc_model: &str, platform: &str) -> Option<String> {
    let soc_u = soc_model.trim().to_ascii_uppercase();
    let plat_l = platform.trim().to_ascii_lowercase();

    if soc_u.contains("SM8550") || plat_l == "kalama" {
        return Some("V73".to_string());
    }
    if soc_u.contains("SM8650") || plat_l == "pineapple" {
        return Some("V75".to_string());
    }
    if soc_u.contains("SM8750") || plat_l == "sun" {
        return Some("V79".to_string());
    }
    if soc_u.contains("SM8850") || soc_u.contains("SM8950") {
        return Some("V81".to_string());
    }
    // Generic SM8xxx >= 8550 check (e.g., SM8550P, SM8650-AB, SM8750-AC)
    if let Some(pos) = soc_u.find("SM8") {
        let digits: String = soc_u[pos + 2..]
            .chars()
            .take_while(|c| c.is_ascii_digit())
            .collect();
        if let Ok(num) = digits.parse::<u32>() {
            if num >= 8750 {
                return Some("V79".to_string());
            } else if num >= 8650 {
                return Some("V75".to_string());
            } else if num >= 8550 {
                return Some("V73".to_string());
            }
        }
    }
    None
}

fn check_hexagon_dsp_available(native_lib_dir: Option<&Path>) -> bool {
    let dsp_nodes = [
        "/dev/cdsprpc",
        "/dev/adsprpc-smd",
        "/vendor/lib64/libcdsprpc.so",
        "/system/vendor/lib64/libcdsprpc.so",
        "/vendor/lib64/libadsprpc.so",
    ];
    let has_system_dsp = dsp_nodes.iter().any(|p| Path::new(p).exists());

    if let Some(dir) = native_lib_dir {
        let has_qnn_bundle = dir.join("libggml-hexagon.so").exists()
            || dir.join("libQnnHtp.so").exists();
        if has_qnn_bundle && has_system_dsp {
            return true;
        }
        // APK에 QNN 번들이 아직 없더라도 시스템 FastRPC 드라이버가 존재하면 하드웨어 지원 여부는 별도 확인
        if has_qnn_bundle {
            return true;
        }
    }
    has_system_dsp
}

fn probe_vulkan_1_2() -> VulkanProbeResult {
    let lib_candidates = if cfg!(target_os = "windows") {
        vec!["vulkan-1.dll"]
    } else if cfg!(target_os = "macos") {
        vec!["libvulkan.1.dylib", "libMoltenVK.dylib"]
    } else {
        vec!["libvulkan.so.1", "libvulkan.so"]
    };

    for name in lib_candidates {
        if let Some(res) = probe_vulkan_from_lib(name) {
            return res;
        }
    }
    VulkanProbeResult::default()
}

fn probe_vulkan_from_lib(lib_name: &str) -> Option<VulkanProbeResult> {
    #[repr(C)]
    struct VkApplicationInfo {
        s_type: u32,
        p_next: *const c_void,
        p_application_name: *const c_char,
        application_version: u32,
        p_engine_name: *const c_char,
        engine_version: u32,
        api_version: u32,
    }

    #[repr(C)]
    struct VkInstanceCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
        p_application_info: *const VkApplicationInfo,
        enabled_layer_count: u32,
        pp_enabled_layer_names: *const *const c_char,
        enabled_extension_count: u32,
        pp_enabled_extension_names: *const *const c_char,
    }

    type VkEnumerateInstanceVersionFn = unsafe extern "system" fn(*mut u32) -> i32;
    type VkCreateInstanceFn =
        unsafe extern "system" fn(*const VkInstanceCreateInfo, *const c_void, *mut *mut c_void) -> i32;
    type VkDestroyInstanceFn = unsafe extern "system" fn(*mut c_void, *const c_void);
    type VkEnumeratePhysicalDevicesFn =
        unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut c_void) -> i32;
    type VkGetPhysicalDevicePropertiesFn = unsafe extern "system" fn(*mut c_void, *mut u8);

    let lib = unsafe { libloading::Library::new(lib_name).ok()? };

    let instance_api_ver = unsafe {
        if let Ok(sym) = lib.get::<VkEnumerateInstanceVersionFn>(b"vkEnumerateInstanceVersion\0") {
            let mut ver = 0u32;
            if sym(&mut ver) == 0 {
                ver
            } else {
                0
            }
        } else {
            // Vulkan 1.0 loader without vkEnumerateInstanceVersion
            1 << 22
        }
    };

    let create_instance: libloading::Symbol<VkCreateInstanceFn> =
        unsafe { lib.get(b"vkCreateInstance\0").ok()? };
    let destroy_instance: libloading::Symbol<VkDestroyInstanceFn> =
        unsafe { lib.get(b"vkDestroyInstance\0").ok()? };
    let enum_phys: libloading::Symbol<VkEnumeratePhysicalDevicesFn> =
        unsafe { lib.get(b"vkEnumeratePhysicalDevices\0").ok()? };
    let get_props: libloading::Symbol<VkGetPhysicalDevicePropertiesFn> =
        unsafe { lib.get(b"vkGetPhysicalDeviceProperties\0").ok()? };

    let app_name = b"violet_probe\0";
    let app_info = VkApplicationInfo {
        s_type: 0, // VK_STRUCTURE_TYPE_APPLICATION_INFO
        p_next: std::ptr::null(),
        p_application_name: app_name.as_ptr() as *const c_char,
        application_version: 1,
        p_engine_name: app_name.as_ptr() as *const c_char,
        engine_version: 1,
        api_version: if instance_api_ver >= VK_API_VERSION_1_2 {
            VK_API_VERSION_1_2
        } else {
            1 << 22
        },
    };
    let create_info = VkInstanceCreateInfo {
        s_type: 1, // VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO
        p_next: std::ptr::null(),
        flags: 0,
        p_application_info: &app_info,
        enabled_layer_count: 0,
        pp_enabled_layer_names: std::ptr::null(),
        enabled_extension_count: 0,
        pp_enabled_extension_names: std::ptr::null(),
    };

    let mut instance: *mut c_void = std::ptr::null_mut();
    let rc = unsafe { create_instance(&create_info, std::ptr::null(), &mut instance) };
    if rc != 0 || instance.is_null() {
        return None;
    }

    let mut dev_count = 0u32;
    let mut best_ver = 0u32;
    let mut best_name = String::new();
    let mut best_priority = 0u8;

    let enum_rc = unsafe { enum_phys(instance, &mut dev_count, std::ptr::null_mut()) };
    if enum_rc == 0 && dev_count > 0 {
        let mut devs = vec![std::ptr::null_mut(); (dev_count as usize).min(16)];
        let mut count = devs.len() as u32;
        if unsafe { enum_phys(instance, &mut count, devs.as_mut_ptr()) } == 0 {
            for &dev in devs.iter().take(count as usize) {
                if dev.is_null() {
                    continue;
                }
                let mut props_buf = [0u8; 2048];
                unsafe { get_props(dev, props_buf.as_mut_ptr()) };
                let api_ver = u32::from_ne_bytes(props_buf[0..4].try_into().unwrap_or([0; 4]));
                let dev_type = u32::from_ne_bytes(props_buf[16..20].try_into().unwrap_or([0; 4]));
                let name_cstr = unsafe {
                    CStr::from_ptr(props_buf[20..276].as_ptr() as *const c_char)
                };
                let dev_name = name_cstr.to_string_lossy().trim().to_string();

                // Prefer Discrete (2) / Integrated (1) over Virtual (3) / CPU (4)
                let priority = match dev_type {
                    2 => 4,
                    1 => 3,
                    3 => 2,
                    4 => 1,
                    _ => 1,
                };
                if priority > best_priority || (priority == best_priority && api_ver > best_ver) {
                    best_priority = priority;
                    best_ver = api_ver;
                    best_name = dev_name;
                }
            }
        }
    }

    unsafe { destroy_instance(instance, std::ptr::null()) };

    if best_ver == 0 {
        return None;
    }

    let major = best_ver >> 22;
    let minor = (best_ver >> 12) & 0x3ff;
    let patch = best_ver & 0xfff;
    Some(VulkanProbeResult {
        supports_1_2: best_ver >= VK_API_VERSION_1_2 && best_priority >= 2,
        api_version: format!("{major}.{minor}.{patch}"),
        device_name: best_name,
    })
}

pub(crate) fn recommend_tier_and_backends(
    soc_model: &str,
    total_ram_mb: u64,
    supports_htp: bool,
    htp_gen: &str,
    has_dsp_libs: bool,
    supports_vulkan: bool,
    vulkan_api_version: &str,
) -> (String, String, Vec<String>, String) {
    let mut backends = Vec::new();
    if supports_htp {
        backends.push("htp".to_string());
    }
    if supports_vulkan {
        backends.push("vulkan".to_string());
    }
    backends.push("cpu".to_string());

    if total_ram_mb >= TIER1_MIN_RAM_MB && supports_htp {
        let note = format!(
            "Flagship Snapdragon NPU ({soc_model}, Hexagon {htp_gen}, RAM {total_ram_mb} MB) -> Tier 1 HTP"
        );
        return ("tier1".to_string(), "htp".to_string(), backends, note);
    }

    if total_ram_mb >= TIER1_MIN_RAM_MB && supports_vulkan {
        let note = format!(
            "Mid-high GPU ({soc_model}, Vulkan {vulkan_api_version}, RAM {total_ram_mb} MB) -> Tier 1 Vulkan"
        );
        return ("tier1".to_string(), "vulkan".to_string(), backends, note);
    }

    let reason = if total_ram_mb > 0 && total_ram_mb < TIER1_MIN_RAM_MB {
        format!("RAM {total_ram_mb} MB < {TIER1_MIN_RAM_MB} MB -> Tier 2 CPU")
    } else if !htp_gen.is_empty() && !has_dsp_libs {
        format!("SoC {soc_model} ({htp_gen}) detected without Hexagon DSP libs -> Tier 2 CPU")
    } else {
        format!("CPU fallback ({soc_model}, RAM {total_ram_mb} MB) -> Tier 2 CPU")
    };
    ("tier2".to_string(), "cpu".to_string(), backends, reason)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_meminfo_and_cpuinfo() {
        let meminfo = "MemTotal:       11482912 kB\nMemFree:          452100 kB\n";
        assert_eq!(parse_meminfo_total_mb(meminfo), Some(11213));

        let cpuinfo = "processor\t: 0\nFeatures\t: fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp cpuid asimdrdm jscvt fcma lrcpc dcpop sha3 sm3 sm4 asimddp sha512 sve asimdfhm dit uscat ilrcpc flagm ssbs sb paca pacg dcpodp sve2 sveaes svepmull svebitperm svesha3 svesm4 flagm2 frint svei8mm i8mm bf16 rng bti ecv\nHardware\t: Qualcomm Technologies, Inc SM8750\n";
        let parsed = parse_cpuinfo(cpuinfo);
        assert!(parsed.supports_dotprod);
        assert!(parsed.supports_i8mm);
        assert!(parsed.hardware.contains("SM8750"));
    }

    #[test]
    fn test_snapdragon_htp_classification_and_tier_routing() {
        assert_eq!(
            classify_snapdragon_htp_gen("SM8550", "kalama").as_deref(),
            Some("V73")
        );
        assert_eq!(
            classify_snapdragon_htp_gen("SM8650", "pineapple").as_deref(),
            Some("V75")
        );
        assert_eq!(
            classify_snapdragon_htp_gen("SM8750", "sun").as_deref(),
            Some("V79")
        );
        assert_eq!(classify_snapdragon_htp_gen("Exynos 2400", "s5e9945"), None);

        // 1) Flagship NPU (S25 12GB SM8750 + HTP + Vulkan)
        let (tier, backend, avail, _) = recommend_tier_and_backends(
            "SM8750", 11213, true, "V79", true, true, "1.3.280",
        );
        assert_eq!(tier, "tier1");
        assert_eq!(backend, "htp");
        assert_eq!(avail, vec!["htp", "vulkan", "cpu"]);

        // 2) Mid-high GPU (Exynos/Dimensity 8GB + Vulkan 1.2+)
        let (tier, backend, avail, _) = recommend_tier_and_backends(
            "Exynos 2400", 7500, false, "", false, true, "1.3.260",
        );
        assert_eq!(tier, "tier1");
        assert_eq!(backend, "vulkan");
        assert_eq!(avail, vec!["vulkan", "cpu"]);

        // 3) Low RAM (6GB device even with Vulkan) -> Tier 2 CPU
        let (tier, backend, avail, _) = recommend_tier_and_backends(
            "SM7475", 5600, false, "", false, true, "1.3.260",
        );
        assert_eq!(tier, "tier2");
        assert_eq!(backend, "cpu");
        assert_eq!(avail, vec!["vulkan", "cpu"]);
    }

    #[test]
    fn test_probe_host_does_not_panic() {
        let info = probe_device_capabilities_uncached();
        assert!(!info.recommended_tier.is_empty());
        assert!(!info.available_backends.is_empty());
        assert!(info.available_backends.contains(&"cpu".to_string()));
    }
}
