//! Raw C ABI of Venturi's two native libraries and of the CUDA driver.
//!
//! Hand-written rather than bindgen-generated: the surface is small, explicitly
//! versioned and verified again at load time. Layouts below are asserted
//! against the native `venturi_qwen_sizes` report before any structure is passed.
#![allow(non_camel_case_types, dead_code)]

use std::ffi::{c_char, c_int, c_uint, c_void};

/// Operator library ABI (`VENTURI_OPS_ABI` in ops/csrc/ops_api.h).
pub const VENTURI_OPS_ABI: c_int = 18;
/// Qwen runtime ABI (`venturi_qwen_abi`).
pub const VENTURI_QWEN_ABI: c_int = 3;

/// `VRConfig` in models/qwen/csrc/qwen_runtime.cuh.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VRConfig {
    pub device: c_int,
    /// 0 = FP16 activations, 1 = BF16.
    pub dtype: c_int,
    pub layers: c_int,
    pub hidden: c_int,
    pub intermediate: c_int,
    pub vocab: c_int,
    pub hq: c_int,
    pub hkv: c_int,
    pub dim: c_int,
    pub rotary: c_int,
    pub gqk: c_int,
    pub gvh: c_int,
    pub gkd: c_int,
    pub gvd: c_int,
    pub convolution: c_int,
    pub max_tokens: c_int,
    pub max_position: c_int,
    pub resident: c_int,
    pub weight_bits: c_int,
    pub weight_group: c_int,
    pub dequant_resident: c_int,
    pub epsilon: f32,
    pub gdn_scale: f32,
    pub attention_scale: f32,
    pub second_device: c_int,
    pub peer_transport: c_int,
    pub reserve: u64,
    /// 0 = auto, 1 = dequant reference, 2 = fused.
    pub linear_implementation: c_int,
}

/// `VRSpan`: one mapped file region holding the encoded weight planes.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VRSpan {
    pub path: *const c_char,
    pub logical: u64,
    pub file_offset: u64,
    pub bytes: u64,
    pub file_bytes: u64,
}

/// `VRMatrix`: plane offsets relative to the span's logical start. Zero
/// bits/group inherit the config's dominant codec.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VRMatrix {
    pub offset: u64,
    pub high: u64,
    pub scales: u64,
    pub n: c_int,
    pub k: c_int,
    pub bits: c_int,
    pub group: c_int,
}

/// `VRLayer`. GDN rows: QKV,z,output. Attention rows: Q/gate,K,V,O. Then MLP gate/up/down.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VRLayer {
    pub kind: c_int,
    pub conv_fp32: c_int,
    pub gamma_fp32: c_int,
    pub ab_fp32: c_int,
    pub matrix: [VRMatrix; 7],
    pub norm: *const c_void,
    pub post: *const c_void,
    pub conv: *const c_void,
    pub rate: *const c_void,
    pub bias: *const c_void,
    pub gamma: *const c_void,
    pub a: *const c_void,
    pub b: *const c_void,
    pub qgamma: *const c_void,
    pub kgamma: *const c_void,
}

// glibc x86-64 layout, identical to the ctypes descriptors and native sizeof.
const _: () = assert!(std::mem::size_of::<VRConfig>() == 120);
const _: () = assert!(std::mem::align_of::<VRConfig>() == 8);
const _: () = assert!(std::mem::size_of::<VRSpan>() == 40);
const _: () = assert!(std::mem::size_of::<VRMatrix>() == 40);
const _: () = assert!(std::mem::size_of::<VRLayer>() == 376);
const _: () = assert!(std::mem::offset_of!(VRLayer, matrix) == 16);
const _: () = assert!(std::mem::offset_of!(VRLayer, norm) == 296);
const _: () = assert!(std::mem::offset_of!(VRConfig, reserve) == 104);
const _: () = assert!(std::mem::offset_of!(VRConfig, linear_implementation) == 112);

pub type FnBlocksAbi = unsafe extern "C" fn() -> c_int;
pub type FnBlocksArch = unsafe extern "C" fn() -> c_int;
pub type FnBlocksError = unsafe extern "C" fn() -> *const c_char;
pub type FnQwenAbi = unsafe extern "C" fn() -> c_int;
pub type FnQwenRequiredOpsAbi = unsafe extern "C" fn() -> c_int;
pub type FnQwenArch = unsafe extern "C" fn() -> c_int;
pub type FnQwenError = unsafe extern "C" fn() -> *const c_char;
pub type FnQwenOpsIdentity = unsafe extern "C" fn() -> *const c_void;
pub type FnQwenSizes = unsafe extern "C" fn(*mut u64) -> c_int;
pub type FnQwenCreate = unsafe extern "C" fn(
    *const VRConfig,
    *const VRSpan,
    c_int,
    *const VRLayer,
    *const VRMatrix,
    *const VRMatrix,
    *const c_void,
    *const f32,
) -> *mut c_void;
pub type FnQwenDestroy = unsafe extern "C" fn(*mut c_void);
pub type FnQwenSession = unsafe extern "C" fn(*mut c_void, c_int) -> *mut c_void;
pub type FnQwenSessionDestroy = unsafe extern "C" fn(*mut c_void);
pub type FnQwenGenerate = unsafe extern "C" fn(
    *mut c_void,
    *const i64,
    c_int,
    c_int,
    *const i64,
    c_int,
    *mut i64,
    *mut c_int,
) -> c_int;
pub type FnQwenForward = unsafe extern "C" fn(
    *mut c_void,
    *const i64,
    c_int,
    *mut f32,
    u64,
    c_int,
    *mut c_void,
    u64,
) -> c_int;
pub type FnQwenInfo = unsafe extern "C" fn(*mut c_void, *mut u64) -> c_int;
pub type FnQwenLinearPlanInfo = unsafe extern "C" fn(*mut c_void, c_int, *mut u64) -> c_int;
pub type FnQwenParallelInfo = unsafe extern "C" fn(*mut c_void, *mut u64) -> c_int;
pub type FnQwenTimings = unsafe extern "C" fn(*mut c_void, *mut f64) -> c_int;
pub type FnQwenReset = unsafe extern "C" fn(*mut c_void) -> c_int;

// CUDA driver API subset. Runtime-API code in the native libraries always
// runs on a device's primary context, which is what `cuDevicePrimaryCtxRetain`
// yields here, so host-allocated device pointers are valid there.
pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUcontext = *mut c_void;
pub type CUdeviceptr = u64;

pub const CUDA_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub const CUDA_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;

pub type CuInit = unsafe extern "C" fn(c_uint) -> CUresult;
pub type CuDriverGetVersion = unsafe extern "C" fn(*mut c_int) -> CUresult;
pub type CuDeviceGetCount = unsafe extern "C" fn(*mut c_int) -> CUresult;
pub type CuDeviceGet = unsafe extern "C" fn(*mut CUdevice, c_int) -> CUresult;
pub type CuDeviceGetAttribute =
    unsafe extern "C" fn(*mut c_int, c_int, CUdevice) -> CUresult;
pub type CuDevicePrimaryCtxRetain = unsafe extern "C" fn(*mut CUcontext, CUdevice) -> CUresult;
pub type CuDevicePrimaryCtxRelease_v2 = unsafe extern "C" fn(CUdevice) -> CUresult;
pub type CuCtxSetCurrent = unsafe extern "C" fn(CUcontext) -> CUresult;
pub type CuCtxSynchronize = unsafe extern "C" fn() -> CUresult;
pub type CuMemGetInfo = unsafe extern "C" fn(*mut usize, *mut usize) -> CUresult;
pub type CuMemAlloc = unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUresult;
pub type CuMemFree = unsafe extern "C" fn(CUdeviceptr) -> CUresult;
pub type CuMemcpyHtoD = unsafe extern "C" fn(CUdeviceptr, *const c_void, usize) -> CUresult;
pub type CuMemcpyDtoH = unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize) -> CUresult;
pub type CuGetErrorString =
    unsafe extern "C" fn(CUresult, *mut *const c_char) -> CUresult;

// Host-constant kernel library (rust/native/host_constants.cu).
pub const VENTURI_HOST_ABI: c_int = 1;
pub type FnHostAbi = unsafe extern "C" fn() -> c_int;
pub type FnHostArch = unsafe extern "C" fn() -> c_int;
pub type FnHostError = unsafe extern "C" fn() -> *const c_char;
/// out[i] = exp(a[i]) in FP32 on the device; synchronous.
pub type FnHostExpF32 = unsafe extern "C" fn(c_int, *const f32, *mut f32, c_int) -> c_int;
