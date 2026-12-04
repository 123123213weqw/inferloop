//! Owned C++/CUDA Qwen model. The Rust host admits the checkpoint, plans the
//! residency budget, prepares small constants and assembles the explicit
//! native descriptors; native code owns mapped planes, buffers, state, cursor
//! and the greedy generation loop. Streaming and resident modes never
//! substitute for one another, and nothing is re-encoded or silently cast.

use std::collections::BTreeMap;
use std::ffi::{c_int, c_void, CString};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use venturi_sys::{VRLayer, VRMatrix, VRSpan, VRConfig};

use crate::codecs::{
    align128, execution_qualified, execution_qualified_anywhere, fused_linear_qualified, Format,
};
use crate::container::DType;
use crate::cuda::{Cuda, DeviceBuffer};
use crate::native::{HostConstants, QwenRuntime};
use crate::{Error, Result};

use super::rope::QwenTextRoPE;
use super::source::{product, LayerKind};
use super::weights::{f32_bytes, FloatTensor, Plane, QwenWeights};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Activation {
    Fp16,
    Bf16,
}

impl Activation {
    pub fn parse(name: &str) -> Result<Activation> {
        match name {
            "fp16" => Ok(Activation::Fp16),
            "bf16" => Ok(Activation::Bf16),
            _ => Err(Error::invalid("Native Qwen supports explicit FP16/BF16 only")),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Activation::Fp16 => "fp16",
            Activation::Bf16 => "bf16",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum WeightMode {
    Streaming,
    Resident,
}

impl WeightMode {
    pub fn parse(name: &str) -> Result<WeightMode> {
        match name {
            "streaming" => Ok(WeightMode::Streaming),
            "resident" => Ok(WeightMode::Resident),
            _ => Err(Error::invalid("Select explicit streaming or resident weight_mode")),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            WeightMode::Streaming => "streaming",
            WeightMode::Resident => "resident",
        }
    }
}

/// How row-codec matrices are executed. Qualification is bound to the native
/// family actually selected, never to this selector string alone.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LinearImplementation {
    /// Canonical A16 decode per architecture.
    Auto,
    /// FP16 dense dequantize-then-GEMM reference.
    Dequant,
    /// Fused kernel families; most remain research-only.
    Fused,
}

impl LinearImplementation {
    pub fn parse(name: &str) -> Result<LinearImplementation> {
        match name {
            "auto" => Ok(LinearImplementation::Auto),
            "dequant" => Ok(LinearImplementation::Dequant),
            "fused" => Ok(LinearImplementation::Fused),
            _ => Err(Error::invalid(
                "linear_implementation must be explicit auto/dequant/fused",
            )),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            LinearImplementation::Auto => "auto",
            LinearImplementation::Dequant => "dequant",
            LinearImplementation::Fused => "fused",
        }
    }

    fn code(self) -> c_int {
        match self {
            LinearImplementation::Auto => 0,
            LinearImplementation::Dequant => 1,
            LinearImplementation::Fused => 2,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct LoadOptions {
    pub weight_mode: WeightMode,
    pub dtype: Activation,
    pub device: i32,
    /// Native workspace width; longer prompts are chunked by the runtime.
    pub max_tokens: i32,
    pub reserve_bytes: u64,
    pub dequant_resident: bool,
    pub linear_implementation: LinearImplementation,
}

impl Default for LoadOptions {
    fn default() -> LoadOptions {
        LoadOptions {
            weight_mode: WeightMode::Resident,
            dtype: Activation::Bf16,
            device: 0,
            max_tokens: 128,
            reserve_bytes: 512 << 20,
            dequant_resident: false,
            linear_implementation: LinearImplementation::Auto,
        }
    }
}

/// Residency budget: encoded byte accounting and memory admission. No
/// allocation happens here; the guard fails closed with no implicit fallback.
#[derive(Clone, Debug)]
pub struct Budget {
    pub rope: QwenTextRoPE,
    pub weight_bytes: u64,
    pub small_bytes: u64,
    pub peak_bytes: u64,
    pub required_bytes: u64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct LoadPhases {
    pub admission_seconds: f64,
    pub budget_seconds: f64,
    pub constants_seconds: f64,
    pub native_create_seconds: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct SessionInfo {
    pub position: u64,
    pub failed: bool,
    pub model_device_bytes: u64,
    pub request_device_bytes: u64,
    pub pinned_host_bytes: u64,
    pub mapped_payload_bytes: u64,
    pub model_weight_upload_bytes: u64,
    pub streaming_embedding_upload_bytes: u64,
}

#[derive(Clone, Debug)]
pub struct Generated {
    pub tokens: Vec<i64>,
    /// Prefill through the first selected token, measured by the native loop.
    pub first_token_seconds: f64,
    /// The whole native loop, prefill included.
    pub generation_seconds: f64,
}

impl Generated {
    /// Steady-state decode rate: the tokens after the first, over the time
    /// after the first. Generation as a whole includes prefill and is not a
    /// decode TPS figure.
    pub fn decode_tokens_per_second(&self) -> Option<f64> {
        let decode = self.tokens.len().checked_sub(1)? as f64;
        let seconds = self.generation_seconds - self.first_token_seconds;
        (decode > 0.0 && seconds > 0.0).then(|| decode / seconds)
    }
}

/// One host-prepared constant, exactly as uploaded to the device.
#[derive(Clone, Debug)]
pub struct ConstantRecord {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<u64>,
    pub bytes: Vec<u8>,
}

/// Optional load-time evidence for comparison against another host.
#[derive(Clone, Debug, Default)]
pub struct Dump {
    /// Keep the host-prepared constants in memory for `write_constants`.
    pub constants: bool,
    /// Write the native descriptors as JSON to this path.
    pub descriptors: Option<PathBuf>,
}

/// Write the constants in a small fixed binary format for reference comparison:
/// `VCDUMP01`, u32 record count, then per record a length-prefixed name, a
/// length-prefixed dtype label, a u32/u64 shape and a u64-prefixed payload.
pub fn write_constants(path: impl AsRef<Path>, records: &[ConstantRecord]) -> Result<()> {
    fn text(out: &mut Vec<u8>, value: &str) {
        out.extend_from_slice(&(value.len() as u32).to_le_bytes());
        out.extend_from_slice(value.as_bytes());
    }
    let mut records: Vec<&ConstantRecord> = records.iter().collect();
    records.sort_by(|a, b| a.name.cmp(&b.name));
    let mut out = Vec::new();
    out.extend_from_slice(b"VCDUMP01");
    out.extend_from_slice(&(records.len() as u32).to_le_bytes());
    for record in records {
        text(&mut out, &record.name);
        text(&mut out, record.dtype.label());
        out.extend_from_slice(&(record.shape.len() as u32).to_le_bytes());
        for dimension in &record.shape {
            out.extend_from_slice(&dimension.to_le_bytes());
        }
        out.extend_from_slice(&(record.bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&record.bytes);
    }
    std::fs::write(path, out)?;
    Ok(())
}

fn validate_arguments(weights: &QwenWeights, options: &LoadOptions) -> Result<()> {
    if !(1..=1024).contains(&options.max_tokens) {
        return Err(Error::invalid(
            "Native Qwen max_tokens must be 1..1024; longer prompts are chunked",
        ));
    }
    if options.dequant_resident {
        let quantized: Vec<Format> = weights
            .plan
            .bindings
            .iter()
            .map(|binding| binding.format)
            .filter(|format| format.codec().quantized())
            .collect();
        if quantized.is_empty() || !quantized.iter().all(|format| format.is_row_codec()) {
            return Err(Error::invalid(
                "dequant_resident requires a row-codec artifact (q4/q5/q6)",
            ));
        }
        if options.weight_mode != WeightMode::Resident {
            return Err(Error::invalid(
                "dequant_resident requires resident single-device plain profile",
            ));
        }
        if options.linear_implementation != LinearImplementation::Auto {
            return Err(Error::invalid(
                "FP16 shadow cannot combine with an explicit projection implementation",
            ));
        }
    }
    // Loading qualification and execution qualification are separate tiers: a
    // codec must be execution-qualified somewhere before a model is created.
    for binding in &weights.plan.bindings {
        if binding.format.codec().quantized()
            && !execution_qualified_anywhere(binding.format)
        {
            return Err(Error::invalid(format!(
                "Codec {:?} loads and storage-verifies; native execution qualification pending",
                binding.format.name()
            )));
        }
    }
    Ok(())
}

/// The native linear plan reported for one weight bit width.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LinearPlan {
    pub bits: u64,
    pub group: u64,
    pub activation_passes: u64,
    pub family_id: u64,
    pub min_hmma_tokens: u64,
    pub resident_shadow: u64,
}

impl LinearPlan {
    fn values(self) -> [u64; 6] {
        [
            self.bits,
            self.group,
            self.activation_passes,
            self.family_id,
            self.min_hmma_tokens,
            self.resident_shadow,
        ]
    }

    fn from(values: [u64; 6]) -> LinearPlan {
        LinearPlan {
            bits: values[0],
            group: values[1],
            activation_passes: values[2],
            family_id: values[3],
            min_hmma_tokens: values[4],
            resident_shadow: values[5],
        }
    }
}

/// Load-time linear diagnostics for one stored codec, bound to the native
/// family that was actually selected.
#[derive(Clone, Debug)]
pub struct LinearContract {
    pub format: Format,
    pub layout: &'static str,
    pub activation_policy: &'static str,
    pub weight_decode: String,
    pub accumulation: &'static str,
    pub native_plan: Option<LinearPlan>,
    pub selected_family: Option<String>,
}

/// Pure load-time numerical/capability validation for canonical row
/// QuantLinear. Codec storage admission, kernel capability and model execution
/// qualification are independent; unsupported combinations never fall back.
fn validate_linear_contracts(
    weights: &QwenWeights,
    options: &LoadOptions,
    capability: (i32, i32),
) -> Result<()> {
    if !matches!(capability, (7, 0) | (8, 9)) {
        return Err(Error::invalid("Unsupported QuantLinear architecture"));
    }
    let mut row = false;
    for binding in &weights.plan.bindings {
        let codec = binding.format.codec();
        if !codec.quantized() {
            continue;
        }
        let name = binding.format.name();
        if !execution_qualified(capability.0, capability.1).contains(&name) {
            return Err(Error::invalid(format!(
                "Matrix codec is not execution-qualified on this architecture: {name}"
            )));
        }
        if options.linear_implementation == LinearImplementation::Fused
            && !fused_linear_qualified(capability.0, capability.1).contains(&name)
        {
            return Err(Error::invalid(format!(
                "Fused model execution qualification pending: {name}"
            )));
        }
        if codec.bits != 8 {
            row = true;
            if options.dtype != Activation::Fp16 || options.weight_mode != WeightMode::Resident
            {
                return Err(Error::invalid(
                    "row-codec matrices require resident single-device FP16 without TP/PP",
                ));
            }
        }
    }
    if options.linear_implementation == LinearImplementation::Dequant && !row {
        return Err(Error::invalid(
            "dequant reference requires Q4/Q5/Q6 matrices",
        ));
    }
    if options.linear_implementation == LinearImplementation::Dequant
        && (options.dtype != Activation::Fp16 || options.weight_mode != WeightMode::Resident)
    {
        return Err(Error::invalid(
            "dequant reference requires resident single-device FP16 without TP/PP",
        ));
    }
    if options.dequant_resident
        && weights
            .plan
            .bindings
            .iter()
            .any(|binding| binding.format.codec().quantized() && binding.format.codec().bits == 8)
    {
        return Err(Error::invalid("FP16 shadow requires only Q4/Q5/Q6 matrices"));
    }
    Ok(())
}

/// Diagnostics for each stored codec. No device IO; the native plan is bound
/// after creation.
fn describe_linear_contracts(weights: &QwenWeights, options: &LoadOptions) -> Vec<LinearContract> {
    let mut formats: BTreeMap<&'static str, Format> = BTreeMap::new();
    for binding in &weights.plan.bindings {
        if binding.format.codec().quantized() {
            formats.insert(binding.format.name(), binding.format);
        }
    }
    formats
        .into_values()
        .map(|format| {
            let codec = format.codec();
            let fused_q4 = codec.bits == 4
                && options.linear_implementation == LinearImplementation::Fused;
            LinearContract {
                format,
                layout: "row_split_k128_v1",
                activation_policy: "fp16",
                weight_decode: if matches!(codec.bits, 4 | 5 | 6) && !fused_q4 {
                    "fp16-rounded-q-times-scale".to_owned()
                } else {
                    "fp32-scaled-integer-products".to_owned()
                },
                accumulation: "fp32; implementation-dependent association",
                native_plan: None,
                selected_family: None,
            }
        })
        .collect()
}

/// Bind qualification to the actual native family, not the selector string.
fn validate_reported_plan(
    format: Format,
    capability: (i32, i32),
    values: [u64; 6],
) -> Result<&'static str> {
    let codec = format.codec();
    // The A16 projection policy runs no activation quantization pass.
    let passes = 0;
    if values[..3] != [codec.bits, codec.group, passes] {
        return Err(Error::native(
            "Native QuantLinear numerical/codec contract mismatch",
        ));
    }
    let family = values[3];
    if family == 0 && !fused_linear_qualified(capability.0, capability.1).contains(&format.name())
    {
        return Err(Error::invalid(format!(
            "Native backend selected an unqualified direct/fused family: {}",
            format.name()
        )));
    }
    if family == 1 && !matches!(codec.bits, 4 | 5 | 6) {
        return Err(Error::native("Native dense row-codec plan contract mismatch"));
    }
    if family == 2 || !matches!(family, 0 | 1 | 2) {
        return Err(Error::native(
            "Native QuantLinear family/activation-policy mismatch",
        ));
    }
    Ok(if values[5] != 0 {
        "resident-fp16-shadow"
    } else {
        ["direct", "chunked-dense", "activation-int8"][family as usize]
    })
}

fn validate_device(cuda: &Cuda, runtime: &QwenRuntime, dtype: Activation) -> Result<()> {
    let architecture = runtime.architecture;
    if cuda.capability != (architecture / 10, architecture % 10) {
        return Err(Error::invalid(format!(
            "Blocks library requires SM{architecture}; select a matching explicit build"
        )));
    }
    if architecture == 70 && dtype == Activation::Bf16 {
        return Err(Error::invalid(
            "SM70 requires FP16 or FP32, not native BF16",
        ));
    }
    Ok(())
}

/// Tensor payload budget, not allocator/context/workspace peak memory.
fn resident_bytes(weights: &QwenWeights, dtype: Activation) -> u64 {
    weights
        .plan
        .bindings
        .iter()
        .map(|spec| {
            let work_bytes = 4u64;
            let norms = [
                "input_norm",
                "post_attention_norm",
                "output_norm",
                "/q_norm",
                "/k_norm",
            ];
            if spec.format == Format::Q8 {
                // File planes are separately aligned; the gap between
                // code/scales is not uploaded.
                let padded = align128(spec.shape[1]);
                spec.shape[0] * (padded + padded / 32 * 2)
            } else if norms.iter().any(|suffix| spec.binding.ends_with(suffix)) {
                product(&spec.shape) * work_bytes
            } else if dtype == Activation::Fp16
                && ["/gdn/a", "/gdn/b", "/gdn/convolution"]
                    .iter()
                    .any(|suffix| spec.binding.ends_with(suffix))
            {
                product(&spec.shape) * 4
            } else {
                spec.nbytes()
            }
        })
        .sum()
}

fn thousands(value: u64) -> String {
    let digits = value.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (index, digit) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index) % 3 == 0 {
            out.push(',');
        }
        out.push(digit);
    }
    out
}

fn plan_budget(weights: &QwenWeights, options: &LoadOptions, cuda: &Cuda) -> Result<Budget> {
    let rope = QwenTextRoPE::from_config(&weights.plan.config)?;
    let uploads: Vec<u64> = weights
        .plan
        .bindings
        .iter()
        .filter(|binding| binding.format.codec().quantized())
        .map(|binding| {
            binding
                .format
                .codec()
                .upload_bytes(binding.shape[0], binding.shape[1])
        })
        .collect();
    let weight_bytes: u64 = uploads.iter().sum();
    let small_bytes = resident_bytes(weights, options.dtype).saturating_sub(weight_bytes);
    let ep = align128(weights.plan.config.hidden_size as u64);
    let workspace = options.max_tokens as u64 * (ep + ep / 32 * 2);
    let peak_bytes = uploads.iter().copied().max().unwrap_or(0).max(workspace);
    // Temporary loader constants and native owned copies coexist at creation.
    let required = (if options.weight_mode == WeightMode::Resident {
        weight_bytes
    } else {
        peak_bytes
    }) + 2 * small_bytes
        + (4 << 20)
        + rope.rotary_dim as u64 * 2;
    let (free, _) = cuda.free_and_total_bytes()?;
    if required.saturating_add(options.reserve_bytes) > free {
        return Err(Error::memory(format!(
            "Qwen needs at least {} tensor bytes plus {} reserved bytes; available budget is {}. \
             No implicit offload, precision downgrade or external-backend fallback is allowed.",
            thousands(required),
            thousands(options.reserve_bytes),
            thousands(free)
        )));
    }
    Ok(Budget {
        rope,
        weight_bytes,
        small_bytes,
        peak_bytes,
        required_bytes: required,
    })
}

fn zero_matrix() -> VRMatrix {
    VRMatrix {
        offset: 0,
        high: 0,
        scales: 0,
        n: 0,
        k: 0,
        bits: 0,
        group: 0,
    }
}

fn zero_layer() -> VRLayer {
    VRLayer {
        kind: 0,
        conv_fp32: 0,
        gamma_fp32: 0,
        ab_fp32: 0,
        matrix: [zero_matrix(); 7],
        norm: std::ptr::null(),
        post: std::ptr::null(),
        conv: std::ptr::null(),
        rate: std::ptr::null(),
        bias: std::ptr::null(),
        gamma: std::ptr::null(),
        a: std::ptr::null(),
        b: std::ptr::null(),
        qgamma: std::ptr::null(),
        kgamma: std::ptr::null(),
    }
}

fn matrix(weights: &QwenWeights, role: &str, capability: (i32, i32)) -> Result<VRMatrix> {
    let desc = weights.descriptor(role)?;
    let codec = desc.format.codec();
    if codec.quantized()
        && !execution_qualified(capability.0, capability.1).contains(&desc.format.name())
    {
        return Err(Error::invalid(format!(
            "Matrix codec is not execution-qualified on this architecture: {}",
            desc.format.name()
        )));
    }
    Ok(VRMatrix {
        offset: weights.plane_offset(role, Plane::Codes)?,
        high: if codec.high_plane {
            weights.plane_offset(role, Plane::High)?
        } else {
            0
        },
        scales: weights.plane_offset(role, Plane::Scales)?,
        n: desc.shape[0] as c_int,
        k: desc.shape[1] as c_int,
        // Loader descriptors always state their codec explicitly.
        bits: codec.bits as c_int,
        group: codec.group as c_int,
    })
}

#[derive(Default)]
struct Sink {
    records: Option<Vec<ConstantRecord>>,
}

impl Sink {
    fn push(&mut self, name: String, dtype: DType, shape: Vec<u64>, bytes: &[u8]) {
        if let Some(records) = &mut self.records {
            records.push(ConstantRecord {
                name,
                dtype,
                shape,
                bytes: bytes.to_vec(),
            });
        }
    }
}

/// Uploads one small constant and keeps the host copy alive until the native
/// constructor has made its own copy.
struct Uploader<'a, 'b> {
    cuda: &'a Cuda,
    host: &'b HostConstants,
    keep: &'b mut Vec<DeviceBuffer<'a>>,
    sink: &'b mut Sink,
}

impl<'a, 'b> Uploader<'a, 'b> {
    fn push(
        &mut self,
        name: String,
        dtype: DType,
        shape: Vec<u64>,
        bytes: &[u8],
    ) -> Result<*const c_void> {
        let buffer = self.cuda.upload(bytes)?;
        let pointer = buffer.as_ptr();
        self.keep.push(buffer);
        self.sink.push(name, dtype, shape, bytes);
        Ok(pointer)
    }

    /// Effective FP32 gamma = 1 + checkpoint weight, computed once at load.
    fn gamma(&mut self, name: String, value: &FloatTensor, message: &str) -> Result<*const c_void> {
        let gamma: Vec<f32> = value.values().map(|weight| 1.0f32 + weight).collect();
        if gamma.iter().any(|value| !value.is_finite()) {
            return Err(Error::invalid(message));
        }
        let shape = value.shape.clone();
        let bytes = f32_bytes(&gamma);
        self.push(name, DType::F32, shape, &bytes)
    }

    fn norm(&mut self, weights: &QwenWeights, role: &str) -> Result<*const c_void> {
        let value = weights.read_float(role)?;
        self.gamma(
            format!("norm/{role}"),
            &value,
            "RMSNorm weight must be finite in FP32",
        )
    }

    /// rate = exp(A_log) and the raw dt_bias, both FP32.
    fn gates(
        &mut self,
        weights: &QwenWeights,
        prefix: &str,
    ) -> Result<(*const c_void, *const c_void)> {
        let a_log = weights.read_float(&format!("{prefix}gdn/a_log"))?;
        let dt_bias = weights.read_float(&format!("{prefix}gdn/dt_bias"))?;
        if a_log.dtype != DType::F32 || dt_bias.dtype != DType::F32 {
            return Err(Error::invalid("GDN gate constants require FP32 parameters"));
        }
        // Evaluated on the device exactly as the reference did: a host exp
        // differs by one ULP for a large share of real values.
        let source: Vec<f32> = a_log.values().collect();
        let rate = self.host.exp_f32(self.cuda, self.cuda.ordinal, &source)?;
        if rate.iter().any(|value| !value.is_finite()) {
            return Err(Error::invalid(
                "exp(A_log) must be finite in the gate arithmetic dtype",
            ));
        }
        let rate_pointer = self.push(
            format!("gdn/{prefix}rate"),
            DType::F32,
            a_log.shape.clone(),
            &f32_bytes(&rate),
        )?;
        let bias_pointer = self.push(
            format!("gdn/{prefix}bias"),
            DType::F32,
            dt_bias.shape.clone(),
            &dt_bias.raw,
        )?;
        Ok((rate_pointer, bias_pointer))
    }
}

struct Descriptors<'a> {
    layers: Vec<VRLayer>,
    config: VRConfig,
    // Declared before `spans`, which points into it.
    path: CString,
    spans: [VRSpan; 1],
    embedding: VRMatrix,
    head: VRMatrix,
    // Points into `_keep`; the native constructor copies before returning.
    final_norm: *const c_void,
    _keep: Vec<DeviceBuffer<'a>>,
}

fn build_descriptors<'a>(
    weights: &QwenWeights,
    options: &LoadOptions,
    cuda: &'a Cuda,
    host: &HostConstants,
    budget: &Budget,
    sink: &mut Sink,
) -> Result<Descriptors<'a>> {
    let config = &weights.plan.config;
    let dtype = options.dtype;
    let capability = cuda.capability;
    let mut keep = Vec::new();
    let mut uploader = Uploader {
        cuda,
        host,
        keep: &mut keep,
        sink,
    };
    let mut layers = Vec::with_capacity(config.layer_types.len());
    for (layer, kind) in config.layer_types.iter().enumerate() {
        let prefix = format!("text/layers/{layer}/");
        let mut descriptor = zero_layer();
        descriptor.post = uploader.norm(weights, &format!("{prefix}post_attention_norm"))?;
        match kind {
            LayerKind::LinearAttention => {
                descriptor.kind = 0;
                descriptor.norm = uploader.norm(weights, &format!("{prefix}input_norm"))?;
                let conv = weights.read_float(&format!("{prefix}gdn/convolution"))?;
                match dtype {
                    // FP16 activations keep the convolution lossless in FP32.
                    Activation::Fp16 => {
                        descriptor.conv_fp32 = 1;
                        descriptor.conv = uploader.push(
                            format!("gdn/{prefix}conv"),
                            DType::F32,
                            conv.shape.clone(),
                            &conv.to_f32_bytes(),
                        )?;
                    }
                    Activation::Bf16 => {
                        if conv.dtype != DType::BF16 {
                            return Err(Error::invalid(
                                "Convolution needs matching dtype or explicit FP32 parameter storage",
                            ));
                        }
                        descriptor.conv = uploader.push(
                            format!("gdn/{prefix}conv"),
                            DType::BF16,
                            conv.shape.clone(),
                            &conv.raw,
                        )?;
                    }
                }
                (descriptor.rate, descriptor.bias) = uploader.gates(weights, &prefix)?;
                let gated = weights.read_float(&format!("{prefix}gdn/norm"))?;
                if gated.dtype != DType::F32 && gated.dtype != activation_dtype(dtype) {
                    return Err(Error::invalid(
                        "Gated RMSNorm requires activation-dtype or FP32 weights",
                    ));
                }
                // The original Qwen convention: FP32 gamma does not add an
                // activation-dtype cast on the weighted product.
                descriptor.gamma_fp32 = (gated.dtype == DType::F32) as c_int;
                descriptor.gamma = uploader.push(
                    format!("gdn/{prefix}gamma"),
                    gated.dtype,
                    gated.shape.clone(),
                    &gated.raw,
                )?;
                // Small sensitive projections: FP32 parameters under FP16
                // activations, otherwise the activation dtype.
                descriptor.ab_fp32 = (dtype == Activation::Fp16) as c_int;
                for name in ["a", "b"] {
                    let value = weights.read_float(&format!("{prefix}gdn/{name}"))?;
                    let pointer = if descriptor.ab_fp32 == 1 {
                        uploader.push(
                            format!("gdn/{prefix}{name}"),
                            DType::F32,
                            value.shape.clone(),
                            &value.to_f32_bytes(),
                        )?
                    } else {
                        if value.dtype != activation_dtype(dtype) {
                            return Err(Error::invalid(
                                "Dense weight and activation dtype must match; no implicit cast",
                            ));
                        }
                        uploader.push(
                            format!("gdn/{prefix}{name}"),
                            value.dtype,
                            value.shape.clone(),
                            &value.raw,
                        )?
                    };
                    if name == "a" {
                        descriptor.a = pointer;
                    } else {
                        descriptor.b = pointer;
                    }
                }
                for (index, name) in ["qkv", "z", "output"].into_iter().enumerate() {
                    descriptor.matrix[index] =
                        matrix(weights, &format!("{prefix}gdn/{name}"), capability)?;
                }
            }
            LayerKind::FullAttention => {
                descriptor.kind = 1;
                descriptor.norm = uploader.norm(weights, &format!("{prefix}input_norm"))?;
                let query = weights.read_float(&format!("{prefix}attention/q_norm"))?;
                let key = weights.read_float(&format!("{prefix}attention/k_norm"))?;
                if !matches!(query.element_count(), 64 | 128 | 256) {
                    return Err(Error::invalid("QK norm requires head_dim 64, 128 or 256"));
                }
                descriptor.qgamma = uploader.gamma(
                    format!("qk/{prefix}q"),
                    &query,
                    "Effective zero-centered QK gamma must be finite",
                )?;
                descriptor.kgamma = uploader.gamma(
                    format!("qk/{prefix}k"),
                    &key,
                    "Effective zero-centered QK gamma must be finite",
                )?;
                for (index, name) in ["q", "k", "v", "o"].into_iter().enumerate() {
                    descriptor.matrix[index] =
                        matrix(weights, &format!("{prefix}attention/{name}"), capability)?;
                }
            }
        }
        for (index, name) in ["gate", "up", "down"].into_iter().enumerate() {
            descriptor.matrix[4 + index] =
                matrix(weights, &format!("{prefix}mlp/{name}"), capability)?;
        }
        layers.push(descriptor);
    }
    let final_norm = uploader.norm(weights, "text/output_norm")?;
    let half = budget.rope.inverse_frequency.len() as u64;
    uploader.sink.push(
        "rope/inverse".to_owned(),
        DType::F32,
        vec![half],
        &f32_bytes(&budget.rope.inverse_frequency),
    );
    let embedding = matrix(weights, "text/token_embedding", capability)?;
    let head = matrix(weights, "text/output_head", capability)?;
    let codec = weights.descriptor("text/token_embedding")?.format.codec();
    let config = VRConfig {
        device: options.device,
        dtype: (dtype == Activation::Bf16) as c_int,
        layers: config.num_hidden_layers as c_int,
        hidden: config.hidden_size as c_int,
        intermediate: config.intermediate_size as c_int,
        vocab: config.vocab_size as c_int,
        hq: config.num_attention_heads as c_int,
        hkv: config.num_key_value_heads as c_int,
        dim: config.head_dim as c_int,
        rotary: budget.rope.rotary_dim as c_int,
        gqk: config.linear_num_key_heads as c_int,
        gvh: config.linear_num_value_heads as c_int,
        gkd: config.linear_key_head_dim as c_int,
        gvd: config.linear_value_head_dim as c_int,
        convolution: config.linear_conv_kernel_dim as c_int,
        max_tokens: options.max_tokens,
        max_position: config.max_position_embeddings as c_int,
        resident: (options.weight_mode == WeightMode::Resident) as c_int,
        weight_bits: codec.bits as c_int,
        weight_group: codec.group as c_int,
        dequant_resident: options.dequant_resident as c_int,
        epsilon: config.rms_norm_eps as f32,
        gdn_scale: (config.linear_key_head_dim as f64).powf(-0.5) as f32,
        attention_scale: (config.head_dim as f64).powf(-0.5) as f32,
        // Single device: no peer and no host transport.
        second_device: -1,
        peer_transport: 0,
        reserve: options.reserve_bytes,
        linear_implementation: options.linear_implementation.code(),
    };
    let span = weights.source.byte_span();
    let path = CString::new(span.path.clone())
        .map_err(|_| Error::invalid("Weight source path is not a valid C string"))?;
    let spans = [VRSpan {
        path: path.as_ptr(),
        logical: span.logical_start,
        file_offset: span.file_offset,
        bytes: span.bytes,
        file_bytes: span.file_bytes,
    }];
    Ok(Descriptors {
        layers,
        config,
        path,
        spans,
        embedding,
        head,
        final_norm,
        // The uploader's borrow of `keep` has ended; take the host copies.
        _keep: std::mem::take(&mut keep),
    })
}

fn activation_dtype(activation: Activation) -> DType {
    match activation {
        Activation::Fp16 => DType::F16,
        Activation::Bf16 => DType::BF16,
    }
}

fn f32_hex(value: f32) -> String {
    format!("{:08x}", value.to_bits())
}

/// The descriptors exactly as handed to the native constructor. FP32 fields
/// are bit patterns, so a comparison cannot be blurred by decimal rounding.
fn descriptor_report(descriptors: &Descriptors<'_>, weights: &QwenWeights) -> Value {
    fn matrix(value: &VRMatrix) -> Value {
        json!({
            "offset": value.offset,
            "high": value.high,
            "scales": value.scales,
            "n": value.n,
            "k": value.k,
            "bits": value.bits,
            "group": value.group,
        })
    }
    let c = &descriptors.config;
    let span = &descriptors.spans[0];
    json!({
        "config": {
            "device": c.device,
            "dtype": c.dtype,
            "layers": c.layers,
            "hidden": c.hidden,
            "intermediate": c.intermediate,
            "vocab": c.vocab,
            "hq": c.hq,
            "hkv": c.hkv,
            "dim": c.dim,
            "rotary": c.rotary,
            "gqk": c.gqk,
            "gvh": c.gvh,
            "gkd": c.gkd,
            "gvd": c.gvd,
            "convolution": c.convolution,
            "max_tokens": c.max_tokens,
            "max_position": c.max_position,
            "resident": c.resident,
            "weight_bits": c.weight_bits,
            "weight_group": c.weight_group,
            "dequant_resident": c.dequant_resident,
            "epsilon": f32_hex(c.epsilon),
            "gdn_scale": f32_hex(c.gdn_scale),
            "attention_scale": f32_hex(c.attention_scale),
            "second_device": c.second_device,
            "peer_transport": c.peer_transport,
            "reserve": c.reserve,
            "linear_implementation": c.linear_implementation,
        },
        "span": {
            "path": descriptors.path.to_string_lossy(),
            "logical": span.logical,
            "file_offset": span.file_offset,
            "bytes": span.bytes,
            "file_bytes": span.file_bytes,
        },
        "embedding": matrix(&descriptors.embedding),
        "head": matrix(&descriptors.head),
        "layers": descriptors
            .layers
            .iter()
            .map(|layer| {
                json!({
                    "kind": layer.kind,
                    "conv_fp32": layer.conv_fp32,
                    "gamma_fp32": layer.gamma_fp32,
                    "ab_fp32": layer.ab_fp32,
                    "matrix": layer.matrix.iter().map(matrix).collect::<Vec<_>>(),
                })
            })
            .collect::<Vec<_>>(),
        "layer_types": weights
            .plan
            .config
            .layer_types
            .iter()
            .map(|kind| kind.name())
            .collect::<Vec<_>>(),
    })
}

pub struct NativeQwenModel {
    runtime: Arc<QwenRuntime>,
    handle: *mut c_void,
    /// The weights re-admitted from the file at load time.
    pub weights: QwenWeights,
    pub max_tokens: i32,
    pub weight_mode: WeightMode,
    pub dtype: Activation,
    pub device: i32,
    pub budget: Budget,
    pub phases: LoadPhases,
    /// Each stored codec with the native family actually selected for it.
    pub linear_contracts: Vec<LinearContract>,
    digest: [u8; 32],
}

impl NativeQwenModel {
    /// spec -> planner -> budget -> descriptors -> native create -> verify,
    /// with the reference validation order and accounting.
    pub fn load(
        runtime: Arc<QwenRuntime>,
        host: &HostConstants,
        weights: &QwenWeights,
        options: &LoadOptions,
        dump: Option<&Dump>,
    ) -> Result<(NativeQwenModel, Vec<ConstantRecord>)> {
        let begun = Instant::now();
        validate_arguments(weights, options)?;
        let cuda = Cuda::open(options.device)?;
        validate_device(&cuda, &runtime, options.dtype)?;
        if cuda.capability != (host.architecture / 10, host.architecture % 10) {
            return Err(Error::invalid(format!(
                "Host constants library requires SM{}; select a matching explicit build",
                host.architecture
            )));
        }
        let admission_seconds = seconds(begun.elapsed());
        // Re-admit physical tensors and declared codecs from the file itself,
        // never trusting a caller-mutated in-memory descriptor table.
        let owned = QwenWeights::open(weights.source.path())?;
        validate_linear_contracts(&owned, options, cuda.capability)?;
        let budget_start = Instant::now();
        let budget = plan_budget(&owned, options, &cuda)?;
        let digest = owned.metadata_digest();
        let budget_seconds = seconds(budget_start.elapsed());
        let constants_start = Instant::now();
        let mut sink = Sink {
            records: dump.is_some_and(|dump| dump.constants).then(Vec::new),
        };
        let descriptors = build_descriptors(&owned, options, &cuda, host, &budget, &mut sink)?;
        cuda.synchronize()?;
        if let Some(path) = dump.and_then(|dump| dump.descriptors.as_deref()) {
            std::fs::write(
                path,
                serde_json::to_string_pretty(&descriptor_report(&descriptors, &owned))? + "\n",
            )?;
        }
        let constants_seconds = seconds(constants_start.elapsed());
        let create_start = Instant::now();
        let handle = unsafe {
            (runtime.create)(
                &descriptors.config,
                descriptors.spans.as_ptr(),
                descriptors.spans.len() as c_int,
                descriptors.layers.as_ptr(),
                &descriptors.embedding,
                &descriptors.head,
                descriptors.final_norm,
                budget.rope.inverse_frequency.as_ptr(),
            )
        };
        if handle.is_null() {
            return Err(runtime.failure());
        }
        let native_create_seconds = seconds(create_start.elapsed());
        // Bind qualification to the native family that was actually selected.
        let mut contracts = describe_linear_contracts(&owned, options);
        for contract in &mut contracts {
            let bits = contract.format.codec().bits as i32;
            let outcome = runtime
                .linear_plan_info(handle, bits)
                .map(LinearPlan::from)
                .and_then(|plan| validate_reported_plan(contract.format, cuda.capability, plan.values()).map(|family| (plan, family)));
            match outcome {
                Ok((plan, family)) => {
                    if plan.family_id == 1 {
                        contract.weight_decode = "fp16-rounded-q-times-scale".to_owned();
                    }
                    contract.native_plan = Some(plan);
                    contract.selected_family = Some(family.to_owned());
                }
                Err(error) => {
                    // Nothing partial is left behind.
                    unsafe { (runtime.destroy)(handle) };
                    return Err(error);
                }
            }
        }
        // Native code owns its copies; the host uploads are released here.
        drop(descriptors);
        owned.check_source()?;
        let model = NativeQwenModel {
            runtime,
            handle,
            weights: owned,
            max_tokens: options.max_tokens,
            weight_mode: options.weight_mode,
            dtype: options.dtype,
            device: options.device,
            budget,
            phases: LoadPhases {
                admission_seconds,
                budget_seconds,
                constants_seconds,
                native_create_seconds,
            },
            linear_contracts: contracts,
            digest,
        };
        let records = sink.records.unwrap_or_default();
        Ok((model, records))
    }

    pub fn config(&self) -> &super::source::Config {
        self.weights.config()
    }

    /// Bytes one decode step must move at context length `context`, from the
    /// model geometry: every weight once, the attention KV of the whole
    /// context, and the GDN recurrent state read then written. This is a
    /// model-based ledger; it assumes no spurious traffic and has to be
    /// reconciled against hardware counters before it is quoted as achieved
    /// bandwidth.
    pub fn decode_step_bytes(&self, context: u64) -> u64 {
        let config = self.config();
        let (full, linear) = config.layer_types.iter().fold((0u64, 0u64), |counts, kind| {
            match kind {
                LayerKind::FullAttention => (counts.0 + 1, counts.1),
                LayerKind::LinearAttention => (counts.0, counts.1 + 1),
            }
        });
        // FP16 or BF16: two bytes per stored element; GDN state stays FP32.
        let (element, head) = (2u64, config.head_dim as u64);
        let key_value = full
            * config.num_key_value_heads as u64
            * head
            * 2
            * element;
        let channels = 2 * config.linear_num_key_heads as u64 * config.linear_key_head_dim as u64
            + config.linear_num_value_heads as u64 * config.linear_value_head_dim as u64;
        self.budget.weight_bytes
            + self.budget.small_bytes
            + key_value * context
            + key_value
            + 2 * linear
                * config.linear_num_value_heads as u64
                * config.linear_value_head_dim as u64
                * config.linear_key_head_dim as u64
                * 4
            + 2 * linear * (config.linear_conv_kernel_dim as u64 - 1) * channels * element
            + config.vocab_size as u64 * 4
    }

    /// Ideal decode time at `peak_bytes_per_second` for `steps` steps that
    /// start at context length `first_context`.
    pub fn decode_roofline_seconds(
        &self,
        first_context: u64,
        steps: u64,
        peak_bytes_per_second: f64,
    ) -> f64 {
        (0..steps)
            .map(|step| self.decode_step_bytes(first_context + step) as f64 / peak_bytes_per_second)
            .sum()
    }

    fn check_metadata(&self) -> Result<()> {
        if self.weights.metadata_digest() != self.digest {
            return Err(Error::invalid(
                "Native Qwen metadata changed; recreate model",
            ));
        }
        self.weights.check_source()
    }

    /// Independent request cursor with native-owned workspace and state.
    pub fn create_session(&self, capacity: i64) -> Result<NativeQwenSession<'_>> {
        if !(0 < capacity && capacity <= self.config().max_position_embeddings) {
            return Err(Error::invalid("Native Qwen capacity exceeds context"));
        }
        self.check_metadata()?;
        let handle = unsafe { (self.runtime.session)(self.handle, capacity as c_int) };
        if handle.is_null() {
            return Err(self.runtime.failure());
        }
        Ok(NativeQwenSession {
            model: self,
            handle,
            capacity,
        })
    }
}

impl Drop for NativeQwenModel {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { (self.runtime.destroy)(self.handle) };
        }
    }
}

fn seconds(duration: Duration) -> f64 {
    duration.as_secs_f64()
}

fn validate_ids(ids: &[i64], vocab: i64, what: &str) -> Result<()> {
    if let Some(bad) = ids.iter().find(|id| **id < 0 || **id >= vocab) {
        return Err(Error::invalid(format!(
            "{what} token id {bad} is outside the {vocab}-token vocabulary"
        )));
    }
    Ok(())
}

pub struct NativeQwenSession<'m> {
    model: &'m NativeQwenModel,
    handle: *mut c_void,
    pub capacity: i64,
}

impl NativeQwenSession<'_> {
    pub fn info(&self) -> Result<SessionInfo> {
        let mut out = [0u64; 8];
        self.model
            .runtime
            .check(unsafe { (self.model.runtime.info)(self.handle, out.as_mut_ptr()) })?;
        Ok(SessionInfo {
            position: out[0],
            failed: out[1] != 0,
            model_device_bytes: out[2],
            request_device_bytes: out[3],
            pinned_host_bytes: out[4],
            mapped_payload_bytes: out[5],
            model_weight_upload_bytes: out[6],
            streaming_embedding_upload_bytes: out[7],
        })
    }

    pub fn position(&self) -> Result<u64> {
        Ok(self.info()?.position)
    }

    /// Peer accounting of the single-device path: index + 1 (zero when there
    /// is no peer), peer device bytes, peer input copy bytes, peer output
    /// copy bytes.
    pub fn parallel_info(&self) -> Result<[u64; 4]> {
        let mut out = [0u64; 4];
        self.model.runtime.check(unsafe {
            (self.model.runtime.parallel_info)(self.handle, out.as_mut_ptr())
        })?;
        Ok(out)
    }

    /// (first token seconds, whole-loop seconds) of the last native generate.
    pub fn timings(&self) -> Result<(f64, f64)> {
        let mut out = [0f64; 2];
        self.model
            .runtime
            .check(unsafe { (self.model.runtime.timings)(self.handle, out.as_mut_ptr()) })?;
        Ok((out[0], out[1]))
    }

    /// Greedy native loop. The session advances by the prompt and the tokens
    /// returned before EOS (EOS itself included when it stopped the loop).
    pub fn generate(&self, prompt: &[i64], max_new_tokens: i32, eos: &[i64]) -> Result<Generated> {
        let vocab = self.model.config().vocab_size;
        validate_ids(prompt, vocab, "prompt")?;
        validate_ids(eos, vocab, "EOS")?;
        if max_new_tokens <= 0 {
            return Err(Error::invalid("max_new_tokens must be positive int32"));
        }
        if prompt.is_empty() {
            return Err(Error::invalid("prompt must contain at least one token"));
        }
        self.model.check_metadata()?;
        let position = self.position()? as i64;
        if prompt.len() as i64 + max_new_tokens as i64 > self.capacity - position {
            return Err(Error::invalid("Native Qwen generation exceeds capacity"));
        }
        let mut tokens = vec![0i64; max_new_tokens as usize];
        let mut count: c_int = 0;
        self.model.runtime.check(unsafe {
            (self.model.runtime.generate)(
                self.handle,
                prompt.as_ptr(),
                prompt.len() as c_int,
                max_new_tokens,
                eos.as_ptr(),
                eos.len() as c_int,
                tokens.as_mut_ptr(),
                &mut count,
            )
        })?;
        tokens.truncate(count.max(0) as usize);
        let (first_token_seconds, generation_seconds) = self.timings()?;
        Ok(Generated {
            tokens,
            first_token_seconds,
            generation_seconds,
        })
    }

    /// Owned CPU FP32 logits for diagnostics: the last position, or every
    /// position. Diagnostic output is bounded; generation never calls this.
    pub fn forward(&self, token_ids: &[i64], all_logits: bool) -> Result<Vec<f32>> {
        let config = self.model.config();
        validate_ids(token_ids, config.vocab_size, "input")?;
        let position = self.position()? as i64;
        if token_ids.is_empty() || token_ids.len() as i64 > self.capacity - position {
            return Err(Error::invalid("Native Qwen input exceeds capacity"));
        }
        let rows = if all_logits { token_ids.len() } else { 1 };
        let elements = rows * config.vocab_size as usize;
        if elements as u64 * 4 > 512 << 20 {
            return Err(Error::memory(
                "Native Qwen explicit CPU diagnostic output exceeds budget",
            ));
        }
        let mut logits = vec![0f32; elements];
        self.model.runtime.check(unsafe {
            (self.model.runtime.forward)(
                self.handle,
                token_ids.as_ptr(),
                token_ids.len() as c_int,
                logits.as_mut_ptr(),
                elements as u64,
                all_logits as c_int,
                std::ptr::null_mut(),
                0,
            )
        })?;
        Ok(logits)
    }

    pub fn reset(&self) -> Result<()> {
        self.model
            .runtime
            .check(unsafe { (self.model.runtime.reset)(self.handle) })
    }
}

impl Drop for NativeQwenSession<'_> {
    fn drop(&mut self) {
        unsafe { (self.model.runtime.session_destroy)(self.handle) };
    }
}
