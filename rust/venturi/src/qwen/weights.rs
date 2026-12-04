//! Qwen role admission over standard safetensors tensor names, not a
//! container ABI. Reading a role never dequantizes a matrix.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::codecs::{align128, Format, ROW_FORMATS};
use crate::container::{DType, SafetensorsContainer, TensorInfo};
use crate::json;
use crate::{Error, Result};

use super::source::{product, SourcePlan};

/// Bound for one small floating parameter read.
pub const SMALL_READ_BOUND: u64 = 8 << 20;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Plane {
    Codes,
    High,
    Scales,
}

impl Plane {
    fn suffix(self) -> &'static str {
        match self {
            Plane::Codes => "codes",
            Plane::High => "high",
            Plane::Scales => "scales",
        }
    }
}

#[derive(Clone, Debug)]
pub struct QwenTensor {
    pub role: String,
    pub source: String,
    pub shape: Vec<u64>,
    pub format: Format,
    pub planes: Vec<TensorInfo>,
}

impl QwenTensor {
    pub fn nbytes(&self) -> u64 {
        self.planes.iter().map(|plane| plane.byte_size).sum()
    }
}

/// Per-role codec overrides: logical matrix role -> canonical row codec.
fn parse_matrix_formats(text: &str) -> Result<BTreeMap<String, Format>> {
    let message = "matrix_formats must map logical matrix roles to canonical row codecs";
    let value = json::parse(text)?;
    let Some(object) = value.as_object() else {
        return Err(Error::invalid(message));
    };
    object
        .iter()
        .map(|(role, format)| {
            let format = format
                .as_str()
                .filter(|name| ROW_FORMATS.iter().any(|(known, _, _)| known == name))
                .ok_or_else(|| Error::invalid(message))?;
            Ok((role.clone(), Format::parse(format)?))
        })
        .collect()
}

#[derive(Debug)]
pub struct QwenWeights {
    pub source: SafetensorsContainer,
    pub plan: SourcePlan,
    tensors: BTreeMap<String, QwenTensor>,
    pub provenance: Option<Value>,
}

impl QwenWeights {
    /// Admit one Venturi Qwen text checkpoint from its own path.
    pub fn open(path: impl AsRef<Path>) -> Result<QwenWeights> {
        let source = SafetensorsContainer::open(path)?;
        let metadata = source.metadata();
        if metadata.get("venturi.component").map(String::as_str) != Some("text") {
            return Err(Error::invalid("Expected a Qwen text checkpoint"));
        }
        let (Some(config), Some(matrix_format)) = (
            metadata.get("venturi.config"),
            metadata.get("venturi.matrix_format"),
        ) else {
            return Err(Error::invalid("Missing Qwen checkpoint metadata"));
        };
        let config = json::parse(config)?;
        let matrix_format = Format::parse(matrix_format)?;
        let matrix_formats = match metadata.get("venturi.matrix_formats") {
            None => BTreeMap::new(),
            Some(text) => parse_matrix_formats(text)?,
        };
        let plan = SourcePlan::from_config(&config, matrix_format, &matrix_formats)?;
        Self::admit(source, plan)
    }

    fn admit(source: SafetensorsContainer, plan: SourcePlan) -> Result<QwenWeights> {
        let available: BTreeSet<&str> = source.list_tensors().collect();
        let mut expected: BTreeSet<String> = BTreeSet::new();
        let mut tensors = BTreeMap::new();
        for spec in &plan.bindings {
            let codec = spec.format.codec();
            let mut want: Vec<(String, Vec<u64>, DType)> = Vec::new();
            if codec.quantized() {
                let (n, k) = (spec.shape[0], spec.shape[1]);
                let groups = align128(k) / codec.group;
                want.push((
                    format!("{}.codes", spec.source),
                    vec![n, groups * 32],
                    if codec.bits == 8 { DType::I8 } else { DType::U8 },
                ));
                if codec.high_plane {
                    want.push((
                        format!("{}.high", spec.source),
                        vec![n, groups * 8 * (codec.bits - 4)],
                        DType::U8,
                    ));
                }
                want.push((format!("{}.scales", spec.source), vec![n, groups], DType::F16));
            } else {
                let dtype = match spec.format {
                    Format::Fp16 => DType::F16,
                    Format::Bf16 => DType::BF16,
                    Format::Fp32 => DType::F32,
                    _ => unreachable!("row codecs are quantized"),
                };
                want.push((spec.source.clone(), spec.shape.clone(), dtype));
            }
            let mut planes = Vec::new();
            for (name, shape, dtype) in want {
                let Some(info) = source.tensor(&name) else {
                    return Err(Error::invalid(format!("Missing Qwen tensor: {name}")));
                };
                if info.shape != shape || info.dtype != dtype {
                    return Err(Error::invalid(format!(
                        "Qwen tensor shape/dtype mismatch: {name}"
                    )));
                }
                if !codec.quantized() && info.byte_size > SMALL_READ_BOUND && info.shape.len() != 2 {
                    return Err(Error::invalid("Small parameter read bound exceeded"));
                }
                planes.push(info.clone());
                expected.insert(name);
            }
            tensors.insert(
                spec.binding.clone(),
                QwenTensor {
                    role: spec.binding.clone(),
                    source: spec.source.clone(),
                    shape: spec.shape.clone(),
                    format: spec.format,
                    planes,
                },
            );
        }
        let unexpected: Vec<&str> = available
            .iter()
            .filter(|name| !expected.contains(**name))
            .copied()
            .take(5)
            .collect();
        if !unexpected.is_empty() {
            return Err(Error::invalid(format!(
                "Unexpected Qwen tensors: {:?}",
                unexpected
            )));
        }
        if plan.tied_embeddings {
            let tied = tensors["text/token_embedding"].clone();
            tensors.insert("text/output_head".to_owned(), tied);
        }
        let provenance = match source.metadata().get("venturi.source") {
            Some(text) => {
                let value = json::parse(text)?;
                if !value.is_object() {
                    return Err(Error::invalid("Invalid Qwen source provenance"));
                }
                Some(value)
            }
            None => None,
        };
        Ok(QwenWeights {
            source,
            plan,
            tensors,
            provenance,
        })
    }

    pub fn config(&self) -> &super::source::Config {
        &self.plan.config
    }

    /// Every admitted role, including the tied output head when present.
    pub fn tensors(&self) -> impl Iterator<Item = &QwenTensor> {
        self.tensors.values()
    }

    pub fn descriptor(&self, role: &str) -> Result<&QwenTensor> {
        self.tensors
            .get(role)
            .ok_or_else(|| Error::invalid(format!("Unknown Qwen role: {role}")))
    }

    /// Byte offset of one plane relative to the start of the data section.
    pub fn plane_offset(&self, role: &str, plane: Plane) -> Result<u64> {
        let desc = self.descriptor(role)?;
        let quantized = desc.format.codec().quantized();
        let name = if quantized {
            format!("{}.{}", desc.source, plane.suffix())
        } else {
            desc.source.clone()
        };
        if !quantized && plane != Plane::Codes {
            return Err(Error::invalid("Unknown matrix plane"));
        }
        if !desc.planes.iter().any(|info| info.name == name) {
            return Err(Error::invalid("Unknown matrix plane"));
        }
        self.source.logical_offset(&name)
    }

    /// Read a small floating parameter. Never dequantizes a matrix.
    pub fn read_float(&self, role: &str) -> Result<FloatTensor> {
        let desc = self.descriptor(role)?;
        if desc.format.codec().quantized() {
            return Err(Error::invalid("Floating read never dequantizes a matrix"));
        }
        let info = &desc.planes[0];
        let raw = self
            .source
            .read_bytes(&info.name, 0, None, SMALL_READ_BOUND)?;
        FloatTensor::decode(info, raw, role)
    }

    pub fn check_source(&self) -> Result<()> {
        self.source.check_source()
    }

    /// Digest of the admitted metadata (header, file stamp, role table). It
    /// detects a changed descriptor set; it is not a payload hash.
    pub fn metadata_digest(&self) -> [u8; 32] {
        fn feed(hash: &mut Sha256, bytes: &[u8]) {
            hash.update((bytes.len() as u64).to_le_bytes());
            hash.update(bytes);
        }
        let mut hash = Sha256::new();
        feed(&mut hash, self.source.path().to_string_lossy().as_bytes());
        feed(&mut hash, self.source.header_sha256().as_bytes());
        let stamp = self.source.stamp();
        for word in [stamp.dev, stamp.ino, stamp.size, stamp.mtime_ns as u64, stamp.ctime_ns as u64]
        {
            feed(&mut hash, &word.to_le_bytes());
        }
        for (role, tensor) in &self.tensors {
            feed(&mut hash, role.as_bytes());
            feed(&mut hash, tensor.source.as_bytes());
            feed(&mut hash, tensor.format.name().as_bytes());
            for plane in &tensor.planes {
                feed(&mut hash, plane.name.as_bytes());
                feed(&mut hash, plane.dtype.label().as_bytes());
                for dimension in plane.shape.iter().chain([&plane.byte_offset, &plane.byte_size]) {
                    feed(&mut hash, &dimension.to_le_bytes());
                }
            }
        }
        hash.finalize().into()
    }
}

/// A small floating parameter in its stored dtype.
#[derive(Clone, Debug)]
pub struct FloatTensor {
    pub shape: Vec<u64>,
    pub dtype: DType,
    pub raw: Vec<u8>,
}

impl FloatTensor {
    fn decode(info: &TensorInfo, raw: Vec<u8>, role: &str) -> Result<FloatTensor> {
        if !matches!(info.dtype, DType::F16 | DType::BF16 | DType::F32) {
            return Err(Error::invalid(format!(
                "Expected a floating-point Qwen parameter: {role}"
            )));
        }
        if raw.len() as u64 != info.byte_size {
            return Err(Error::invalid(format!("Short parameter read: {role}")));
        }
        let tensor = FloatTensor {
            shape: info.shape.clone(),
            dtype: info.dtype,
            raw,
        };
        if !tensor.is_finite() {
            return Err(Error::invalid(format!(
                "Nonfinite Qwen parameter: {role}"
            )));
        }
        Ok(tensor)
    }

    pub fn element_count(&self) -> u64 {
        product(&self.shape)
    }

    /// Exact widening to FP32: BF16 and FP16 -> FP32 loses nothing.
    pub fn values(&self) -> impl Iterator<Item = f32> + '_ {
        let width = self.dtype.item_size() as usize;
        let dtype = self.dtype;
        self.raw.chunks_exact(width).map(move |bytes| match dtype {
            DType::F32 => f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
            DType::F16 => f16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]])),
            DType::BF16 => bf16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]])),
            _ => f32::NAN,
        })
    }

    pub fn is_finite(&self) -> bool {
        self.values().all(f32::is_finite)
    }

    pub fn to_f32_bytes(&self) -> Vec<u8> {
        f32_bytes(self.values().collect::<Vec<_>>().as_slice())
    }
}

pub fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|value| value.to_le_bytes()).collect()
}

/// BF16 is the upper half of an FP32 value; widening is exact.
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exponent = ((bits >> 10) & 0x1f) as u32;
    let fraction = (bits & 0x3ff) as u32;
    if exponent == 0 {
        // Subnormal: ten significant bits fit FP32 exactly.
        let magnitude = fraction as f32 * (-24.0f32).exp2();
        if sign == 1 {
            -magnitude
        } else {
            magnitude
        }
    } else if exponent == 31 {
        f32::from_bits(sign << 31 | 0x7f800000 | fraction << 13)
    } else {
        f32::from_bits(sign << 31 | (exponent - 15 + 127) << 23 | fraction << 13)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn widening_is_exact() {
        assert_eq!(bf16_to_f32(0x3f80), 1.0);
        assert_eq!(bf16_to_f32(0xc000), -2.0);
        assert_eq!(bf16_to_f32(0x3f7f), 0.99609375);
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc400), -4.0);
        assert_eq!(f16_to_f32(0xc200), -3.0);
        assert_eq!(f16_to_f32(0x03ff), 2.0f32.powi(-14) * (1.0 - 2.0f32.powi(-10)));
        assert_eq!(f16_to_f32(0x0001), 2.0f32.powi(-24));
        assert!(f16_to_f32(0x7c00).is_infinite());
        assert!(f16_to_f32(0x7e00).is_nan());
    }

    #[test]
    fn float_tensor_reads_little_endian_values() {
        let info = TensorInfo {
            name: "w".to_owned(),
            dtype: DType::BF16,
            shape: vec![2, 2],
            byte_offset: 8,
            byte_size: 8,
        };
        let raw: Vec<u8> = [0x3f80u16, 0xc000, 0x3f7f, 0x4040]
            .iter()
            .flat_map(|bits| bits.to_le_bytes())
            .collect();
        let tensor = FloatTensor::decode(&info, raw, "w").unwrap();
        assert_eq!(tensor.element_count(), 4);
        assert_eq!(tensor.to_f32_bytes()[..4], 1.0f32.to_le_bytes());
        assert!(tensor.is_finite());
        let info = TensorInfo {
            byte_size: 4,
            dtype: DType::F32,
            ..info
        };
        let nonfinite = FloatTensor::decode(&info, f32::INFINITY.to_le_bytes().to_vec(), "w");
        assert!(nonfinite.is_err());
    }
}
