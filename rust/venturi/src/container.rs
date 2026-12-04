//! Strict bounded safetensors storage, independent of models and tensor
//! frameworks. One standard file; tensor offsets are coordinates in the
//! physical data section. Shape/dtype, interval coverage and file identity are
//! validated before any tensor read.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::ErrorKind;
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::{Path, PathBuf};

use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::json;
use crate::{Error, Result};

const DEFAULT_MAX_HEADER_BYTES: u64 = 64 << 20;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DType {
    Bool,
    U8,
    I8,
    F16,
    BF16,
    F32,
    F64,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
}

impl DType {
    pub fn parse(name: &str) -> Option<DType> {
        Some(match name {
            "BOOL" => DType::Bool,
            "U8" => DType::U8,
            "I8" => DType::I8,
            "F16" => DType::F16,
            "BF16" => DType::BF16,
            "F32" => DType::F32,
            "F64" => DType::F64,
            "I16" => DType::I16,
            "U16" => DType::U16,
            "I32" => DType::I32,
            "U32" => DType::U32,
            "I64" => DType::I64,
            "U64" => DType::U64,
            _ => return None,
        })
    }

    pub fn item_size(self) -> u64 {
        match self {
            DType::Bool | DType::U8 | DType::I8 => 1,
            DType::F16 | DType::BF16 | DType::I16 | DType::U16 => 2,
            DType::F32 | DType::I32 | DType::U32 => 4,
            DType::F64 | DType::I64 | DType::U64 => 8,
        }
    }

    /// Lower-case name used by the admission tables.
    pub fn label(self) -> &'static str {
        match self {
            DType::Bool => "bool",
            DType::U8 => "uint8",
            DType::I8 => "int8",
            DType::F16 => "float16",
            DType::BF16 => "bfloat16",
            DType::F32 => "float32",
            DType::F64 => "float64",
            DType::I16 => "int16",
            DType::U16 => "uint16",
            DType::I32 => "int32",
            DType::U32 => "uint32",
            DType::I64 => "int64",
            DType::U64 => "uint64",
        }
    }
}

#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<u64>,
    /// Absolute offset within the container file.
    pub byte_offset: u64,
    pub byte_size: u64,
}

/// File identity checked around every open and read.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Stamp {
    pub dev: u64,
    pub ino: u64,
    pub size: u64,
    pub mtime_ns: i64,
    pub ctime_ns: i64,
}

impl Stamp {
    fn of(metadata: &std::fs::Metadata) -> Stamp {
        Stamp {
            dev: metadata.dev(),
            ino: metadata.ino(),
            size: metadata.size(),
            mtime_ns: metadata.mtime() * 1_000_000_000 + metadata.mtime_nsec() as i64,
            ctime_ns: metadata.ctime() * 1_000_000_000 + metadata.ctime_nsec(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct ByteSpan {
    pub path: String,
    pub logical_start: u64,
    pub file_offset: u64,
    pub bytes: u64,
    pub file_bytes: u64,
}

#[derive(Debug)]
pub struct SafetensorsContainer {
    path: PathBuf,
    stamp: Stamp,
    header_sha256: String,
    data_start: u64,
    payload: u64,
    tensors: BTreeMap<String, TensorInfo>,
    metadata: BTreeMap<String, String>,
}

impl SafetensorsContainer {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_budget(path, DEFAULT_MAX_HEADER_BYTES)
    }

    pub fn open_with_budget(path: impl AsRef<Path>, max_header_bytes: u64) -> Result<Self> {
        let path = crate::expand_user(path.as_ref());
        if std::fs::symlink_metadata(&path)?.file_type().is_symlink() {
            return Err(Error::invalid("Weight source must not be a symlink"));
        }
        let before = std::fs::metadata(&path)?;
        if !before.is_file() {
            return Err(Error::invalid("Weight source must be a regular file"));
        }
        if max_header_bytes < 2 {
            return Err(Error::invalid("Invalid header budget"));
        }
        let stamp = Stamp::of(&before);
        let file = File::open(&path)?;
        if Stamp::of(&file.metadata()?) != stamp {
            return Err(Error::invalid("Source changed during open"));
        }
        let mut prefix = [0u8; 8];
        read_prefix(&file, &mut prefix)?;
        let length = u64::from_le_bytes(prefix);
        let limit = max_header_bytes.min(before.len().saturating_sub(8));
        if !(2..=limit).contains(&length) {
            return Err(Error::invalid("Invalid or oversized safetensors header"));
        }
        let mut encoded = vec![0u8; length as usize];
        file.read_exact_at(&mut encoded, 8)?;
        let text = std::str::from_utf8(&encoded)
            .map_err(|_| Error::invalid("Safetensors header must be UTF-8"))?;
        let mut header = json::parse(text)?;
        let object = header
            .as_object_mut()
            .ok_or_else(|| Error::invalid("Safetensors header must be an object"))?;
        let mut metadata = BTreeMap::new();
        if let Some(value) = object.remove("__metadata__") {
            match value {
                Value::Object(map) if map.values().all(Value::is_string) => {
                    metadata = map
                        .into_iter()
                        .map(|(key, value)| {
                            (key, value.as_str().unwrap_or_default().to_owned())
                        })
                        .collect();
                }
                _ => return Err(Error::invalid("Safetensors metadata must contain strings")),
            }
        }
        let data_start = 8 + length;
        let payload = before.len() - data_start;
        let mut tensors = BTreeMap::new();
        let mut intervals = Vec::new();
        for (name, spec) in object.iter() {
            if name.is_empty() || name.contains('\0') {
                return Err(Error::invalid("Invalid tensor name"));
            }
            let described = spec
                .as_object()
                .filter(|descriptor| {
                    descriptor.len() == 3
                        && descriptor.contains_key("dtype")
                        && descriptor.contains_key("shape")
                        && descriptor.contains_key("data_offsets")
                })
                .ok_or_else(|| Error::invalid(format!("Invalid tensor descriptor: {name}")))?;
            let dtype = described
                .get("dtype")
                .and_then(Value::as_str)
                .and_then(DType::parse)
                .ok_or_else(|| Error::invalid("Unsupported safetensors dtype"))?;
            // Every nonnegative i64 is below 2**63; `1 << 63` itself overflows.
            let dimension = |value: &Value| json::integer(Some(value)).filter(|n| *n >= 0);
            let shape = described
                .get("shape")
                .and_then(Value::as_array)
                .filter(|shape| shape.len() <= 16 && shape.iter().all(|n| dimension(n).is_some()))
                .ok_or_else(|| Error::invalid("Invalid tensor shape"))?;
            let offsets = described
                .get("data_offsets")
                .and_then(Value::as_array)
                .filter(|offsets| {
                    offsets.len() == 2 && offsets.iter().all(|n| json::integer(Some(n)).is_some())
                })
                .ok_or_else(|| Error::invalid("Invalid tensor offsets"))?;
            let (a, b) = (
                json::integer(offsets.first()).unwrap_or(0),
                json::integer(offsets.last()).unwrap_or(0),
            );
            let elements: u128 = shape.iter().filter_map(|n| dimension(n)).map(|n| n as u128).product();
            let consistent = 0 <= a
                && a <= b
                && b as u128 <= payload as u128
                && elements * dtype.item_size() as u128 == (b - a) as u128;
            if !consistent {
                return Err(Error::invalid(format!(
                    "Tensor shape/dtype/byte range mismatch: {name}"
                )));
            }
            let shape: Vec<u64> = shape.iter().filter_map(|n| dimension(n)).map(|n| n as u64).collect();
            tensors.insert(
                name.clone(),
                TensorInfo {
                    name: name.clone(),
                    dtype,
                    shape,
                    byte_offset: data_start + a as u64,
                    byte_size: (b - a) as u64,
                },
            );
            if a != b {
                intervals.push((a as u64, b as u64));
            }
        }
        intervals.sort_unstable();
        let mut cursor = 0u64;
        for (a, b) in intervals {
            if a != cursor {
                return Err(Error::invalid("Tensor ranges overlap or leave holes"));
            }
            cursor = b;
        }
        if cursor != payload {
            return Err(Error::invalid("Unaccounted safetensors data bytes"));
        }
        let container = SafetensorsContainer {
            path,
            stamp,
            header_sha256: format!("{:x}", Sha256::digest(&encoded)),
            data_start,
            payload,
            tensors,
            metadata,
        };
        container.check_source()?;
        Ok(container)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn stamp(&self) -> Stamp {
        self.stamp
    }

    pub fn header_sha256(&self) -> &str {
        &self.header_sha256
    }

    pub fn data_start(&self) -> u64 {
        self.data_start
    }

    pub fn payload_bytes(&self) -> u64 {
        self.payload
    }

    pub fn check_source(&self) -> Result<()> {
        let kind = std::fs::symlink_metadata(&self.path)?;
        if kind.file_type().is_symlink() || Stamp::of(&std::fs::metadata(&self.path)?) != self.stamp
        {
            return Err(Error::invalid(
                "Weight source changed; reopen after verification",
            ));
        }
        Ok(())
    }

    pub fn list_tensors(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name)
    }

    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }

    /// Offset relative to the start of the data section.
    pub fn logical_offset(&self, name: &str) -> Result<u64> {
        self.tensors
            .get(name)
            .map(|info| info.byte_offset - self.data_start)
            .ok_or_else(|| Error::invalid(format!("Unknown tensor: {name}")))
    }

    /// The one region a native `VRSpan` maps.
    pub fn byte_span(&self) -> ByteSpan {
        ByteSpan {
            path: self.path.to_string_lossy().into_owned(),
            logical_start: 0,
            file_offset: self.data_start,
            bytes: self.payload,
            file_bytes: self.stamp.size,
        }
    }

    pub fn read_bytes(
        &self,
        name: &str,
        offset: u64,
        size: Option<u64>,
        max_bytes: u64,
    ) -> Result<Vec<u8>> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| Error::invalid(format!("Unknown tensor: {name}")))?;
        let size = size.unwrap_or(info.byte_size.saturating_sub(offset));
        if offset > info.byte_size
            || size > info.byte_size - offset
            || size > max_bytes
        {
            return Err(Error::invalid("Tensor read exceeds range or budget"));
        }
        self.check_source()?;
        let file = File::open(&self.path)?;
        if Stamp::of(&file.metadata()?) != self.stamp {
            return Err(Error::invalid("Weight source changed during open"));
        }
        let mut data = vec![0u8; size as usize];
        file.read_exact_at(&mut data, info.byte_offset + offset)?;
        if Stamp::of(&file.metadata()?) != self.stamp {
            return Err(Error::invalid("Weight source changed during read"));
        }
        drop(file);
        self.check_source()?;
        Ok(data)
    }

    /// Whole small tensor under the default bound.
    pub fn read_tensor(&self, name: &str, max_bytes: u64) -> Result<Vec<u8>> {
        self.read_bytes(name, 0, None, max_bytes)
    }
}

fn read_prefix(file: &File, prefix: &mut [u8; 8]) -> Result<()> {
    match file.read_exact_at(prefix, 0) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == ErrorKind::UnexpectedEof => {
            Err(Error::invalid("Truncated safetensors header length"))
        }
        Err(error) => Err(error.into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file_with(header: &[u8], payload: &[u8]) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header);
        bytes.extend_from_slice(payload);
        bytes
    }

    #[test]
    fn admits_a_dense_file_and_reads_bytes() {
        let path = std::env::temp_dir().join(format!("venturi-st-{}.safetensors", std::process::id()));
        let bytes = file_with(
            br#"{"x":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}}"#,
            &[1.0f32, 2.0, 3.0, 4.0].map(f32::to_le_bytes).concat(),
        );
        std::fs::write(&path, &bytes).unwrap();
        let container = SafetensorsContainer::open(&path).unwrap();
        assert_eq!(container.list_tensors().collect::<Vec<_>>(), vec!["x"]);
        assert_eq!(container.logical_offset("x").unwrap(), 0);
        let data = container.read_tensor("x", 64).unwrap();
        assert_eq!(data.len(), 16);
        assert!(container.read_bytes("x", 0, Some(17), 64).is_err());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn rejects_holes_duplicate_keys_and_symlinks() {
        let dir = std::env::temp_dir().join(format!("venturi-st-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let hole = file_with(
            br#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
            &[0u8; 8],
        );
        std::fs::write(dir.join("hole.safetensors"), &hole).unwrap();
        assert!(SafetensorsContainer::open(dir.join("hole.safetensors")).is_err());

        let duplicate = file_with(
            br#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
            &[0u8; 4],
        );
        std::fs::write(dir.join("dup.safetensors"), &duplicate).unwrap();
        assert!(SafetensorsContainer::open(dir.join("dup.safetensors")).is_err());

        std::os::unix::fs::symlink(dir.join("dup.safetensors"), dir.join("link.safetensors")).unwrap();
        assert!(SafetensorsContainer::open(dir.join("link.safetensors")).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }
}
