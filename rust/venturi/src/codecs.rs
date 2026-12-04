//! Weight codec registry: the engine-wide, architecture-neutral source of
//! truth for how one matrix role is stored as safetensors planes. No codec
//! implies conversion; a codec executes on an architecture only after its
//! qualification lands with evidence.

use crate::{Error, Result};

pub const ROW_FORMATS: [(&str, u64, u64); 4] = [
    ("q4_g64_fp16", 4, 64),
    ("q5_g64_fp16", 5, 64),
    ("q6_g64_fp16", 6, 64),
    ("q8_g32_fp16", 8, 32),
];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Format {
    Q4,
    Q5,
    Q6,
    Q8,
    Fp16,
    Bf16,
    Fp32,
}

impl Format {
    pub fn parse(name: &str) -> Result<Format> {
        Ok(match name {
            "q4_g64_fp16" => Format::Q4,
            "q5_g64_fp16" => Format::Q5,
            "q6_g64_fp16" => Format::Q6,
            "q8_g32_fp16" => Format::Q8,
            "fp16" => Format::Fp16,
            "bf16" => Format::Bf16,
            "fp32" => Format::Fp32,
            _ => {
                return Err(Error::invalid(format!(
                    "Unknown weight format {name:?}; registered: [{}]",
                    ROW_FORMATS
                        .iter()
                        .map(|entry| entry.0)
                        .chain(["bf16", "fp16", "fp32"])
                        .collect::<Vec<_>>()
                        .join(", ")
                )))
            }
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Format::Q4 => "q4_g64_fp16",
            Format::Q5 => "q5_g64_fp16",
            Format::Q6 => "q6_g64_fp16",
            Format::Q8 => "q8_g32_fp16",
            Format::Fp16 => "fp16",
            Format::Bf16 => "bf16",
            Format::Fp32 => "fp32",
        }
    }

    pub fn codec(self) -> Codec {
        let (bits, group) = match self {
            Format::Q4 => (4, 64),
            Format::Q5 => (5, 64),
            Format::Q6 => (6, 64),
            Format::Q8 => (8, 32),
            Format::Fp16 | Format::Bf16 | Format::Fp32 => (0, 0),
        };
        Codec {
            fmt: self,
            bits,
            group,
            high_plane: matches!(self, Format::Q5 | Format::Q6),
            dense: bits == 0,
        }
    }

    pub fn dense_item_size(self) -> u64 {
        if self == Format::Fp32 {
            4
        } else {
            2
        }
    }

    pub fn is_row_codec(self) -> bool {
        matches!(self, Format::Q4 | Format::Q5 | Format::Q6)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Codec {
    pub fmt: Format,
    pub bits: u64,
    pub group: u64,
    pub high_plane: bool,
    pub dense: bool,
}

impl Codec {
    pub fn quantized(self) -> bool {
        !self.dense
    }

    /// Resident VRAM upload size: plane payloads without inter-plane padding.
    pub fn upload_bytes(self, n: u64, k: u64) -> u64 {
        if self.dense {
            return n * k * self.fmt.dense_item_size();
        }
        let padded = align128(k);
        n * (padded * self.bits / 8 + (padded / self.group) * 2)
    }
}

pub fn align128(k: u64) -> u64 {
    (k + 127) / 128 * 128
}

/// Physical code/high/scale bytes, without GPU-local alignment padding.
pub fn row_payload_bytes(n: u64, k: u64, fmt: Format) -> u64 {
    fmt.codec().upload_bytes(n, k)
}

/// Formats whose native execution is qualified on an architecture. Loading
/// tiers are independent of this table.
pub fn execution_qualified(major: i32, minor: i32) -> &'static [&'static str] {
    match (major, minor) {
        // SM70 Q5 canonical FP16 decode passed real-27B scalar and
        // private-state parity on V100_222, 2026-11-17
        // (operations/pr14-quantlinear-fix-20261117-v1). This does not qualify
        // fused Q5 or activation INT8.
        (7, 0) => &["q8_g32_fp16", "q5_g64_fp16"],
        (8, 9) => &["q8_g32_fp16", "q4_g64_fp16", "q5_g64_fp16", "q6_g64_fp16"],
        (8, 6) => &["q8_g32_fp16"],
        _ => &[],
    }
}

/// One-pass INT8 activation: numerically sound kernels still failed the
/// model quality gate (relative L2 0.0553 > 0.02). Closed everywhere.
pub fn activation_int8_qualified(major: i32, minor: i32) -> &'static [&'static str] {
    let _ = (major, minor);
    &[]
}

/// Direct/fused linear families with model execution qualification. Fused Q5
/// and SM89 Q4 preserve research arithmetic but are never auto-admitted.
pub fn fused_linear_qualified(major: i32, minor: i32) -> &'static [&'static str] {
    match (major, minor) {
        (7, 0) | (8, 9) => &["q8_g32_fp16"],
        _ => &[],
    }
}

/// Qualified on at least one architecture: the pre-device gate.
pub fn execution_qualified_anywhere(fmt: Format) -> bool {
    [(7, 0), (8, 9), (8, 6)]
        .iter()
        .any(|(major, minor)| execution_qualified(*major, *minor).contains(&fmt.name()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q8_upload_bytes_match_the_budget_formula() {
        // n * (padded + padded // 32 * 2)
        assert_eq!(Format::Q8.codec().upload_bytes(3, 5120), 3 * (5120 + 5120 / 32 * 2));
        assert_eq!(Format::Q8.codec().upload_bytes(3, 5119), 3 * (5120 + 5120 / 32 * 2));
        // K is padded to 128 columns before any plane is sized.
        assert_eq!(Format::Q5.codec().upload_bytes(1, 129), 256 * 5 / 8 + 256 / 64 * 2);
        assert!(Format::Q5.codec().high_plane);
        assert!(!Format::Q8.codec().high_plane);
        assert_eq!(Format::Bf16.codec().upload_bytes(2, 3), 12);
    }

    #[test]
    fn qualification_table_is_explicit() {
        assert!(execution_qualified(8, 9).contains(&Format::Q5.name()));
        assert!(execution_qualified(7, 0).contains(&Format::Q5.name()));
        assert!(execution_qualified_anywhere(Format::Q6));
        assert!(!execution_qualified(9, 0).contains(&Format::Q8.name()));
        assert!(Format::parse("q7_g64_fp16").is_err());
        assert!(fused_linear_qualified(8, 9).contains(&Format::Q8.name()));
        assert!(!fused_linear_qualified(8, 9).contains(&Format::Q4.name()));
    }
}
