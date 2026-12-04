//! Explicit text-only equal-axis Qwen3.5 default partial/mRoPE tables.
//!
//! All three position axes are equal for plain text, so frequency-axis
//! interleaving reduces to the same 1D phase while channel rotation remains
//! split-half. No image/video positions, scaling variants or silent fallback.
//! Only the FP32 inverse frequencies live on the host; the native runtime
//! builds cos/sin tables from them on the device.

use crate::json;
use crate::{Error, Result};

use super::source::Config;

#[derive(Clone, Debug)]
pub struct QwenTextRoPE {
    pub rotary_dim: i64,
    pub maximum_position: i64,
    pub inverse_frequency: Vec<f32>,
    pub mrope_section: Option<Vec<i64>>,
}

impl QwenTextRoPE {
    pub fn from_config(config: &Config) -> Result<QwenTextRoPE> {
        let text = "Only explicit default Qwen text RoPE is supported";
        let Some(rope) = config.raw.get("rope_parameters").and_then(serde_json::Value::as_object)
        else {
            return Err(Error::invalid(text));
        };
        if json::text(rope.get("rope_type")) != Some("default") {
            return Err(Error::invalid(text));
        }
        let (d, maximum) = (config.head_dim, config.max_position_embeddings);
        let factor = match rope.get("partial_rotary_factor") {
            None => 1.0,
            Some(value) => json::number(Some(value))
                .ok_or_else(|| Error::invalid("Invalid rotary factor/theta"))?,
        };
        let base = json::number(rope.get("rope_theta"))
            .ok_or_else(|| Error::invalid("Invalid rotary factor/theta"))?;
        if !(factor.is_finite() && 0.0 < factor && factor <= 1.0 && base.is_finite() && base > 0.0)
        {
            return Err(Error::invalid("Invalid rotary factor/theta"));
        }
        let dim = (d as f64 * factor) as i64;
        if dim < 2 || dim % 2 != 0 {
            return Err(Error::invalid("Rotary width must be positive and even"));
        }
        let mrope_section = match rope.get("mrope_section") {
            None | Some(serde_json::Value::Null) => None,
            Some(serde_json::Value::Array(section)) => {
                let parts: Option<Vec<i64>> = section
                    .iter()
                    .map(|value| json::integer(Some(value)))
                    .collect();
                match parts {
                    Some(parts)
                        if parts.len() == 3
                            && parts.iter().all(|part| *part >= 0)
                            && parts.iter().sum::<i64>() == dim / 2 =>
                    {
                        Some(parts)
                    }
                    _ => {
                        return Err(Error::invalid(
                            "mRoPE sections must partition the rotary half width",
                        ))
                    }
                }
            }
            Some(_) => {
                return Err(Error::invalid(
                    "mRoPE sections must partition the rotary half width",
                ))
            }
        };
        match rope.get("mrope_interleaved") {
            None | Some(serde_json::Value::Bool(_)) => {}
            Some(_) => return Err(Error::invalid("mRoPE interleaving flag must be boolean")),
        }
        let base = base as f32;
        let half = (dim / 2) as usize;
        let inverse_frequency: Vec<f32> = (0..half)
            .map(|i| 1.0f32 / base.powf((2 * i) as f32 / dim as f32))
            .collect();
        if inverse_frequency.iter().any(|value| !value.is_finite()) {
            return Err(Error::invalid("Inverse frequencies must be finite FP32"));
        }
        Ok(QwenTextRoPE {
            rotary_dim: dim,
            maximum_position: maximum,
            inverse_frequency,
            mrope_section,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_table_matches_the_reference_formula() {
        let mut raw = crate::json::parse(
            r#"{"head_dim": 256, "max_position_embeddings": 262144,
                "rope_parameters": {"rope_type": "default", "rope_theta": 10000000.0,
                                    "mrope_section": [14, 10, 8], "partial_rotary_factor": 0.25}}"#,
        )
        .unwrap();
        let mut config = Config {
            hidden_size: 1,
            intermediate_size: 1,
            num_hidden_layers: 1,
            num_attention_heads: 1,
            num_key_value_heads: 1,
            head_dim: 256,
            linear_num_key_heads: 1,
            linear_num_value_heads: 1,
            linear_key_head_dim: 64,
            linear_value_head_dim: 64,
            linear_conv_kernel_dim: 4,
            vocab_size: 1,
            max_position_embeddings: 262144,
            rms_norm_eps: 1e-6,
            layer_types: vec![super::super::source::LayerKind::FullAttention],
            tie_word_embeddings: false,
            eos_token_id: vec![],
            raw: raw.clone(),
        };
        let rope = QwenTextRoPE::from_config(&config).unwrap();
        assert_eq!(rope.rotary_dim, 64);
        assert_eq!(rope.inverse_frequency.len(), 32);
        assert_eq!(rope.inverse_frequency[0], 1.0);
        assert!((rope.inverse_frequency[31] - 1.0 / 10_000_000f32.powf(62.0 / 64.0)).abs() < 1e-9);
        raw["rope_parameters"]["mrope_section"] = serde_json::json!([1, 2, 3]);
        config.raw = raw;
        assert!(QwenTextRoPE::from_config(&config).is_err());
    }
}
