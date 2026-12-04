//! Strict Qwen3.5 text source roles; no weight reads or architecture guessing.
//!
//! Original HF names are kept separate from logical runtime bindings. Norm
//! vectors remain raw zero-centered parameters; convolution alone is stored
//! transposed to chronological [kernel, channels]. Q/gate rows stay
//! head-interleaved, and Q/K/V or gate/up projections are not silently fused.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value};

use crate::codecs::{row_payload_bytes, Format};
use crate::json;
use crate::{Error, Result};

const FLOATING_SOURCE: &str = "Expected original floating Qwen3.5 source config";
const TEXT_CONFIG: &str = "Expected unquantized qwen3_5_text config";
const TIED: &str = "Inconsistent tied-embedding config";

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LayerKind {
    LinearAttention,
    FullAttention,
}

impl LayerKind {
    pub fn parse(name: &str) -> Option<LayerKind> {
        Some(match name {
            "linear_attention" => LayerKind::LinearAttention,
            "full_attention" => LayerKind::FullAttention,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            LayerKind::LinearAttention => "linear_attention",
            LayerKind::FullAttention => "full_attention",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Transform {
    Identity,
    /// [channels, 1, kernel] is stored as chronological [kernel, channels].
    ConvKc,
}

#[derive(Clone, Debug)]
pub struct SourceBinding {
    pub source: String,
    pub binding: String,
    pub source_shape: Vec<u64>,
    pub shape: Vec<u64>,
    pub format: Format,
    pub transform: Transform,
}

impl SourceBinding {
    /// Bytes of the stored representation of this role.
    pub fn nbytes(&self) -> u64 {
        if self.format.codec().quantized() {
            row_payload_bytes(self.shape[0], self.shape[1], self.format)
        } else {
            product(&self.shape) * self.format.dense_item_size()
        }
    }
}

pub fn product(shape: &[u64]) -> u64 {
    shape.iter().product()
}

#[derive(Clone, Debug)]
pub struct Config {
    pub hidden_size: i64,
    pub intermediate_size: i64,
    pub num_hidden_layers: i64,
    pub num_attention_heads: i64,
    pub num_key_value_heads: i64,
    pub head_dim: i64,
    pub linear_num_key_heads: i64,
    pub linear_num_value_heads: i64,
    pub linear_key_head_dim: i64,
    pub linear_value_head_dim: i64,
    pub linear_conv_kernel_dim: i64,
    pub vocab_size: i64,
    pub max_position_embeddings: i64,
    pub rms_norm_eps: f64,
    pub layer_types: Vec<LayerKind>,
    pub tie_word_embeddings: bool,
    pub eos_token_id: Vec<i64>,
    /// The admitted text config, including the resolved `tie_word_embeddings`.
    pub raw: Value,
}

#[derive(Clone, Debug)]
pub struct SourcePlan {
    pub config: Config,
    pub bindings: Vec<SourceBinding>,
    pub prefix: String,
    pub tied_embeddings: bool,
}

fn dimension(config: &Map<String, Value>, key: &str) -> Result<i64> {
    json::integer(config.get(key))
        .filter(|n| 0 < *n && *n < (1 << 31))
        .ok_or_else(|| Error::invalid("Qwen dimensions must be positive int32 values"))
}

fn fits(shape: &[u64]) -> bool {
    shape.iter().all(|d| 0 < *d && *d < (1 << 31))
}

/// Builds the role table. Matrix roles resolve their codec from the per-role
/// overrides first, then from the checkpoint's dominant format.
struct PlanBuilder<'a> {
    matrix_format: Format,
    overrides: &'a BTreeMap<String, Format>,
    used: BTreeSet<String>,
    specs: Vec<SourceBinding>,
}

impl PlanBuilder<'_> {
    fn fixed(
        &mut self,
        source: String,
        target: &str,
        shape: Vec<u64>,
        format: Format,
        transform: Transform,
        source_shape: Vec<u64>,
    ) -> Result<()> {
        if !fits(&shape) || !fits(&source_shape) {
            return Err(Error::invalid(
                "Derived Qwen tensor dimensions must fit positive int32",
            ));
        }
        self.specs.push(SourceBinding {
            source,
            binding: target.to_owned(),
            source_shape,
            shape,
            format,
            transform,
        });
        Ok(())
    }

    /// A quantized matrix role.
    fn matrix(&mut self, source: String, target: &str, shape: Vec<u64>) -> Result<()> {
        let format = self
            .overrides
            .get(target)
            .copied()
            .unwrap_or(self.matrix_format);
        self.used.insert(target.to_owned());
        self.fixed(
            source,
            target,
            shape.clone(),
            format,
            Transform::Identity,
            shape,
        )
    }
}

impl SourcePlan {
    /// `matrix_formats` maps logical matrix roles to canonical row codecs;
    /// any override that names no matrix role is an error.
    pub fn from_config(
        raw: &Value,
        matrix_format: Format,
        matrix_formats: &BTreeMap<String, Format>,
    ) -> Result<SourcePlan> {
        if matrix_formats
            .values()
            .any(|format| !format.codec().quantized())
        {
            return Err(Error::invalid(
                "matrix_formats must map logical matrix roles to canonical row codecs",
            ));
        }
        let Some(object) = raw.as_object() else {
            return Err(Error::invalid(FLOATING_SOURCE));
        };
        if !json::absent_or_null(object.get("quantization_config")) {
            return Err(Error::invalid(FLOATING_SOURCE));
        }
        let (text, prefix) = match json::text(object.get("model_type")) {
            Some("qwen3_5") => (object.get("text_config"), "model.language_model"),
            Some("qwen3_5_text") => (Some(raw), "model"),
            _ => {
                return Err(Error::invalid(
                    "Unsupported source model_type; expected Qwen3.5 text or conditional model",
                ))
            }
        };
        let Some(config) = text.and_then(Value::as_object) else {
            return Err(Error::invalid(TEXT_CONFIG));
        };
        if json::text(config.get("model_type")) != Some("qwen3_5_text")
            || !json::absent_or_null(config.get("quantization_config"))
        {
            return Err(Error::invalid(TEXT_CONFIG));
        }
        let h = dimension(config, "hidden_size")?;
        let i = dimension(config, "intermediate_size")?;
        let layers = dimension(config, "num_hidden_layers")?;
        let hq = dimension(config, "num_attention_heads")?;
        let hkv = dimension(config, "num_key_value_heads")?;
        let d = dimension(config, "head_dim")?;
        let hk = dimension(config, "linear_num_key_heads")?;
        let hv = dimension(config, "linear_num_value_heads")?;
        let dk = dimension(config, "linear_key_head_dim")?;
        let dv = dimension(config, "linear_value_head_dim")?;
        let kernel = dimension(config, "linear_conv_kernel_dim")?;
        let vocab = dimension(config, "vocab_size")?;
        let maximum = dimension(config, "max_position_embeddings")?;
        if hq % hkv != 0 || hv % hk != 0 || !matches!(dk, 64 | 128 | 256) || kernel > 32 {
            return Err(Error::invalid("Unsupported Qwen attention/GDN geometry"));
        }
        let empty_mlp_only = match config.get("mlp_only_layers") {
            None => true,
            Some(Value::Array(items)) => items.is_empty(),
            Some(_) => false,
        };
        if json::text(config.get("dtype")) != Some("bfloat16")
            || json::text(config.get("hidden_act")) != Some("silu")
            || config.get("attention_bias") != Some(&Value::Bool(false))
            || config.get("attn_output_gate") != Some(&Value::Bool(true))
            || !empty_mlp_only
        {
            return Err(Error::invalid(
                "Expected original BF16 bias-free gated-attention/SwiGLU Qwen",
            ));
        }
        let epsilon = json::number(config.get("rms_norm_eps"))
            .filter(|epsilon| epsilon.is_finite() && *epsilon > 0.0)
            .ok_or_else(|| Error::invalid("Invalid Qwen norm epsilon"))?;
        let layer_types: Vec<LayerKind> = match config.get("layer_types") {
            Some(Value::Array(kinds)) if kinds.len() as i64 == layers => kinds
                .iter()
                .map(|kind| LayerKind::parse(kind.as_str()?))
                .collect::<Option<Vec<_>>>(),
            _ => None,
        }
        .ok_or_else(|| {
            Error::invalid("Qwen requires an explicit supported type for every layer")
        })?;
        let tied = match object
            .get("tie_word_embeddings")
            .or_else(|| config.get("tie_word_embeddings"))
        {
            None => false,
            Some(Value::Bool(value)) => *value,
            Some(_) => return Err(Error::invalid(TIED)),
        };
        if matches!(config.get("tie_word_embeddings"), Some(Value::Bool(inner)) if *inner != tied)
        {
            return Err(Error::invalid(TIED));
        }
        match config.get("mamba_ssm_dtype") {
            None => {}
            Some(Value::String(value)) if value == "float32" => {}
            Some(_) => return Err(Error::invalid("Qwen GDN recurrent state must be FP32")),
        }
        let eos_message = "eos_token_id must be an integer or a list of integers";
        let eos_token_id = match config.get("eos_token_id") {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::Number(_)) => {
                vec![json::integer(config.get("eos_token_id")).ok_or_else(|| Error::invalid(eos_message))?]
            }
            Some(Value::Array(list)) => list
                .iter()
                .map(|value| json::integer(Some(value)))
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| Error::invalid(eos_message))?,
            Some(_) => return Err(Error::invalid(eos_message)),
        };
        if !json::absent_or_null(config.get("venturi_gguf_q8_0")) {
            return Err(Error::invalid(
                "Historical GGUF bridge parameters are not canonical HF parameters",
            ));
        }
        let mut admitted = config.clone();
        admitted.insert("tie_word_embeddings".to_owned(), Value::Bool(tied));
        let config = Config {
            hidden_size: h,
            intermediate_size: i,
            num_hidden_layers: layers,
            num_attention_heads: hq,
            num_key_value_heads: hkv,
            head_dim: d,
            linear_num_key_heads: hk,
            linear_num_value_heads: hv,
            linear_key_head_dim: dk,
            linear_value_head_dim: dv,
            linear_conv_kernel_dim: kernel,
            vocab_size: vocab,
            max_position_embeddings: maximum,
            rms_norm_eps: epsilon,
            layer_types,
            tie_word_embeddings: tied,
            eos_token_id,
            raw: Value::Object(admitted),
        };

        let (h, i, hq, hkv, d) = (h as u64, i as u64, hq as u64, hkv as u64, d as u64);
        let (hk, hv, dk, dv, kernel, vocab) = (
            hk as u64,
            hv as u64,
            dk as u64,
            dv as u64,
            kernel as u64,
            vocab as u64,
        );
        let mut builder = PlanBuilder {
            matrix_format,
            overrides: matrix_formats,
            used: BTreeSet::new(),
            specs: Vec::new(),
        };
        builder.matrix(
            format!("{prefix}.embed_tokens.weight"),
            "text/token_embedding",
            vec![vocab, h],
        )?;
        if !tied {
            builder.matrix(
                "lm_head.weight".to_owned(),
                "text/output_head",
                vec![vocab, h],
            )?;
        }
        builder.fixed(
            format!("{prefix}.norm.weight"),
            "text/output_norm",
            vec![h],
            Format::Bf16,
            Transform::Identity,
            vec![h],
        )?;
        for layer in 0..layers {
            let (src, dst) = (
                format!("{prefix}.layers.{layer}."),
                format!("text/layers/{layer}/"),
            );
            builder.fixed(
                format!("{src}input_layernorm.weight"),
                &format!("{dst}input_norm"),
                vec![h],
                Format::Bf16,
                Transform::Identity,
                vec![h],
            )?;
            builder.fixed(
                format!("{src}post_attention_layernorm.weight"),
                &format!("{dst}post_attention_norm"),
                vec![h],
                Format::Bf16,
                Transform::Identity,
                vec![h],
            )?;
            for (name, shape) in [("gate", vec![i, h]), ("up", vec![i, h]), ("down", vec![h, i])] {
                builder.matrix(
                    format!("{src}mlp.{name}_proj.weight"),
                    &format!("{dst}mlp/{name}"),
                    shape,
                )?;
            }
            match config.layer_types[layer as usize] {
                LayerKind::LinearAttention => {
                    let (channels, values) = (2 * hk * dk + hv * dv, hv * dv);
                    for (name, target, shape) in [
                        ("in_proj_qkv", "qkv", vec![channels, h]),
                        ("in_proj_z", "z", vec![values, h]),
                        ("out_proj", "output", vec![h, values]),
                    ] {
                        builder.matrix(
                            format!("{src}linear_attn.{name}.weight"),
                            &format!("{dst}gdn/{target}"),
                            shape,
                        )?;
                    }
                    // Preserve small sensitive a/b projections as BF16, not
                    // a quantized matrix.
                    for name in ["a", "b"] {
                        builder.fixed(
                            format!("{src}linear_attn.in_proj_{name}.weight"),
                            &format!("{dst}gdn/{name}"),
                            vec![hv, h],
                            Format::Bf16,
                            Transform::Identity,
                            vec![hv, h],
                        )?;
                    }
                    builder.fixed(
                        format!("{src}linear_attn.conv1d.weight"),
                        &format!("{dst}gdn/convolution"),
                        vec![kernel, channels],
                        Format::Bf16,
                        Transform::ConvKc,
                        vec![channels, 1, kernel],
                    )?;
                    for (name, target) in [("A_log", "a_log"), ("dt_bias", "dt_bias")] {
                        builder.fixed(
                            format!("{src}linear_attn.{name}"),
                            &format!("{dst}gdn/{target}"),
                            vec![hv],
                            Format::Fp32,
                            Transform::Identity,
                            vec![hv],
                        )?;
                    }
                    builder.fixed(
                        format!("{src}linear_attn.norm.weight"),
                        &format!("{dst}gdn/norm"),
                        vec![dv],
                        Format::Fp32,
                        Transform::Identity,
                        vec![dv],
                    )?;
                }
                LayerKind::FullAttention => {
                    for (name, shape) in [
                        ("q", vec![2 * hq * d, h]),
                        ("k", vec![hkv * d, h]),
                        ("v", vec![hkv * d, h]),
                        ("o", vec![h, hq * d]),
                    ] {
                        builder.matrix(
                            format!("{src}self_attn.{name}_proj.weight"),
                            &format!("{dst}attention/{name}"),
                            shape,
                        )?;
                    }
                    for name in ["q", "k"] {
                        builder.fixed(
                            format!("{src}self_attn.{name}_norm.weight"),
                            &format!("{dst}attention/{name}_norm"),
                            vec![d],
                            Format::Bf16,
                            Transform::Identity,
                            vec![d],
                        )?;
                    }
                }
            }
        }
        if tied {
            if let Some(head) = matrix_formats.get("text/output_head") {
                let embedding = matrix_formats
                    .get("text/token_embedding")
                    .copied()
                    .unwrap_or(matrix_format);
                if *head != embedding {
                    return Err(Error::invalid(
                        "Tied embedding/head must use the same matrix codec",
                    ));
                }
                builder.used.insert("text/output_head".to_owned());
            }
        }
        let unknown: Vec<&str> = matrix_formats
            .keys()
            .filter(|role| !builder.used.contains(*role))
            .map(String::as_str)
            .collect();
        if !unknown.is_empty() {
            return Err(Error::invalid(format!(
                "Unknown or non-matrix codec override: {unknown:?}"
            )));
        }
        Ok(SourcePlan {
            config,
            bindings: builder.specs,
            prefix: prefix.to_owned(),
            tied_embeddings: tied,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn source_config() -> Value {
        json::parse(
            r#"{
              "model_type": "qwen3_5",
              "tie_word_embeddings": false,
              "text_config": {
                "model_type": "qwen3_5_text",
                "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
                "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
                "linear_num_key_heads": 4, "linear_num_value_heads": 4,
                "linear_key_head_dim": 64, "linear_value_head_dim": 64,
                "linear_conv_kernel_dim": 4, "vocab_size": 100,
                "max_position_embeddings": 4096, "rms_norm_eps": 1e-6,
                "dtype": "bfloat16", "hidden_act": "silu", "attention_bias": false,
                "attn_output_gate": true,
                "layer_types": ["linear_attention", "full_attention"]
              }
            }"#,
        )
        .unwrap()
    }

    #[test]
    fn derives_roles_from_original_names() {
        let plan = SourcePlan::from_config(&source_config(), Format::Q8, &BTreeMap::new()).unwrap();
        assert_eq!(plan.prefix, "model.language_model");
        // 3 globals + (5 common + 9 GDN) + (5 common + 6 attention).
        assert_eq!(plan.bindings.len(), 3 + 14 + 11);
        let roles: Vec<&str> = plan.bindings.iter().map(|b| b.binding.as_str()).collect();
        assert!(roles.contains(&"text/layers/0/gdn/convolution"));
        assert!(roles.contains(&"text/layers/1/attention/o"));
        assert_eq!(
            plan.bindings[0].source,
            "model.language_model.embed_tokens.weight"
        );
        let conv = plan
            .bindings
            .iter()
            .find(|b| b.binding.ends_with("gdn/convolution"))
            .unwrap();
        assert_eq!(conv.shape, vec![4, 2 * 4 * 64 + 4 * 64]);
        assert_eq!(conv.source_shape, vec![2 * 4 * 64 + 4 * 64, 1, 4]);
        assert_eq!(conv.transform, Transform::ConvKc);
    }

    #[test]
    fn applies_per_role_codec_overrides_and_rejects_unknown_roles() {
        let overrides: BTreeMap<String, Format> = [
            ("text/token_embedding".to_owned(), Format::Q5),
            ("text/output_head".to_owned(), Format::Q5),
        ]
        .into_iter()
        .collect();
        let plan = SourcePlan::from_config(&source_config(), Format::Q8, &overrides).unwrap();
        assert_eq!(plan.bindings[0].format, Format::Q5);
        assert_eq!(
            plan.bindings
                .iter()
                .find(|b| b.binding == "text/output_head")
                .unwrap()
                .format,
            Format::Q5
        );
        let bad: BTreeMap<String, Format> =
            [("text/layers/0/input_norm".to_owned(), Format::Q5)]
                .into_iter()
                .collect();
        assert!(SourcePlan::from_config(&source_config(), Format::Q8, &bad).is_err());
        let dense: BTreeMap<String, Format> =
            [("text/token_embedding".to_owned(), Format::Bf16)].into_iter().collect();
        assert!(SourcePlan::from_config(&source_config(), Format::Q8, &dense).is_err());
    }

    #[test]
    fn rejects_guessed_or_unsupported_geometry() {
        let mut raw = source_config();
        raw["text_config"]["attn_output_gate"] = Value::Bool(false);
        assert!(SourcePlan::from_config(&raw, Format::Q8, &BTreeMap::new()).is_err());
        let mut raw = source_config();
        raw["text_config"]["linear_key_head_dim"] = Value::from(96);
        assert!(SourcePlan::from_config(&raw, Format::Q8, &BTreeMap::new()).is_err());
        let mut raw = source_config();
        raw["text_config"]["layer_types"] = Value::Array(vec![Value::from("sliding_attention")]);
        assert!(SourcePlan::from_config(&raw, Format::Q8, &BTreeMap::new()).is_err());
        let mut raw = source_config();
        raw["quantization_config"] = Value::Null;
        raw["text_config"]["tie_word_embeddings"] = Value::Bool(true);
        assert!(SourcePlan::from_config(&raw, Format::Q8, &BTreeMap::new()).is_err());
    }
}
