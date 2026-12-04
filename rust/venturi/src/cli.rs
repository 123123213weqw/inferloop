//! Command line: explicit arguments, fail-closed admission, JSON reports.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use clap::{Args, Parser, Subcommand};
use serde_json::{json, Value};

use venturi::cuda::Cuda;
use venturi::native::{HostConstants, QwenRuntime};
use venturi::nvtx::Nvtx;
use venturi::qwen::model::{
    self, Activation, LinearImplementation, LoadOptions, NativeQwenModel, SessionInfo,
    WeightMode,
};
use venturi::qwen::weights::QwenWeights;
use venturi::text::LocalTokenizer;
use venturi::{Error, Result};

#[derive(Parser)]
#[command(
    name = "venturi",
    version,
    about = "Venturi inference engine: Rust host over the owned CUDA/C++ runtime"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Native Qwen text runtime: owned C++/CUDA execution.
    QwenNative {
        #[command(flatten)]
        model: ModelArgs,
        #[command(subcommand)]
        action: QwenAction,
    },
}

#[derive(Args)]
struct ModelArgs {
    /// Venturi Qwen text checkpoint (.safetensors).
    path: PathBuf,
    /// libventuri_ops_*.so built for the target GPU.
    #[arg(long, requires = "qwen_library")]
    ops_library: Option<PathBuf>,
    /// libventuri_qwen.so linked against that operator library.
    #[arg(long)]
    qwen_library: Option<PathBuf>,
    /// libventuri_hostops.so: device-libm constant preparation.
    #[arg(long)]
    hostops_library: Option<PathBuf>,
    /// Directory holding all three native libraries.
    #[arg(long, conflicts_with_all = ["ops_library", "qwen_library", "hostops_library"])]
    library_dir: Option<PathBuf>,
}

#[derive(Subcommand)]
enum QwenAction {
    /// Admit and describe the checkpoint. No GPU and no native libraries.
    Inspect,
    /// Load the native libraries and open the CUDA device. No model.
    Probe(ProbeArgs),
    /// Greedy generation from token ids or a raw prompt.
    Generate(GenerateArgs),
    /// Encode raw texts and decode them back. No GPU, no native libraries.
    Tokenize(TokenizeArgs),
}

#[derive(Args)]
struct TokenizeArgs {
    /// Local tokenizer.json. No network access, no chat template.
    #[arg(long)]
    tokenizer: PathBuf,
    /// Raw text to encode; repeatable.
    #[arg(long = "text", required = true)]
    texts: Vec<String>,
}

#[derive(Args)]
struct ProbeArgs {
    /// CUDA device ordinal.
    #[arg(long, default_value_t = 0)]
    device: i32,
}

#[derive(Args)]
struct GenerateArgs {
    /// Prompt token ids, comma separated.
    #[arg(long, value_delimiter = ',', conflicts_with = "prompt")]
    token_ids: Option<Vec<i64>>,
    /// Raw prompt text; requires --tokenizer.
    #[arg(long, requires = "tokenizer")]
    prompt: Option<String>,
    /// Local tokenizer.json. No network access, no chat template.
    #[arg(long)]
    tokenizer: Option<PathBuf>,
    /// Activation storage and KV precision.
    #[arg(long, default_value = "bf16")]
    dtype: String,
    /// CUDA device ordinal.
    #[arg(long, default_value_t = 0)]
    device: i32,
    /// Weight residency mode.
    #[arg(long, default_value = "resident")]
    weight_mode: String,
    /// Native workspace width, 1..=1024. Defaults to --max-new-tokens.
    #[arg(long)]
    max_tokens: Option<i32>,
    #[arg(long, default_value_t = 32)]
    max_new_tokens: i32,
    /// Bytes kept free on the device beyond the model's own budget.
    #[arg(long, default_value_t = 512)]
    reserve_mib: u64,
    /// Session capacity in tokens. Defaults to prompt plus --max-new-tokens.
    #[arg(long)]
    capacity: Option<i64>,
    /// EOS token ids, comma separated. Defaults to the checkpoint config.
    #[arg(long, value_delimiter = ',')]
    eos_token_ids: Option<Vec<i64>>,
    /// Generate exactly --max-new-tokens; ignore EOS.
    #[arg(long)]
    no_eos: bool,
    /// Dequantize row-codec weights to resident FP16 at load.
    #[arg(long)]
    dequant_resident: bool,
    /// Row-codec linear implementation.
    #[arg(long, default_value = "auto")]
    linear_implementation: String,
    /// JSON file of {name, token_ids, max_new_tokens} prompts; one fresh session each.
    #[arg(long, conflicts_with_all = ["token_ids", "prompt"])]
    prompts_file: Option<PathBuf>,
    /// Write the native descriptors as JSON for reference comparison.
    #[arg(long)]
    dump_descriptors: Option<PathBuf>,
    /// Peak device memory bandwidth in GB/s for the roofline ledger, e.g. the
    /// card's specification. Model-based bytes; not a counter measurement.
    #[arg(long)]
    peak_bandwidth_gbps: Option<f64>,
    /// Emit NVTX ranges `venturi.load` and `venturi.<prompt>.generate` so a
    /// profiler can select one generation.
    #[arg(long)]
    nvtx: bool,
    /// Fresh session per run. Runs are reported individually, never summed.
    #[arg(long, default_value_t = 1)]
    repeat: usize,
    /// Write the host-prepared constants for reference comparison.
    #[arg(long)]
    dump_constants: Option<PathBuf>,
}

struct Libraries {
    qwen: PathBuf,
    ops: PathBuf,
    hostops: PathBuf,
}

fn resolve_libraries(args: &ModelArgs) -> Result<Libraries> {
    if let Some(dir) = &args.library_dir {
        let dir = venturi::expand_user(dir);
        let (mut qwen, mut ops, mut hostops) = (None, None, None);
        for entry in std::fs::read_dir(&dir)? {
            let path = entry?.path();
            let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
                continue;
            };
            if name == "libventuri_qwen.so" {
                qwen = Some(path);
            } else if name.starts_with("libventuri_ops_") && name.ends_with(".so") {
                ops = Some(path);
            } else if name == "libventuri_hostops.so" {
                hostops = Some(path);
            }
        }
        let missing = [
            ("libventuri_qwen.so", qwen.is_none()),
            ("libventuri_ops_*.so", ops.is_none()),
            ("libventuri_hostops.so", hostops.is_none()),
        ]
        .into_iter()
        .filter(|(_, absent)| *absent)
        .map(|(name, _)| name)
        .collect::<Vec<_>>();
        if !missing.is_empty() {
            return Err(Error::invalid(format!(
                "--library-dir {} is missing {}",
                dir.display(),
                missing.join(", ")
            )));
        }
        return Ok(Libraries {
            qwen: qwen.unwrap(),
            ops: ops.unwrap(),
            hostops: hostops.unwrap(),
        });
    }
    match (
        args.qwen_library.clone(),
        args.ops_library.clone(),
        args.hostops_library.clone(),
    ) {
        (Some(qwen), Some(ops), Some(hostops)) => Ok(Libraries { qwen, ops, hostops }),
        _ => Err(Error::invalid(
            "Pass --library-dir, or all of --qwen-library, --ops-library and --hostops-library",
        )),
    }
}

fn inspect(args: &ModelArgs) -> Result<Value> {
    let weights = QwenWeights::open(&args.path)?;
    let config = weights.config();
    let mut stored_bytes_by_format: BTreeMap<&str, u64> = BTreeMap::new();
    for binding in &weights.plan.bindings {
        *stored_bytes_by_format.entry(binding.format.name()).or_default() += binding.nbytes();
    }
    let mut layers: BTreeMap<&str, usize> = BTreeMap::new();
    for kind in &config.layer_types {
        *layers.entry(kind.name()).or_default() += 1;
    }
    let metadata = weights.source.metadata();
    Ok(json!({
        "artifact": venturi::expand_user(&args.path).to_string_lossy(),
        "file_bytes": weights.source.stamp().size,
        "header_sha256": weights.source.header_sha256(),
        "payload_bytes": weights.source.payload_bytes(),
        "tensor_count": weights.source.tensor_count(),
        "metadata_keys": metadata.keys().collect::<Vec<_>>(),
        "component": metadata.get("venturi.component"),
        "matrix_format": metadata.get("venturi.matrix_format"),
        "roles": weights.tensors().count(),
        "stored_bytes_by_format": stored_bytes_by_format,
        "layers": layers,
        "config": {
            "hidden_size": config.hidden_size,
            "intermediate_size": config.intermediate_size,
            "num_hidden_layers": config.num_hidden_layers,
            "num_attention_heads": config.num_attention_heads,
            "num_key_value_heads": config.num_key_value_heads,
            "head_dim": config.head_dim,
            "linear_num_key_heads": config.linear_num_key_heads,
            "linear_num_value_heads": config.linear_num_value_heads,
            "linear_key_head_dim": config.linear_key_head_dim,
            "linear_value_head_dim": config.linear_value_head_dim,
            "linear_conv_kernel_dim": config.linear_conv_kernel_dim,
            "vocab_size": config.vocab_size,
            "max_position_embeddings": config.max_position_embeddings,
            "rms_norm_eps": config.rms_norm_eps,
            "tie_word_embeddings": config.tie_word_embeddings,
            "eos_token_id": config.eos_token_id,
        },
        "has_provenance": weights.provenance.is_some(),
    }))
}

fn probe(args: &ModelArgs, options: &ProbeArgs) -> Result<Value> {
    let libraries = resolve_libraries(args)?;
    let runtime = QwenRuntime::load(&libraries.qwen, &libraries.ops)?;
    let host = HostConstants::load(&libraries.hostops)?;
    let cuda = Cuda::open(options.device)?;
    let (free_bytes, total_bytes) = cuda.free_and_total_bytes()?;
    Ok(json!({
        "operator_library": {
            "path": runtime.ops_path,
            // ABI and architecture are plain integer getters.
            "abi": unsafe { (runtime.blocks_abi)() },
            "architecture": runtime.architecture,
        },
        "qwen_runtime": {
            "path": runtime.qwen_path,
            "abi": venturi_sys::VENTURI_QWEN_ABI,
            "architecture": runtime.architecture,
        },
        "host_constants": {
            "path": host.path,
            "abi": venturi_sys::VENTURI_HOST_ABI,
            "architecture": host.architecture,
        },
        "device": {
            "ordinal": cuda.ordinal,
            "capability": [cuda.capability.0, cuda.capability.1],
            "free_bytes": free_bytes,
            "total_bytes": total_bytes,
            "driver_version": cuda.driver_version,
        },
        "matches_blocks_architecture":
            cuda.capability == (runtime.architecture / 10, runtime.architecture % 10),
    }))
}

fn tokenize(args: &ModelArgs, options: &TokenizeArgs) -> Result<Value> {
    let vocab = QwenWeights::open(&args.path)?.config().vocab_size;
    let tokenizer = LocalTokenizer::open(&options.tokenizer, vocab)?;
    let cases = options
        .texts
        .iter()
        .map(|text| {
            let ids = tokenizer.encode(text)?;
            let decoded = tokenizer.decode(&ids)?;
            Ok(json!({ "text": text, "ids": ids, "decoded": decoded }))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(json!({
        "tokenizer": {
            "path": tokenizer.path().to_string_lossy(),
            "sha256": tokenizer.sha256,
        },
        "cases": cases,
    }))
}

struct PromptFile {
    name: String,
    token_ids: Vec<i64>,
    max_new_tokens: i32,
}

fn read_prompts(path: &std::path::Path) -> Result<Vec<PromptFile>> {
    let value: Value = serde_json::from_slice(&std::fs::read(path)?)
        .map_err(|error| Error::invalid(format!("Invalid prompts file: {error}")))?;
    let Some(list) = value.as_array() else {
        return Err(Error::invalid("A prompts file must be a JSON array"));
    };
    list.iter()
        .map(|prompt| {
            Ok(PromptFile {
                name: prompt.get("name").and_then(Value::as_str).unwrap_or("").to_owned(),
                token_ids: prompt
                    .get("token_ids")
                    .and_then(Value::as_array)
                    .ok_or_else(|| Error::invalid("Every prompt needs a token_ids array"))?
                    .iter()
                    .map(|id| {
                        id.as_i64().ok_or_else(|| Error::invalid("token_ids must be integers"))
                    })
                    .collect::<Result<Vec<_>>>()?,
                max_new_tokens: prompt
                    .get("max_new_tokens")
                    .and_then(Value::as_i64)
                    .ok_or_else(|| Error::invalid("Every prompt needs max_new_tokens"))?
                    as i32,
            })
        })
        .collect()
}

fn session_info(info: &SessionInfo, peer: [u64; 4]) -> Value {
    json!({
        "peer_device_index": if peer[0] != 0 { Some(peer[0] as i64 - 1) } else { None },
        "peer_device_bytes": peer[1],
        "peer_input_copy_bytes": peer[2],
        "peer_output_copy_bytes": peer[3],
        "position": info.position,
        "failed": info.failed,
        "model_device_bytes": info.model_device_bytes,
        "request_device_bytes": info.request_device_bytes,
        "pinned_host_bytes": info.pinned_host_bytes,
        "mapped_payload_bytes": info.mapped_payload_bytes,
        "model_weight_upload_bytes": info.model_weight_upload_bytes,
        "streaming_embedding_upload_bytes": info.streaming_embedding_upload_bytes,
    })
}

fn generate(args: &ModelArgs, options: &GenerateArgs) -> Result<Value> {
    let weights = QwenWeights::open(&args.path)?;
    let dtype = Activation::parse(&options.dtype)?;
    let weight_mode = WeightMode::parse(&options.weight_mode)?;
    let linear_implementation = LinearImplementation::parse(&options.linear_implementation)?;
    if options.max_new_tokens <= 0 {
        return Err(Error::invalid("max-new-tokens must be positive"));
    }
    let max_tokens = options.max_tokens.unwrap_or(options.max_new_tokens);
    let vocab = weights.config().vocab_size;
    let (tokenizer, tokenizer_report) = match &options.prompt {
        Some(_) => {
            let path = options.tokenizer.as_deref().expect("clap requires --tokenizer");
            let tokenizer = LocalTokenizer::open(path, vocab)?;
            let report = json!({
                "path": tokenizer.path().to_string_lossy(),
                "sha256": tokenizer.sha256,
            });
            (Some(tokenizer), Some(report))
        }
        None => (None, None),
    };
    // Each prompt runs on its own fresh session and is reported on its own.
    let default_maximum = options.max_new_tokens;
    let mut prompts: Vec<(String, Vec<i64>, i32)> = Vec::new();
    if let Some(path) = &options.prompts_file {
        for prompt in read_prompts(path)? {
            prompts.push((prompt.name, prompt.token_ids, prompt.max_new_tokens));
        }
    } else if let Some(text) = &options.prompt {
        let tokenizer = tokenizer.as_ref().expect("a prompt requires a tokenizer");
        prompts.push((String::from("prompt"), tokenizer.encode(text)?, default_maximum));
    } else if let Some(ids) = &options.token_ids {
        if ids.is_empty() {
            return Err(Error::invalid("generate requires at least one --token-ids value"));
        }
        prompts.push((String::from("token-ids"), ids.clone(), default_maximum));
    } else {
        return Err(Error::invalid(
            "generate requires a raw --prompt or explicit --token-ids",
        ));
    }
    for (_, ids, maximum) in &prompts {
        if ids.is_empty() || *maximum <= 0 {
            return Err(Error::invalid("every prompt needs tokens and a positive token budget"));
        }
        if let Some(bad) = ids.iter().find(|id| **id < 0 || **id >= vocab) {
            return Err(Error::invalid(format!(
                "prompt token id {bad} is outside the {vocab}-token vocabulary"
            )));
        }
    }
    let eos = if options.no_eos {
        Vec::new()
    } else {
        options
            .eos_token_ids
            .clone()
            .unwrap_or_else(|| weights.config().eos_token_id.clone())
    };
    let context = weights.config().max_position_embeddings;
    let capacity_of = |ids: &[i64], maximum: i32| -> Result<i64> {
        let capacity = options.capacity.unwrap_or(ids.len() as i64 + maximum as i64);
        if capacity < ids.len() as i64 + maximum as i64 || capacity > context {
            return Err(Error::invalid(
                "Requested generation exceeds explicit capacity/context",
            ));
        }
        Ok(capacity)
    };
    let load = LoadOptions {
        weight_mode,
        dtype,
        device: options.device,
        max_tokens,
        reserve_bytes: options.reserve_mib << 20,
        dequant_resident: options.dequant_resident,
        linear_implementation,
    };
    let nvtx = options
        .nvtx
        .then(Nvtx::load)
        .transpose()?
        .map(Arc::new);
    let begun = Instant::now();
    let libraries = resolve_libraries(args)?;
    let runtime = Arc::new(QwenRuntime::load(&libraries.qwen, &libraries.ops)?);
    let host = HostConstants::load(&libraries.hostops)?;
    let _loading = nvtx.as_ref().map(|nvtx| nvtx.range("venturi.load"));
    let dump = model::Dump {
        constants: options.dump_constants.is_some(),
        descriptors: options.dump_descriptors.clone(),
    };
    let (model, constants) = NativeQwenModel::load(
        Arc::clone(&runtime),
        &host,
        &weights,
        &load,
        Some(&dump),
    )?;
    drop(_loading);
    let load_seconds = begun.elapsed().as_secs_f64();
    if let Some(path) = &options.dump_constants {
        model::write_constants(path, &constants)?;
    }
    let budget = &model.budget;
    let mut runs = Vec::new();
    for _ in 0..options.repeat.max(1) {
        for (name, ids, maximum) in &prompts {
            let _range = nvtx
                .as_ref()
                .map(|nvtx| nvtx.range(&format!("venturi.{name}.generate")));
            let session = model.create_session(capacity_of(ids, *maximum)?)?;
            let generated = session.generate(ids, *maximum, &eos)?;
            let scorecard = options
                .peak_bandwidth_gbps
                .map(|peak| scorecard(&model, &generated, ids.len(), peak))
                .transpose()?;
            let text = match &tokenizer {
                Some(tokenizer) => Some(tokenizer.decode(&generated.tokens)?),
                None => None,
            };
            runs.push(json!({
                "name": name,
                "max_new_tokens": maximum,
                "prompt_tokens": ids.len(),
                "tokens": generated.tokens,
                "count": generated.tokens.len(),
                "text": text,
                "first_token_seconds": generated.first_token_seconds,
                "generation_seconds": generated.generation_seconds,
                "decode_tokens_per_second": generated.decode_tokens_per_second(),
                "scorecard": scorecard,
                "session": session_info(&session.info()?, session.parallel_info()?),
            }));
        }
    }
    Ok(json!({
        "command": "generate",
        "artifact": venturi::expand_user(&args.path).to_string_lossy(),
        "host": "rust",
        "activation": dtype.name(),
        "weight_mode": weight_mode.name(),
        "linear_implementation": linear_implementation.name(),
        "dequant_resident": options.dequant_resident,
        "device": options.device,
        "max_tokens": max_tokens,
        "reserve_bytes": load.reserve_bytes,
        "eos_token_ids": eos,
        "tokenizer": tokenizer_report,
        "load_seconds": load_seconds,
        "load": {
            "total_seconds": load_seconds,
            "phases_seconds": {
                "admission": model.phases.admission_seconds,
                "budget": model.phases.budget_seconds,
                "constants": model.phases.constants_seconds,
                "native_create": model.phases.native_create_seconds,
            },
            "budget": {
                "weight_bytes": budget.weight_bytes,
                "small_bytes": budget.small_bytes,
                "peak_bytes": budget.peak_bytes,
                "required_bytes": budget.required_bytes,
                "rotary_dim": budget.rope.rotary_dim,
            },
            "linear_contracts": model.linear_contracts.iter().map(|contract| json!({
                "format": contract.format.name(),
                "layout": contract.layout,
                "activation_policy": contract.activation_policy,
                "weight_decode": contract.weight_decode,
                "accumulation": contract.accumulation,
                "native_plan": contract.native_plan.map(|plan| json!({
                    "bits": plan.bits,
                    "group": plan.group,
                    "activation_passes": plan.activation_passes,
                    "family_id": plan.family_id,
                    "min_hmma_tokens": plan.min_hmma_tokens,
                    "resident_shadow": plan.resident_shadow,
                })),
                "selected_family": contract.selected_family,
            })).collect::<Vec<_>>(),
        },
        "runs": runs,
        "timing_scope": "Load and preparation are reported separately from generation. generation_seconds is the whole native loop including prefill; decode_tokens_per_second is steady-state decode after the first token. Repeated runs use fresh sessions and are reported individually, never summed.",
    }))
}

/// Model-based roofline accounting for the steady-state decode of one run.
fn scorecard(
    model: &NativeQwenModel,
    generated: &model::Generated,
    prompt_tokens: usize,
    peak_gbps: f64,
) -> Result<Value> {
    if !(peak_gbps.is_finite() && peak_gbps > 0.0) {
        return Err(Error::invalid("peak bandwidth must be a positive GB/s value"));
    }
    let peak = peak_gbps * 1e9;
    let steps = generated.tokens.len().saturating_sub(1) as u64;
    let first_context = prompt_tokens as u64 + 1;
    let roofline_seconds = model.decode_roofline_seconds(first_context, steps, peak);
    let achieved_seconds = generated.generation_seconds - generated.first_token_seconds;
    Ok(json!({
        "scope": "Steady-state decode after the first token. Model-based byte ledger against an explicit peak bandwidth; not a hardware-counter measurement.",
        "peak_bandwidth_bytes_per_second": peak,
        "decode_steps": steps,
        "context_tokens_first_step": first_context,
        "context_tokens_last_step": first_context + steps.saturating_sub(1),
        "bytes_first_step": model.decode_step_bytes(first_context),
        "bytes_last_step": model.decode_step_bytes(first_context + steps.saturating_sub(1)),
        "roofline_seconds": roofline_seconds,
        "achieved_seconds": achieved_seconds,
        "roofline_utilization": (steps > 0 && achieved_seconds > 0.0)
            .then(|| roofline_seconds / achieved_seconds),
    }))
}

pub fn run() -> Result<()> {
    let cli = Cli::parse();
    let report = match cli.command {
        Command::QwenNative { model, action } => match action {
            QwenAction::Inspect => inspect(&model)?,
            QwenAction::Probe(probe_args) => probe(&model, &probe_args)?,
            QwenAction::Generate(options) => generate(&model, &options)?,
            QwenAction::Tokenize(options) => tokenize(&model, &options)?,
        },
    };
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
