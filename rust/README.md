# Rust host

Inferloop's host side in Rust. It admits a checkpoint, plans the residency
budget, prepares the small constants and assembles the explicit native
descriptors. The owned CUDA/C++ runtime keeps owning weight planes, buffers,
state and the generation loop. The Python host remains the reference: every
port is accepted only when it matches the Python host bit for bit.

## Status (2026-12-04)

Ported: the single-device native Qwen text runtime with the A16 projection
policy, exposed as `inspect`, `probe`, `generate` and `tokenize`.

Verified against the Python host on an RTX 4090 D (SM89, driver 580.196.07)
with the 27B Q5 artifact (`q5_g64_fp16`, FP16 activations, 64 layers):

| Check | Result |
| --- | --- |
| Host-prepared constants | identical: 450 records, 26,238,496 values |
| Native descriptors | identical: config, span, 64 layer tables |
| Greedy tokens | identical: 6 prompts, 1,024 tokens, contexts 1..1151 |
| Tokenizer encode and decode | identical on 6 texts |
| Decode throughput | equal within run-to-run noise (the loop is native) |
| `cargo test` | 10 passed |

Load time is dominated by reading the weights from disk (60..190 s on the
validation host) and moved in both directions between runs. No load-time
claim is made.

Not ported: streaming, batch, MTP and PD sessions; TP/PP; the `int8` and
residual projection profiles; VRAM-first KV; sealed metadata; the dense model
paths (Pythia, Llama, Flash-Next); HTTP serving and telemetry collectors.
The SM70 (V100) build compiles but has not been run: its validation GPUs are
occupied by a production service.

## Layout

| Path | Contents |
| --- | --- |
| `venturi-sys/` | Raw C ABI of the two native libraries and of the CUDA driver. Hand-written; every layout and ABI number is checked again at load time. |
| `venturi/` | The engine and the `venturi` binary: strict safetensors container, codec registry, Qwen role admission, RoPE tables, residency budget, linear-contract validation, the runtime binding and the CLI. |
| `native/` | `libventuri_hostops.so`: the one constant the host must not compute itself. |
| `scripts/build-on-server.sh` | The remote build. |
| `verification/` | Reference dumps from the Python host, the comparison, and the GPU-host scripts: `run-on-star.sh` for the bit-level parity, `counters-on-star.sh` for the counter measurement (`timeline.py`, `counters.py`). |

## Build

Nothing is compiled on the editing machine.

```sh
rust/remote.sh build   # or: rust/remote.sh test
```

This syncs `src/` and `rust/` to the build server (`WZU_V100`), builds the
operator library, the Qwen runtime and the host-constant kernel for `sm89`
with nvcc, then builds the Rust host with cargo. The result is one
relocatable directory, `dist/<arch>/`, holding the three libraries under the
names the loader needs, and `target/release/venturi`.

The first build needs a Rust toolchain on the build server. The one used here
lives under `/home/wzu/data/{cargo,rustup}` and reaches crates.io through the
`rsproxy.cn` mirror.

## Use

```sh
venturi qwen-native MODEL.safetensors inspect
venturi qwen-native MODEL.safetensors --library-dir DIST probe
venturi qwen-native MODEL.safetensors --library-dir DIST generate \
    --token-ids 9707,11,1879 --max-new-tokens 64 --dtype fp16 \
    --peak-bandwidth-gbps 1008
venturi qwen-native MODEL.safetensors tokenize --tokenizer tokenizer.json --text "hello"
```

Libraries are opened by explicit path; there is no plugin lookup. The Qwen
runtime must be linked to the very operator library instance the host opened.
`inspect` and `tokenize` need neither a GPU nor the native libraries.

## Two things the port had to get right

**Gate constants are computed on the device.** The Python host evaluates
`exp(A_log)` with torch on the GPU. The same values rounded on the CPU differ
by one ULP for 691 of the 2,304 `A_log` entries of a real checkpoint, which is
enough to drift away from reference tokens. The host therefore calls a
one-line kernel in `native/host_constants.cu` instead of reimplementing device
libm; that kernel matched `torch.exp` on every value.

**Driver entry points are the `_v2` ones.** `cuda.h` maps `cuMemAlloc`,
`cuMemFree`, `cuMemGetInfo`, `cuMemcpyHtoD` and `cuMemcpyDtoH` to their `_v2`
symbols. The unversioned exports are CUDA 3.x compatibility stubs that reject
a modern context with `CUDA_ERROR_INVALID_CONTEXT`.

## Measurement

Two ledgers, never mixed. `generate --peak-bandwidth-gbps` prints a model-based
ledger for the steady decode: every weight once, the attention KV of the whole
context, and the GDN recurrent state read and written, divided by an explicit
peak. It is arithmetic. `verification/counters-on-star.sh` measures the same
steps with hardware counters, in three separate runs: an unprofiled Rust
generate for the step time, a CUPTI timeline for the step window and for the
time the host spends between launches, and Nsight Compute over two whole decode
steps. The counter window is translated from the timeline's kernel ordinals,
and every profiled kernel name must match the timeline's before a byte is
summed. `ncu` runs as administrator because `RmProfilingAdminOnly` is 1 on this
host; clocks are not locked, caches are not flushed, and the collection took
one replay pass. No driver setting was changed.

RTX 4090 D, 27B Q5 artifact, FP16 activations, peak 1,008 GB/s, eight new
tokens per prompt:

| | 64-token prompt | 1,024-token prompt |
| --- | --- | --- |
| unprofiled decode step | 104.10 ms | 114.96 ms |
| DRAM read / write per step | 37.27 / 46.47 GB | 37.32 / 46.47 GB |
| moved per step | 83.73 GB | 83.79 GB |
| model ledger per step | 18.05 GB | 18.12 GB |
| traffic overhead | 4.64x | 4.63x |
| bandwidth inside kernels | 799 GB/s (79% of peak) | 723 GB/s (72%) |
| achieved warp occupancy | 57.6% | 53.7% |
| useful RLU | 17.2% | 15.6% |

The counter bytes explain the RLU, and the answer is not occupancy: the engine
already streams DRAM at 72..80% of peak. It moves 4.6x the bytes the profile
needs. The Q5 decode path dequantizes every weight tile to FP16 in memory and
hands it to cuBLAS:

| kernel | launches / step | DRAM read | DRAM write | time | bandwidth | occupancy |
| --- | --- | --- | --- | --- | --- | --- |
| `vrow::row_dequant_rows_kernel` | 751 | 16.80 GB | 37.82 GB | 61.2 ms | 893 GB/s | 81% |
| cuBLAS `internal::kernel` (gemvx) | 751 | 20.19 GB | 8.63 GB | 38.7 ms | 745 GB/s | 24% |
| everything else | 661 | 0.28 GB | 0.01 GB | 5.0 ms | | |

The whole weight set is written out as FP16 - two bytes per element, 37.8 GB
per step - only to be read back by the next kernel. The dequantize kernel
alone runs at 88.6% of peak and takes 58% of the step. A fused
dequantize-and-multiply kernel, or the Q8 fused profile the operator library
already qualifies, removes that materialization; at the same bandwidth the
step would be about 23 ms instead of 104 ms. The timeline puts the
inter-launch gap at 1.93 ms (1.9% of the step), so the host side is not the
constraint.

The 1,024-token prompt adds a second effect that the byte ledger understates:
`causal_attention` reads 68 MB per step but takes 11.7 ms (5.8 GB/s, 17%
occupancy), against 0.8 ms at 68 tokens of context. Attention at batch one is
latency-bound, about 11 us per context token, and grows linearly.
