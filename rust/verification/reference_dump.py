"""Reference dump from the Python host, for comparison with the Rust host.

Runs the real Python load pipeline against the same native library pair and
writes: the host-prepared constants in the Rust ``VCDUMP01`` format, the
native descriptors as JSON (FP32 values as bit patterns), and greedy token
ids for explicit prompts. Nothing here is a second implementation: it reads
the tensors the Python host actually uploaded.

    python reference_dump.py --artifact MODEL --ops LIB --qwen LIB \
        --prompts-file prompts.json --out-dir out/python
"""

import argparse
import ctypes as C
import json
import struct
import time
from pathlib import Path

import torch

from venturi.ops import CudaBackend
from venturi.models.qwen.native_runtime import QwenRuntime
from venturi.models.qwen.qwen_native import NativeQwenModel
from venturi.models.qwen.qwen_weights import QwenWeights
from venturi.models.qwen_load.abi import Config
from venturi.models.qwen_load.budget import plan_budget
from venturi.models.qwen_load.descriptors import build_descriptors
from venturi.models.qwen_load.planner import prepare_source
from venturi.models.qwen_load.spec import validate_load_spec

DTYPES = {torch.float32: "float32", torch.bfloat16: "bfloat16", torch.float16: "float16"}


def f32_hex(value):
    return format(struct.unpack("<I", struct.pack("<f", value))[0], "08x")


def write_constants(path, records):
    """records: sorted (name, dtype label, shape, bytes)."""
    out = bytearray(b"VCDUMP01")
    out += struct.pack("<I", len(records))

    def text(value):
        encoded = value.encode()
        return struct.pack("<I", len(encoded)) + encoded

    for name, dtype, shape, payload in records:
        out += text(name) + text(dtype) + struct.pack("<I", len(shape))
        out += b"".join(struct.pack("<Q", dimension) for dimension in shape)
        out += struct.pack("<Q", len(payload)) + payload
    Path(path).write_bytes(out)


def constant_records(desc):
    uploaded = {}
    for resident in desc.keep:
        for tensor in resident.storage_tensors:
            uploaded[tensor.data_ptr()] = tensor
    records = []

    def take(name, pointer):
        tensor = uploaded[pointer]
        raw = tensor.detach().cpu().contiguous().view(torch.uint8)
        records.append((name, DTYPES[tensor.dtype], list(tensor.shape), raw.numpy().tobytes()))

    for index, layer in enumerate(desc.layers):
        base = f"text/layers/{index}/"
        take(f"norm/{base}post_attention_norm", layer.post)
        take(f"norm/{base}input_norm", layer.norm)
        if layer.kind == 0:
            for field in ("conv", "rate", "bias", "gamma", "a", "b"):
                take(f"gdn/{base}{field}", getattr(layer, field))
        else:
            take(f"qk/{base}q", layer.qgamma)
            take(f"qk/{base}k", layer.kgamma)
    take("norm/text/output_norm", desc.final_norm)
    inverse = desc.rope.inverse_frequency
    records.append(
        (
            "rope/inverse",
            "float32",
            [inverse.numel()],
            inverse.contiguous().view(torch.uint8).numpy().tobytes(),
        )
    )
    return sorted(records, key=lambda record: record[0])


def matrix_report(matrix):
    return {
        "offset": matrix.offset,
        "high": matrix.high,
        "scales": matrix.scales,
        "n": matrix.n,
        "k": matrix.k,
        "bits": matrix.bits,
        "group": matrix.group,
    }


def descriptor_report(desc, layer_types):
    config = {}
    for name, _ in Config._fields_:
        value = getattr(desc.config, name)
        config[name] = f32_hex(value) if isinstance(value, float) else int(value)
    span = desc.spans[0]
    return {
        "config": config,
        "span": {
            "path": span.path.decode(),
            "logical": span.logical,
            "file_offset": span.file_offset,
            "bytes": span.bytes,
            "file_bytes": span.file_bytes,
        },
        "embedding": matrix_report(desc.embedding),
        "head": matrix_report(desc.head),
        "layers": [
            {
                "kind": layer.kind,
                "conv_fp32": layer.conv_fp32,
                "gamma_fp32": layer.gamma_fp32,
                "ab_fp32": layer.ab_fp32,
                "matrix": [matrix_report(layer.matrix[j]) for j in range(7)],
            }
            for layer in desc.layers
        ],
        "layer_types": layer_types,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--ops", required=True)
    parser.add_argument("--qwen", required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--dtype", choices=("fp16", "bf16"), default="bf16")
    parser.add_argument("--weight-mode", choices=("streaming", "resident"), default="resident")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--reserve-mib", type=int, default=512)
    parser.add_argument("--prompts-file", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    device = f"cuda:{args.device}"
    common = dict(
        weight_mode=args.weight_mode,
        dtype=dtype,
        device=device,
        max_tokens=args.max_tokens,
        reserve_bytes=args.reserve_mib * 2**20,
    )
    weights = QwenWeights.open(args.artifact)
    runtime = QwenRuntime(args.qwen, CudaBackend(args.ops))
    # The same options the Rust host passes: single device, A16 projection
    # policy, static KV, checked JSON metadata, automatic linear family.
    spec = validate_load_spec(
        weights,
        runtime,
        **common,
        tensor_parallel_device=None,
        tensor_parallel_transport="peer",
        projection_profile="fp16",
        _stage_range=None,
        experimental_flags=0,
        kv_cache="static",
        kv_gpu_budget_bytes=0,
        kv_ram_budget_bytes=0,
        metadata_mode="checked-json",
    )
    owned, cfg = prepare_source(spec)
    budget = plan_budget(spec, owned, cfg)
    desc = build_descriptors(spec, owned, cfg, budget)
    torch.cuda.synchronize()
    write_constants(out / "constants.bin", constant_records(desc))
    (out / "descriptors.json").write_text(
        json.dumps(descriptor_report(desc, cfg["layer_types"]), indent=1) + "\n"
    )
    del desc

    begun = time.perf_counter()
    model = NativeQwenModel.from_q8(weights, runtime, **common)
    load_seconds = time.perf_counter() - begun
    vocab = cfg["vocab_size"]
    prompts = json.loads(Path(args.prompts_file).read_text())
    runs = []
    for prompt in prompts:
        ids, maximum = prompt["token_ids"], prompt["max_new_tokens"]
        assert all(0 <= token < vocab for token in ids) and maximum > 0
        session = model.create_session(len(ids) + maximum)
        started = time.perf_counter()
        tokens = session.generate(ids, max_new_tokens=maximum)
        wall = time.perf_counter() - started
        timings = (C.c_double * 2)()
        runtime._check(model._native.venturi_qwen_timings(session._handle, timings))
        runs.append(
            dict(
                name=prompt.get("name", ""),
                prompt_tokens=len(ids),
                max_new_tokens=maximum,
                tokens=list(tokens),
                first_token_seconds=timings[0],
                generation_seconds=timings[1],
                wall_seconds=wall,
            )
        )
        session.close()
    report = dict(
        host="python",
        artifact=str(args.artifact),
        ops=str(runtime.library),
        dtype=args.dtype,
        weight_mode=args.weight_mode,
        max_tokens=args.max_tokens,
        reserve_bytes=common["reserve_bytes"],
        load_seconds=load_seconds,
        runs=runs,
    )
    (out / "generation.json").write_text(json.dumps(report, indent=1) + "\n")
    model.close()
    print(
        f"python: load {load_seconds:.3f}s, {len(runs)} run(s), "
        f"{sum(len(run['tokens']) for run in runs)} tokens"
    )


if __name__ == "__main__":
    main()
