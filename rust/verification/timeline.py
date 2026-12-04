"""Kernel timeline of the native loop, from CUPTI activity records.

A profiling run, kept separate from the unprofiled throughput measurement: the
step span and the gap below are observed under instrumentation and are not
quoted as throughput. Kernel durations attribute time to the launching code,
and each decode step's kernel ordinal lets a counter run select a launch
window. The Python host is profiled because it enters the same native loop as
the Rust host; the counter run verifies the kernel names at the window.

    python timeline.py --artifact MODEL --ops LIB --qwen LIB \\
        --prompts-file prompts.json --out-dir out/timeline
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

GPU_CATEGORIES = {"kernel", "gpu_memcpy", "gpu_memset"}
# CUPTI's and Nsight Compute's demanglers spell cuBLAS's internal template
# differently for the same symbol.
ALIASES = {"internal::gemvx::kernel": "internal::kernel"}
API_CATEGORIES = {"cuda_runtime", "cuda_driver"}


def base_name(name):
    """The kernel's own name: no return type, template arguments, parameters
    or the '(anonymous namespace)' qualifier.

    nvcc can print a deduced return type such as
    ``std::enable_if<...>::type`` in front of the function name; without
    stripping it, every such kernel collapses into one bucket.
    """
    text = name.strip().replace("(anonymous namespace)::", "").replace("<unnamed>::", "")
    text = re.sub(r"^void\s+", "", text)
    if ">::type " in text:
        text = text.rsplit(">::type ", 1)[1]
    text = re.sub(r"\s*\[clone[^\]]*\]\s*$", "", text)
    text = re.split(r"[<(]", text, maxsplit=1)[0].strip()
    return ALIASES.get(text, text)


def load_events(path):
    document = json.loads(Path(path).read_text())
    return sorted(
        (event for event in document["traceEvents"] if event.get("ph") == "X"),
        key=lambda event: event["ts"],
    )


def span(events):
    if not events:
        return {"busy_us": 0.0, "span_us": 0.0, "gap_us": 0.0}
    begin = min(event["ts"] for event in events)
    end = max(event["ts"] + event["dur"] for event in events)
    busy = sum(event["dur"] for event in events)
    return {
        "busy_us": round(busy, 1),
        "span_us": round(end - begin, 1),
        "gap_us": round(end - begin - busy, 1),
    }


def step_marker(names):
    """The kernel that closes each decode step.

    A once-per-step kernel has equally spaced occurrences. Several kernel
    names can share that period, including ones that only ran per prefill
    chunk; the step closer is the one launched last in the trace, because the
    last decode step is the last thing the trace contains.
    """
    positions = defaultdict(list)
    for index, name in enumerate(names):
        positions[base_name(name)].append(index)
    candidates = []
    for base, where in positions.items():
        if len(where) < 4:
            continue
        gaps = [b - a for a, b in zip(where, where[1:])]
        period = Counter(gaps).most_common(1)[0][0]
        if period >= 8 and gaps.count(period) >= 0.8 * len(gaps):
            candidates.append((period, where[-1], base))
    if not candidates:
        raise RuntimeError("No once-per-step kernel found to delimit decode steps")
    period = max(size for size, _, _ in candidates)
    return max((last, base) for size, last, base in candidates if size == period)[1]


def host_api(api, gpu, steps):
    """Host time inside CUDA entry points for the given steps, per step."""
    anchor = {event.get("args", {}).get("correlation"): event for event in api}
    launching = [anchor.get(event.get("args", {}).get("correlation")) for event in gpu]
    # From the call that launched the first steady step to the call that
    # launched what follows the last one: the readback closing a step belongs
    # to that step.
    after = steps[-1]["first_launch"] + steps[-1]["launches"] + 1
    first = next((event for event in launching[steps[0]["first_launch"] :] if event), None)
    if first is None:
        return {}
    last = next((event for event in launching[after:] if event), None)
    end = last["ts"] if last else max(event["ts"] + event["dur"] for event in api)
    totals = defaultdict(lambda: [0, 0.0])
    for event in api:
        if first["ts"] <= event["ts"] < end:
            entry = totals[event["name"]]
            entry[0] += 1
            entry[1] += event["dur"]
    return {
        name: {
            "calls_per_step": round(count / len(steps), 2),
            "us_per_step": round(total / len(steps), 1),
        }
        for name, (count, total) in sorted(totals.items(), key=lambda item: -item[1][1])
    }


def describe(name, ids, maximum, tokens, events, out):
    gpu = [event for event in events if event.get("cat") in GPU_CATEGORIES]
    api = [event for event in events if event.get("cat") in API_CATEGORIES]
    names = [event["name"] for event in gpu]
    marker = step_marker(names)
    bounds = [i for i, entry in enumerate(names) if base_name(entry) == marker]
    # A counter run counts kernel launches only, never copies or memsets.
    before, seen = [], 0
    for event in gpu:
        before.append(seen)
        seen += event["cat"] == "kernel"
    before.append(seen)
    annotation = next(
        (event for event in events if event.get("name") == f"venturi.{name}.generate"),
        None,
    )
    if annotation:
        preceding = sum(1 for event in gpu if event["ts"] < annotation["ts"])
        if preceding:
            raise RuntimeError(f"{name}: {preceding} GPU activities precede the NVTX range")
    prefill = gpu[: bounds[0] + 1]
    decode = []
    # The prefill produces the first token; decode step k reads prompt + k
    # generated tokens and produces token k + 1.
    for step, (previous, current) in enumerate(zip(bounds, bounds[1:]), start=1):
        window = gpu[previous + 1 : current + 1]
        decode.append(
            dict(
                step=step,
                context_tokens=len(ids) + step,
                first_launch=previous + 1,
                launches=len(window),
                first_kernel=before[previous + 1],
                kernels=before[current + 1] - before[previous + 1],
                **span(window),
            )
        )
    steady = decode[1:]
    attribution = defaultdict(lambda: [0, 0.0])
    for record in steady:
        window = gpu[record["first_launch"] : record["first_launch"] + record["launches"]]
        for event in window:
            entry = attribution[base_name(event["name"])]
            entry[0] += 1
            entry[1] += event["dur"]
    busy = sum(value[1] for value in attribution.values())
    kernels = sorted(
        (
            dict(
                name=base,
                launches_per_step=round(value[0] / len(steady), 2),
                us_per_step=round(value[1] / len(steady), 2),
                share_of_kernel_time=round(value[1] / busy, 4) if busy else 0.0,
            )
            for base, value in attribution.items()
        ),
        key=lambda item: -item["us_per_step"],
    )
    compact = [
        {
            "i": index,
            "kernel": event["cat"] == "kernel",
            "cat": event["cat"],
            "name": base_name(event["name"]),
            "ts": round(event["ts"] - gpu[0]["ts"], 1),
            "dur": round(event["dur"], 2),
        }
        for index, event in enumerate(gpu)
    ]
    (out / f"{name}.events.json").write_text(json.dumps(compact) + "\n")
    middle = len(steady) // 2
    return dict(
        case=name,
        prompt_tokens=len(ids),
        max_new_tokens=maximum,
        tokens=tokens,
        nvtx_range_captured=annotation is not None,
        gpu_activities=len(gpu),
        kernel_launches=seen,
        marker=marker,
        prefill=dict(launches=len(prefill), kernels=before[bounds[0] + 1], **span(prefill)),
        decode=decode,
        steady_decode=dict(
            steps=len(steady),
            launches_per_step=sorted({r["launches"] for r in steady}),
            kernels_per_step=sorted({r["kernels"] for r in steady}),
            median_step_span_us=sorted(r["span_us"] for r in steady)[middle],
            median_step_busy_us=sorted(r["busy_us"] for r in steady)[middle],
            median_step_gap_us=sorted(r["gap_us"] for r in steady)[middle],
            host_api_us_per_step=host_api(api, gpu, steady),
        ),
        kernels=kernels,
    )


def main():
    import torch
    from torch.profiler import ProfilerActivity, profile

    from venturi.ops import CudaBackend
    from venturi.models.qwen.native_runtime import QwenRuntime
    from venturi.models.qwen.qwen_native import NativeQwenModel
    from venturi.models.qwen.qwen_weights import QwenWeights

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--ops", required=True)
    parser.add_argument("--qwen", required=True)
    parser.add_argument("--dtype", choices=("fp16", "bf16"), default="fp16")
    parser.add_argument("--prompts-file", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--reserve-mib", type=int, default=512)
    args = parser.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16

    weights = QwenWeights.open(args.artifact)
    runtime = QwenRuntime(args.qwen, CudaBackend(args.ops))
    model = NativeQwenModel.from_q8(
        weights,
        runtime,
        weight_mode="resident",
        dtype=dtype,
        device="cuda:0",
        max_tokens=args.max_tokens,
        reserve_bytes=args.reserve_mib * 2**20,
    )
    reports = []
    for prompt in json.loads(Path(args.prompts_file).read_text()):
        ids, maximum = prompt["token_ids"], prompt["max_new_tokens"]
        torch.cuda.synchronize()
        trace = out / f"{prompt['name']}.trace.json"
        # The same range the Rust host emits under --nvtx.
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as profiler:
            with torch.cuda.nvtx.range(f"venturi.{prompt['name']}.generate"):
                session = model.create_session(len(ids) + maximum)
                tokens = session.generate(ids, max_new_tokens=maximum)
                torch.cuda.synchronize()
        profiler.export_chrome_trace(str(trace))
        session.close()
        reports.append(describe(prompt["name"], ids, maximum, tokens, load_events(trace), out))
    (out / "summary.json").write_text(json.dumps(reports, indent=1) + "\n")
    for report in reports:
        steady = report["steady_decode"]
        print(
            f"{report['case']}: {report['kernel_launches']} kernels, marker {report['marker']}, "
            f"{steady['launches_per_step']} launches and {steady['kernels_per_step']} kernels "
            f"per decode step, median span {steady['median_step_span_us'] / 1e3:.2f} ms, "
            f"kernel time {steady['median_step_busy_us'] / 1e3:.2f} ms, "
            f"gap {steady['median_step_gap_us'] / 1e3:.2f} ms"
        )
    model.close()


if __name__ == "__main__":
    main()
