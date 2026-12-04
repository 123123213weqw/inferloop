"""Hardware counters for one decode step, reconciled with the byte ledger.

Three runs are kept apart: the unprofiled throughput, the CUPTI timeline and
the Nsight Compute counters. The timeline supplies the launch window: the
counter run skips the kernel launches before it and profiles two whole decode
steps. The kernel names at the window are checked against the timeline before
anything is summed.

    python counters.py plan OUT/TIMELINE PROMPT-FILE
    python counters.py report OUT --peak-bandwidth-gbps 1008
"""

import argparse
import csv
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

# The fourth and fifth decode steps: past the first launches of each kernel,
# and in the middle of the seven decode steps of the unprofiled twin.
WINDOW_STEPS = (3, 4)
# Byte movement per launch, for grouping kernel time: a large launch streams
# more than the L2 can hold, a small one may never reach DRAM.
SIZE_CLASSES = ((">=256MB", 256 << 20), ("16-256MB", 16 << 20), ("1-16MB", 1 << 20), ("<1MB", 0))
READ, WRITE, TIME = "dram__bytes_read.sum", "dram__bytes_write.sum", "gpu__time_duration.sum"
OCCUPANCY = "sm__warps_active.avg.pct_of_peak_sustained_active"
META = {
    "ID", "Process ID", "Process Name", "Host Name", "Kernel Name", "Kernel Time",
    "Context", "Stream", "Block Size", "Grid Size", "Device", "CC", "Section Name",
    "Metric Name", "Metric Unit", "Metric Value",
}
UNITS = {
    "byte": 1.0, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9, "Tbyte": 1e12,
    "s": 1.0, "second": 1.0, "ms": 1e-3, "msecond": 1e-3, "us": 1e-6,
    "usecond": 1e-6, "ns": 1e-9, "nsecond": 1e-9, "%": 1.0,
}
# CUPTI's and Nsight Compute's demanglers spell cuBLAS's internal template
# differently for the same symbol; the window check compares one launch
# position at a time, so the two spellings are folded together.
ALIASES = {"internal::gemvx::kernel": "internal::kernel"}


def function_name(text):
    """Function base of a demangled kernel name: no return type (including a
    deduced ``std::enable_if<...>::type``), template arguments, parameters or
    the '(anonymous namespace)' qualifier."""
    text = text.strip().replace("(anonymous namespace)::", "").replace("<unnamed>::", "")
    text = re.sub(r"^void\s+", "", text)
    if ">::type " in text:
        text = text.rsplit(">::type ", 1)[1]
    text = re.sub(r"\s*\[clone[^\]]*\]\s*$", "", text)
    text = re.split(r"[<(]", text, maxsplit=1)[0].strip()
    return ALIASES.get(text, text)


def number(text):
    try:
        return float(text.replace(",", ""))
    except ValueError:
        return None


def scaled(text, unit):
    value = number(text)
    return value * UNITS.get(unit, 1.0) if value is not None else None


def read_counters(path):
    """One record per profiled launch, in launch order, with raw metrics.

    The log around the table carries progress lines from ncu itself, so the
    table is located by its header rather than by its offset.
    """
    rows = list(csv.reader(Path(path).read_text().splitlines()))
    start = next(
        (index for index, row in enumerate(rows) if "Kernel Name" in row), None
    )
    if start is None:
        raise RuntimeError(f"{path}: no counter table")
    column = {name: index for index, name in enumerate(rows[start])}
    body = [row for row in rows[start + 1 :] if len(row) == len(rows[start])]
    if "Metric Name" in column:
        # Long export: one row per metric.
        launches = {}
        for row in body:
            identity = row[column["ID"]].strip()
            if not identity.isdigit():
                continue
            launch = launches.setdefault(
                int(identity), {"name": row[column["Kernel Name"]]}
            )
            launch[row[column["Metric Name"]]] = scaled(
                row[column["Metric Value"]], row[column["Metric Unit"]]
            )
        records = [launches[key] for key in sorted(launches)]
        if not records:
            raise RuntimeError(f"{path}: no profiled launches")
        return records
    # Wide export: one column per metric, the unit in the header or in a row.
    metrics = [
        (name.partition(" [")[0], name.partition(" [")[2].rstrip("]"), index)
        for name, index in column.items()
        if name not in META
    ]
    units = {}
    if body and all(number(body[0][index]) is None for _, _, index in metrics):
        units = {metric: body[0][index] for metric, _, index in metrics}
        body = body[1:]
    records = [
        {
            "name": row[column["Kernel Name"]],
            **{
                metric: scaled(row[index], units.get(metric, unit))
                for metric, unit, index in metrics
            },
        }
        for row in body
        if row[column["ID"]].strip().isdigit()
    ]
    if not records:
        raise RuntimeError(f"{path}: no profiled launches")
    return records


def total(launches, metric):
    values = [launch[metric] for launch in launches if launch.get(metric) is not None]
    return sum(values) if len(values) == len(launches) else None


def weighted_mean(launches, metric):
    """Mean of a per-launch percentage, weighted by kernel time."""
    pairs = [
        (launch[TIME], launch[metric])
        for launch in launches
        if launch.get(metric) is not None and launch.get(TIME)
    ]
    return sum(a * b for a, b in pairs) / sum(a for a, _ in pairs) if pairs else None


def plan(timeline_dir, prompt_file):
    reports = {
        report["case"]: report
        for report in json.loads((Path(timeline_dir) / "summary.json").read_text())
    }
    print("name\tskip\tcount")
    for prompt in json.loads(Path(prompt_file).read_text()):
        steps = reports[prompt["name"]]["decode"]
        if len(steps) <= WINDOW_STEPS[1]:
            raise RuntimeError(f"{prompt['name']}: {len(steps)} decode steps, window needs more")
        window = steps[WINDOW_STEPS[0] : WINDOW_STEPS[1] + 1]
        print(f"{prompt['name']}\t{window[0]['first_kernel']}\t{sum(s['kernels'] for s in window)}")


def align(kernel_names, recorded, skip):
    """The profiled launches must be the timeline's kernels at the window."""
    expected = kernel_names[skip : skip + len(recorded)]
    if expected == recorded:
        return
    first = next(
        (i for i, (a, b) in enumerate(zip(expected, recorded)) if a != b),
        min(len(expected), len(recorded)),
    )
    raise RuntimeError(
        f"Counter window does not match the timeline at launch {first}: "
        f"counters say {recorded[first] if first < len(recorded) else 'nothing'}, "
        f"timeline says {expected[first] if first < len(expected) else 'nothing'}"
    )


def size_class(bytes_per_launch):
    for label, floor in SIZE_CLASSES:
        if bytes_per_launch >= floor:
            return label
    return SIZE_CLASSES[-1][0]


def require_metrics(launches, name):
    """Every profiled launch must have every metric; n/a means the window is
    wrong or the collector dropped a launch, and summing a partial window
    would misstate the bytes."""
    for metric in (READ, WRITE, TIME, OCCUPANCY):
        missing = sum(1 for launch in launches if launch.get(metric) is None)
        if missing:
            raise RuntimeError(
                f"{name}: {metric} is unavailable for {missing} of "
                f"{len(launches)} profiled launches"
            )


def case_report(name, out, peak, runs_all, app):
    timeline_dir = out / "timeline"
    timeline = next(
        report
        for report in json.loads((timeline_dir / "summary.json").read_text())
        if report["case"] == name
    )
    events = json.loads((timeline_dir / f"{name}.events.json").read_text())
    # The events file may predate a spelling alias; fold both sides the same way.
    kernel_names = [
        ALIASES.get(event["name"], event["name"]) for event in events if event["kernel"]
    ]
    recorded = read_counters(out / f"{name}.csv")
    require_metrics(recorded, name)
    steps = timeline["decode"][WINDOW_STEPS[0] : WINDOW_STEPS[1] + 1]
    skip = steps[0]["first_kernel"]
    align(kernel_names, [function_name(launch["name"]) for launch in recorded], skip)
    if sum(step["kernels"] for step in steps) != len(recorded):
        raise RuntimeError(
            f"{name}: {len(recorded)} profiled launches for "
            f"{sum(step['kernels'] for step in steps)} timeline kernels"
        )

    counter_steps, offset = [], 0
    for step in steps:
        launches = recorded[offset : offset + step["kernels"]]
        offset += step["kernels"]
        read, write, seconds = (
            total(launches, metric) for metric in (READ, WRITE, TIME)
        )
        counter_steps.append(
            dict(
                step=step["step"],
                context_tokens=step["context_tokens"],
                kernels=len(launches),
                dram_read_bytes=round(read),
                dram_write_bytes=round(write),
                dram_bytes=round(read + write),
                kernel_seconds=seconds,
                dram_bytes_per_second=(read + write) / seconds,
                achieved_occupancy_pct=weighted_mean(launches, OCCUPANCY),
                timeline=dict(
                    span_ms=step["span_us"] / 1e3,
                    kernel_ms=step["busy_us"] / 1e3,
                    gap_ms=step["gap_us"] / 1e3,
                ),
            )
        )

    grouped = defaultdict(list)
    for launch in recorded:
        grouped[function_name(launch["name"])].append(launch)
    step_bytes = statistics.mean(step["dram_bytes"] for step in counter_steps)
    step_seconds = statistics.mean(step["kernel_seconds"] for step in counter_steps)
    kernels = []
    for base, group in grouped.items():
        read, write, seconds = total(group, READ), total(group, WRITE), total(group, TIME)
        kernels.append(
            dict(
                name=base,
                launches_per_step=len(group) / len(steps),
                dram_read_bytes_per_step=read / len(steps),
                dram_write_bytes_per_step=write / len(steps),
                kernel_seconds_per_step=seconds / len(steps),
                dram_bytes_per_second=(read + write) / seconds,
                achieved_occupancy_pct=weighted_mean(group, OCCUPANCY),
                share_of_step_dram_bytes=(read + write) / len(steps) / step_bytes,
                share_of_step_kernel_time=seconds / len(steps) / step_seconds,
                size_class=size_class((read + write) / len(group)),
            )
        )
    kernels.sort(key=lambda item: -(item["dram_read_bytes_per_step"] + item["dram_write_bytes_per_step"]))
    classes = defaultdict(lambda: [0.0, 0.0])
    for item in kernels:
        entry = classes[item["size_class"]]
        entry[0] += item["dram_read_bytes_per_step"] + item["dram_write_bytes_per_step"]
        entry[1] += item["kernel_seconds_per_step"]

    # The unprofiled twin: fresh sessions, reported individually.
    runs = [run for run in runs_all if run["name"] == name]
    step_times = [
        (run["generation_seconds"] - run["first_token_seconds"]) / (run["count"] - 1)
        for run in runs
    ]
    prefill = [run["first_token_seconds"] for run in runs]
    # The first run after a load pays cold caches; the rest are quoted.
    steady_times = step_times[1:] if len(step_times) > 1 else step_times
    step_time = statistics.median(steady_times)
    tokens = tuple(runs[0]["tokens"])
    same_tokens = (
        all(tuple(run["tokens"]) == tokens for run in runs)
        and tuple(timeline["tokens"]) == tokens
        and (app is None or all(tuple(run["tokens"]) == tokens for run in app["runs"]))
    )

    # The model-based ledger is linear in the context length: every weight
    # once, plus the attention KV of the context.
    card = runs[0]["scorecard"]
    first, last = card["bytes_first_step"], card["bytes_last_step"]
    slope = (last - first) / (card["context_tokens_last_step"] - card["context_tokens_first_step"])
    ledger = {
        step["context_tokens"]: first + slope * (step["context_tokens"] - card["context_tokens_first_step"])
        for step in counter_steps
    }

    steady = timeline["steady_decode"]
    return dict(
        case=name,
        prompt_tokens=timeline["prompt_tokens"],
        max_new_tokens=timeline["max_new_tokens"],
        window=dict(
            skip=skip,
            launches=len(recorded),
            decode_steps=[step["step"] for step in steps],
            kernel_names_match_timeline=True,
        ),
        unprofiled=dict(
            runs=len(runs),
            prefill_seconds_median=statistics.median(prefill[1:] if len(prefill) > 1 else prefill),
            step_seconds_median=step_time,
            step_seconds_min=min(steady_times),
            step_seconds_max=max(steady_times),
            first_run_step_seconds=step_times[0],
            tokens_identical_everywhere=same_tokens,
        ),
        timeline=dict(
            launches_per_step=steady["launches_per_step"],
            kernels_per_step=steady["kernels_per_step"],
            step_span_ms=steady["median_step_span_us"] / 1e3,
            kernel_ms=steady["median_step_busy_us"] / 1e3,
            gap_ms=steady["median_step_gap_us"] / 1e3,
            host_api_ms_per_step={
                entry_name: dict(
                    calls_per_step=entry["calls_per_step"],
                    ms_per_step=entry["us_per_step"] / 1e3,
                )
                for entry_name, entry in steady["host_api_us_per_step"].items()
            },
        ),
        counter_steps=counter_steps,
        ledger_bytes={str(context): round(bytes_) for context, bytes_ in ledger.items()},
        kernel_time_by_launch_size={
            label: dict(
                share_of_step_kernel_time=classes[label][1] / step_seconds,
                share_of_step_dram_bytes=classes[label][0] / step_bytes,
            )
            for label, _ in SIZE_CLASSES
        },
        rlu=dict(
            useful_bytes_per_step=statistics.mean(ledger.values()),
            moved_bytes_per_step=step_bytes,
            traffic_overhead=step_bytes / statistics.mean(ledger.values()),
            achieved_bandwidth_fraction=step_bytes / (peak * step_seconds),
            kernel_busy_fraction=step_seconds / step_time,
            moved_rlu=step_bytes / (peak * step_time),
            useful_rlu=statistics.mean(ledger.values()) / (peak * step_time),
        ),
        kernels=kernels,
    )


def values(items):
    return ",".join(f"{item:g}" for item in items)


def show(report):
    window, unprofiled, timeline, rlu = (
        report[key] for key in ("window", "unprofiled", "timeline", "rlu")
    )
    print(
        f"== {report['case']}: {report['prompt_tokens']} prompt tokens, "
        f"{report['max_new_tokens']} new =="
    )
    print(
        f"window: skip {window['skip']}, {window['launches']} launches, decode steps "
        f"{window['decode_steps']}; kernel names match the timeline"
    )
    print(
        f"unprofiled ({unprofiled['runs']} fresh sessions, median of runs 2..): "
        f"prefill {unprofiled['prefill_seconds_median'] * 1e3:.2f} ms, "
        f"decode {unprofiled['step_seconds_median'] * 1e3:.2f} ms/step "
        f"(min {unprofiled['step_seconds_min'] * 1e3:.2f}, "
        f"max {unprofiled['step_seconds_max'] * 1e3:.2f}, "
        f"first run {unprofiled['first_run_step_seconds'] * 1e3:.2f}), "
        f"tokens identical in every run: {unprofiled['tokens_identical_everywhere']}"
    )
    host = ", ".join(
        f"{entry_name} {entry['calls_per_step']:.0f}x {entry['ms_per_step']:.2f} ms"
        for entry_name, entry in list(timeline["host_api_ms_per_step"].items())[:3]
    )
    print(
        f"timeline (instrumented): {values(timeline['launches_per_step'])} launches, "
        f"{values(timeline['kernels_per_step'])} kernels per step, "
        f"span {timeline['step_span_ms']:.2f} ms, "
        f"kernel time {timeline['kernel_ms']:.2f} ms, gap {timeline['gap_ms']:.2f} ms"
    )
    print(f"  host API per step: {host}")
    print("  step  context  read GB  write GB  DRAM GB  kernel ms   GB/s  occupancy  ledger GB  counters/ledger")
    for step, ledger in zip(report["counter_steps"], report["ledger_bytes"].values()):
        occupancy = step["achieved_occupancy_pct"]
        print(
            f"  {step['step']:>4}  {step['context_tokens']:>7}  "
            f"{step['dram_read_bytes'] / 1e9:>7.3f}  {step['dram_write_bytes'] / 1e9:>8.3f}  "
            f"{step['dram_bytes'] / 1e9:>7.3f}  {step['kernel_seconds'] * 1e3:>9.2f}  "
            f"{step['dram_bytes_per_second'] / 1e9:>5.1f}  "
            f"{occupancy:>9.1f}%  {ledger / 1e9:>9.3f}  "
            f"{step['dram_bytes'] / ledger:>15.3f}"
        )
    print(
        f"RLU at peak: useful {rlu['useful_rlu']:.1%}, moved bytes {rlu['moved_rlu']:.1%}; "
        f"useful = 1/{rlu['traffic_overhead']:.2f} traffic overhead x "
        f"{rlu['achieved_bandwidth_fraction']:.1%} of peak inside kernels x "
        f"{rlu['kernel_busy_fraction']:.1%} kernel busy"
    )
    print("kernel time by bytes per launch: " + ", ".join(
        f"{label} {entry['share_of_step_kernel_time']:.1%} of time / "
        f"{entry['share_of_step_dram_bytes']:.1%} of bytes"
        for label, entry in report["kernel_time_by_launch_size"].items()
    ))
    print("  GB/step   ms/step   GB/s   occ   share  kernel")
    for item in report["kernels"][:14]:
        bytes_per_step = item["dram_read_bytes_per_step"] + item["dram_write_bytes_per_step"]
        occupancy = item["achieved_occupancy_pct"]
        print(
            f"  {bytes_per_step / 1e9:>7.3f}  {item['kernel_seconds_per_step'] * 1e3:>8.2f}  "
            f"{item['dram_bytes_per_second'] / 1e9:>5.1f}  {occupancy:>4.0f}%  "
            f"{item['share_of_step_kernel_time']:>5.1%}  "
            f"{item['name']} x{item['launches_per_step']:g}"
        )
    print()


def report(out, peak):
    runs_all = json.loads((out / "unprofiled.json").read_text())["runs"]
    names = [line.split("\t")[0] for line in (out / "plan.tsv").read_text().splitlines()[1:]]
    cases = []
    for name in names:
        # The profiled process prints its own JSON; ncu's log goes elsewhere.
        try:
            app = json.loads((out / f"{name}.app.json").read_text())
        except (OSError, ValueError):
            app = None
        cases.append(case_report(name, out, peak, runs_all, app))
    document = dict(
        scope=(
            "Counters: Nsight Compute over two whole decode steps of an otherwise "
            "unprofiled run, administrator collector, clocks not locked, caches not "
            "flushed. Step time: the unprofiled twin, a separate run. RLU is DRAM "
            "bytes divided by peak bandwidth times step time."
        ),
        peak_bandwidth_bytes_per_second=peak,
        policy=(out / "profile-policy.txt").read_text().strip().splitlines(),
        gpu=(out / "gpu.csv").read_text().strip().splitlines(),
        ncu=(out / "ncu-version.txt").read_text().strip().splitlines(),
        cases=cases,
    )
    (out / "report.json").write_text(json.dumps(document, indent=1) + "\n")
    for line in document["gpu"] + document["ncu"] + document["policy"]:
        print(line)
    print()
    for case in cases:
        show(case)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    planning = commands.add_parser("plan")
    planning.add_argument("timeline_dir")
    planning.add_argument("prompt_file")
    reporting = commands.add_parser("report")
    reporting.add_argument("out_dir")
    reporting.add_argument("--peak-bandwidth-gbps", type=float, required=True)
    args = parser.parse_args()
    if args.command == "plan":
        plan(args.timeline_dir, args.prompt_file)
    else:
        report(Path(args.out_dir), args.peak_bandwidth_gbps * 1e9)


if __name__ == "__main__":
    main()
