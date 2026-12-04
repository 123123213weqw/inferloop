#!/usr/bin/env bash
# Runs on the GPU host. Three separate runs, never mixed:
#   A. unprofiled Rust generate, fresh sessions, the throughput and step time;
#   B. CUPTI activity timeline of the same window, for step spans and gaps;
#   C. Nsight Compute counters over two whole decode steps of an otherwise
#      unprofiled run, as administrator (RmProfilingAdminOnly is 1 here).
# The driver policy is read, not changed. No clock is locked.
#
# Environment: ARTIFACT (required), PEAK_BANDWIDTH_GBPS, NCU, GPU_UUID.
set -euo pipefail
cd "$(dirname "$0")/.."
run=$PWD
artifact=${ARTIFACT:?set ARTIFACT}
peak=${PEAK_BANDWIDTH_GBPS:-1008}
python=${PYTHON:-/data/wangyue/venvs/sglang/bin/python}
ncu=${NCU:-/data/wangyue/tools/cuda-13.0/nsight-compute-2025.3.0/ncu}
out="$run/out/counters"
mkdir -p "$out/timeline"
venturi="$run/dist/venturi"

# One advisory-locked GPU, refusing to share it with a running compute job.
lock=/data/wangyue/runs/venturi-ada-95-20261123/gpu2-advisory.lock
exec 8>"$lock"
flock -n 8 || { echo "GPU 2 advisory lock is held; try later" >&2; exit 3; }
gpu=${GPU_UUID:-GPU-9e023bca-ff79-833d-193c-9909f99e2ff5}
if [[ -n "$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)" ]]; then
  echo "GPU $gpu already has a compute process" >&2
  exit 4
fi
export CUDA_VISIBLE_DEVICES="$gpu"
export LD_LIBRARY_PATH="/data/wangyue/cuda-12.9/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$run/source/src"
ops=$(echo "$run"/dist/libventuri_ops_*.so)

# Evidence around the measurement, then the two prompts: prefill-dominated
# (64 tokens) and KV-dominated (1,024 tokens), eight new tokens each.
grep -i RmProfiling /proc/driver/nvidia/params >"$out/profile-policy.txt" || true
nvidia-smi --query-gpu=name,uuid,memory.total,clocks.max.memory,clocks.max.sm,persistence_mode \
  --format=csv -i "$gpu" >"$out/gpu.csv"
"$ncu" --version >"$out/ncu-version.txt"
"$python" - "$run/out/prompts.json" "$out" <<'PY'
import json
import sys
from pathlib import Path

source, out = Path(sys.argv[1]), Path(sys.argv[2])
cases = {case["name"]: case for case in json.loads(source.read_text())}
window = []
for name in ("medium", "long"):
    case = dict(cases[name])
    case["max_new_tokens"] = 8
    window.append(case)
    (out / f"{name}.prompt.json").write_text(json.dumps([case]) + "\n")
(out / "window.json").write_text(json.dumps(window) + "\n")
print("cases:", ", ".join(case["name"] for case in window))
PY

# A. Unprofiled. The first session after a load pays cold caches; the report
# quotes the median of the later runs and keeps the spread.
"$venturi" qwen-native "$artifact" --library-dir "$run/dist" generate \
  --prompts-file "$out/window.json" --dtype fp16 --max-tokens 128 \
  --reserve-mib 512 --no-eos --repeat 8 --peak-bandwidth-gbps "$peak" \
  >"$out/unprofiled.json"

# B. Instrumented timeline. Its own run: its spans are not quoted as throughput.
"$python" verification/timeline.py --artifact "$artifact" --ops "$ops" \
  --qwen "$run/dist/libventuri_qwen.so" --prompts-file "$out/window.json" \
  --out-dir "$out/timeline" >"$out/timeline.log" 2>&1
cat "$out/timeline.log"
"$python" verification/counters.py plan "$out/timeline" "$out/window.json" >"$out/plan.tsv"
cat "$out/plan.tsv"

# C. Counters at the timeline's launch window. ncu's own output goes to the
# CSV log; the profiled process still prints its JSON report.
while IFS=$'\t' read -r name skip count; do
  [[ "$name" == "name" ]] && continue
  sudo -n env CUDA_VISIBLE_DEVICES="$gpu" HOME=/tmp \
    LD_LIBRARY_PATH="$LD_LIBRARY_PATH" PATH="$PATH" \
    "$ncu" --nvtx --nvtx-include "venturi.$name.generate/" \
      --launch-skip "$skip" --launch-count "$count" \
      --target-processes application-only \
      --metrics dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum,sm__warps_active.avg.pct_of_peak_sustained_active \
      --clock-control none --cache-control none \
      --print-units base --csv --page raw --log-file "$out/$name.csv" \
      "$venturi" qwen-native "$artifact" --library-dir "$run/dist" generate \
      --prompts-file "$out/$name.prompt.json" --dtype fp16 --max-tokens 128 \
      --reserve-mib 512 --no-eos --nvtx >"$out/$name.app.json" || {
        echo "ncu failed for $name; see $out/$name.csv" >&2
        exit 5
      }
done <"$out/plan.tsv"

"$python" verification/counters.py report "$out" --peak-bandwidth-gbps "$peak" | tee "$out/report.txt"
