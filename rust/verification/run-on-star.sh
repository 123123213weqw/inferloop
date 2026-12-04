#!/usr/bin/env bash
# Runs on the GPU host. Both hosts use the same native library pair, the same
# checkpoint and the same arguments, so the comparison is bit-level.
#
# Environment: ARTIFACT (required), DTYPE, MAX_TOKENS, RESERVE_MIB, GPU_UUID.
set -euo pipefail
cd "$(dirname "$0")/.."
run=$PWD
artifact=${ARTIFACT:?set ARTIFACT}
dtype=${DTYPE:-fp16}
max_tokens=${MAX_TOKENS:-128}
reserve_mib=${RESERVE_MIB:-512}
python=${PYTHON:-/data/wangyue/venvs/sglang/bin/python}
out="$run/out"
peak_gbps=${PEAK_BANDWIDTH_GBPS:-1008}
mkdir -p "$out/rust" "$out/python"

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

venturi="$run/dist/venturi"
"$venturi" qwen-native "$artifact" inspect >"$out/inspect.json"
"$venturi" qwen-native "$artifact" --library-dir "$run/dist" probe >"$out/probe.json"
vocab=$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["config"]["vocab_size"])' "$out/inspect.json")
"$python" verification/make_prompts.py "$vocab" >"$out/prompts.json"

# Sampled GPU telemetry alongside the unprofiled run. It is context, not a
# substitute for achieved occupancy or bandwidth counters.
grep -i RmProfiling /proc/driver/nvidia/params >"$out/profile-policy.txt" || true
nvidia-smi --query-gpu=timestamp,index,uuid,utilization.gpu,memory.used,power.draw,clocks.sm,clocks.mem,temperature.gpu \
  --format=csv,noheader,nounits -i "$gpu" -lms 250 >"$out/rust/telemetry.csv" 8>&- &
tele=$!
trap 'kill "$tele" 2>/dev/null || true' EXIT
"$venturi" qwen-native "$artifact" --library-dir "$run/dist" generate \
  --prompts-file "$out/prompts.json" --dtype "$dtype" --max-tokens "$max_tokens" \
  --reserve-mib "$reserve_mib" --no-eos --peak-bandwidth-gbps "$peak_gbps" \
  --dump-constants "$out/rust/constants.bin" \
  --dump-descriptors "$out/rust/descriptors.json" >"$out/rust/generation.json"
kill "$tele" 2>/dev/null || true
wait "$tele" 2>/dev/null || true
"$python" verification/reference_dump.py --artifact "$artifact" --ops "$ops" \
  --qwen "$run/dist/libventuri_qwen.so" --dtype "$dtype" --max-tokens "$max_tokens" \
  --reserve-mib "$reserve_mib" --prompts-file "$out/prompts.json" \
  --out-dir "$out/python"
# A comparison failure is a result to report, not a reason to skip the rest.
if "$python" verification/compare.py "$out/python" "$out/rust" | tee "$out/compare.txt"; then
  status=0
else
  status=1
fi

# Tokenizer parity with the Python `tokenizers` package, if a tokenizer.json
# for this vocabulary is available. No GPU: encode and decode only.
if [[ -n "${TOKENIZER:-}" ]]; then
  "$venturi" qwen-native "$artifact" tokenize --tokenizer "$TOKENIZER" \
    --text "The quick brown fox jumps over the lazy dog." \
    --text "人工智能正在改变世界，而且速度越来越快。" \
    --text "def fib(n):\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n" \
    --text "  leading, trailing  " --text "" --text "🎯 mixed emoji 👩‍💻 and accents émoji" \
    >"$out/rust/tokenize.json"
  if "$python" verification/reference_tokenizer.py "$TOKENIZER" "$vocab" "$out/rust/tokenize.json" | tee "$out/compare-tokenizer.txt"; then
    :
  else
    status=1
  fi
fi
exit "$status"
