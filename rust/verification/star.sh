#!/usr/bin/env bash
# Copy the build products from the build server to the GPU host, then run both
# hosts there for comparison. Nothing is compiled locally.
#
# usage: star.sh [ARTIFACT]
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
build_host=${VENTURI_BUILD_HOST:-WZU_V100}
build_dir=${VENTURI_BUILD_DIR:-/home/wzu/data/venturi-rust-20261204}
gpu_host=${VENTURI_GPU_HOST:-Star_4090D}
gpu_run=${VENTURI_GPU_RUN_DIR:-/data/wangyue/runs/venturi-rust-p0-20261204}
artifact=${1:-/data/wangyue/runs/venturi-ada-95-20261123/models/qwen38-27b-text-q5.safetensors}

stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
rsync -a "$build_host:$build_dir/dist/sm89/" "$stage/dist/"
rsync -a "$build_host:$build_dir/target/release/venturi" "$stage/dist/venturi"
rsync -a --exclude __pycache__ "$build_host:$build_dir/source/" "$stage/source/"
rsync -a "$here/" "$stage/verification/"
ssh "$gpu_host" "mkdir -p '$gpu_run'"
rsync -a --delete "$stage/dist/" "$gpu_host:$gpu_run/dist/"
rsync -a --delete "$stage/source/" "$gpu_host:$gpu_run/source/"
rsync -a --delete "$stage/verification/" "$gpu_host:$gpu_run/verification/"
ssh "$gpu_host" "cd '$gpu_run' && ARTIFACT='$artifact' TOKENIZER='${TOKENIZER:-/data/wangyue/models/Qwen3.5-4B/tokenizer.json}' bash verification/run-on-star.sh"
