#!/usr/bin/env bash
# Sync the Rust host and its native sources to the remote build server, then
# build there. The local machine only edits source: no cargo, rustc or nvcc
# runs on it.
#
# usage: remote.sh [build|test]
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/.." && pwd)
host="${VENTURI_BUILD_HOST:-WZU_V100}"
remote="${VENTURI_BUILD_DIR:-/home/wzu/data/venturi-rust-20261204}"
action="${1:-build}"

ssh "$host" "mkdir -p '$remote/source' '$remote/scripts'"
rsync -a --delete --exclude __pycache__ --exclude '*.so' "$root/src/" "$host:$remote/source/src/"
rsync -a --delete --exclude target "$here/venturi-sys/" "$host:$remote/venturi-sys/"
rsync -a --delete --exclude target "$here/venturi/" "$host:$remote/venturi/"
rsync -a --delete "$here/native/" "$host:$remote/native/"
rsync -a --delete "$here/scripts/" "$host:$remote/scripts/"
rsync -a "$here/Cargo.toml" "$host:$remote/"
if [[ -f "$here/Cargo.lock" ]]; then
  rsync -a "$here/Cargo.lock" "$host:$remote/"
fi

ssh "$host" "cd '$remote' && bash scripts/build-on-server.sh $action"
