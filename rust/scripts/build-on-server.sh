#!/usr/bin/env bash
# Runs on the remote build server, never locally: the native libraries from
# the synced Python source tree, the host-constant kernel, then the Rust host.
#
# usage (on the server): scripts/build-on-server.sh [build|test]
set -euo pipefail
cd "$(dirname "$0")/.."

export CARGO_HOME="${VENTURI_CARGO_HOME:-/home/wzu/data/cargo}"
export RUSTUP_HOME="${VENTURI_RUSTUP_HOME:-/home/wzu/data/rustup}"
export PATH="$CARGO_HOME/bin:$PATH"
export CARGO_TARGET_DIR="$PWD/target"
arch="${VENTURI_ARCH:-sm89}"
nvcc="${VENTURI_NVCC:-/usr/local/cuda-12.9/bin/nvcc}"
python="${VENTURI_BUILD_PYTHON:-/home/wzu/venvs/venturi-sm70/bin/python}"
action="${1:-build}"
export PYTHONPATH="$PWD/source/src"

# Explicit, content-keyed builds; unchanged sources are not recompiled.
ops=$("$python" -m venturi.ops.build --component ops --architecture "$arch" \
  --output-dir build-native --nvcc "$nvcc" | tail -n1)
qwen=$("$python" -m venturi.models.qwen.build --output-dir build-native \
  --ops-library "$ops" --nvcc "$nvcc" | tail -n1)
hostops=$(bash native/build-hostops.sh "$nvcc" "$arch" build-native)

# One relocatable directory holding the three libraries and their manifests.
# The Qwen runtime NEEDS its operator library by SONAME and finds it through
# $ORIGIN, so the pair is copied under the name the runtime was linked against.
dist="$PWD/dist/$arch"
mkdir -p "$dist"
rm -f "$dist"/libventuri_ops*.so
cp -f "$qwen" "$hostops" "$dist/"
cp -f "$(dirname "$qwen")"/libventuri_ops_*.so "$dist/"
cp -f "$(dirname "$ops")/build.json" "$dist/ops-build.json"
cp -f "$(dirname "$qwen")/build.json" "$dist/qwen-build.json"
needed=$(readelf -d "$dist/libventuri_qwen.so" | sed -n 's/.*NEEDED.*\(libventuri_ops_[^]]*\).*/\1/p')
test -n "$needed" && test -f "$dist/$needed"

cargo_flags=(--release)
[[ -n "${VENTURI_CARGO_NO_DEFAULT:-}" ]] && cargo_flags+=(--no-default-features)
[[ -n "${VENTURI_CARGO_FEATURES:-}" ]] && cargo_flags+=(--features "$VENTURI_CARGO_FEATURES")
cargo build "${cargo_flags[@]}"
if [[ "$action" == test ]]; then
  cargo test "${cargo_flags[@]}"
fi

echo "ops=$ops"
echo "qwen=$qwen"
echo "hostops=$hostops"
echo "dist=$dist"
echo "binary=$CARGO_TARGET_DIR/release/venturi"
