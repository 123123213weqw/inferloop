#!/usr/bin/env bash
# Explicit build of the host-constant kernel library; never run implicitly by
# execution. Flags mirror src/venturi/ops/build.py.
#
# usage: build-hostops.sh <nvcc> <sm89|sm70> <output-dir>
set -euo pipefail
nvcc=$1
arch=$2
out=$3
case "$arch" in sm89|sm70) compute=${arch#sm} ;; *) echo "unsupported architecture: $arch" >&2; exit 2 ;; esac
mkdir -p "$out/$arch"
$nvcc -O3 -std=c++20 -lineinfo -shared --cudart=static \
  -Xcompiler=-fPIC -Xcompiler=-fvisibility=hidden \
  -Xlinker=-z -Xlinker=defs \
  "-DVENTURI_HOST_ARCH=$compute" \
  -gencode=arch=compute_$compute,code=sm_$compute \
  "$(dirname "$0")/host_constants.cu" -o "$out/$arch/libventuri_hostops.so"
echo "$out/$arch/libventuri_hostops.so"
