"""Qualify the vcomm mapped-host handoff: bit-exactness, fail-closed timeout, latency.

Bit-exactness is measured against the existing two-rank FP32 partial sum
(`venturi_q8_column_sum`) and against an explicit torch reference. Latency is
reported next to a pinned-host staged baseline measured in the same process; the
baseline is a comparison, not a claim about any other transport.

Usage:
  python tools/qualify_vcomm_handoff.py --library "$LIB" --output-directory DIR
"""

import argparse
import ctypes as C
import json
from pathlib import Path
from time import perf_counter

import torch

from venturi.ops import create_backend
from venturi.ops.q8_column_tp import _bind as _bind_column
from venturi.ops.vcomm import create_vcomm_arena


def column_sum(backend, local, remote, out):
    native = _bind_column(backend)
    with torch.cuda.device(out.device):
        stream = torch.cuda.current_stream(out.device).cuda_stream
        backend._check(
            native.reduce(
                local.data_ptr(),
                remote.data_ptr(),
                out.data_ptr(),
                local.numel(),
                stream,
            )
        )


def reference_sum(backend, local, remote, out):
    """Two-rank FP32 partial sum in the existing semantics.

    `venturi_q8_column_sum` is an explicit SM70 operator, so on another
    architecture the reference is the elementwise FP32 add followed by one cast,
    which is the same arithmetic the operator performs.
    """
    if backend.architecture == 70:
        column_sum(backend, local, remote, out)
        return "native-column-sum"
    out.copy_((local + remote).to(out.dtype))
    return "torch-elementwise"


def bitwise_equal(a, b):
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    width = {torch.float16: torch.int16, torch.float32: torch.int32}[a.dtype]
    return bool(torch.equal(a.view(width), b.view(width)))


def handoff_round(arena, slot, local, remote, out, tag):
    arena.publish(1, slot, remote, tag=tag)
    arena.reduce_add(0, slot, local, out, tag=tag)


def host_staged_round(backend, local, remote, out, staging):
    staging.copy_(remote, non_blocking=True)
    torch.cuda.synchronize(remote.device)
    remote_on_primary = staging.to(local.device, non_blocking=True)
    torch.cuda.synchronize(local.device)
    reference_sum(backend, local, remote_on_primary, out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library", required=True)
    p.add_argument("--output-directory", required=True)
    p.add_argument("--devices", default="0,1")
    p.add_argument("--slot-bytes", type=int, default=4 * 1024 * 1024)
    p.add_argument("--sizes-kb", default="16,64,256,1024")
    p.add_argument("--dma-sizes-kb", default="256,1024,4096")
    p.add_argument("--dma-chunks", default="1,2,4,8")
    p.add_argument("--iterations", type=int, default=100)
    p.add_argument("--timeout-cycles", type=int, default=20_000_000)
    a = p.parse_args()

    out_dir = Path(a.output_directory)
    out_dir.mkdir(parents=True, exist_ok=False)
    devices = tuple(int(d) for d in a.devices.split(","))
    sizes_kb = [int(s) for s in a.sizes_kb.split(",")]
    torch.set_num_threads(4)

    backend = create_backend("cuda", library=a.library)
    arena = create_vcomm_arena(
        backend, devices, slots=4, slot_bytes=a.slot_bytes
    )
    primary = torch.device("cuda", devices[0])
    peer = torch.device("cuda", devices[1])
    report = {
        "library": str(backend.library),
        "architecture": backend.architecture,
        "devices": list(devices),
        "slot_bytes": a.slot_bytes,
        "iterations": a.iterations,
        "bit_exact": {},
        "timeout": {},
        "latency": [],
        "dma": {"bit_exact": {}, "latency": []},
    }

    # --- bit-exactness: two-rank FP32 partial reduce -------------------------
    torch.manual_seed(20261204)
    count = max(sizes_kb) * 1024 // 4
    local = torch.randn(count, dtype=torch.float32, device=primary)
    remote = torch.randn(count, dtype=torch.float32, device=peer)
    remote_on_primary = remote.cpu().to(primary)

    reference = torch.empty(count, dtype=torch.float16, device=primary)
    reference_kind = reference_sum(backend, local, remote_on_primary, reference)
    torch.cuda.synchronize(primary)

    torch_reference = (local + remote_on_primary).to(torch.float16)

    vcomm_out = torch.empty(count, dtype=torch.float16, device=primary)
    tag = arena.next_tag(0)
    handoff_round(arena, 0, local, remote, vcomm_out, tag)
    torch.cuda.synchronize(peer)
    torch.cuda.synchronize(primary)
    report["bit_exact"] = {
        "count": count,
        "status": arena.status(0),
        "reference": reference_kind,
        "matches_reference": bitwise_equal(vcomm_out, reference),
        "matches_torch_reference": bitwise_equal(vcomm_out, torch_reference),
    }

    # --- bit-exactness: plain FP16 payload consume ---------------------------
    payload = torch.randn(count, dtype=torch.float16, device=peer)
    received = torch.empty(count, dtype=torch.float16, device=primary)
    tag = arena.next_tag(1)
    arena.publish(1, 1, payload, tag=tag)
    arena.consume(0, 1, received, tag=tag)
    torch.cuda.synchronize(peer)
    torch.cuda.synchronize(primary)
    report["bit_exact"]["consume_matches_source"] = bitwise_equal(
        received, payload.cpu().to(primary)
    )
    report["bit_exact"]["consume_status"] = arena.status(1)

    # --- multi-round bit-exact stress ---------------------------------------
    # One verified round proves nothing about a spin/fence protocol: every round
    # is checked, across changing payload sizes and data.
    generator = torch.Generator(device="cpu").manual_seed(7)
    mismatches = 0
    timeouts = 0
    rounds = 64
    for r in range(rounds):
        n = sizes_kb[r % len(sizes_kb)] * 1024 // 4
        local_r = torch.randn(n, generator=generator, dtype=torch.float32).to(primary)
        remote_r = torch.randn(n, generator=generator, dtype=torch.float32).to(peer)
        expected = (local_r + remote_r.cpu().to(primary)).to(torch.float16)
        out_r = torch.empty(n, dtype=torch.float16, device=primary)
        tag = arena.next_tag(0)
        handoff_round(arena, 0, local_r, remote_r, out_r, tag)
        torch.cuda.synchronize(peer)
        torch.cuda.synchronize(primary)
        if arena.status(0) != 0:
            timeouts += 1
        if not bitwise_equal(out_r, expected):
            mismatches += 1
    report["stress"] = {
        "rounds": rounds,
        "sizes_kb": sizes_kb,
        "mismatches": mismatches,
        "timeouts": timeouts,
    }

    # --- fail-closed timeout: consumer without a producer --------------------
    arena.reset()
    stale = torch.zeros(count, dtype=torch.float32, device=primary)
    timeout_out = torch.empty(count, dtype=torch.float16, device=primary)
    tag = arena.next_tag(0)
    start = perf_counter()
    arena.reduce_add(0, 0, stale, timeout_out, tag=tag, budget=a.timeout_cycles)
    torch.cuda.synchronize(primary)
    report["timeout"] = {
        "cycles": a.timeout_cycles,
        "status": arena.status(0),
        "wall_seconds": round(perf_counter() - start, 6),
    }
    arena.reset()

    # --- latency -------------------------------------------------------------
    for kb in sizes_kb:
        n = kb * 1024 // 4
        local = torch.randn(n, dtype=torch.float32, device=primary)
        remote = torch.randn(n, dtype=torch.float32, device=peer)
        out = torch.empty(n, dtype=torch.float16, device=primary)
        staging = torch.empty(n, dtype=torch.float32, pin_memory=True)

        for _ in range(10):
            tag = arena.next_tag(0)
            handoff_round(arena, 0, local, remote, out, tag)
        torch.cuda.synchronize(peer)
        torch.cuda.synchronize(primary)

        start = perf_counter()
        for _ in range(a.iterations):
            tag = arena.next_tag(0)
            handoff_round(arena, 0, local, remote, out, tag)
        torch.cuda.synchronize(peer)
        torch.cuda.synchronize(primary)
        vcomm_us = (perf_counter() - start) / a.iterations * 1e6

        for _ in range(5):
            host_staged_round(backend, local, remote, out, staging)
        start = perf_counter()
        for _ in range(a.iterations):
            host_staged_round(backend, local, remote, out, staging)
        staged_us = (perf_counter() - start) / a.iterations * 1e6

        report["latency"].append(
            {
                "payload_kb": kb,
                "vcomm_us": round(vcomm_us, 2),
                "host_staged_us": round(staged_us, 2),
                "ratio": round(staged_us / vcomm_us, 3) if vcomm_us else None,
                "status": arena.status(0),
            }
        )

    # --- DMA path: bit-exactness --------------------------------------------
    dma_sizes = [int(x) for x in a.dma_sizes_kb.split(",")]
    dma_chunks = [int(x) for x in a.dma_chunks.split(",")]
    n = max(dma_sizes) * 1024 // 4
    local = torch.randn(n, dtype=torch.float32, device=primary)
    remote = torch.randn(n, dtype=torch.float32, device=peer)
    expected = (local + remote.cpu().to(primary)).to(torch.float16)
    out = torch.empty(n, dtype=torch.float16, device=primary)
    arena.reduce_add_dma(1, 0, 2, remote, local, out, chunks=4)
    torch.cuda.synchronize(peer)
    torch.cuda.synchronize(primary)
    report["dma"]["bit_exact"]["reduce_add"] = bitwise_equal(out, expected)

    payload = torch.randn(n, dtype=torch.float16, device=peer)
    received = torch.empty(n, dtype=torch.float16, device=primary)
    arena.handoff_dma(1, 0, 3, payload, received, chunks=4)
    torch.cuda.synchronize(peer)
    torch.cuda.synchronize(primary)
    report["dma"]["bit_exact"]["handoff"] = bitwise_equal(
        received, payload.cpu().to(primary)
    )

    # --- DMA path: latency across chunk counts ------------------------------
    for kb in dma_sizes:
        n = kb * 1024 // 4
        local = torch.randn(n, dtype=torch.float32, device=primary)
        remote = torch.randn(n, dtype=torch.float32, device=peer)
        out = torch.empty(n, dtype=torch.float16, device=primary)
        for chunks in dma_chunks:
            for _ in range(5):
                arena.reduce_add_dma(1, 0, 2, remote, local, out, chunks=chunks)
            torch.cuda.synchronize(peer)
            torch.cuda.synchronize(primary)
            start = perf_counter()
            for _ in range(a.iterations):
                arena.reduce_add_dma(1, 0, 2, remote, local, out, chunks=chunks)
            torch.cuda.synchronize(peer)
            torch.cuda.synchronize(primary)
            us = (perf_counter() - start) / a.iterations * 1e6
            report["dma"]["latency"].append(
                {
                    "payload_kb": kb,
                    "chunks": chunks,
                    "reduce_add_dma_us": round(us, 2),
                    "gb_per_s": round(kb / 1024 / (us / 1e6), 2) if us else None,
                }
            )

    arena.close()
    (out_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
