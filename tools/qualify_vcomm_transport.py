"""Offline vcomm transport calibration: measure, decide, write a manifest.

For every primitive, ordered device pair and payload size this measures the
mapped-host spin path and the DMA path at each candidate chunk count, then
records the winner with an explicit noise margin. A band where no transport wins
by that margin stays undetermined and the tool exits non-zero until an operator
resolves it with --resolve, which is recorded as an explicit decision rather
than a measurement.

The runtime never runs this: it reads the manifest and fails closed when the
manifest does not cover the request or the fingerprint no longer matches.
"""

import argparse
import json
import socket
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import torch

from venturi.ops import create_backend, create_vcomm_arena
from venturi.ops.vcomm_transport import (
    DEFAULT_MARGIN,
    SCHEMA,
    decide,
    gather_fingerprint,
    pair_descriptors,
    read_topology,
    resolve_band,
    undetermined_bands,
)


def parse_resolve(text):
    """`primitive:src->dst:bytes=transport[:chunks]`"""
    try:
        key, value = text.split("=", 1)
        primitive, pair, upto = key.split(":")
        src, dst = pair.split("->")
        transport, _, chunks = value.partition(":")
        return {
            "primitive": primitive,
            "src": int(src),
            "dst": int(dst),
            "upto_bytes": int(upto),
            "transport": transport,
            "chunks": int(chunks) if chunks else None,
        }
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"bad --resolve {text!r}: {e}") from e


def time_rounds(rounds, iterations, devices, repeats=3):
    """Best-of-N wall time per round; a single sample is too noisy to rank paths."""

    def sync():
        for device in devices:
            torch.cuda.synchronize(device)

    best = None
    for _ in range(repeats):
        for _ in range(5):
            rounds()
        sync()
        start = perf_counter()
        for _ in range(iterations):
            rounds()
        sync()
        sample = (perf_counter() - start) / iterations * 1e6
        best = sample if best is None else min(best, sample)
    return best


def measure_reduce(arena, src, dst, n, chunks_list, iterations, repeats=3):
    local = torch.randn(n, dtype=torch.float32, device=arena.device(dst))
    remote = torch.randn(n, dtype=torch.float32, device=arena.device(src))
    out = torch.empty(n, dtype=torch.float16, device=arena.device(dst))

    def spin():
        tag = arena.next_tag(0)
        arena.publish(src, 0, remote, tag=tag)
        arena.reduce_add(dst, 0, local, out, tag=tag)

    spin_us = time_rounds(spin, iterations, arena.devices, repeats)
    dma = {}
    for chunks in chunks_list:
        dma[chunks] = time_rounds(
            lambda c=chunks: arena.reduce_add_dma(
                src, dst, 2, remote, local, out, chunks=c
            ),
            iterations,
            arena.devices,
            repeats,
        )
    return spin_us, dma


def measure_handoff(arena, src, dst, n, chunks_list, iterations, repeats=3):
    payload = torch.randn(n, dtype=torch.float16, device=arena.device(src))
    received = torch.empty(n, dtype=torch.float16, device=arena.device(dst))

    def spin():
        tag = arena.next_tag(1)
        arena.publish(src, 1, payload, tag=tag)
        arena.consume(dst, 1, received, tag=tag)

    spin_us = time_rounds(spin, iterations, arena.devices, repeats)
    dma = {}
    for chunks in chunks_list:
        dma[chunks] = time_rounds(
            lambda c=chunks: arena.handoff_dma(src, dst, 3, payload, received, chunks=c),
            iterations,
            arena.devices,
            repeats,
        )
    return spin_us, dma


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--devices", required=True, help="comma separated physical ordinals")
    p.add_argument("--sizes-kb", default="16,64,256,1024")
    p.add_argument("--chunks", default="1,2")
    p.add_argument("--iterations", type=int, default=50)
    p.add_argument("--repeats", type=int, default=3, help="best-of-N samples per point")
    p.add_argument(
        "--tie-break",
        choices=("undetermined", "spin", "dma"),
        default="undetermined",
        help="what to record when no transport wins by the margin",
    )
    p.add_argument("--margin", type=float, default=DEFAULT_MARGIN)
    p.add_argument("--host", default=socket.gethostname())
    p.add_argument("--resolve", action="append", type=parse_resolve, default=[])
    a = p.parse_args()

    devices = tuple(int(d) for d in a.devices.split(","))
    if len(devices) < 2 or len(set(devices)) != len(devices):
        raise SystemExit("at least two distinct devices are required")
    sizes_kb = [int(s) for s in a.sizes_kb.split(",")]
    chunks_list = [int(c) for c in a.chunks.split(",")]
    if max(sizes_kb) * 1024 % 16:
        raise SystemExit("payload sizes must be multiples of 16 bytes")

    backend = create_backend("cuda", library=a.library)
    capability = torch.cuda.get_device_capability(devices[0])
    expected = capability[0] * 10 + capability[1]
    if backend.architecture != expected:
        raise SystemExit(
            f"library architecture {backend.architecture} does not match the device "
            f"compute capability {expected}; build the library for this machine"
        )
    arena = create_vcomm_arena(
        backend, devices, slots=4, slot_bytes=max(sizes_kb) * 1024
    )
    fingerprint = gather_fingerprint(
        library=backend.library,
        vcomm_abi=1,
        ops_architecture=backend.architecture,
    )

    entries = []
    for primitive, measure in (("reduce_add", measure_reduce), ("handoff", measure_handoff)):
        for src in range(len(devices)):
            for dst in range(len(devices)):
                if src == dst:
                    continue
                bands = []
                for kb in sizes_kb:
                    n = kb * 1024 // 4
                    spin_us, dma = measure(
                        arena, src, dst, n, chunks_list, a.iterations, a.repeats
                    )
                    band = decide(spin_us, dma, margin=a.margin)
                    band["upto_bytes"] = kb * 1024
                    if band["undetermined"] and a.tie_break != "undetermined":
                        band = resolve_band(
                            band,
                            a.tie_break,
                            band["dma_chunks"] if a.tie_break == "dma" else None,
                            resolved=f"tie-break:{a.tie_break}",
                        )
                    bands.append(band)
                entries.append(
                    {
                        "primitive": primitive,
                        "src": devices[src],
                        "dst": devices[dst],
                        "bands": bands,
                    }
                )
    arena.close()

    for resolution in a.resolve:
        applied = False
        for entry in entries:
            if (
                entry["primitive"] == resolution["primitive"]
                and entry["src"] == resolution["src"]
                and entry["dst"] == resolution["dst"]
            ):
                entry["bands"] = [
                    resolve_band(band, resolution["transport"], resolution["chunks"])
                    if band["upto_bytes"] == resolution["upto_bytes"]
                    else band
                    for band in entry["bands"]
                ]
                applied = True
        if not applied:
            raise SystemExit(f"--resolve matched no band: {resolution}")

    manifest = {
        "schema": SCHEMA,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "host": a.host,
        "measurement": {
            "sizes_kb": sizes_kb,
            "chunks": chunks_list,
            "iterations": a.iterations,
            "repeats": a.repeats,
            "margin": a.margin,
            "tie_break": a.tie_break,
        },
        "fingerprint": fingerprint,
        "topology": pair_descriptors(read_topology(), fingerprint["devices"]),
        "entries": entries,
    }
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    Path(a.output).write_text(json.dumps(manifest, indent=2) + "\n")

    pending = undetermined_bands(manifest)
    for entry in entries:
        head = f"{entry['primitive']} {entry['src']}->{entry['dst']}"
        picks = "  ".join(
            f"{b['upto_bytes']//1024}KB:{b['transport'] or '???'}"
            + (f"/{b['chunks']}" if b["transport"] == "dma" else "")
            for b in entry["bands"]
        )
        print(f"{head:26s} {picks}")
    print(f"\nwrote {a.output}")
    if pending:
        print("\nundetermined bands (resolve explicitly with --resolve):")
        for band in pending:
            print(
                f"  {band['primitive']}:{band['src']}->{band['dst']}:{band['upto_bytes']}"
                f"=spin|dma[:chunks]   spin={band['spin_us']}us dma={band['dma_us']}us"
            )
        raise SystemExit(1)


if __name__ == "__main__":
    main()
