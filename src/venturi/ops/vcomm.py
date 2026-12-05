"""Explicit cross-device handoff over mapped pinned host memory (vcomm ABI 1).

One process drives every device. A payload moves through a slot in a mapped
pinned arena; each slot carries a flag/ack pair in the same arena, so the
consumer waits on the device and neither host copies nor stream synchronisation
are involved. Slot/tag pairing is caller-owned and explicit: a producer waits
for the slot's previous ack, so one tag may be used once per slot per round.

Nothing here is selected by model dispatch. The ops ABI stays 18; this subsystem
carries its own ABI number and fails closed when the library predates it.
"""

import ctypes as C
import json
from dataclasses import dataclass, field
from pathlib import Path

import torch

from .kernel_patch import PatchError, describe, load_patches, resolve as resolve_patch
from .vcomm_transport import (
    SCHEMA as TRANSPORT_SCHEMA,
    ManifestError,
    band_for,
    descriptor_for,
    gather_fingerprint,
    load_manifest,
    lookup,
    pair_descriptors,
    read_topology,
    validate_fingerprint,
)

PLAN_SCHEMA = "venturi-vcomm-plan/1"
_DISPATCH_LOG_LIMIT = 4096

VCOMM_ABI = 1
_STATUS_TIMEOUT = 1


def _bind(backend):
    native = backend._native
    try:
        native.venturi_vcomm_abi.argtypes = []
        native.venturi_vcomm_abi.restype = C.c_int
        if native.venturi_vcomm_abi() != VCOMM_ABI:
            raise RuntimeError("vcomm ABI mismatch; rebuild the ops library explicitly")
        native.venturi_vcomm_create.argtypes = [
            C.c_int,
            C.POINTER(C.c_int),
            C.c_int,
            C.c_uint64,
        ]
        native.venturi_vcomm_create.restype = C.c_void_p
        for name in (
            "venturi_vcomm_destroy",
            "venturi_vcomm_reset",
        ):
            getattr(native, name).argtypes = [C.c_void_p]
            getattr(native, name).restype = C.c_int
        native.venturi_vcomm_status.argtypes = [
            C.c_void_p,
            C.c_int,
            C.POINTER(C.c_uint),
        ]
        native.venturi_vcomm_status.restype = C.c_int
        for name in ("venturi_vcomm_publish", "venturi_vcomm_consume"):
            getattr(native, name).argtypes = [
                C.c_void_p,
                C.c_int,
                C.c_int,
                C.c_void_p,
                C.c_uint64,
                C.c_uint,
                C.c_ulonglong,
                C.c_void_p,
            ]
            getattr(native, name).restype = C.c_int
        native.venturi_vcomm_reduce_add.argtypes = [
            C.c_void_p,
            C.c_int,
            C.c_int,
            C.c_void_p,
            C.c_void_p,
            C.c_uint64,
            C.c_int,
            C.c_uint,
            C.c_ulonglong,
            C.c_void_p,
        ]
        native.venturi_vcomm_reduce_add.restype = C.c_int
        native.venturi_vcomm_handoff_dma.argtypes = [
            C.c_void_p,
            C.c_int,
            C.c_int,
            C.c_int,
            C.c_void_p,
            C.c_void_p,
            C.c_uint64,
            C.c_int,
            C.c_void_p,
            C.c_void_p,
        ]
        native.venturi_vcomm_handoff_dma.restype = C.c_int
        native.venturi_vcomm_reduce_add_dma.argtypes = [
            C.c_void_p,
            C.c_int,
            C.c_int,
            C.c_int,
            C.c_void_p,
            C.c_void_p,
            C.c_void_p,
            C.c_uint64,
            C.c_int,
            C.c_int,
            C.c_void_p,
            C.c_void_p,
        ]
        native.venturi_vcomm_reduce_add_dma.restype = C.c_int
    except AttributeError as e:
        raise RuntimeError("vcomm exports absent; rebuild the ops library") from e
    return native


@dataclass
class VcommArena:
    """Caller-owned arena: explicit devices, slots, slot bytes and tag sequence."""

    handle: int
    devices: tuple
    slots: int
    slot_bytes: int
    backend: object
    _native: object
    _tags: list = field(default_factory=list)
    _streams: dict = field(default_factory=dict)
    _manifest: object = None
    _patches: object = None
    _evidence: dict = field(default_factory=dict)
    _descriptors: list = field(default_factory=list)
    _dispatch_log: list = field(default_factory=list)

    def __post_init__(self):
        self._tags = [0] * self.slots
        # vcomm owns one dedicated stream per device. The legacy default stream is
        # never used: a cross-device wait on it was measured at milliseconds on a
        # PCIe pair where the same wait on a dedicated stream costs microseconds.
        # A caller that needs a different stream passes it explicitly.
        self._streams = {
            index: torch.cuda.Stream(device=torch.device("cuda", device)).cuda_stream
            for index, device in enumerate(self.devices)
        }

    def device(self, index):
        if type(index) is not int or not 0 <= index < len(self.devices):
            raise ValueError("vcomm device index out of range")
        return torch.device("cuda", self.devices[index])

    def next_tag(self, slot):
        """Advance and return one slot's tag; one tag per slot per round."""
        if type(slot) is not int or not 0 <= slot < self.slots:
            raise ValueError("vcomm slot out of range")
        self._tags[slot] += 1
        return self._tags[slot]

    def reset(self):
        self.backend._check(self._native.venturi_vcomm_reset(self.handle))
        self._tags = [0] * self.slots

    def status(self, slot):
        out = C.c_uint(0)
        self.backend._check(
            self._native.venturi_vcomm_status(self.handle, slot, C.byref(out))
        )
        return int(out.value)

    def _check_slot(self, device, slot, tensor, name, bytes_):
        if type(slot) is not int or not 0 <= slot < self.slots:
            raise ValueError("vcomm slot out of range")
        if tensor.device != self.device(device):
            raise ValueError(f"{name} must live on the selected vcomm device")
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
        if tensor.data_ptr() % 16:
            raise ValueError(f"{name} requires 16-byte alignment")
        if bytes_ > self.slot_bytes:
            raise ValueError(f"{name} exceeds slot bytes")

    def publish(self, device, slot, src, *, tag, budget=0, stream=None):
        if src.dtype not in (torch.float16, torch.float32, torch.int8):
            raise ValueError("vcomm publish supports FP16/FP32/INT8 payloads")
        self._check_slot(device, slot, src, "src", src.numel() * src.element_size())
        if src.numel() * src.element_size() % 16:
            raise ValueError("vcomm publish payload must be a multiple of 16 bytes")
        stream = self._streams[device] if stream is None else stream
        self.backend._check(
            self._native.venturi_vcomm_publish(
                    self.handle,
                    device,
                    slot,
                    src.data_ptr(),
                    src.numel() * src.element_size(),
                    tag,
                    budget,
                    stream,
                )
            )

    def consume(self, device, slot, dst, *, tag, budget=0, stream=None):
        if dst.dtype not in (torch.float16, torch.float32, torch.int8):
            raise ValueError("vcomm consume supports FP16/FP32/INT8 payloads")
        self._check_slot(device, slot, dst, "dst", dst.numel() * dst.element_size())
        if dst.numel() * dst.element_size() % 16:
            raise ValueError("vcomm consume payload must be a multiple of 16 bytes")
        stream = self._streams[device] if stream is None else stream
        self.backend._check(
            self._native.venturi_vcomm_consume(
                    self.handle,
                    device,
                    slot,
                    dst.data_ptr(),
                    dst.numel() * dst.element_size(),
                    tag,
                    budget,
                    stream,
                )
            )

    def reduce_add(self, device, slot, local, out, *, tag, budget=0, stream=None):
        """Sum a local FP32 partial with the slot's remote FP32 partial."""
        if local.dtype != torch.float32 or not local.is_contiguous():
            raise ValueError("vcomm reduce requires a contiguous FP32 local partial")
        if out.dtype not in (torch.float16, torch.float32) or not out.is_contiguous():
            raise ValueError("vcomm reduce output must be contiguous FP16 or FP32")
        if local.shape != out.shape:
            raise ValueError("vcomm reduce partial and output shapes must match")
        if local.numel() % 4:
            raise ValueError("vcomm reduce count must be a multiple of four")
        self._check_slot(device, slot, local, "local", local.numel() * 4)
        stream = self._streams[device] if stream is None else stream
        self.backend._check(
            self._native.venturi_vcomm_reduce_add(
                    self.handle,
                    device,
                    slot,
                    local.data_ptr(),
                    out.data_ptr(),
                    local.numel(),
                    0 if out.dtype == torch.float16 else 2,
                    tag,
                    budget,
                    stream,
                )
            )

    def handoff_dma(self, src_device, dst_device, slot, src, dst, *, chunks=4,
                    src_stream=None, dst_stream=None):
        """Copy a payload between devices through the DMA engines, chunk-pipelined.

        Ordering is carried by cross-device events, so no tag, spin or fence is
        involved and the caller only synchronises its own streams.
        """
        if src_device == dst_device:
            raise ValueError("vcomm DMA handoff needs two distinct devices")
        if type(chunks) is not int or not 1 <= chunks <= 8:
            raise ValueError("vcomm DMA chunks must be 1..8")
        self._check_slot(src_device, slot, src, "src", src.numel() * src.element_size())
        self._check_slot(dst_device, slot, dst, "dst", dst.numel() * dst.element_size())
        if src.shape != dst.shape or src.dtype != dst.dtype:
            raise ValueError("vcomm DMA handoff needs matching payload shapes and dtypes")
        self.backend._check(
            self._native.venturi_vcomm_handoff_dma(
                self.handle,
                src_device,
                dst_device,
                slot,
                src.data_ptr(),
                dst.data_ptr(),
                src.numel() * src.element_size(),
                chunks,
                self._streams[src_device] if src_stream is None else src_stream,
                self._streams[dst_device] if dst_stream is None else dst_stream,
            )
        )

    def reduce_add_dma(self, src_device, dst_device, slot, remote, local, out, *, chunks=4,
                       src_stream=None, dst_stream=None):
        """Two-rank FP32 partial reduce through the DMA engines, chunk-pipelined."""
        if src_device == dst_device:
            raise ValueError("vcomm DMA reduce needs two distinct devices")
        if type(chunks) is not int or not 1 <= chunks <= 8:
            raise ValueError("vcomm DMA chunks must be 1..8")
        if remote.dtype != torch.float32 or local.dtype != torch.float32:
            raise ValueError("vcomm DMA reduce requires FP32 partials")
        if out.dtype not in (torch.float16, torch.float32):
            raise ValueError("vcomm DMA reduce output must be FP16 or FP32")
        if remote.shape != local.shape or local.shape != out.shape:
            raise ValueError("vcomm DMA reduce shapes must match")
        if not (remote.is_contiguous() and local.is_contiguous() and out.is_contiguous()):
            raise ValueError("vcomm DMA reduce tensors must be contiguous")
        if remote.numel() % 4:
            raise ValueError("vcomm DMA reduce count must be a multiple of four")
        self._check_slot(src_device, slot, remote, "remote", remote.numel() * 4)
        self._check_slot(dst_device, slot, local, "local", local.numel() * 4)
        self.backend._check(
            self._native.venturi_vcomm_reduce_add_dma(
                self.handle,
                src_device,
                dst_device,
                slot,
                remote.data_ptr(),
                local.data_ptr(),
                out.data_ptr(),
                remote.numel(),
                0 if out.dtype == torch.float16 else 2,
                chunks,
                self._streams[src_device] if src_stream is None else src_stream,
                self._streams[dst_device] if dst_stream is None else dst_stream,
            )
        )

    def dispatch(self, primitive, src_device, dst_device, nbytes):
        """Resolve the transport; never benchmark, never guess, never fall back."""
        source, destination = self.devices[src_device], self.devices[dst_device]
        if self._patches is not None:
            descriptor = descriptor_for(self._descriptors, source, destination)
            patch = resolve_patch(
                f"vcomm.{primitive}",
                {
                    "arch": getattr(self.backend, "architecture", None),
                    "link": descriptor["link"],
                    "same_numa": descriptor["same_numa"],
                    "pcie_width_min": descriptor["pcie_width_min"],
                    "pair": f"{source}->{destination}",
                    "bytes": nbytes,
                },
                self._patches,
            )
            transport = patch.impl.split(".", 1)[1]
            chunks = None
            if transport == "dma":
                # The measured chunk count comes from the patch's own evidence, so a
                # patch can select a transport but never invent its parameters.
                band = band_for(
                    self._evidence[patch.evidence], primitive, source, destination, nbytes
                )
                chunks = band.get("dma_chunks")
                if not chunks:
                    raise PatchError(
                        f"{patch.logical}: evidence has no measured dma chunk count "
                        f"for {source}->{destination} at {nbytes} bytes"
                    )
            self._record(primitive, source, destination, nbytes, transport, chunks, patch)
            return transport, chunks
        if self._manifest is None:
            raise ManifestError(
                "no transport manifest and no kernel patches: create the arena with "
                "manifest=... or patches=..., or call an explicit transport method"
            )
        transport, chunks = lookup(
            self._manifest, primitive, source, destination, nbytes
        )
        self._record(primitive, source, destination, nbytes, transport, chunks, None)
        return transport, chunks

    def _record(self, primitive, source, destination, nbytes, transport, chunks, patch):
        if len(self._dispatch_log) >= _DISPATCH_LOG_LIMIT:
            return
        self._dispatch_log.append(
            {
                "logical": f"vcomm.{primitive}",
                "pair": f"{source}->{destination}",
                "bytes": nbytes,
                "transport": transport,
                "chunks": chunks,
                "evidence": None if patch is None else Path(patch.evidence).name,
                "reason": None if patch is None else patch.reason,
            }
        )

    def write_plan(self, path):
        """Write the provenance of this arena: context, patches and every dispatch."""
        document = {
            "schema": PLAN_SCHEMA,
            "context": {
                "ops_architecture": getattr(self.backend, "architecture", None),
                "devices": list(self.devices),
                "slots": self.slots,
                "slot_bytes": self.slot_bytes,
                "library": str(self.backend.library),
            },
            "topology": self._descriptors,
            "source": (
                "patches" if self._patches is not None
                else "manifest" if self._manifest is not None
                else "explicit"
            ),
            "patches": [] if self._patches is None else describe(self._patches).split("\n"),
            "dispatch_log": self._dispatch_log,
        }
        Path(path).write_text(json.dumps(document, indent=2) + "\n")
        return document

    def reduce_add_auto(self, src_device, dst_device, slot, remote, local, out, *, budget=0):
        """Two-rank FP32 partial reduce over the calibrated transport."""
        transport, chunks = self.dispatch(
            "reduce_add", src_device, dst_device, remote.numel() * 4
        )
        if transport == "dma":
            return self.reduce_add_dma(
                src_device, dst_device, slot, remote, local, out, chunks=chunks
            )
        tag = self.next_tag(slot)
        self.publish(src_device, slot, remote, tag=tag, budget=budget)
        return self.reduce_add(dst_device, slot, local, out, tag=tag, budget=budget)

    def handoff_auto(self, src_device, dst_device, slot, src, dst, *, budget=0):
        """Device-to-device payload copy over the calibrated transport."""
        transport, chunks = self.dispatch(
            "handoff", src_device, dst_device, src.numel() * src.element_size()
        )
        if transport == "dma":
            return self.handoff_dma(
                src_device, dst_device, slot, src, dst, chunks=chunks
            )
        tag = self.next_tag(slot)
        self.publish(src_device, slot, src, tag=tag, budget=budget)
        return self.consume(dst_device, slot, dst, tag=tag, budget=budget)

    def close(self):
        if self.handle:
            self.backend._check(self._native.venturi_vcomm_destroy(self.handle))
            self.handle = 0


def create_vcomm_arena(backend, devices, *, slots, slot_bytes, manifest=None,
                       patches=None):
    """Explicit arena construction; never inferred from a model or plan."""
    devices = tuple(int(d) for d in devices)
    if len(devices) < 2 or len(set(devices)) != len(devices):
        raise ValueError("vcomm requires at least two distinct devices")
    if type(slots) is not int or not 1 <= slots <= 64:
        raise ValueError("vcomm slots must be 1..64")
    if type(slot_bytes) is not int or slot_bytes <= 0 or slot_bytes % 16:
        raise ValueError("vcomm slot bytes must be a positive multiple of 16")
    if torch.cuda.device_count() <= max(devices):
        raise ValueError("vcomm device is not visible")
    if manifest is not None and patches is not None:
        raise ValueError("pass either a transport manifest or kernel patches, not both")
    native = _bind(backend)
    loaded = None
    loaded_patches = None
    evidence = {}
    current = None
    descriptors = []
    if manifest is not None or patches is not None:
        current = gather_fingerprint(
            library=backend.library,
            vcomm_abi=VCOMM_ABI,
            ops_architecture=getattr(backend, "architecture", None),
        )
        descriptors = pair_descriptors(read_topology(), current["devices"])
    if manifest is not None:
        loaded = load_manifest(manifest)
        validate_fingerprint(loaded, current)
    if patches is not None:
        loaded_patches = load_patches(patches)
        for patch in loaded_patches:
            document = json.loads(Path(patch.evidence).read_text())
            if document.get("schema") != TRANSPORT_SCHEMA:
                raise PatchError(
                    f"{patch.logical}: evidence {Path(patch.evidence).name} is not a "
                    f"{TRANSPORT_SCHEMA} artefact, so it cannot be validated"
                )
            if patch.evidence not in evidence:
                evidence[patch.evidence] = load_manifest(patch.evidence)
            # A topology-keyed patch may travel to another slot; an ordinal patch
            # may not. Each patch states which tier its evidence must still meet.
            validate_fingerprint(
                evidence[patch.evidence], current, tier=patch.fingerprint
            )
    array = (C.c_int * len(devices))(*devices)
    handle = native.venturi_vcomm_create(len(devices), array, slots, slot_bytes)
    if not handle:
        detail = native.venturi_blocks_error().decode("utf-8", "replace")
        raise RuntimeError(f"vcomm arena creation failed: {detail}")
    return VcommArena(
        handle,
        devices,
        slots,
        slot_bytes,
        backend,
        native,
        _manifest=loaded,
        _patches=loaded_patches,
        _evidence=evidence,
        _descriptors=descriptors,
    )
