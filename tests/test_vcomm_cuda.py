"""Opt-in vcomm tests. Never compile or select a GPU implicitly."""

import os
from pathlib import Path

import pytest
import torch

from venturi.ops import create_backend, create_vcomm_arena
from venturi.ops.kernel_patch import PatchError
from venturi.ops.vcomm_transport import (
    FingerprintMismatch,
    gather_fingerprint,
    load_manifest,
    validate_fingerprint,
)

REPO_MANIFESTS = (
    Path(__file__).resolve().parents[1] / "operations" / "vcomm-transport-20261205"
)


pytestmark = pytest.mark.cuda


@pytest.fixture(scope="module")
def backend():
    library = os.environ.get("VENTURI_OPS_LIBRARY")
    if not library:
        pytest.skip("set VENTURI_OPS_LIBRARY to an explicitly built native library")
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        pytest.skip("vcomm needs two visible CUDA devices")
    return create_backend("cuda", library=library)


@pytest.fixture(scope="module")
def arena(backend):
    arena = create_vcomm_arena(
        backend, (0, 1), slots=4, slot_bytes=4 * 1024 * 1024
    )
    yield arena
    arena.close()


@pytest.fixture(scope="module")
def manifest_path():
    path = os.environ.get("VENTURI_VCOMM_TRANSPORT")
    if not path:
        pytest.skip("set VENTURI_VCOMM_TRANSPORT to a manifest for this machine")
    return path


@pytest.fixture(scope="module")
def patches_path():
    path = os.environ.get("VENTURI_VCOMM_PATCHES")
    if not path:
        pytest.skip("set VENTURI_VCOMM_PATCHES to a patch file for this machine")
    return path


def bitwise_equal(a, b):
    width = {torch.float16: torch.int16, torch.float32: torch.int32}[a.dtype]
    return bool(torch.equal(a.view(width), b.view(width)))


def partials(count, seed):
    generator = torch.Generator().manual_seed(seed)
    local = torch.randn(count, generator=generator, dtype=torch.float32).to("cuda:0")
    remote = torch.randn(count, generator=generator, dtype=torch.float32).to("cuda:1")
    # The remote partial is compared on the primary through an explicit host copy,
    # never through the transport under test.
    expected = (local + remote.cpu().to("cuda:0")).to(torch.float16)
    return local, remote, expected


def test_spin_reduce_matches_reference(arena):
    local, remote, expected = partials(4096, 11)
    out = torch.empty(4096, dtype=torch.float16, device="cuda:0")
    tag = arena.next_tag(0)
    arena.publish(1, 0, remote, tag=tag)
    arena.reduce_add(0, 0, local, out, tag=tag)
    torch.cuda.synchronize("cuda:1")
    torch.cuda.synchronize("cuda:0")
    assert arena.status(0) == 0
    assert bitwise_equal(out, expected)


def test_dma_reduce_matches_reference(arena):
    local, remote, expected = partials(262144, 12)
    out = torch.empty(262144, dtype=torch.float16, device="cuda:0")
    arena.reduce_add_dma(1, 0, 2, remote, local, out, chunks=2)
    torch.cuda.synchronize("cuda:1")
    torch.cuda.synchronize("cuda:0")
    assert bitwise_equal(out, expected)


def test_dma_handoff_matches_source(arena):
    generator = torch.Generator().manual_seed(13)
    payload = torch.randn(
        262144, generator=generator, dtype=torch.float16
    ).to("cuda:1")
    received = torch.empty(262144, dtype=torch.float16, device="cuda:0")
    arena.handoff_dma(1, 0, 3, payload, received, chunks=2)
    torch.cuda.synchronize("cuda:1")
    torch.cuda.synchronize("cuda:0")
    assert bitwise_equal(received, payload.cpu().to("cuda:0"))


def test_repeated_rounds_stay_bit_exact(arena):
    for round_index in range(16):
        count = 1024 * (1 + round_index % 4)
        local, remote, expected = partials(count, 100 + round_index)
        out = torch.empty(count, dtype=torch.float16, device="cuda:0")
        tag = arena.next_tag(0)
        arena.publish(1, 0, remote, tag=tag)
        arena.reduce_add(0, 0, local, out, tag=tag)
        torch.cuda.synchronize("cuda:1")
        torch.cuda.synchronize("cuda:0")
        assert arena.status(0) == 0
        assert bitwise_equal(out, expected)


def test_consumer_times_out_without_producer(arena):
    arena.reset()
    local = torch.zeros(4096, dtype=torch.float32, device="cuda:0")
    out = torch.empty(4096, dtype=torch.float16, device="cuda:0")
    tag = arena.next_tag(0)
    arena.reduce_add(0, 0, local, out, tag=tag, budget=20_000_000)
    torch.cuda.synchronize("cuda:0")
    assert arena.status(0) == 1
    arena.reset()


def test_rejects_a_single_device(arena):
    local = torch.zeros(4096, dtype=torch.float32, device="cuda:0")
    out = torch.empty(4096, dtype=torch.float16, device="cuda:0")
    with pytest.raises(ValueError):
        arena.reduce_add_dma(0, 0, 2, local, local, out)


def test_rejects_an_unaligned_chunk_count(arena):
    local = torch.zeros(4092, dtype=torch.float32, device="cuda:0")
    out = torch.empty(4092, dtype=torch.float16, device="cuda:0")
    with pytest.raises(ValueError):
        arena.reduce_add_dma(1, 0, 2, local, local, out)


def test_rejects_an_unsupported_chunk_count(arena):
    local = torch.zeros(4096, dtype=torch.float32, device="cuda:0")
    out = torch.empty(4096, dtype=torch.float16, device="cuda:0")
    with pytest.raises(ValueError):
        arena.reduce_add_dma(1, 0, 2, local, local, out, chunks=9)


def test_auto_reduce_matches_reference(backend, manifest_path):
    arena = create_vcomm_arena(
        backend, (0, 1), slots=4, slot_bytes=4 * 1024 * 1024, manifest=manifest_path
    )
    try:
        for kb in (16, 64, 256, 1024):
            n = kb * 1024 // 4
            local, remote, expected = partials(n, 300 + kb)
            out = torch.empty(n, dtype=torch.float16, device="cuda:0")
            arena.reduce_add_auto(1, 0, 2, remote, local, out)
            torch.cuda.synchronize("cuda:1")
            torch.cuda.synchronize("cuda:0")
            assert bitwise_equal(out, expected)
    finally:
        arena.close()


def test_auto_handoff_matches_source(backend, manifest_path):
    arena = create_vcomm_arena(
        backend, (0, 1), slots=4, slot_bytes=4 * 1024 * 1024, manifest=manifest_path
    )
    try:
        for kb in (16, 64, 256, 1024):
            n = kb * 1024 // 4
            generator = torch.Generator().manual_seed(400 + kb)
            payload = torch.randn(n, generator=generator, dtype=torch.float16).to("cuda:1")
            received = torch.empty(n, dtype=torch.float16, device="cuda:0")
            arena.handoff_auto(1, 0, 3, payload, received)
            torch.cuda.synchronize("cuda:1")
            torch.cuda.synchronize("cuda:0")
            assert bitwise_equal(received, payload.cpu().to("cuda:0"))
    finally:
        arena.close()


def test_auto_refuses_without_a_manifest(backend):
    arena = create_vcomm_arena(
        backend, (0, 1), slots=4, slot_bytes=4 * 1024 * 1024
    )
    try:
        local, remote, _ = partials(4096, 500)
        out = torch.empty(4096, dtype=torch.float16, device="cuda:0")
        with pytest.raises(Exception):
            arena.reduce_add_auto(1, 0, 2, remote, local, out)
    finally:
        arena.close()


def test_repo_manifests_fail_closed_on_foreign_hardware(backend):
    current = gather_fingerprint(
        library=backend.library, vcomm_abi=1, ops_architecture=backend.architecture
    )
    manifests = sorted(REPO_MANIFESTS.glob("*.json"))
    assert manifests, "no calibrated manifests are checked in"
    matched = 0
    for path in manifests:
        document = load_manifest(path)
        try:
            validate_fingerprint(document, current)
        except FingerprintMismatch:
            continue
        matched += 1
        arena = create_vcomm_arena(
            backend, (0, 1), slots=4, slot_bytes=4 * 1024 * 1024, manifest=str(path)
        )
        arena.close()
    assert matched <= 1, "more than one checked-in manifest claims this machine"


def test_patches_drive_auto_dispatch(backend, patches_path, tmp_path):
    arena = create_vcomm_arena(
        backend, (0, 1), slots=4, slot_bytes=4 * 1024 * 1024, patches=patches_path
    )
    try:
        for kb in (16, 64, 256, 1024):
            n = kb * 1024 // 4
            local, remote, expected = partials(n, 600 + kb)
            out = torch.empty(n, dtype=torch.float16, device="cuda:0")
            arena.reduce_add_auto(1, 0, 2, remote, local, out)
            torch.cuda.synchronize("cuda:1")
            torch.cuda.synchronize("cuda:0")
            assert bitwise_equal(out, expected)

            generator = torch.Generator().manual_seed(700 + kb)
            payload = torch.randn(n, generator=generator, dtype=torch.float16).to("cuda:1")
            received = torch.empty(n, dtype=torch.float16, device="cuda:0")
            arena.handoff_auto(1, 0, 3, payload, received)
            torch.cuda.synchronize("cuda:1")
            torch.cuda.synchronize("cuda:0")
            assert bitwise_equal(received, payload.cpu().to("cuda:0"))

        plan_path = tmp_path / "plan.json"
        document = arena.write_plan(plan_path)
        assert document["source"] == "patches"
        assert document["dispatch_log"], "the plan recorded no dispatch"
        for record in document["dispatch_log"]:
            assert record["transport"] in ("spin", "dma")
            assert record["evidence"], "a patch-driven dispatch must name its evidence"
            assert record["reason"]
    finally:
        arena.close()


def test_patches_and_manifest_are_mutually_exclusive(backend, manifest_path, patches_path):
    with pytest.raises(ValueError):
        create_vcomm_arena(
            backend,
            (0, 1),
            slots=4,
            slot_bytes=4 * 1024 * 1024,
            manifest=manifest_path,
            patches=patches_path,
        )


def test_patch_evidence_from_another_machine_is_rejected(backend):
    candidates = sorted(REPO_MANIFESTS.glob("*.json"))
    assert len(candidates) >= 2, "expected manifests for more than one machine"
    current = gather_fingerprint(
        library=backend.library, vcomm_abi=1, ops_architecture=backend.architecture
    )
    rejected = 0
    for manifest in candidates:
        document = load_manifest(manifest)
        try:
            validate_fingerprint(document, current)
        except FingerprintMismatch:
            rejected += 1
            patch_file = (
                REPO_MANIFESTS.parent / "kernel-patches-20261205" / manifest.name
            )
            if not patch_file.is_file():
                continue
            with pytest.raises((PatchError, FingerprintMismatch)):
                create_vcomm_arena(
                    backend,
                    (0, 1),
                    slots=4,
                    slot_bytes=4 * 1024 * 1024,
                    patches=str(patch_file),
                )
    assert rejected >= 1, "no foreign manifest was available to test rejection"
