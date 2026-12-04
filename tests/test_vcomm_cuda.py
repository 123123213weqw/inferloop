"""Opt-in vcomm tests. Never compile or select a GPU implicitly."""

import os

import pytest
import torch

from venturi.ops import create_backend, create_vcomm_arena


pytestmark = pytest.mark.cuda


@pytest.fixture(scope="module")
def arena():
    library = os.environ.get("VENTURI_OPS_LIBRARY")
    if not library:
        pytest.skip("set VENTURI_OPS_LIBRARY to an explicitly built native library")
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        pytest.skip("vcomm needs two visible CUDA devices")
    backend = create_backend("cuda", library=library)
    arena = create_vcomm_arena(
        backend, (0, 1), slots=4, slot_bytes=4 * 1024 * 1024
    )
    yield arena
    arena.close()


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
