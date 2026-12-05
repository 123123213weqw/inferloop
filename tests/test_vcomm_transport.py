"""Manifest modelling, decision and lookup rules. No GPU, no native library."""

import json

import pytest

from venturi.ops.vcomm_transport import (
    DEFAULT_MARGIN,
    SCHEMA,
    FingerprintMismatch,
    ManifestError,
    OutOfRange,
    Undetermined,
    decide,
    load_manifest,
    lookup,
    resolve_band,
    undetermined_bands,
    validate_fingerprint,
)


def band(upto, transport, chunks=None, **extra):
    entry = {"upto_bytes": upto, "transport": transport, "chunks": chunks}
    entry.update(extra)
    return entry


def manifest(entries, fingerprint=None):
    return {
        "schema": SCHEMA,
        "entries": entries,
        "fingerprint": fingerprint if fingerprint is not None else {},
    }


def entry(primitive="reduce_add", src=1, dst=0, bands=None):
    return {"primitive": primitive, "src": src, "dst": dst, "bands": bands or []}


def test_decide_picks_spin_when_it_wins_by_the_margin():
    result = decide(20.0, {1: 40.0, 2: 35.0})
    assert result["transport"] == "spin"
    assert result["chunks"] is None
    assert result["undetermined"] is False
    assert result["dma_chunks"] == 2


def test_decide_picks_dma_and_its_best_chunk_count():
    result = decide(80.0, {1: 60.0, 2: 30.0})
    assert result["transport"] == "dma"
    assert result["chunks"] == 2
    assert result["dma_us"] == 30.0


def test_decide_refuses_when_the_margin_is_not_met():
    result = decide(30.0, {1: 29.0})
    assert result["undetermined"] is True
    assert result["transport"] is None


def test_decide_accepts_a_single_measured_path():
    assert decide(15.0, {})["transport"] == "spin"
    assert decide(None, {2: 12.0})["transport"] == "dma"
    assert decide(None, {2: 12.0})["chunks"] == 2


def test_decide_rejects_an_unusable_margin():
    with pytest.raises(ValueError):
        decide(10.0, {1: 20.0}, margin=1.0)
    with pytest.raises(ValueError):
        decide(None, {})


def test_decide_uses_the_documented_default_margin():
    assert decide(100.0, {1: 91.0})["undetermined"] is True
    assert decide(100.0, {1: 89.0})["transport"] == "dma"
    assert DEFAULT_MARGIN == 0.10


def test_resolve_band_records_an_explicit_decision():
    resolved = resolve_band(decide(30.0, {1: 29.0}), "dma", 2)
    assert resolved["transport"] == "dma"
    assert resolved["chunks"] == 2
    assert resolved["undetermined"] is False
    assert resolved["resolved"] == "explicit"


def test_resolve_band_requires_a_chunk_count_for_dma():
    with pytest.raises(ValueError):
        resolve_band(decide(30.0, {1: 29.0}), "dma")
    with pytest.raises(ValueError):
        resolve_band(decide(30.0, {1: 29.0}), "spin", 2)


def test_resolve_band_rejects_an_unknown_transport():
    with pytest.raises(ValueError):
        resolve_band(decide(30.0, {1: 29.0}), "nvlink")


def test_lookup_uses_the_smallest_sufficient_band():
    document = manifest(
        [
            entry(
                bands=[
                    band(16 * 1024, "spin"),
                    band(256 * 1024, "spin"),
                    band(1024 * 1024, "dma", 2),
                ]
            )
        ]
    )
    assert lookup(document, "reduce_add", 1, 0, 4096) == ("spin", None)
    assert lookup(document, "reduce_add", 1, 0, 16 * 1024) == ("spin", None)
    assert lookup(document, "reduce_add", 1, 0, 256 * 1024) == ("spin", None)
    assert lookup(document, "reduce_add", 1, 0, 300 * 1024) == ("dma", 2)
    assert lookup(document, "reduce_add", 1, 0, 1024 * 1024) == ("dma", 2)


def test_lookup_refuses_a_payload_beyond_the_largest_band():
    document = manifest([entry(bands=[band(64 * 1024, "spin")])])
    with pytest.raises(OutOfRange):
        lookup(document, "reduce_add", 1, 0, 128 * 1024)


def test_lookup_refuses_an_undetermined_band():
    document = manifest([entry(bands=[band(64 * 1024, None, undetermined=True)])])
    with pytest.raises(Undetermined):
        lookup(document, "reduce_add", 1, 0, 4096)


def test_lookup_refuses_an_uncovered_pair_or_primitive():
    document = manifest([entry(bands=[band(64 * 1024, "spin")])])
    with pytest.raises(ManifestError):
        lookup(document, "reduce_add", 0, 1, 4096)
    with pytest.raises(ManifestError):
        lookup(document, "handoff", 1, 0, 4096)
    with pytest.raises(ValueError):
        lookup(document, "broadcast", 1, 0, 4096)


def test_load_manifest_rejects_a_foreign_schema(tmp_path):
    path = tmp_path / "m.json"
    path.write_text(json.dumps({"schema": "something-else", "entries": []}))
    with pytest.raises(ManifestError):
        load_manifest(path)


def test_load_manifest_rejects_an_incomplete_band(tmp_path):
    path = tmp_path / "m.json"
    path.write_text(
        json.dumps(
            {
                "schema": SCHEMA,
                "entries": [entry(bands=[{"transport": "spin"}])],
            }
        )
    )
    with pytest.raises(ManifestError):
        load_manifest(path)


def test_load_manifest_rejects_an_unknown_primitive(tmp_path):
    path = tmp_path / "m.json"
    path.write_text(
        json.dumps({"schema": SCHEMA, "entries": [entry(primitive="broadcast")]})
    )
    with pytest.raises(ManifestError):
        load_manifest(path)


def test_load_manifest_accepts_a_well_formed_document(tmp_path):
    path = tmp_path / "m.json"
    path.write_text(json.dumps(manifest([entry(bands=[band(4096, "spin")])])))
    assert load_manifest(path)["schema"] == SCHEMA


def fingerprint(**overrides):
    device = {
        "index": 0,
        "name": "NVIDIA GeForce RTX 4090 D",
        "uuid": "GPU-aaaa",
        "pci_bus_id": "00000000:17:00.0",
        "driver_version": "580.196.07",
        "pcie_link_gen_max": 4,
        "pcie_link_width_max": 16,
    }
    device.update(overrides)
    return {
        "devices": [device],
        "topology_sha256": "topo",
        "library_sha256": "lib",
        "vcomm_abi": 1,
        "ops_architecture": 89,
    }


def test_validate_fingerprint_accepts_an_identical_machine():
    validate_fingerprint({"fingerprint": fingerprint()}, fingerprint())


def test_validate_fingerprint_names_the_changed_device_field():
    with pytest.raises(FingerprintMismatch) as error:
        validate_fingerprint(
            {"fingerprint": fingerprint()},
            fingerprint(driver_version="580.178.04"),
        )
    assert "driver_version" in str(error.value)


def test_validate_fingerprint_rejects_a_moved_card():
    with pytest.raises(FingerprintMismatch) as error:
        validate_fingerprint(
            {"fingerprint": fingerprint()}, fingerprint(pci_bus_id="00000000:CA:00.0")
        )
    assert "pci_bus_id" in str(error.value)


def test_validate_fingerprint_rejects_a_different_topology_or_build():
    with pytest.raises(FingerprintMismatch):
        validate_fingerprint({"fingerprint": fingerprint()}, fingerprint(topology_sha256="other"))
    with pytest.raises(FingerprintMismatch):
        validate_fingerprint({"fingerprint": fingerprint()}, fingerprint(library_sha256="other"))
    with pytest.raises(FingerprintMismatch):
        validate_fingerprint({"fingerprint": fingerprint()}, fingerprint(ops_architecture=70))


def test_validate_fingerprint_rejects_a_manifest_without_one():
    with pytest.raises(ManifestError):
        validate_fingerprint({}, fingerprint())


def test_undetermined_bands_lists_every_open_decision():
    document = manifest(
        [
            entry(bands=[band(4096, None, undetermined=True), band(8192, "spin")]),
            entry(primitive="handoff", bands=[band(4096, "dma", 2)]),
        ]
    )
    pending = undetermined_bands(document)
    assert len(pending) == 1
    assert pending[0]["primitive"] == "reduce_add"
    assert pending[0]["upto_bytes"] == 4096
