"""Kernel patch model: validation, condition matching, resolution. No GPU."""

import json

import pytest

from venturi.ops.kernel_patch import (
    ALLOWED_WHEN,
    LOGICAL,
    SCHEMA,
    AmbiguousPatch,
    NoPatch,
    PatchError,
    describe,
    generate_from_manifest,
    load_patches,
    matches,
    resolve,
)


def write_patches(tmp_path, patches, *, schema=SCHEMA, evidence="evidence.json"):
    evidence_path = tmp_path / evidence
    evidence_path.write_text(json.dumps({"schema": "venturi-vcomm-transport/1"}))
    document = {"schema": schema, "patches": patches}
    path = tmp_path / "patches.json"
    path.write_text(json.dumps(document))
    return path


def patch(**overrides):
    entry = {
        "logical": "vcomm.reduce_add",
        "impl": "vcomm.spin",
        "when": {"arch": [70]},
        "fingerprint": "exact",
        "evidence": "evidence.json",
        "reason": "measured",
    }
    entry.update(overrides)
    return entry


def test_a_well_formed_file_loads(tmp_path):
    path = write_patches(tmp_path, [patch()])
    patches = load_patches(path)
    assert len(patches) == 1
    assert patches[0].impl == "vcomm.spin"
    assert patches[0].when == {"arch": [70]}


def test_the_logical_names_are_a_small_enumerated_set():
    assert set(LOGICAL) == {"vcomm.reduce_add", "vcomm.handoff"}
    assert set(ALLOWED_WHEN) == {
        "arch",
        "link",
        "same_numa",
        "pcie_width_min",
        "pair",
        "min_bytes",
        "max_bytes",
    }


def test_an_unknown_logical_name_is_rejected(tmp_path):
    path = write_patches(tmp_path, [patch(logical="vcomm.broadcast")])
    with pytest.raises(PatchError):
        load_patches(path)


def test_an_implementation_outside_the_logical_name_is_rejected(tmp_path):
    path = write_patches(tmp_path, [patch(impl="vcomm.nvlink")])
    with pytest.raises(PatchError):
        load_patches(path)


def test_an_unsupported_condition_is_rejected(tmp_path):
    path = write_patches(tmp_path, [patch(when={"arch": [70], "phase": "decode"})])
    with pytest.raises(PatchError) as error:
        load_patches(path)
    assert "phase" in str(error.value)


def test_a_topology_condition_is_accepted(tmp_path):
    path = write_patches(
        tmp_path,
        [
            patch(
                when={
                    "arch": [89],
                    "link": "SYS",
                    "same_numa": False,
                    "pcie_width_min": 8,
                },
                fingerprint="topology",
            )
        ],
    )
    entry = load_patches(path)[0]
    assert entry.fingerprint == "topology"
    assert entry.when["link"] == "SYS"


def test_an_unknown_link_type_is_rejected(tmp_path):
    for link in ("CROSSBRIDGE", "", 3):
        path = write_patches(tmp_path, [patch(when={"link": link})])
        with pytest.raises(PatchError):
            load_patches(path)


def test_a_link_list_is_accepted(tmp_path):
    path = write_patches(tmp_path, [patch(when={"link": ["NODE", "PHB"]})])
    assert load_patches(path)[0].when["link"] == ["NODE", "PHB"]


def test_a_non_boolean_numa_condition_is_rejected(tmp_path):
    path = write_patches(tmp_path, [patch(when={"same_numa": 1})])
    with pytest.raises(PatchError):
        load_patches(path)


def test_a_bad_link_width_is_rejected(tmp_path):
    for width in (0, -8, True, "16"):
        path = write_patches(tmp_path, [patch(when={"pcie_width_min": width})])
        with pytest.raises(PatchError):
            load_patches(path)


def test_a_missing_fingerprint_tier_is_rejected(tmp_path):
    entry = patch()
    del entry["fingerprint"]
    path = write_patches(tmp_path, [entry])
    with pytest.raises(PatchError) as error:
        load_patches(path)
    assert "fingerprint" in str(error.value)


def test_an_unknown_fingerprint_tier_is_rejected(tmp_path):
    path = write_patches(tmp_path, [patch(fingerprint="loose")])
    with pytest.raises(PatchError):
        load_patches(path)


def test_an_ordinal_pair_requires_the_exact_tier(tmp_path):
    path = write_patches(
        tmp_path, [patch(when={"pair": "1->0"}, fingerprint="topology")]
    )
    with pytest.raises(PatchError) as error:
        load_patches(path)
    assert "exact" in str(error.value)


def test_a_malformed_pair_condition_is_rejected(tmp_path):
    for pair in ("0-1", "gpu0->gpu1", "0->1->2"):
        path = write_patches(tmp_path, [patch(when={"pair": pair})])
        with pytest.raises(PatchError):
            load_patches(path)


def test_an_inverted_byte_range_is_rejected(tmp_path):
    path = write_patches(
        tmp_path, [patch(when={"min_bytes": 1024, "max_bytes": 512})]
    )
    with pytest.raises(PatchError):
        load_patches(path)


def test_a_non_integer_architecture_list_is_rejected(tmp_path):
    path = write_patches(tmp_path, [patch(when={"arch": "sm70"})])
    with pytest.raises(PatchError):
        load_patches(path)


def test_missing_evidence_is_rejected(tmp_path):
    path = write_patches(tmp_path, [patch(evidence="absent.json")])
    with pytest.raises(PatchError) as error:
        load_patches(path)
    assert "evidence" in str(error.value)


def test_an_empty_reason_is_rejected(tmp_path):
    path = write_patches(tmp_path, [patch(reason="   ")])
    with pytest.raises(PatchError):
        load_patches(path)


def test_a_missing_field_is_rejected(tmp_path):
    entry = patch()
    del entry["reason"]
    path = write_patches(tmp_path, [entry])
    with pytest.raises(PatchError):
        load_patches(path)


def test_a_foreign_schema_is_rejected(tmp_path):
    path = write_patches(tmp_path, [patch()], schema="something-else")
    with pytest.raises(PatchError):
        load_patches(path)


def test_an_empty_patch_list_is_rejected(tmp_path):
    path = write_patches(tmp_path, [])
    with pytest.raises(PatchError):
        load_patches(path)


def test_an_unreadable_file_is_rejected(tmp_path):
    with pytest.raises(PatchError):
        load_patches(tmp_path / "absent.json")


def test_topology_conditions_are_all_required_to_hold(tmp_path):
    patches = load_patches(
        write_patches(
            tmp_path,
            [
                patch(
                    when={
                        "arch": [89],
                        "link": "SYS",
                        "same_numa": False,
                        "pcie_width_min": 8,
                        "max_bytes": 65536,
                    },
                    fingerprint="topology",
                )
            ],
        )
    )
    entry = patches[0]
    good = {
        "arch": 89,
        "link": "SYS",
        "same_numa": False,
        "pcie_width_min": 8,
        "pair": "0->2",
        "bytes": 4096,
    }
    assert matches(entry, good)
    assert not matches(entry, dict(good, link="NODE"))
    assert not matches(entry, dict(good, same_numa=True))
    assert not matches(entry, dict(good, pcie_width_min=16))
    assert not matches(entry, dict(good, arch=70))
    assert not matches(entry, dict(good, bytes=131072))
    assert not matches(entry, {k: v for k, v in good.items() if k != "link"})


def test_conditions_are_all_required_to_hold(tmp_path):
    patches = load_patches(
        write_patches(
            tmp_path,
            [patch(when={"arch": [70, 89], "pair": "1->0", "max_bytes": 65536})],
        )
    )
    entry = patches[0]
    assert matches(entry, {"arch": 70, "pair": "1->0", "bytes": 4096})
    assert not matches(entry, {"arch": 80, "pair": "1->0", "bytes": 4096})
    assert not matches(entry, {"arch": 70, "pair": "0->1", "bytes": 4096})
    assert not matches(entry, {"arch": 70, "pair": "1->0", "bytes": 131072})
    assert not matches(entry, {"arch": 70, "pair": "1->0", "bytes": None})


def test_the_most_specific_patch_wins(tmp_path):
    patches = load_patches(
        write_patches(
            tmp_path,
            [
                patch(impl="vcomm.spin", when={"arch": [70]}),
                patch(impl="vcomm.dma", when={"arch": [70], "pair": "1->0"}),
            ],
        )
    )
    chosen = resolve("vcomm.reduce_add", {"arch": 70, "pair": "1->0", "bytes": 4096}, patches)
    assert chosen.impl == "vcomm.dma"
    other = resolve("vcomm.reduce_add", {"arch": 70, "pair": "0->1", "bytes": 4096}, patches)
    assert other.impl == "vcomm.spin"


def test_equally_specific_patches_are_ambiguous(tmp_path):
    patches = load_patches(
        write_patches(
            tmp_path,
            [
                patch(impl="vcomm.spin", when={"arch": [70], "pair": "1->0"}),
                patch(impl="vcomm.dma", when={"arch": [70], "pair": "1->0"}),
            ],
        )
    )
    with pytest.raises(AmbiguousPatch):
        resolve("vcomm.reduce_add", {"arch": 70, "pair": "1->0", "bytes": 4096}, patches)


def test_no_matching_patch_fails_closed(tmp_path):
    patches = load_patches(write_patches(tmp_path, [patch(when={"arch": [70]})]))
    with pytest.raises(NoPatch):
        resolve("vcomm.reduce_add", {"arch": 89, "pair": "1->0", "bytes": 4096}, patches)


def test_resolving_an_unknown_logical_name_fails(tmp_path):
    patches = load_patches(write_patches(tmp_path, [patch()]))
    with pytest.raises(PatchError):
        resolve("vcomm.broadcast", {"arch": 70, "pair": "1->0", "bytes": 4096}, patches)


def test_describe_reports_impl_evidence_and_reason(tmp_path):
    patches = load_patches(write_patches(tmp_path, [patch(reason="because measured")]))
    text = describe(patches)
    assert "vcomm.reduce_add -> vcomm.spin" in text
    assert "evidence.json" in text
    assert "because measured" in text


def manifest_for(entries, topology, *, architecture=89, pending=False):
    return {
        "schema": "venturi-vcomm-transport/1",
        "fingerprint": {"ops_architecture": architecture},
        "topology": topology,
        "entries": entries,
    }


def band(upto, transport, **extra):
    entry = {"upto_bytes": upto, "transport": transport, "chunks": None}
    entry.update(extra)
    return entry


def entry(primitive, src, dst, bands):
    return {"primitive": primitive, "src": src, "dst": dst, "bands": bands}


def test_generation_keys_on_topology_when_the_signature_agrees():
    document = generate_from_manifest(
        manifest_for(
            [
                entry("reduce_add", 0, 1, [band(65536, "spin"), band(262144, "spin")]),
                entry("reduce_add", 1, 0, [band(65536, "spin"), band(262144, "spin")]),
            ],
            [
                {"src": 0, "dst": 1, "link": "NODE", "same_numa": True, "pcie_width_min": 16},
                {"src": 1, "dst": 0, "link": "NODE", "same_numa": True, "pcie_width_min": 16},
            ],
        ),
        evidence="m.json",
        reason="measured",
    )
    assert len(document["patches"]) == 2
    for patch_entry in document["patches"]:
        assert patch_entry["fingerprint"] == "topology"
        assert patch_entry["when"]["link"] == "NODE"
        assert patch_entry["when"]["same_numa"] is True
        assert patch_entry["when"]["pcie_width_min"] == 16
        assert "pair" not in patch_entry["when"]
    assert [p["when"]["max_bytes"] for p in document["patches"]] == [65536, 262144]
    assert [p["when"]["min_bytes"] for p in document["patches"]] == [0, 65537]


def test_generation_falls_back_to_ordinals_when_directions_disagree():
    document = generate_from_manifest(
        manifest_for(
            [
                entry("reduce_add", 0, 1, [band(65536, "spin")]),
                entry("reduce_add", 1, 0, [band(65536, "dma")]),
            ],
            [
                {"src": 0, "dst": 1, "link": "NODE", "same_numa": True, "pcie_width_min": 16},
                {"src": 1, "dst": 0, "link": "NODE", "same_numa": True, "pcie_width_min": 16},
            ],
        ),
        evidence="m.json",
        reason="measured",
    )
    assert len(document["patches"]) == 2
    for patch_entry in document["patches"]:
        assert patch_entry["fingerprint"] == "exact"
        assert "pair" in patch_entry["when"]
        assert "does not explain" in patch_entry["reason"]
    assert {p["when"]["pair"] for p in document["patches"]} == {"0->1", "1->0"}


def test_generation_separates_distinct_topology_signatures():
    document = generate_from_manifest(
        manifest_for(
            [
                entry("handoff", 0, 1, [band(65536, "dma")]),
                entry("handoff", 0, 2, [band(65536, "spin")]),
            ],
            [
                {"src": 0, "dst": 1, "link": "NODE", "same_numa": True, "pcie_width_min": 16},
                {"src": 0, "dst": 2, "link": "SYS", "same_numa": False, "pcie_width_min": 8},
            ],
        ),
        evidence="m.json",
        reason="measured",
    )
    by_link = {p["when"]["link"]: p["impl"] for p in document["patches"]}
    assert by_link == {"NODE": "vcomm.dma", "SYS": "vcomm.spin"}
    assert all(p["fingerprint"] == "topology" for p in document["patches"])


def test_generation_refuses_an_undetermined_band():
    with pytest.raises(PatchError):
        generate_from_manifest(
            manifest_for(
                [entry("reduce_add", 0, 1, [band(65536, None, undetermined=True)])],
                [{"src": 0, "dst": 1, "link": "NODE", "same_numa": True, "pcie_width_min": 16}],
            ),
            evidence="m.json",
            reason="measured",
        )


def test_generation_refuses_a_manifest_without_topology():
    with pytest.raises(PatchError) as error:
        generate_from_manifest(
            {
                "schema": "venturi-vcomm-transport/1",
                "fingerprint": {"ops_architecture": 89},
                "entries": [entry("reduce_add", 0, 1, [band(65536, "spin")])],
            },
            evidence="m.json",
            reason="measured",
        )
    assert "topology" in str(error.value)
