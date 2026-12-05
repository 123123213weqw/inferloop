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
    assert set(ALLOWED_WHEN) == {"arch", "pair", "min_bytes", "max_bytes"}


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
