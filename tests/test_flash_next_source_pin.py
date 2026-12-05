"""Each official FP8 repository is citable only at its own pinned revision."""

import hashlib
import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from benchmark_flash_next_full import PINNED_OFFICIAL_FP8, checked_payloads

NEW_REPOSITORY, NEW_REVISION = "Qwen/Qwen4-35B-A3B-FP8", "4d35041fcd017a5608bd83bb65388757919d029c"
OLD_REPOSITORY, OLD_REVISION = "Qwen/Qwen3.8-Flash-Next-FP8", "236dfdf285828023ca3bcd3f37366c58a3469b13"


def checkpoint(tmp_path, repo, revision, *, payload=b"official-payload", complete=True):
    """A directory whose proof and manifest agree, as the verified downloader writes them."""
    entry = dict(filename="model.safetensors", bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())
    raw = json.dumps(dict(repo=repo, hf_revision=revision, files=[entry])).encode()
    (tmp_path / ".venturi-download-manifest.json").write_bytes(raw)
    (tmp_path / ".venturi-complete.json").write_text(
        json.dumps(dict(complete=complete, manifest_sha256=hashlib.sha256(raw).hexdigest(), files=[entry]))
    )
    (tmp_path / "model.safetensors").write_bytes(payload)
    return tmp_path


@pytest.mark.parametrize(
    "repo,revision,admitted",
    [
        *[(repo, revision, True) for repo, revision in PINNED_OFFICIAL_FP8.items()],
        (NEW_REPOSITORY, OLD_REVISION, False),
        (OLD_REPOSITORY, NEW_REVISION, False),
        (NEW_REPOSITORY, "main", False),
        ("Qwen/Some-Other-FP8", NEW_REVISION, False),
    ],
)
def test_pin_is_per_repository_and_revision(tmp_path, repo, revision, admitted):
    directory = checkpoint(tmp_path, repo, revision)
    if admitted:
        proof, manifest = checked_payloads(directory)
        assert proof["complete"] and manifest["repo"] == repo and manifest["hf_revision"] == revision
    else:
        with pytest.raises(ValueError, match="pinned ORIGINAL official FP8"):
            checked_payloads(directory)


def test_admitted_source_still_requires_its_recorded_payloads(tmp_path):
    directory = checkpoint(tmp_path, NEW_REPOSITORY, NEW_REVISION)
    (directory / "model.safetensors").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="Authenticated payload changed or missing"):
        checked_payloads(directory)


def test_admitted_source_requires_a_complete_proof(tmp_path):
    with pytest.raises(ValueError, match="Complete authenticated checkpoint proof required"):
        checked_payloads(checkpoint(tmp_path, NEW_REPOSITORY, NEW_REVISION, complete=False))
