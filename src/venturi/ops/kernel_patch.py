"""Explicit kernel patches: logical name -> implementation, under stated conditions.

A patch says "for this logical operation, on this hardware, in this payload
range, use this implementation". It never replaces code and never becomes a
default: resolution is a lookup over an explicit patch list, the most specific
matching patch wins, a tie is ambiguous, and no match is an error rather than a
fallback. Every patch must name the evidence that qualified it, and a caller may
validate that evidence against the machine before the patch is used.

The logical names are a small enumerated set on purpose. A free-form name is a
patch that can apply somewhere nobody reviewed.
"""

import json
from dataclasses import dataclass
from pathlib import Path

SCHEMA = "venturi-kernel-patch/1"

# Logical name -> the implementations that exist for it. Adding a name here is a
# deliberate act: it declares that these implementations are interchangeable for
# that operation, which is exactly what a patch asserts.
LOGICAL = {
    "vcomm.reduce_add": ("vcomm.spin", "vcomm.dma"),
    "vcomm.handoff": ("vcomm.spin", "vcomm.dma"),
}

ALLOWED_WHEN = ("arch", "pair", "min_bytes", "max_bytes")


class PatchError(RuntimeError):
    """The patch list cannot be used as given."""


class NoPatch(PatchError):
    """No patch covers this request; the caller must not fall back silently."""


class AmbiguousPatch(PatchError):
    """Two patches match equally well, so neither can be chosen."""


@dataclass(frozen=True)
class Patch:
    logical: str
    impl: str
    when: dict
    evidence: str
    reason: str

    def specificity(self):
        return len(self.when)


def _validate_when(logical, when):
    if not isinstance(when, dict):
        raise PatchError(f"{logical}: 'when' must be an object")
    unknown = sorted(set(when) - set(ALLOWED_WHEN))
    if unknown:
        raise PatchError(f"{logical}: unsupported condition(s) {unknown}")
    if "arch" in when:
        arch = when["arch"]
        if not isinstance(arch, list) or not arch or not all(
            isinstance(a, int) for a in arch
        ):
            raise PatchError(f"{logical}: 'arch' must be a non-empty list of integers")
    if "pair" in when:
        pair = when["pair"]
        if not isinstance(pair, str) or pair.count("->") != 1:
            raise PatchError(f"{logical}: 'pair' must look like 'src->dst'")
        src, dst = pair.split("->")
        if not (src.strip().isdigit() and dst.strip().isdigit()):
            raise PatchError(f"{logical}: 'pair' must use device ordinals")
    for key in ("min_bytes", "max_bytes"):
        if key in when and (not isinstance(when[key], int) or when[key] < 0):
            raise PatchError(f"{logical}: {key!r} must be a non-negative integer")
    if (
        "min_bytes" in when
        and "max_bytes" in when
        and when["min_bytes"] > when["max_bytes"]
    ):
        raise PatchError(f"{logical}: min_bytes exceeds max_bytes")


def load_patches(path):
    """Read a patch file, validate every field, and require the evidence to exist."""
    path = Path(path)
    try:
        document = json.loads(path.read_text())
    except (OSError, ValueError) as e:
        raise PatchError(f"cannot read patch file {path}: {e}") from e
    if document.get("schema") != SCHEMA:
        raise PatchError(
            f"unsupported patch schema {document.get('schema')!r}; expected {SCHEMA!r}"
        )
    entries = document.get("patches")
    if not isinstance(entries, list) or not entries:
        raise PatchError("patch file has no patches")
    patches = []
    for entry in entries:
        for field in ("logical", "impl", "when", "evidence", "reason"):
            if field not in entry:
                raise PatchError(f"patch is missing {field!r}")
        logical = entry["logical"]
        if logical not in LOGICAL:
            raise PatchError(f"unknown logical operation {logical!r}")
        if entry["impl"] not in LOGICAL[logical]:
            raise PatchError(
                f"{logical}: implementation {entry['impl']!r} is not one of "
                f"{LOGICAL[logical]}"
            )
        _validate_when(logical, entry["when"])
        if not isinstance(entry["reason"], str) or not entry["reason"].strip():
            raise PatchError(f"{logical}: a patch needs a reason")
        evidence = Path(entry["evidence"])
        if not evidence.is_absolute():
            evidence = path.parent / evidence
        if not evidence.is_file():
            raise PatchError(f"{logical}: evidence {entry['evidence']!r} does not exist")
        patches.append(
            Patch(
                logical=logical,
                impl=entry["impl"],
                when=dict(entry["when"]),
                evidence=str(evidence),
                reason=entry["reason"],
            )
        )
    return patches


def matches(patch, context):
    """Whether every stated condition of a patch holds for this context."""
    when = patch.when
    if "arch" in when and context.get("arch") not in when["arch"]:
        return False
    if "pair" in when and context.get("pair") != when["pair"]:
        return False
    nbytes = context.get("bytes")
    if "min_bytes" in when and (nbytes is None or nbytes < when["min_bytes"]):
        return False
    if "max_bytes" in when and (nbytes is None or nbytes > when["max_bytes"]):
        return False
    return True


def resolve(logical, context, patches):
    """Return the patch that governs this request, or fail closed."""
    if logical not in LOGICAL:
        raise PatchError(f"unknown logical operation {logical!r}")
    candidates = [p for p in patches if p.logical == logical and matches(p, context)]
    if not candidates:
        raise NoPatch(
            f"no patch covers {logical} for {context}; refusing to fall back"
        )
    best = max(p.specificity() for p in candidates)
    winners = [p for p in candidates if p.specificity() == best]
    if len(winners) > 1:
        raise AmbiguousPatch(
            f"{logical} for {context} is covered by {len(winners)} equally specific "
            "patches: " + ", ".join(sorted(w.impl for w in winners))
        )
    return winners[0]


def describe(patches):
    """Human-readable provenance for a patch list."""
    lines = []
    for patch in patches:
        conditions = ", ".join(f"{k}={v}" for k, v in sorted(patch.when.items()))
        lines.append(
            f"{patch.logical} -> {patch.impl}  when[{conditions}]  "
            f"evidence={Path(patch.evidence).name}  reason={patch.reason}"
        )
    return "\n".join(lines)
