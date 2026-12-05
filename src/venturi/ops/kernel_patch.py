"""Explicit kernel patches: logical name -> implementation, under stated conditions.

A patch says "for this logical operation, on this hardware, in this payload
range, use this implementation". It never replaces code and never becomes a
default: resolution is a lookup over an explicit patch list, the most specific
matching patch wins, a tie is ambiguous, and no match is an error rather than a
fallback. Every patch must name the evidence that qualified it, the fingerprint
tier that evidence must still satisfy, and a reason.

The logical names are a small enumerated set on purpose. A free-form name is a
patch that can apply somewhere nobody reviewed.

Conditions are either topological (link type, NUMA equality, narrowest link
width) or ordinal (a device pair). Topology is preferred because it survives a
card moving to another slot; an ordinal condition is only used where topology
cannot express a measured difference, and it forces the exact fingerprint tier.
"""

import json
import re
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

ALLOWED_WHEN = (
    "arch",
    "link",
    "same_numa",
    "pcie_width_min",
    "pair",
    "min_bytes",
    "max_bytes",
)
FINGERPRINT_TIERS = ("exact", "topology")
_LINK_PATTERN = re.compile(r"^(PIX|PXB|PHB|NODE|SYS|NV\d+)$")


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
    fingerprint: str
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
    if "link" in when:
        link = when["link"]
        values = link if isinstance(link, list) else [link]
        if not values or not all(
            isinstance(v, str) and _LINK_PATTERN.match(v) for v in values
        ):
            raise PatchError(f"{logical}: 'link' must name PCIe/NVLink topology types")
    if "same_numa" in when and not isinstance(when["same_numa"], bool):
        raise PatchError(f"{logical}: 'same_numa' must be a boolean")
    if "pcie_width_min" in when and (
        not isinstance(when["pcie_width_min"], int)
        or isinstance(when["pcie_width_min"], bool)
        or when["pcie_width_min"] < 1
    ):
        raise PatchError(f"{logical}: 'pcie_width_min' must be a positive integer")
    if "pair" in when:
        pair = when["pair"]
        if not isinstance(pair, str) or pair.count("->") != 1:
            raise PatchError(f"{logical}: 'pair' must look like 'src->dst'")
        src, dst = pair.split("->")
        if not (src.strip().isdigit() and dst.strip().isdigit()):
            raise PatchError(f"{logical}: 'pair' must use device ordinals")
    for key in ("min_bytes", "max_bytes"):
        if key in when and (
            not isinstance(when[key], int)
            or isinstance(when[key], bool)
            or when[key] < 0
        ):
            raise PatchError(f"{logical}: {key!r} must be a non-negative integer")
    if (
        "min_bytes" in when
        and "max_bytes" in when
        and when["min_bytes"] > when["max_bytes"]
    ):
        raise PatchError(f"{logical}: min_bytes exceeds max_bytes")


def _validate_tier(logical, when, tier):
    if tier not in FINGERPRINT_TIERS:
        raise PatchError(f"{logical}: 'fingerprint' must be one of {FINGERPRINT_TIERS}")
    if "pair" in when and tier != "exact":
        raise PatchError(
            f"{logical}: an ordinal pair condition needs the exact fingerprint tier"
        )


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
        for field in ("logical", "impl", "when", "fingerprint", "evidence", "reason"):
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
        _validate_tier(logical, entry["when"], entry["fingerprint"])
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
                fingerprint=entry["fingerprint"],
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
    if "link" in when:
        link = when["link"]
        accepted = link if isinstance(link, list) else [link]
        if context.get("link") not in accepted:
            return False
    if "same_numa" in when and context.get("same_numa") != when["same_numa"]:
        return False
    if "pcie_width_min" in when and context.get("pcie_width_min") != when["pcie_width_min"]:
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
            f"tier={patch.fingerprint}  evidence={Path(patch.evidence).name}  "
            f"reason={patch.reason}"
        )
    return "\n".join(lines)


def generate_from_manifest(manifest, *, evidence, reason):
    """Derive a patch document from a calibrated manifest.

    A band is keyed on topology when every measured pair that shares its topology
    signature agrees on the transport. When they disagree, topology cannot
    express the difference, so those pairs are keyed on their ordinals and
    require the exact fingerprint tier.
    """
    from .vcomm_transport import undetermined_bands

    pending = undetermined_bands(manifest)
    if pending:
        raise PatchError(
            f"{len(pending)} band(s) are undetermined; resolve them before "
            "generating patches"
        )
    descriptors = manifest.get("topology")
    if not isinstance(descriptors, list) or not descriptors:
        raise PatchError("manifest has no topology descriptors; recalibrate")
    architecture = manifest["fingerprint"]["ops_architecture"]

    bands_by_pair = {}
    for entry in manifest["entries"]:
        bands_by_pair[(entry["primitive"], entry["src"], entry["dst"])] = sorted(
            entry["bands"], key=lambda b: b["upto_bytes"]
        )
    primitives = sorted({key[0] for key in bands_by_pair})

    signatures = {}
    for descriptor in descriptors:
        signature = (
            descriptor["link"],
            descriptor["same_numa"],
            descriptor["pcie_width_min"],
        )
        signatures.setdefault(signature, []).append(
            (descriptor["src"], descriptor["dst"])
        )

    patches = []
    for signature in sorted(signatures):
        pairs = sorted(signatures[signature])
        for primitive in primitives:
            lists = [
                bands_by_pair[(primitive, src, dst)]
                for src, dst in pairs
                if (primitive, src, dst) in bands_by_pair
            ]
            if not lists:
                continue
            if any(len(b) != len(lists[0]) for b in lists):
                raise PatchError(
                    f"{primitive}: pairs in one topology signature disagree on band layout"
                )
            for index, bands in enumerate(zip(*lists)):
                upto = bands[0]["upto_bytes"]
                lower = 0 if index == 0 else lists[0][index - 1]["upto_bytes"] + 1
                transports = {
                    pair: band["transport"] for pair, band in zip(pairs, bands)
                }
                if len(set(transports.values())) == 1:
                    patches.append(
                        {
                            "logical": f"vcomm.{primitive}",
                            "impl": f"vcomm.{bands[0]['transport']}",
                            "when": {
                                "arch": [architecture],
                                "link": signature[0],
                                "same_numa": signature[1],
                                "pcie_width_min": signature[2],
                                "min_bytes": lower,
                                "max_bytes": upto,
                            },
                            "fingerprint": "topology",
                            "evidence": evidence,
                            "reason": reason,
                        }
                    )
                    continue
                detail = (
                    f"topology {signature[0]}/{signature[2]}x does not explain the "
                    "measured difference between directions or pairs"
                )
                for (src, dst), band in zip(pairs, bands):
                    patches.append(
                        {
                            "logical": f"vcomm.{primitive}",
                            "impl": f"vcomm.{band['transport']}",
                            "when": {
                                "arch": [architecture],
                                "pair": f"{src}->{dst}",
                                "min_bytes": lower,
                                "max_bytes": upto,
                            },
                            "fingerprint": "exact",
                            "evidence": evidence,
                            "reason": f"{reason}; {detail}",
                        }
                    )
    return {"schema": SCHEMA, "patches": patches}
