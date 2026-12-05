"""Measured vcomm transport manifests: offline calibration, explicit runtime use.

A manifest records, per primitive, ordered device pair and payload size band,
which transport was measured fastest on one specific machine. The runtime never
benchmarks: it looks the answer up and fails closed when the manifest does not
cover the request, when a band stayed undetermined, or when the hardware
fingerprint no longer matches.

Calibration is a tool (`tools/qualify_vcomm_transport.py`); this module only
models the artefact, decides between measurements, and refuses to guess.
"""

import hashlib
import json
import subprocess
from pathlib import Path

SCHEMA = "venturi-vcomm-transport/1"
DEFAULT_MARGIN = 0.10
PRIMITIVES = ("reduce_add", "handoff")
TRANSPORTS = ("spin", "dma")
_FINGERPRINT_DEVICE_FIELDS = (
    "name",
    "uuid",
    "pci_bus_id",
    "driver_version",
    "pcie_link_gen_max",
    "pcie_link_width_max",
)


class ManifestError(RuntimeError):
    """The manifest cannot be used as given."""


class FingerprintMismatch(ManifestError):
    """The manifest was calibrated on different hardware or a different build."""


class Undetermined(ManifestError):
    """A band was measured but no transport won by the required margin."""


class OutOfRange(ManifestError):
    """The payload is larger than any calibrated band."""


def decide(spin_us, dma_us_by_chunks, *, margin=DEFAULT_MARGIN):
    """Pick a transport from one band's measurements, or refuse.

    `spin_us` is the mapped-host spin path latency; `dma_us_by_chunks` maps a
    chunk count to the DMA path latency. A transport only wins when it is at
    least `margin` faster than the other; otherwise the band is undetermined and
    the caller must resolve it explicitly.
    """
    if margin < 0 or margin >= 1:
        raise ValueError("margin must be in [0, 1)")
    dma = {int(k): float(v) for k, v in (dma_us_by_chunks or {}).items()}
    if spin_us is None and not dma:
        raise ValueError("a band needs at least one measurement")
    best_chunks = min(dma, key=lambda k: dma[k]) if dma else None
    best_dma = dma[best_chunks] if best_chunks is not None else None
    result = {
        "spin_us": None if spin_us is None else round(float(spin_us), 3),
        "dma_us": None if best_dma is None else round(best_dma, 3),
        "dma_chunks": best_chunks,
        "margin": margin,
        "transport": None,
        "chunks": None,
        "undetermined": False,
        "resolved": "measured",
    }
    if best_dma is None:
        result["transport"] = "spin"
        return result
    if spin_us is None:
        result["transport"] = "dma"
        result["chunks"] = best_chunks
        return result
    spin_us = float(spin_us)
    if best_dma <= spin_us * (1.0 - margin):
        result["transport"] = "dma"
        result["chunks"] = best_chunks
    elif spin_us <= best_dma * (1.0 - margin):
        result["transport"] = "spin"
    else:
        result["undetermined"] = True
    return result


def resolve_band(band, transport, chunks=None, resolved="explicit"):
    """Record an explicit operator decision for an undetermined band."""
    if transport not in TRANSPORTS:
        raise ValueError(f"transport must be one of {TRANSPORTS}")
    if transport == "dma" and (chunks is None or not 1 <= int(chunks) <= 8):
        raise ValueError("an explicit dma band needs a chunk count in 1..8")
    if transport == "spin" and chunks is not None:
        raise ValueError("the spin transport takes no chunk count")
    band = dict(band)
    band["transport"] = transport
    band["chunks"] = None if transport == "spin" else int(chunks)
    band["undetermined"] = False
    band["resolved"] = resolved
    return band


def band_key(primitive, src, dst):
    return f"{primitive}:{int(src)}->{int(dst)}"


def band_for(manifest, primitive, src, dst, nbytes):
    """Return the band that covers this request, without deciding a transport."""
    if primitive not in PRIMITIVES:
        raise ValueError(f"primitive must be one of {PRIMITIVES}")
    entries = [
        entry
        for entry in manifest.get("entries", [])
        if entry.get("primitive") == primitive
        and entry.get("src") == int(src)
        and entry.get("dst") == int(dst)
    ]
    if not entries:
        raise ManifestError(
            f"manifest has no {primitive} entry for device pair {src}->{dst}"
        )
    bands = sorted(entries[0]["bands"], key=lambda b: b["upto_bytes"])
    for band in bands:
        if nbytes <= band["upto_bytes"]:
            return band
    raise OutOfRange(
        f"{primitive} {src}->{dst} at {nbytes} bytes exceeds the largest calibrated "
        f"band ({bands[-1]['upto_bytes']} bytes)"
    )


def lookup(manifest, primitive, src, dst, nbytes):
    """Return (transport, chunks) for one request, or fail closed."""
    band = band_for(manifest, primitive, src, dst, nbytes)
    if band.get("undetermined") or band.get("transport") is None:
        raise Undetermined(
            f"{primitive} {src}->{dst} at {nbytes} bytes is undetermined; "
            "resolve the band explicitly in the manifest"
        )
    return band["transport"], band.get("chunks")


def _nvidia_smi(query):
    out = subprocess.run(
        ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return [line.strip() for line in out.splitlines() if line.strip()]


def gather_fingerprint(*, library=None, vcomm_abi=None, ops_architecture=None):
    """Collect the hardware and build identity a manifest is valid for."""
    fields = (
        "index",
        "name",
        "uuid",
        "pci.bus_id",
        "driver_version",
        "pcie.link.gen.max",
        "pcie.link.width.max",
    )
    rows = _nvidia_smi(",".join(fields))
    devices = []
    for row in rows:
        parts = [p.strip() for p in row.split(",")]
        devices.append(
            {
                "index": int(parts[0]),
                "name": parts[1],
                "uuid": parts[2],
                "pci_bus_id": parts[3],
                "driver_version": parts[4],
                "pcie_link_gen_max": int(parts[5]),
                "pcie_link_width_max": int(parts[6]),
            }
        )
    topology = subprocess.run(
        ["nvidia-smi", "topo", "-m"], check=True, capture_output=True, text=True
    ).stdout
    fingerprint = {
        "devices": devices,
        "topology_sha256": hashlib.sha256(topology.encode()).hexdigest(),
    }
    if library is not None:
        fingerprint["library_sha256"] = hashlib.sha256(
            Path(library).read_bytes()
        ).hexdigest()
    if vcomm_abi is not None:
        fingerprint["vcomm_abi"] = int(vcomm_abi)
    if ops_architecture is not None:
        fingerprint["ops_architecture"] = int(ops_architecture)
    return fingerprint


def validate_fingerprint(manifest, current):
    """Compare a manifest's fingerprint with the machine it is being used on."""
    recorded = manifest.get("fingerprint")
    if not isinstance(recorded, dict):
        raise ManifestError("manifest has no fingerprint")
    if recorded.get("devices") != current.get("devices"):
        recorded_devices = recorded.get("devices") or []
        current_devices = current.get("devices") or []
        detail = []
        for index in range(max(len(recorded_devices), len(current_devices))):
            a = recorded_devices[index] if index < len(recorded_devices) else {}
            b = current_devices[index] if index < len(current_devices) else {}
            for field in _FINGERPRINT_DEVICE_FIELDS:
                if a.get(field) != b.get(field):
                    detail.append(f"device {index} {field}: {a.get(field)} != {b.get(field)}")
        raise FingerprintMismatch(
            "manifest device fingerprint does not match this machine: "
            + ("; ".join(detail) if detail else "device count differs")
        )
    for field in ("topology_sha256", "library_sha256", "vcomm_abi", "ops_architecture"):
        if recorded.get(field) != current.get(field):
            raise FingerprintMismatch(
                f"manifest {field} does not match this machine: "
                f"{recorded.get(field)} != {current.get(field)}"
            )


def load_manifest(path):
    """Read and structurally validate a manifest."""
    manifest = json.loads(Path(path).read_text())
    if manifest.get("schema") != SCHEMA:
        raise ManifestError(
            f"unsupported manifest schema {manifest.get('schema')!r}; expected {SCHEMA!r}"
        )
    if not isinstance(manifest.get("entries"), list):
        raise ManifestError("manifest has no entries list")
    for entry in manifest["entries"]:
        for field in ("primitive", "src", "dst", "bands"):
            if field not in entry:
                raise ManifestError(f"manifest entry is missing {field!r}")
        if entry["primitive"] not in PRIMITIVES:
            raise ManifestError(f"unknown primitive {entry['primitive']!r}")
        for band in entry["bands"]:
            if "upto_bytes" not in band:
                raise ManifestError("manifest band is missing 'upto_bytes'")
            if band.get("transport") not in TRANSPORTS and not band.get("undetermined"):
                raise ManifestError("manifest band needs a transport or undetermined")
    return manifest


def undetermined_bands(manifest):
    """Every band that still needs an explicit decision."""
    out = []
    for entry in manifest.get("entries", []):
        for band in entry["bands"]:
            if band.get("undetermined"):
                out.append(
                    {
                        "primitive": entry["primitive"],
                        "src": entry["src"],
                        "dst": entry["dst"],
                        "upto_bytes": band["upto_bytes"],
                        "spin_us": band.get("spin_us"),
                        "dma_us": band.get("dma_us"),
                        "dma_chunks": band.get("dma_chunks"),
                    }
                )
    return out
