"""Emit an explicit kernel patch file from a calibrated vcomm transport manifest.

One patch per primitive, ordered device pair and payload band, so each patch
states exactly where it applies. A band that is still undetermined in the
manifest is never turned into a patch: that would be a guess wearing a patch's
clothes. The manifest stays the evidence; the patch file is the thing a run
loads.
"""

import argparse
import json
import os
from pathlib import Path

from venturi.ops.kernel_patch import generate_from_manifest
from venturi.ops.vcomm_transport import load_manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--output", required=True)
    p.add_argument(
        "--reason",
        default="calibrated transport: see the evidence manifest for measurements",
    )
    a = p.parse_args()

    manifest = load_manifest(a.manifest)
    # The loader resolves evidence relative to the patch file, so a manifest that
    # sits beside it is referenced by name.
    evidence = os.path.relpath(
        Path(a.manifest).resolve(), Path(a.output).resolve().parent
    )
    document = generate_from_manifest(manifest, evidence=evidence, reason=a.reason)
    patches = document["patches"]
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    Path(a.output).write_text(json.dumps(document, indent=2) + "\n")
    tiers = {tier: sum(1 for p in patches if p["fingerprint"] == tier) for tier in ("topology", "exact")}
    print(f"wrote {a.output} with {len(patches)} patches {tiers}")
    for patch in patches:
        conditions = ", ".join(f"{k}={v}" for k, v in patch["when"].items())
        print(
            f"  {patch['logical']:18s} -> {patch['impl']:11s} "
            f"[{patch['fingerprint']}] {conditions}"
        )


if __name__ == "__main__":
    main()
