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

from venturi.ops.vcomm_transport import SCHEMA, load_manifest, undetermined_bands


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
    pending = undetermined_bands(manifest)
    if pending:
        raise SystemExit(
            f"{len(pending)} band(s) are undetermined in {a.manifest}; resolve them "
            "before emitting patches"
        )
    architecture = manifest["fingerprint"]["ops_architecture"]
    # The loader resolves evidence relative to the patch file, so a manifest that
    # sits beside it is referenced by name.
    evidence = os.path.relpath(
        Path(a.manifest).resolve(), Path(a.output).resolve().parent
    )

    patches = []
    for entry in manifest["entries"]:
        previous = 0
        for band in sorted(entry["bands"], key=lambda b: b["upto_bytes"]):
            patches.append(
                {
                    "logical": f"vcomm.{entry['primitive']}",
                    "impl": f"vcomm.{band['transport']}",
                    "when": {
                        "arch": [architecture],
                        "pair": f"{entry['src']}->{entry['dst']}",
                        "min_bytes": previous + 1 if previous else 0,
                        "max_bytes": band["upto_bytes"],
                    },
                    "evidence": evidence,
                    "reason": a.reason,
                }
            )
            previous = band["upto_bytes"]

    document = {"schema": "venturi-kernel-patch/1", "patches": patches}
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    Path(a.output).write_text(json.dumps(document, indent=2) + "\n")
    print(f"wrote {a.output} with {len(patches)} patches")
    for patch in patches:
        conditions = ", ".join(f"{k}={v}" for k, v in patch["when"].items())
        print(f"  {patch['logical']:18s} -> {patch['impl']:11s} {conditions}")


if __name__ == "__main__":
    main()
