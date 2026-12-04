"""Compare a Rust host dump with the Python reference dump.

Exit status is nonzero on any difference. Reports, per constant record, how
many bytes differ so a one-ULP drift is distinguishable from a layout error.
"""

import argparse
import json
import struct
import sys
from pathlib import Path


def read_constants(path):
    data = Path(path).read_bytes()
    assert data[:8] == b"VCDUMP01", "bad constants magic"
    (count,) = struct.unpack_from("<I", data, 8)
    offset = 12
    records = {}

    def text():
        nonlocal offset
        (length,) = struct.unpack_from("<I", data, offset)
        offset += 4
        value = data[offset : offset + length].decode()
        offset += length
        return value

    for _ in range(count):
        name, dtype = text(), text()
        (rank,) = struct.unpack_from("<I", data, offset)
        offset += 4
        shape = list(struct.unpack_from(f"<{rank}Q", data, offset))
        offset += 8 * rank
        (size,) = struct.unpack_from("<Q", data, offset)
        offset += 8
        records[name] = (dtype, shape, data[offset : offset + size])
        offset += size
    assert offset == len(data), "trailing constants bytes"
    return records


def compare_constants(reference, candidate):
    left, right = read_constants(reference), read_constants(candidate)
    missing = sorted(left.keys() - right.keys())
    extra = sorted(right.keys() - left.keys())
    differing, differing_bytes, total_bytes, total_values = [], 0, 0, 0
    for name in sorted(left.keys() & right.keys()):
        if left[name][:2] != right[name][:2]:
            differing.append((name, "dtype/shape"))
            continue
        a, b = left[name][2], right[name][2]
        total_bytes += len(a)
        width = {"float32": 4, "bfloat16": 2, "float16": 2}[left[name][0]]
        total_values += len(a) // width
        bad = [i for i in range(0, len(a), width) if a[i : i + width] != b[i : i + width]]
        if bad:
            differing_bytes += len(bad)
            differing.append((name, f"{len(bad)}/{len(a) // width} values"))
    ok = not missing and not extra and not differing
    print(f"constants: {'IDENTICAL' if ok else 'DIFFERENT'}")
    print(
        f"  records={len(left)} values={total_values} bytes={total_bytes} "
        f"missing={len(missing)} extra={len(extra)} differing_records={len(differing)} "
        f"differing_values={differing_bytes}"
    )
    for name, why in differing[:12]:
        print(f"  differs: {name}: {why}")
    for name in (missing + extra)[:6]:
        print(f"  only in {'python' if name in missing else 'rust'}: {name}")
    return ok


def compare_descriptors(reference, candidate):
    left = json.loads(Path(reference).read_text())
    right = json.loads(Path(candidate).read_text())
    if left == right:
        print(f"descriptors: IDENTICAL (layers={len(left['layers'])})")
        return True
    print("descriptors: DIFFERENT")
    for key in left:
        if left[key] != right.get(key):
            if key == "layers":
                for index, (a, b) in enumerate(zip(left[key], right.get(key, []))):
                    if a != b:
                        print(f"  layer {index}: python={json.dumps(a)} rust={json.dumps(b)}")
                        break
            else:
                print(f"  {key}: python={json.dumps(left[key])} rust={json.dumps(right.get(key))}")
    return False


def compare_generation(reference, candidate):
    left = json.loads(Path(reference).read_text())
    right = json.loads(Path(candidate).read_text())
    ok = len(left["runs"]) == len(right["runs"])
    print(f"generation: {'IDENTICAL' if ok else 'DIFFERENT'}")
    for index, (a, b) in enumerate(zip(left["runs"], right["runs"])):
        same = a["tokens"] == b["tokens"]
        ok = ok and same
        first = next(
            (i for i, (x, y) in enumerate(zip(a["tokens"], b["tokens"])) if x != y),
            None,
        )
        decode_a = (len(a["tokens"]) - 1) / (a["generation_seconds"] - a["first_token_seconds"])
        decode_b = (len(b["tokens"]) - 1) / (b["generation_seconds"] - b["first_token_seconds"])
        print(
            f"  [{index}] {a.get('name', '')!r:18} prompt={a['prompt_tokens']:>5} "
            f"tokens={len(a['tokens'])}/{len(b['tokens'])} "
            f"{'same' if same else f'FIRST DIFFERENCE at {first}'}  "
            f"decode tok/s python={decode_a:.2f} rust={decode_b:.2f}"
        )
    print(
        f"  load seconds: python={left['load_seconds']:.3f} rust={right['load_seconds']:.3f}"
    )
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("candidate")
    parser.add_argument("--skip", action="append", default=[])
    args = parser.parse_args()
    left, right = Path(args.reference), Path(args.candidate)
    results = []
    if "constants" not in args.skip:
        results.append(compare_constants(left / "constants.bin", right / "constants.bin"))
    if "descriptors" not in args.skip:
        results.append(compare_descriptors(left / "descriptors.json", right / "descriptors.json"))
    if "generation" not in args.skip:
        results.append(compare_generation(left / "generation.json", right / "generation.json"))
    print("RESULT:", "PASS" if all(results) else "FAIL")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
