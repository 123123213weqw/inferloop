"""Does a correctly rounded CPU exp() match torch's device exp() bit for bit?

Reads every A_log vector of a Venturi Qwen text checkpoint and compares
torch.exp on the GPU with the double-then-round result on the CPU.
"""
import json
import os
import struct
import sys

import numpy as np
import torch

path = sys.argv[1]
with open(path, "rb") as handle:
    length = struct.unpack("<Q", handle.read(8))[0]
    header = json.loads(handle.read(length))
data_start = 8 + length
fd = os.open(path, os.O_RDONLY)
mismatches = total = 0
examples = []
for name, spec in sorted(header.items()):
    if not name.endswith("linear_attn.A_log"):
        continue
    a, b = spec["data_offsets"]
    raw = os.pread(fd, b - a, data_start + a)
    host = np.frombuffer(raw, dtype="<f4")
    device = torch.from_numpy(host.copy()).cuda().exp().cpu().numpy()
    rounded = np.exp(host.astype(np.float64)).astype(np.float32)
    differ = device.view(np.uint32) != rounded.view(np.uint32)
    total += host.size
    mismatches += int(differ.sum())
    if differ.any() and len(examples) < 5:
        for value, left, right in zip(host[differ], device[differ], rounded[differ]):
            examples.append((float(value), hex(left.view(np.uint32).item()), hex(right.view(np.uint32).item())))
os.close(fd)
print(f"a_log_values={total} bit_mismatches={mismatches}")
for example in examples:
    print("  x=%r cuda=%s cpu=%s" % example)
