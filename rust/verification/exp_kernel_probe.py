"""Does libventuri_hostops' expf kernel match torch.exp bit for bit?"""
import ctypes
import json
import os
import struct
import sys

import numpy as np
import torch

path, library = sys.argv[1], sys.argv[2]
lib = ctypes.CDLL(library)
assert lib.venturi_host_abi() == 1
with open(path, "rb") as handle:
    length = struct.unpack("<Q", handle.read(8))[0]
    header = json.loads(handle.read(length))
data_start = 8 + length
fd = os.open(path, os.O_RDONLY)
mismatches = total = 0
for name, spec in sorted(header.items()):
    if not name.endswith("linear_attn.A_log"):
        continue
    a, b = spec["data_offsets"]
    host = np.frombuffer(os.pread(fd, b - a, data_start + a), dtype="<f4")
    source = torch.from_numpy(host.copy()).cuda()
    target = torch.empty_like(source)
    assert lib.venturi_host_exp_f32(0, ctypes.c_void_p(source.data_ptr()), ctypes.c_void_p(target.data_ptr()), host.size) == 0
    reference = source.exp()
    differ = target.view(torch.int32) != reference.view(torch.int32)
    total += host.size
    mismatches += int(differ.sum())
os.close(fd)
print(f"a_log_values={total} bit_mismatches={mismatches}")
