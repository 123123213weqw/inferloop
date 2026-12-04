"""Compare the Rust tokenizer binding with the Python `tokenizers` package.

Both load the same tokenizer.json. Encoding and decoding must agree exactly;
the Rust report already contains what it encoded and decoded.
"""

import json
import sys
from pathlib import Path

from venturi.text import LocalTokenizer

tokenizer_path, vocab, rust_report = sys.argv[1], int(sys.argv[2]), sys.argv[3]
report = json.loads(Path(rust_report).read_text())
tokenizer = LocalTokenizer(tokenizer_path, vocab_size=vocab)
ok = report["tokenizer"]["sha256"] == tokenizer.sha256
print(f"tokenizer.json sha256: {'same' if ok else 'DIFFERENT'}")
for case in report["cases"]:
    ids = list(tokenizer.encode(case["text"]))
    same = ids == case["ids"] and tokenizer.decode(ids) == case["decoded"]
    ok = ok and same
    shown = case["text"] if len(case["text"]) <= 40 else case["text"][:37] + "..."
    print(f"  [{'same' if same else 'DIFFERENT'}] {shown!r}: {len(ids)} tokens")
print("RESULT:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
