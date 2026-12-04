"""Deterministic prompt set for reference comparison (token ids, no tokenizer)."""

import json
import random
import sys

# Name, prompt length, max new tokens. Lengths cross the 128-token native
# workspace so the chunked-prefill path is exercised too.
CASES = [
    ("single", 1, 64),
    ("short", 8, 64),
    ("medium", 64, 128),
    ("cross-workspace", 300, 128),
    ("long", 1024, 128),
    ("long-generation", 48, 512),
]


def main():
    vocab = int(sys.argv[1])
    rng = random.Random(20261204)
    prompts = []
    for name, length, maximum in CASES:
        ids = [rng.randrange(32, vocab) for _ in range(length)]
        prompts.append(dict(name=name, token_ids=ids, max_new_tokens=maximum))
    json.dump(prompts, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
