#!/usr/bin/env python3
"""Build a compact Qwen4 DFlash2 vocabulary from the pack tokenizer files.

The output is a little-endian int32 array of global token IDs.  Vocabulary IDs
come from vocab.json (the authoritative token-to-ID table); merges.txt supplies
the BPE merge rank.  The tokenizer metadata says ignore_merges=true, so merge
rank is only a useful prior, not a replacement tokenizer ordering.
"""

from __future__ import annotations

import argparse
import json
import re
import struct
from pathlib import Path

BASE_SIZE = 32_768
DEFAULT_TOKENIZER = Path("pack-trunk40/tokenizer")
DEFAULT_OUTPUT = Path("qwen4-draft-vocab-32k.bin")
PAD = re.compile(r"^\[PAD\d+\]$")
CODE = set("{}[]();,:.=+-*/%&|^!<>?~_#$@\\\"'`\n\r\t")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tokenizer-dir", type=Path, default=DEFAULT_TOKENIZER)
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    ap.add_argument("--size", type=int, default=BASE_SIZE)
    args = ap.parse_args()

    meta = json.loads((args.tokenizer_dir / "tokenizer.json").read_text(encoding="utf-8"))
    vocab: dict[str, int] = json.loads((args.tokenizer_dir / "vocab.json").read_text(encoding="utf-8"))
    merges = (args.tokenizer_dir / "merges.txt").read_text(encoding="utf-8").splitlines()
    vocab_size = int(meta["vocab_size"])
    if meta.get("model") != "gpt2" or meta.get("pre") != "qwen4":
        raise SystemExit("tokenizer metadata is not the expected Qwen4 GPT-2 BPE table")
    if any(not isinstance(i, int) or i < 0 or i >= vocab_size for i in vocab.values()):
        raise SystemExit("vocab.json contains an ID outside tokenizer.json's vocab_size")
    if len(set(vocab.values())) != len(vocab) or len(vocab) != vocab_size:
        raise SystemExit("vocab.json is not a complete unique token-ID mapping")
    if not 1 <= args.size <= vocab_size:
        raise SystemExit("requested size must be within the tokenizer vocabulary")

    # Include key chat / thinking / tool-call special tokens so DFlash2 can always draft turn boundaries,
    # then fill the remaining slots in native Qwen4 BPE merge-frequency order (IDs 0..255 are raw bytes
    # including spaces/newlines, followed by BPE merges in descending frequency order).
    special_names = (
        "<|endoftext|>", "<|im_start|>", "<|im_end|>",
        "<think>", "</think>",
        "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
    )
    selected: list[int] = []
    seen: set[int] = set()
    for name in special_names:
        tid = vocab.get(name)
        if tid is not None and tid not in seen:
            selected.append(tid)
            seen.add(tid)

    # All non-PAD tokens in ascending ID order (bytes first, then BPE merges by frequency)
    by_id = sorted((tid, tok) for tok, tid in vocab.items() if not PAD.match(tok))
    for tid, _ in by_id:
        if len(selected) >= args.size:
            break
        if tid not in seen:
            selected.append(tid)
            seen.add(tid)
    ids = sorted(selected[: args.size])
    if len(ids) != args.size or len(set(ids)) != args.size:
        raise SystemExit("failed to produce the requested count of unique IDs")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as out:
        for token_id in ids:
            out.write(struct.pack("<i", token_id))
    print(f"wrote {len(ids)} unique int32 IDs to {args.output} (tokenizer vocab {vocab_size})")


if __name__ == "__main__":
    main()
