#!/usr/bin/env python3
"""Collect the non-ZK proof digests that compress_bench prints under STELE_BENCH_DIGEST=1.

Usage: collect_digests.py OUT.csv LOG [LOG ...]

Each log holds one compress_bench run (a compress_*.log of quick.sh / full.sh, or a cluster
run.log). The script pairs the PROOF_DIGEST line with the edit profile and geometry of the CSV
row and writes edit_profile,w,h,proof_bytes,shake256,runs. Logs of the same profile and geometry
must carry the same digest: non-ZK proofs are byte-identical across ISAs, thread counts and runs,
so any disagreement is an error (exit status 1). The output is bench/reference/proof-digests.csv.
"""
import csv
import re
import sys
from pathlib import Path

DIGEST = re.compile(r"PROOF_DIGEST edit=\S+(?: zk=false)? bytes=(\d+) shake256=([0-9a-f]{64})")


def main() -> None:
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    seen = {}
    for p in map(Path, sys.argv[2:]):
        text = p.read_text(errors="replace")
        d = DIGEST.search(text)
        lines = text.splitlines()
        idx = [i for i, l in enumerate(lines) if l.startswith("edit,camera_profile,")]
        if not d or not idx or idx[0] + 1 >= len(lines):
            continue
        row = dict(zip(lines[idx[0]].split(","), lines[idx[0] + 1].split(",")))
        key = (row["edit_profile"], row["w"], row["h"])
        val = (int(d.group(1)), d.group(2))
        if key in seen and seen[key][0] != val:
            sys.exit(f"collect_digests.py: digest of {key} differs: {seen[key][0]} vs {val} ({p})")
        seen[key] = (val, seen.get(key, (None, 0))[1] + 1)
    with open(sys.argv[1], "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["edit_profile", "w", "h", "proof_bytes", "shake256", "runs"])
        for (prof, ww, hh), ((b, h), n) in sorted(seen.items(), key=lambda kv: (int(kv[0][1]) * int(kv[0][2]), kv[0][0])):
            w.writerow([prof, ww, hh, b, h, n])
    print(f"wrote {len(seen)} rows to {sys.argv[1]}")


if __name__ == "__main__":
    main()
