#!/usr/bin/env python3
"""Collect real-camera pipeline runs into bench/reference/real-image.csv.

Usage:
  collect_real_image.py [--out CSV] [--cpu MODEL] [LOG_OR_CSV ...]

Each input is either `results/real_image/summary.csv` produced directly by
`scripts/artifact/real_image.sh` or a log containing `lscpu` provenance and that summary block
(default: `results/real_image/summary.csv` if present). The script adds the host tag and CPU
model (from `Model name:` in the input, `--cpu`, or local `lscpu`), the megapixel count, the peak
RSS in GiB, and the real/pseudo-random prove-time ratio of each configuration. It fails if any
run did not verify or if a real-frame row has no matching pseudo-random row. Python 3 standard
library only.
"""

import argparse
import csv
import re
import subprocess
import sys
from pathlib import Path

CRATE = Path(__file__).resolve().parents[2]
HEADER_START = "image,width,height,edit,zk,input,"
OUT_COLS = [
    "image", "width", "height", "mp", "edit", "zk", "input", "profile", "camera", "host", "cpu",
    "decode_s", "profile_derive_s", "stmt_profile_s", "commit_s", "sign_s", "apply_s",
    "prove_s", "prove_min_s", "prove_max_s", "prove_prng_s", "real_over_prng",
    "verify_s", "verify_vk_1t_s", "vk_bytes", "proof_bytes", "verified", "peak_rss_gib",
    "output_sha256", "source_log",
]


def local_cpu_model():
    try:
        out = subprocess.check_output(["lscpu"], text=True, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError):
        return ""
    return next((l.split(":", 1)[1].strip() for l in out.splitlines() if l.startswith("Model name:")), "")


def parse_log(path, fallback_cpu=""):
    lines = path.read_text().splitlines()
    cpu = next((l.split(":", 1)[1].strip() for l in lines if l.startswith("Model name:")), "") or fallback_cpu
    # A CPU tag instead of the node's hostname, so the reference data carries no site identifiers.
    m = re.search(r"EPYC (\d+)", cpu)
    host = f"epyc{m.group(1)}" if m else re.sub(r"\W+", "-", cpu.lower()).strip("-")
    rows, header = [], None
    for line in lines:
        if line.startswith(HEADER_START):
            header = line.split(",")
            continue
        if header is None:
            continue
        cells = line.split(",")
        if len(cells) != len(header):
            header = None if not line.strip() or line.startswith("==") else header
            continue
        r = dict(zip(header, cells))
        r.update(host=host, cpu=cpu, source_log=str(path.parent.name))
        rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="*", type=Path)
    ap.add_argument("--out", type=Path, default=CRATE / "bench/reference/real-image.csv")
    ap.add_argument("--cpu", default="", help="CPU model name when not present in the input file")
    a = ap.parse_args()
    default_summary = CRATE / "results/real_image/summary.csv"
    logs = a.logs or ([default_summary] if default_summary.is_file() else sorted((CRATE / "bench/results").glob("real-*/run.log")))
    if not logs:
        sys.exit("collect_real_image: no input log or results/real_image/summary.csv found")
    fallback_cpu = a.cpu or local_cpu_model()
    rows = [r for p in logs for r in parse_log(p, fallback_cpu=fallback_cpu)]
    if not rows:
        sys.exit("collect_real_image: no summary rows found")
    bad = [r for r in rows if r["verified"] != "true"]
    if bad:
        sys.exit(f"collect_real_image: {len(bad)} runs did not verify")
    prng = {(r["image"], r["edit"], r["zk"]): r for r in rows if r["input"] == "prng"}
    out = []
    for r in rows:
        key = (r["image"], r["edit"], r["zk"])
        p = prng.get(key)
        if r["input"] == "file" and p is None:
            sys.exit(f"collect_real_image: no pseudo-random row for {key}")
        o = {k: r.get(k, "") for k in OUT_COLS}
        o["decode_s"] = f"{float(r['decode_s']):.4f}"
        o["mp"] = f"{int(r['width']) * int(r['height']) / 1e6:.2f}"
        o["peak_rss_gib"] = f"{int(r['peak_rss_bytes']) / 2**30:.4f}"
        if r["input"] == "file":
            o["prove_prng_s"] = p["prove_s"]
            o["real_over_prng"] = f"{float(r['prove_s']) / float(p['prove_s']):.4f}"
        out.append(o)
    out.sort(key=lambda o: (o["image"], o["edit"], o["zk"], o["input"]))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=OUT_COLS, lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    n_real = sum(o["input"] == "file" for o in out)
    print(f"wrote {len(out)} rows ({n_real} real, {len(out) - n_real} pseudo-random) from {len(logs)} logs to {a.out}")


if __name__ == "__main__":
    main()
