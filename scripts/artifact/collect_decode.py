#!/usr/bin/env python3
"""Collect the camera-board decode log into bench/reference/camera-decode.csv.

Usage:
  collect_decode.py DECODE_LOG [--out CSV]

DECODE_LOG is a decode log recorded on the 4x Cortex-A35 board (1.104 GHz) from `djpeg` and
`tools/jpegdec/band_decode`. One row per (MP, threads):
  threads=1   stock libjpeg-turbo djpeg on one core (median wall time; cycles and instructions
              from one perf stat run; peak RSS from /usr/bin/time)
  threads=2,4 the restart-band decoder (tools/jpegdec/band_decode.c) on the restart-interval
              JPEG of the same frame, bands decoded in parallel (median wall time; peak RSS at
              4 threads; no counters)
Columns: mp,w,h,jpeg_bytes,quality,threads,median_s,cycles,instructions,ipc,peak_rss_kb,decoder.
Python 3 standard library only.
"""
import argparse
import csv
import re
import sys
from pathlib import Path

GEOM = {4000: (12, 3000), 6000: (30, 5000)}
QUALITY = 90
DJPEG = "libjpeg-turbo-3.0.4-islow"
BANDS = "libjpeg-turbo-3.0.4-islow-restart-bands"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", type=Path)
    ap.add_argument("--out", type=Path, default=Path("bench/reference/camera-decode.csv"))
    a = ap.parse_args()

    rows = []
    w = None
    info = {}
    for line in a.log.read_text(errors="replace").splitlines():
        m = re.match(r"w=(\d+) jpeg bytes (\d+) rst bytes (\d+)", line)
        if m:
            w = int(m.group(1))
            info[w] = {"jpeg": int(m.group(2)), "rst": int(m.group(3)), "bands": {}}
            continue
        if w is None:
            continue
        d = info[w]
        if m := re.match(rf"w={w} djpeg median 1core: ([0-9.]+) s (\d+) KB", line):
            d["djpeg_s"], d["djpeg_rss"] = float(m.group(1)), int(m.group(2))
        elif m := re.match(r"\s*(\d+)\s+cycles", line):
            d["cycles"] = int(m.group(1))
        elif m := re.match(r"\s*(\d+)\s+instructions", line):
            d["instructions"] = int(m.group(1))
        elif m := re.match(rf"w={w} band_decode: threads=(\d+) median_s=([0-9.]+)", line):
            d["bands"][int(m.group(1))] = float(m.group(2))
        elif m := re.search(r"band_decode T=4 peak (\d+) KB", line):
            d["band_rss"] = int(m.group(1))

    for w in sorted(info):
        d = info[w]
        mp, h = GEOM[w]
        try:
            cyc, ins = d["cycles"], d["instructions"]
            rows.append([mp, w, h, d["jpeg"], QUALITY, 1, f"{d['djpeg_s']:.2f}", cyc, ins,
                         f"{ins / cyc:.2f}", d["djpeg_rss"], DJPEG])
            for t in (2, 4):
                rows.append([mp, w, h, d["rst"], QUALITY, t, f"{d['bands'][t]:.4f}", "NA", "NA", "NA",
                             d["band_rss"] if t == 4 else "NA", BANDS])
        except KeyError as e:
            sys.exit(f"collect_decode.py: {a.log}: missing {e} for w={w}")

    with a.out.open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["mp", "w", "h", "jpeg_bytes", "quality", "threads", "median_s", "cycles",
                     "instructions", "ipc", "peak_rss_kb", "decoder"])
        wr.writerows(rows)
    print(f"wrote {len(rows)} rows to {a.out}")


if __name__ == "__main__":
    main()
