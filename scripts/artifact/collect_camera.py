#!/usr/bin/env python3
"""Collect camera_bench logs into the camera reference CSVs.

Usage:
  collect_camera.py [--signer OUT.csv] [--results OUT.csv] LOG [LOG ...]

--signer   one row per (mp, kappa, kappa2): the streaming signer's working memory in bytes, as
           printed by camera_bench ("# signer working memory: N bytes"). The value is a property
           of the camera ranks and must agree across logs (the script exits otherwise).
           Columns: mp,kappa,kappa2,signer_state_bytes,runs.
--results  rows in the format of bench/reference/camera-results.csv
           (mp,aes_ce,zk,threads,median_s,min_s,max_s,peak_rss_mib,ipc) from the frame-resident
           signer rows ("fast" = non-ZK, "fastzk" = ZK). Needs logs written by
           scripts/artifact/bench_camera.sh, whose provenance line records no_aes_ce=0|1. Peak RSS
           (MiB = KiB / 1024) comes from /usr/bin/time -v and IPC from perf stat, both per process;
           peak RSS is the maximum over all logs of the same size. When several logs measure the
           same row, the last one wins.

Python 3 standard library only.
"""
import argparse
import csv
import re
import sys
from pathlib import Path

HDR = re.compile(r"# camera_bench mp=(\S+) .*kappa=(\d+) kappa2=(\d+)")
WM = re.compile(r"# signer working memory: (\d+) bytes")
CE = re.compile(r"\bno_aes_ce=([01])\b")
ROW = re.compile(r"^(fast|fastzk),(\d+),([0-9.]+),([0-9.]+),([0-9.]+)\s*$", re.M)
RSS = re.compile(r"Maximum resident set size \(kbytes\):\s*(\d+)")
IPC = re.compile(r"([0-9.]+)\s+insn per cycle")


def mp_label(s: str) -> str:
    f = float(s)
    return str(int(f)) if f == int(f) else s


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--signer", type=Path)
    ap.add_argument("--results", type=Path)
    ap.add_argument("logs", nargs="+", type=Path)
    a = ap.parse_args()
    if not a.signer and not a.results:
        sys.exit("collect_camera.py: give --signer and/or --results")

    signer = {}
    results = {}
    rss_by_mp = {}
    for p in a.logs:
        text = p.read_text(errors="replace")
        h, w = HDR.search(text), WM.search(text)
        if not h or not w:
            continue
        mp = mp_label(h.group(1))
        key = (mp, int(h.group(2)), int(h.group(3)))
        prev = signer.get(key)
        if prev and prev[0] != int(w.group(1)):
            sys.exit(f"collect_camera.py: signer working memory differs for {key}: {prev[0]} vs {w.group(1)} ({p})")
        signer[key] = (int(w.group(1)), (prev[1] if prev else 0) + 1)

        ce = CE.search(text)
        if ce is None:
            continue
        rss = RSS.search(text)
        if rss:
            rss_by_mp[mp] = max(rss_by_mp.get(mp, 0), int(rss.group(1)))
        ipc = IPC.search(text)
        for stage, th, med, mn, mx in ROW.findall(text):
            results[(mp, 1 - int(ce.group(1)), int(stage == "fastzk"), int(th))] = {
                "median_s": med, "min_s": mn, "max_s": mx, "ipc": ipc.group(1) if ipc else ""}

    if a.signer:
        with open(a.signer, "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["mp", "kappa", "kappa2", "signer_state_bytes", "runs"])
            for (mp, k1, k2), (b, n) in sorted(signer.items(), key=lambda kv: (float(kv[0][0]), kv[0][1:])):
                wr.writerow([mp, k1, k2, b, n])
        print(f"wrote {len(signer)} rows to {a.signer}")
    if a.results:
        with open(a.results, "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["mp", "aes_ce", "zk", "threads", "median_s", "min_s", "max_s", "peak_rss_mib", "ipc"])
            for k in sorted(results, key=lambda k: (float(k[0]), -k[1], k[2], k[3])):
                r = results[k]
                rss = f"{rss_by_mp[k[0]] / 1024:.1f}" if k[0] in rss_by_mp else ""
                wr.writerow([*k, r["median_s"], r["min_s"], r["max_s"], rss, r["ipc"]])
        print(f"wrote {len(results)} rows to {a.results}")


if __name__ == "__main__":
    main()
