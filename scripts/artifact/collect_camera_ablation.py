#!/usr/bin/env python3
"""Collect the Cortex-A35 camera ablation log into bench/reference/camera-ablation.csv.

Usage:
  collect_camera_ablation.py LOG [--out CSV]

LOG is a camera-board ablation log produced by running `camera_bench` across the A35 switch matrix
(one `== <experiment> <MP> | <env>` header per configuration, followed by camera_bench rows
`fast,<threads>,<median>,<min>,<max>` and `fastzk,4,...`, each a median of BENCH_REPS runs).
Experiments:
  waterfall-W0..W8  W0 untiled schedule; W1 tiled with every A35 switch off; each later step
                    turns one more A35 technique on, in the order ZT, MAC, BAL, AEXP, L1MAC, MPF,
                    ZCOPY; W8 is the shipped default
  loo               leave-one-out: the default with one kept technique turned off
  addone            the default with one rejected technique turned on
Rows that a configuration measured in several rounds are averaged over the rounds.
Columns: experiment,mp,config,rounds,commit_1c_s,commit_4c_s,commit_zk_4c_s.
Python 3 standard library only.
"""
import argparse
import csv
import re
from collections import OrderedDict
from pathlib import Path

HDR = re.compile(r"^== (\S+)(?: r\d+)? (\d+) \| (.*)$")
ROW = re.compile(r"^(fast|fastzk),(\d),([0-9.]+),")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", type=Path)
    ap.add_argument("--out", type=Path, default=Path("bench/reference/camera-ablation.csv"))
    a = ap.parse_args()

    acc = OrderedDict()
    key = None
    for line in a.log.read_text(errors="replace").splitlines():
        if m := HDR.match(line):
            cfg = " ".join(m.group(3).split()) or "default"
            cfg = "default" if cfg == "X=1" else cfg
            key = (m.group(1), int(m.group(2)), cfg)
            acc.setdefault(key, {"n": 0, "f1": [], "f4": [], "z4": []})
            acc[key]["n"] += 1
        elif key and (m := ROW.match(line)):
            col = {("fast", "1"): "f1", ("fast", "4"): "f4", ("fastzk", "4"): "z4"}.get((m.group(1), m.group(2)))
            if col:
                acc[key][col].append(float(m.group(3)))

    with a.out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["experiment", "mp", "config", "rounds", "commit_1c_s", "commit_4c_s", "commit_zk_4c_s"])
        for (exp, mp, cfg), d in acc.items():
            mean = lambda v: f"{sum(v) / len(v):.4f}" if v else "NA"
            w.writerow([exp, mp, cfg, d["n"], mean(d["f1"]), mean(d["f4"]), mean(d["z4"])])
    print(f"wrote {len(acc)} rows to {a.out}")


if __name__ == "__main__":
    main()
