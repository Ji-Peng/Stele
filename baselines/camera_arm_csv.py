#!/usr/bin/env python3
"""Regenerate camera baseline CSVs from raw Neoverse-N1 or RK3308B board camera logs.

Each log holds CAMRUN lines written by baselines/camera_lib.sh:
  CAMRUN,<system>,<edit>,<size>,<run>,<seconds>,<peak_rss_kb>,<cycles>,<instructions>,<task_clock_ms>
Warm-up runs (w1..) are dropped. For every (system, edit, size) the script takes the median
time over the measured runs, the maximum peak RSS over all runs, and IPC = sum(instructions) /
sum(cycles) over the measured runs. If a size was measured in several logs, the log with the most measured
runs wins, ties going to the newest log (by the YYYYMMDD-HHMMSS stamp in its name).

Two modes:
  1. Default (Neoverse-N1 projection mode -> baselines/reference/camera-arm.csv):
     Projects the N1 median to the Cortex-A35 with Stele's model:
       T_A35 = T_N1 * (f_N1 / f_A35) * R_cyc,  f_N1 = 3.0 GHz, f_A35 = 1.3 GHz,
       R_cyc = 2.5 (2.0-3.0) scalar, 4.0 (3.0-4.5) NEON.
     Columns: system,phase,size,n1_seconds,n1_rss_kb,ipc,rcyc_kind,
              a35_seconds_point,a35_seconds_lo,a35_seconds_hi,fits_512mb,note

  2. Board mode (--board -> baselines/reference/camera-board.csv):
     Reports direct measurements on the 4x Cortex-A35 RK3308B board (1.104 GHz, 487 MiB RAM,
     no swap) with NO R_cyc projection columns. Systems that exceed 512 MiB on N1
     (veritas-mode2 at 14-29 GiB, hyperveritas at 1.7-6.4 GiB) are not run on the board and
     are recorded with measured=no, fits_512mb=no, and their N1 peak RSS from --n1-csv as
     evidence.
     Columns: system,phase,size,measured,board_seconds,board_rss_kb,ipc,
              fits_512mb,n1_rss_kb,note

Usage:
  python3 baselines/camera_arm_csv.py [--out CSV] [--stele CSV] [LOG...]
  python3 baselines/camera_arm_csv.py --board [--out CSV] [--n1-csv CSV] [LOG...]
"""

import argparse
import re
import csv
import math
import statistics
import sys
from pathlib import Path

F_N1_GHZ = 3.0
F_A35_GHZ = 1.3
R_CYC = {"scalar": (2.5, 2.0, 3.0, 1.2), "neon": (4.0, 3.0, 4.5, 0.5)}  # point, lo, hi, A35 IPC cap
CAMERA_DRAM_KIB = 512 * 1024

# (system, edit) -> (R_cyc kind, justification)
KIND = {
    ("veritas-mode1", "hash"): ("scalar", "Goldilocks mul-add and u128 LCG per matrix entry; upstream sequential loop (1 thread)"),
    ("veritas-mode1", "hash-4t"): ("scalar", "same loop split over 4 threads with LCG jump-ahead (same digest)"),
    ("veritas-mode2", "commit"): ("scalar", "Plonky2 Goldilocks IFFT/LDE and Poseidon Merkle tree; 64x64-bit scalar multiplies dominate; rayon on 4 cores"),
    ("hyperveritas", "commit"): ("scalar", "Brakedown over Mersenne-127 (u128 arithmetic) and Blake2s column hashing; rayon on 4 cores"),
    ("tilesproof", "hash"): ("scalar", "upstream camera code: circomlibjs Poseidon in Node.js (WASM field arithmetic), 1 thread"),
    ("tilesproof", "hash-native"): ("scalar", "native Rust port (arkworks BN254 Montgomery arithmetic), tiles on 4 threads"),
    ("vimz", "hash-native"): ("scalar", "native Rust row-hash chain (arkworks Montgomery arithmetic over the vesta prime), rows on 4 threads"),
    ("c2pa-stock", "sha256"): ("neon", "OpenSSL SHA-256 with ARMv8 SHA-2 crypto extensions (SIMD unit), 1 thread"),
    ("c2pa-stock", "sha256-noce"): ("scalar", "OpenSSL portable SHA-256 (OPENSSL_armcap=0), 1 thread"),
    ("c2pa-stock", "ecdsa-p256-sign"): ("scalar", "OpenSSL nistp256 scalar assembly, 1 thread; mean of 200 signatures"),
}

# Upstream geometry behind each size label (for the note column).
GEOMETRY = {
    ("veritas-mode1", "12MP"): "4000x3000 px",
    ("veritas-mode1", "30MP"): "30,000,000 px",
    ("veritas-mode2", "12MP"): "4000x3000 px padded to 2^24",
    ("veritas-mode2", "30MP"): "6000x5000 px (30 MP) padded to 2^25",
    ("hyperveritas", "8.4MP"): "2^23 px",
    ("hyperveritas", "16.8MP"): "2^24 px",
    ("hyperveritas", "12MP"): "4000x3000 px (12 MP) zero-padded to 2^24 px",
    ("hyperveritas", "30MP"): "4000x7500 px (30 MP) zero-padded to 2^25 px",
    ("tilesproof", "12MP"): "356 tiles of 33x1025 (12.04 MP)",
    ("tilesproof", "30MP"): "886 tiles of 33x1025 (29.97 MP)",
    ("vimz", "4K"): "3840x2160",
    ("vimz", "12MP"): "4000x3000",
    ("vimz", "30MP"): "6000x5000",
    ("c2pa-stock", "12MP"): "5,483,319 B JPEG (q90 of the 4000x3000 frame)",
    ("c2pa-stock", "30MP"): "13,701,097 B JPEG (q90 of the 6000x5000 frame)",
}

SYS_ORDER = ["c2pa-stock", "veritas-mode1", "veritas-mode2", "hyperveritas", "tilesproof", "vimz"]
SIZE_ORDER = ["4K", "8.4MP", "12MP", "16.8MP", "30MP"]

COLUMNS = ["system", "phase", "size", "n1_seconds", "n1_rss_kb", "ipc", "rcyc_kind",
           "a35_seconds_point", "a35_seconds_lo", "a35_seconds_hi", "fits_512mb", "note"]

BOARD_COLUMNS = ["system", "phase", "size", "measured", "board_seconds", "board_rss_kb",
                 "ipc", "fits_512mb", "n1_rss_kb", "note"]


def sig(x, n=5):
    """Fixed-point text with n significant digits (no exponent)."""
    d = max(0, n - 1 - math.floor(math.log10(abs(x)))) if x else 0
    return f"{x:.{d}f}"


def proj(t, kind, which):
    return t * (F_N1_GHZ / F_A35_GHZ) * R_CYC[kind][which]


def num(x):
    try:
        return int(x)
    except ValueError:
        return None


def parse_logs(paths):
    runs = {}  # key -> list of runs (most measured runs wins, then the newest log)

    def stamp(p):
        m = re.search(r"\d{8}-\d{6}", Path(p).name)
        return m.group(0) if m else ""

    for path in sorted(paths, key=lambda p: (stamp(p), Path(p).name)):
        per_log = {}
        for line in Path(path).read_text(errors="replace").splitlines():
            if not line.startswith("CAMRUN,"):
                continue
            f = line.strip().split(",")
            if len(f) != 10:
                continue
            _, system, edit, size, run, sec, rss, cyc, ins, tclk = f
            per_log.setdefault((system, edit, size), []).append(
                {"run": run, "sec": sec, "rss": num(rss), "cyc": num(cyc), "ins": num(ins), "log": str(path)})
        for key, rs in per_log.items():
            measured = lambda r: sum(1 for x in r if not x["run"].startswith("w"))
            if key not in runs or measured(rs) >= measured(runs[key]):
                runs[key] = rs
    return runs


def load_n1_evidence(path):
    """Read baselines/reference/camera-arm.csv -> {(system, phase, size): row}."""
    if not path or not path.is_file():
        return {}
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            out[(r["system"], r["phase"], r["size"])] = r
    return out


def summarize(key, rs):
    system, edit, size = key
    measured = [r for r in rs if not r["run"].startswith("w")]
    failed = [r for r in rs if r["sec"].startswith("FAILED")]
    kind, why = KIND.get((system, edit), ("scalar", "unclassified; scalar model"))
    geom = GEOMETRY.get((system, size), "")
    if failed or not measured:
        note = f"did not run: {failed[0]['sec'] if failed else 'no measured runs'}"
        rss = max((r["rss"] for r in rs if r["rss"]), default=None)
        return dict(system=system, phase=edit, size=size, n1_seconds="", n1_rss_kb=rss or "",
                    ipc="", rcyc_kind=kind, a35_seconds_point="", a35_seconds_lo="", a35_seconds_hi="",
                    fits_512mb="no" if rss and rss > CAMERA_DRAM_KIB else "", note=f"{geom}; {note}")
    t = statistics.median(float(r["sec"]) for r in measured)
    rss = max(r["rss"] for r in rs if r["rss"] is not None)
    cyc = sum(r["cyc"] or 0 for r in measured)
    ins = sum(r["ins"] or 0 for r in measured)
    ipc = ins / cyc if cyc and ins else None
    fits = rss <= CAMERA_DRAM_KIB
    notes = [geom, why, f"median of {len(measured)}"]
    if system == "c2pa-stock":
        ipc = None  # the Python interpreter dominates the process counters
        notes.append("RSS is the Python process")
    if ipc is not None:
        ipc_a35 = ipc / R_CYC[kind][0]
        cap = R_CYC[kind][3]
        notes.append(f"IPC_A35={ipc_a35:.2f} {'<=' if ipc_a35 <= cap else '>'} {cap} cap")
    if not fits:
        notes.append(f"peak RSS {rss / 1024:.0f} MiB > 512 MiB: not runnable on the camera (time projected anyway)")
    return dict(system=system, phase=edit, size=size, n1_seconds=sig(t), n1_rss_kb=rss,
                ipc=f"{ipc:.2f}" if ipc is not None else "NA", rcyc_kind=kind,
                a35_seconds_point=sig(proj(t, kind, 0)), a35_seconds_lo=sig(proj(t, kind, 1)),
                a35_seconds_hi=sig(proj(t, kind, 2)), fits_512mb="yes" if fits else "no",
                note="; ".join(n for n in notes if n))


def summarize_board(key, rs, n1_by_key):
    system, edit, size = key
    measured = [r for r in rs if not r["run"].startswith("w")]
    failed = [r for r in rs if r["sec"].startswith("FAILED")]
    _, why = KIND.get((system, edit), ("scalar", "camera phase"))
    geom = GEOMETRY.get((system, size), "")
    n1_row = n1_by_key.get((system, edit, size))
    n1_rss = n1_row["n1_rss_kb"] if n1_row else ""
    if failed or not measured:
        note = f"failed on board: {failed[0]['sec'] if failed else 'no measured runs'}"
        rss = max((r["rss"] for r in rs if r["rss"]), default=None)
        return dict(system=system, phase=edit, size=size, measured="no", board_seconds="",
                    board_rss_kb=rss if rss is not None else "", ipc="",
                    fits_512mb="no" if rss and rss > CAMERA_DRAM_KIB else "",
                    n1_rss_kb=n1_rss, note="; ".join(n for n in (geom, note) if n))
    t = statistics.median(float(r["sec"]) for r in measured)
    rss = max((r["rss"] for r in rs if r["rss"] is not None), default=None)
    cyc = sum(r["cyc"] or 0 for r in measured)
    ins = sum(r["ins"] or 0 for r in measured)
    ipc = ins / cyc if cyc and ins else None
    fits = rss is None or rss <= CAMERA_DRAM_KIB
    notes = [geom, why, f"RK3308B 4x A35 @ 1.104 GHz; median of {len(measured)}"]
    if system == "c2pa-stock":
        ipc = None  # the Python interpreter dominates the process counters
        notes.append("RSS is the Python process")
    return dict(system=system, phase=edit, size=size, measured="yes", board_seconds=sig(t),
                board_rss_kb=rss if rss is not None else "",
                ipc=f"{ipc:.2f}" if ipc is not None else "NA",
                fits_512mb="yes" if fits else "no", n1_rss_kb=n1_rss,
                note="; ".join(n for n in notes if n))


def c2pa_totals(rows):
    """Stock C2PA camera: SHA-256 over the file plus one signature (CE and no-CE variants)."""
    out = []
    by = {(r["phase"], r["size"]): r for r in rows if r["system"] == "c2pa-stock" and r["n1_seconds"]}
    for size in SIZE_ORDER:
        sign = by.get(("ecdsa-p256-sign", size))
        for sha_phase, label in (("sha256", "total"), ("sha256-noce", "total-noce")):
            sha = by.get((sha_phase, size))
            if not (sha and sign):
                continue
            vals = {c: float(sha[c]) + float(sign[c]) for c in
                    ("n1_seconds", "a35_seconds_point", "a35_seconds_lo", "a35_seconds_hi")}
            rss = max(int(sha["n1_rss_kb"]), int(sign["n1_rss_kb"]))
            out.append(dict(system="c2pa-stock", phase=label, size=size, n1_seconds=sig(vals["n1_seconds"]),
                            n1_rss_kb=rss, ipc="NA", rcyc_kind="scalar" if sha["rcyc_kind"] == "scalar" else f"{sha['rcyc_kind']}+scalar",
                            a35_seconds_point=sig(vals["a35_seconds_point"]),
                            a35_seconds_lo=sig(vals["a35_seconds_lo"]),
                            a35_seconds_hi=sig(vals["a35_seconds_hi"]), fits_512mb="yes" if rss <= CAMERA_DRAM_KIB else "no",
                            note=f"{sha_phase} + ecdsa-p256-sign, each projected with its own R_cyc; RSS is the Python process"))
    return out


def c2pa_totals_board(rows, n1_by_key):
    """Stock C2PA board totals: measured SHA-256 + measured ECDSA P-256."""
    out = []
    by = {(r["phase"], r["size"]): r for r in rows if r["system"] == "c2pa-stock" and r["board_seconds"]}
    for size in SIZE_ORDER:
        sign = by.get(("ecdsa-p256-sign", size))
        for sha_phase, label in (("sha256", "total"), ("sha256-noce", "total-noce")):
            sha = by.get((sha_phase, size))
            if not (sha and sign):
                continue
            t = float(sha["board_seconds"]) + float(sign["board_seconds"])
            rss = max(int(sha["board_rss_kb"]), int(sign["board_rss_kb"]))
            n1_row = n1_by_key.get(("c2pa-stock", label, size))
            n1_rss = n1_row["n1_rss_kb"] if n1_row else ""
            out.append(dict(system="c2pa-stock", phase=label, size=size, measured="yes",
                            board_seconds=sig(t), board_rss_kb=rss, ipc="NA",
                            fits_512mb="yes" if rss <= CAMERA_DRAM_KIB else "no",
                            n1_rss_kb=n1_rss,
                            note=f"{sha_phase} + ecdsa-p256-sign on RK3308B; RSS is the Python process"))
    return out


def board_unfit_rows(n1_by_key, present_keys):
    """Record baselines whose N1 peak RSS exceeds 512 MiB as not fitting on the board."""
    out = []
    for key, r in n1_by_key.items():
        system, phase, size = key
        if key in present_keys or r.get("fits_512mb") != "no":
            continue
        rss_kb = num(r.get("n1_rss_kb", ""))
        geom = GEOMETRY.get((system, size), "")
        _, why = KIND.get((system, phase), ("scalar", ""))
        mib = f"{rss_kb / 1024:.0f} MiB" if rss_kb else ">512 MiB"
        notes = [geom, why, f"not run on RK3308B: N1 peak RSS {mib} exceeds 512 MiB camera DRAM (487 MiB board, no swap)"]
        out.append(dict(system=system, phase=phase, size=size, measured="no",
                        board_seconds="", board_rss_kb="", ipc="", fits_512mb="no",
                        n1_rss_kb=rss_kb if rss_kb is not None else "",
                        note="; ".join(n for n in notes if n)))
    return out


def stele_rows(path):
    """Stele's own camera rows (4 threads, ZK, AES CE and no CE), projected as in the paper."""
    out = []
    if not path.is_file():
        return out
    for r in csv.DictReader(open(path, newline="")):
        if r["threads"] != "4" or r["zk"] != "1":
            continue
        t = float(r["median_s"])
        rss_kb = round(float(r["peak_rss_mib"]) * 1024)
        ce = r["aes_ce"] == "1"
        out.append(dict(system="stele", phase="commit-zk" + ("" if ce else "-noce"), size=f"{r['mp']}MP",
                        n1_seconds=sig(t), n1_rss_kb=rss_kb, ipc=r["ipc"], rcyc_kind="neon",
                        a35_seconds_point=sig(proj(t, "neon", 0)), a35_seconds_lo=sig(proj(t, "neon", 1)),
                        a35_seconds_hi=sig(proj(t, "neon", 2)), fits_512mb="yes" if rss_kb <= CAMERA_DRAM_KIB else "no",
                        note="from bench/reference/camera-results.csv (paper's camera rows)"))
    return out


def row_order(r):
    s = SYS_ORDER.index(r["system"]) if r["system"] in SYS_ORDER else 99
    z = SIZE_ORDER.index(r["size"]) if r["size"] in SIZE_ORDER else 99
    return (s, r["phase"], z)


def run_board_mode(a, here):
    out_path = a.out or (here / "reference" / "camera-board.csv")
    logs = a.logs or sorted((here / "results" / "camera-board").glob("*.log"))
    if not logs:
        sys.exit("camera_arm_csv.py --board: no logs")
    n1_by_key = load_n1_evidence(a.n1_csv)
    parsed = parse_logs(logs)
    rows = [summarize_board(k, rs, n1_by_key) for k, rs in parsed.items()]
    rows += c2pa_totals_board(rows, n1_by_key)
    present = {(r["system"], r["phase"], r["size"]) for r in rows}
    rows += board_unfit_rows(n1_by_key, present)
    rows.sort(key=row_order)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=BOARD_COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out_path} ({len(rows)} rows)")
    fmt = "{:<14} {:<16} {:<7} {:<4} {:>10} {:>10} {:>5} {:>4} {:>10}"
    print(fmt.format("system", "phase", "size", "meas", "Board (s)", "Brd MiB", "IPC", "fits", "N1 MiB"))
    for r in rows:
        brss = f"{int(r['board_rss_kb']) / 1024:.1f}" if r["board_rss_kb"] != "" else ""
        nrss = f"{int(r['n1_rss_kb']) / 1024:.1f}" if r["n1_rss_kb"] != "" else ""
        print(fmt.format(r["system"], r["phase"], r["size"], r["measured"], r["board_seconds"],
                         brss, r["ipc"], r["fits_512mb"], nrss))


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="*", type=Path)
    ap.add_argument("--board", action="store_true",
                    help="Parse RK3308B board logs -> baselines/reference/camera-board.csv (no R_cyc projection)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--stele", type=Path, default=here.parent / "bench" / "reference" / "camera-results.csv")
    ap.add_argument("--n1-csv", type=Path, default=here / "reference" / "camera-arm.csv",
                    help="N1 reference CSV supplying peak RSS evidence for non-fitting systems in --board mode")
    a = ap.parse_args()

    if a.board:
        run_board_mode(a, here)
        return

    out_path = a.out or (here / "reference" / "camera-arm.csv")
    logs = a.logs or sorted((here / "results" / "camera-arm").glob("*.log"))
    if not logs:
        sys.exit("camera_arm_csv.py: no logs")
    rows = [summarize(k, rs) for k, rs in parse_logs(logs).items()]
    rows += c2pa_totals(rows)
    rows.sort(key=row_order)
    rows += stele_rows(a.stele)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out_path} ({len(rows)} rows)")
    fmt = "{:<14} {:<16} {:<7} {:>10} {:>9} {:>5} {:<12} {:>9} {:>17} {:>4}"
    print(fmt.format("system", "phase", "size", "N1 (s)", "RSS MiB", "IPC", "R_cyc", "A35 (s)", "A35 range (s)", "fits"))
    for r in rows:
        rss = f"{int(r['n1_rss_kb']) / 1024:.1f}" if r["n1_rss_kb"] != "" else ""
        rng = f"{r['a35_seconds_lo']}-{r['a35_seconds_hi']}" if r["a35_seconds_lo"] else ""
        print(fmt.format(r["system"], r["phase"], r["size"], r["n1_seconds"], rss, r["ipc"], r["rcyc_kind"],
                         r["a35_seconds_point"], rng, r["fits_512mb"]))


if __name__ == "__main__":
    main()
