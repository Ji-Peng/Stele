#!/usr/bin/env python3
"""Generate every result number quoted by the Stele paper from the reference CSVs.

Usage:
  make_paper_numbers.py --out DIR [--check] [--editor CSV] [--new-edits CSV] [--phone CSV]
                        [--mac CSV] [--camera-baselines CSV] [--fresh-editor CSV --fresh-as head512|head2]

Inputs (paths relative to the crate root, overridable by flags):
  bench/reference/editor-results.csv    editor prove/verify/size/RSS medians; rows are keyed by
                                        (tier, host, threads, zk, edit, MP); threads are hardware
                                        threads (SMT2: cores = threads / 2)
  bench/reference/editor-results-new-edits.csv
                                        additional edits (rotations, 4x/8x downscale, crop
                                        compositions, monotone tone curves) at 8 cores / 16 threads
                                        in one CCD on three tiers (AVX-512 and the AVX2 build on
                                        EPYC 9755, AVX2 on EPYC 7763; collected by collect_results.py
                                        from the raw logs in bench/reference/raw/)
  bench/reference/phone-results.csv     Android phone verifier tier (Pixel 8a, Pixel 10; ZK,
                                        pinned 1T big-core and all-core keyed verify; collect_phone.py)
  bench/reference/editor-results-mac-m4pro.csv
                                        the same columns for an Apple M4 Pro laptop (macOS, no SMT;
                                        threads = cores); feeds only tab-mac.tex, which the paper
                                        does not use
  bench/reference/editor-results-epyc9755-2c7558fa.csv
                                        ZK rows on the headline EPYC 9755 cores at the Mac's code
                                        version (tier avx512-2c7558fa), used only for tab-mac.tex
  bench/reference/camera-results.csv    camera signer measured on the 4x Cortex-A35 RK3308B board
                                        (1.104 GHz; 1 and 4 threads, AES CE and no-CE, non-ZK and ZK)
  bench/reference/camera-decode.csv     canonical JPEG decode measured on the RK3308B board
                                        (1-core stock djpeg and 2/4-core restart-band decoder;
                                        scripts/artifact/collect_decode.py)
  bench/reference/camera-signer.csv     streaming-signer working memory (bytes) per camera geometry
                                        (scripts/artifact/collect_camera.py --signer)
  baselines/reference/summary.csv       reproduced prior systems
  baselines/reference/camera-board.csv  camera phase of every baseline and of the stock C2PA signer
                                        measured on the RK3308B board (baselines/camera_arm_csv.py
                                        --board); non-fitting systems (> 512 MiB) keep their
                                        Neoverse-N1 peak RSS (n1_rss_kb) as evidence
  bench/reference/real-image.csv        real C2PA captures vs pseudo-random frames
                                        (scripts/artifact/collect_real_image.py)
  bench/reference/proof-breakdown.csv   per-component proof sizes (scripts/artifact/proof_breakdown.py)
  bench/reference/camera-ablation.csv   camera ablation on the RK3308B board
                                        (scripts/artifact/collect_camera_ablation.py)
  bench/reference/profiles-dump.json    profile parameters (`stele_profiles dump`); protocol
                                        constants via scripts/artifact/paper_constants.py
  bench/reference/profiles-ledger.txt   knowledge-error ledger of the additional edits and real
                                        captures (`stele_profiles ledger all`)

Outputs:
  DIR/stele-numbers.tex                 \\newcommand macros for numbers quoted in prose
                                        and the coordinate lists of the scaling figure
  DIR/tab-intro.tex                     data rows of the key-results table of the introduction
  DIR/tab-camera.tex                    data rows of the camera table (12 and 30 MP, CE and no-CE:
                                        1C, 4C, 4C ZK with overhead, 4C capture incl. band decode)
  DIR/tab-headline.tex                  data rows of the 12 and 30 MP edit table (7 edits, proofs in KB)
  DIR/tab-scaling.tex                   data rows of the core-scaling table (prove s at 1-16 cores)
  DIR/tab-res-scaling.tex               prove s and peak RSS at 1, 12 and 30 MP (Stele, baselines)
  DIR/tab-baselines.tex                 data rows of the prior-system comparison table
  DIR/tab-camera-baselines.tex          data rows of the camera-side comparison on the RK3308B board
                                        (system, camera step, board s at 12 and 30 MP, peak RAM at
                                        30 MP, fits in 512 MiB; non-fitting systems show N1 RAM)
  DIR/tab-real.tex                      data rows of the real-capture table
  DIR/tab-new-edits.tex                 data rows of the additional-edits table (12 and 30 MP ZK)
  DIR/tab-phone.tex                     data rows of the Android phone verifier table (12 and 30 MP ZK)
  DIR/tab-mac.tex                       data rows of an Apple M4 Pro table (not used by the paper)
  DIR/tab-arity.tex                     data rows of tab:app-arity (arities, M_ck, K-hat)

Editor configurations (tier, host, threads):
  HEAD512  avx512    epyc9755  16   headline, 8 cores in one CCD (EPYC 9755), 1/3/12/30 MP
  HEAD2    avx2      epyc7763  16   headline AVX2 tier (EPYC 7763), 12/30 MP
  ISA      avx2-isa  epyc9755  16   AVX2-only build on the HEAD512 core, 30 MP crop and blur
  SEC      avx512    epyc9755  32   secondary, 16 cores over two CCDs, 12/30 MP
  scaling  avx512    epyc9755  2,4,8,16,32  (1-16 cores), 30 MP crop/gray/blur, ZK and non-ZK
  MAC      apple     applem4pro  8   M4 Pro on its 8 performance cores, 12/30 MP (tab-mac.tex only)
  MACALL   apple     applem4pro  12  the same chip on all 12 cores (tab-mac.tex only)
  MACSCALE apple     applem4pro  1,2,4,8,12  30 MP crop/gray/blur (tab-mac.tex only)
Every macro, including those that compare Stele against the baselines (ratios, baseline-table
Stele rows), uses its headline configuration: the baselines ran on the same 8 EPYC 9755 cores.

--fresh-editor replays the editor tables from a reviewer's own run: every row of that CSV (written
by scripts/artifact/collect_results.py from scripts/artifact/full.sh logs) takes the place of the
headline AVX-512 configuration (--fresh-as head512, default) or of the headline AVX2 configuration
(--fresh-as head2), whatever CPU and thread count it ran on; all other configurations keep the
reference rows. The CSV must hold one (tier, host, threads) configuration.

Without --check a missing CSV row is rendered as a bold "??" and reported on
stderr; with --check the script exits with status 1 before writing anything. The same holds
for inconsistent inputs: every camera-board.csv row used must match its measured and fits_512mb
flags against its recorded peak RSS (512 MiB limit), stock C2PA totals must equal SHA-256 plus
ECDSA P-256, and any stele rows present in camera-board.csv must agree with camera-results.csv.
Python 3 standard library only.
"""

import argparse
import csv
import decimal
import math
import sys
from pathlib import Path

import paper_constants

CRATE = Path(__file__).resolve().parents[2]

CAMERA_DRAM_MIB = 512.0

EDITS = ["crop", "gray", "blur", "resize", "redact", "crop_redact", "downscale2x"]
EDIT_LABEL = {
    "crop": "Crop",
    "gray": "Grayscale",
    "blur": "$3{\\times}3$ blur",
    "resize": "Resize $1080\\text{p}$",
    "redact": "Redact",
    "crop_redact": "Crop+redact",
    "downscale2x": "$2{\\times}$ downscale",
}
SCALE_EDITS = [("crop", "Crop"), ("gray", "Gray"), ("blur", "Blur")]
SCALE_CORES = (1, 2, 4, 8, 16)

# Editor configurations: (tier, host, hardware threads).
HEAD512 = ("avx512", "epyc9755", 16)
HEAD2 = ("avx2", "epyc7763", 16)
ISA = ("avx2-isa", "epyc9755", 16)
SEC = ("avx512", "epyc9755", 32)
BASE = HEAD512  # baseline comparison: the baselines ran on the same 8 cores (16T, one CCD)
MAC = ("apple", "applem4pro", 8)  # MacBook Pro, Apple M4 Pro: 8 threads on the 8 performance cores
MACALL = ("apple", "applem4pro", 12)  # all 12 cores (8 performance + 4 efficiency)
# The Mac ran code 2c7558fa; its EPYC reference is the same code on the headline EPYC 9755 cores.
MACREF = ("avx512-2c7558fa", "epyc9755", 16)
MAC_SCALE_THREADS = (1, 2, 4, 8, 12)


def MACSCALE(threads):
    return ("apple", "applem4pro", threads)


def SCALE(cores):
    return ("avx512", "epyc9755", 2 * cores)

SELECTION_EDITS = ["crop", "redact", "crop_redact"]
GEOMETRY_MP = {(1000, 1000): 1, (2048, 1536): 3, (4000, 3000): 12, (6000, 5000): 30}
MP_WORD = {1: "One", 3: "Three", 12: "Twelve", 30: "Thirty"}

HEADER = r"""%% Generated by scripts/artifact/make_paper_numbers.py; do not edit by hand.
%%
%% Sources: bench/reference/editor-results.csv, bench/reference/camera-results.csv,
%% bench/reference/camera-decode.csv (medians of 5 runs after 1 warm-up),
%% baselines/reference/summary.csv (one run per row; baseline runs take minutes to hours),
%% bench/reference/real-image.csv (medians of 5, or 3 for the 60 MP and
%% 4:2:2 captures), baselines/reference/camera-board.csv (camera phases measured on the
%% RK3308B 4x Cortex-A35 @ 1.104 GHz board), bench/reference/proof-breakdown.csv (serializer
%% sizes), and bench/reference/profiles-dump.json (protocol constants, \StKs* macros).
%%
%% Units: times in s; proofs in KB = 10^3 B (MB = 10^6 B); editor and baseline
%% memory in GiB (baseline peak_rss_kb / 1024^2); camera memory in MiB.
%%
%% Camera measurements: direct RK3308B board runs (4x Cortex-A35 @ 1.104 GHz, 487 MiB RAM,
%% no swap; never projected or scaled). AES CE is primary, no-CE is the upper bound.
%% Commitment macros (StCap*) use 4-core ZK with AES CE; capture totals (StCamTotal*) add
%% 4-core restart-band JPEG decode and 4-core ZK commitment.
%%
%% Editor configurations (tier, host, hardware threads; SMT2, cores = threads / 2):
%%   headline avx512 = epyc9755 16T (8 cores, one CCD); headline avx2 = epyc7763 16T;
%%   ISA-only = epyc9755 16T AVX2-only build; secondary (St*Sec*) = epyc9755 32T (16 cores);
%%   scaling (St*Scale*, StFigScale*) = epyc9755 2-32T; baseline comparison = headline avx512.
%%   @ONEMP_NOTE@
%%   Laptop tier (StMac*, tab-mac) = Apple M4 Pro (bench/reference/editor-results-mac-m4pro.csv;
%%   no SMT, threads = cores): 8T on the performance cores (headline), 12T = all cores, 1-12T scaling.
%%   Its Rel. column and StMacZkSpeedup compare with the EPYC 9755 headline cores running the Mac's
%%   code version 2c7558fa (bench/reference/editor-results-epyc9755-2c7558fa.csv).
%%   Every macro uses its headline configuration; the baselines (baselines/reference/summary.csv)
%%   ran on the same 8 EPYC 9755 cores (16T, one CCD), so StRatio* pair them with headline avx512.
%%
%% Ratio pairing rule (speedup = baseline / Stele, memory = baseline GiB / Stele GiB):
%%   * Matched pairs: same edit and same nominal size ("30MP" for every system,
%%     HyperVerITAS's 30 MP is a 4000x7500 image zero-padded to its 2^25-pixel
%%     domain; VerITAS Mode 2's is 6000x5000).
%%   * Same hardware: every baseline row and every Stele row ran on 8 EPYC 9755 cores (16T,
%%     one CCD).
%%   * VerITAS Mode 1 proves only its hash bridge; it is paired with each of the seven
%%     Stele ZK edits at the same size, and the ratio range spans those seven pairs.
%%   * Ranges report the minimum and maximum over the pairs named by the macro.
%%   * "Exceeds the camera DRAM" ratios divide by 512 MiB and round down.
%%
%% Camera-side comparison (StCamBase*, StCamCtwopa*, StCamNoFit*, tab-camera-baselines):
%%   Direct RK3308B board measurements from baselines/reference/camera-board.csv. Variants:
%%   VerITAS Mode 1 on 4 threads, native Rust TilesProof and VIMz hashes, stock C2PA with
%%   SHA-256 extensions (and portable SHA-256 no-CE). Systems exceeding 512 MiB on Neoverse-N1
%%   (VerITAS Mode 2, HyperVerITAS) are recorded with measured=no, fits_512mb=no and their N1
%%   peak RSS. Stele = StCap* (4-core ZK commitment, AES CE). "Fits" = peak RSS <= 512 MiB at
%%   both sizes; ratios = baseline board s / Stele board s over the fitting baselines.
"""


class Missing(Exception):
    pass


NAN = float("nan")


def num(x, nd, sign=False):
    """Format a number for LaTeX math mode with {,} thousands separators."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return r"\textbf{??}"
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    neg = s[0] in "+-"
    head, prefix = (s[1:], s[0]) if neg else (s, "")
    ip, _, fp = head.partition(".")
    if len(ip) > 3:
        groups = []
        while len(ip) > 3:
            groups.insert(0, ip[-3:])
            ip = ip[:-3]
        groups.insert(0, ip)
        ip = "{,}".join(groups)
    if prefix == "-":
        prefix = "-"
    return prefix + ip + ("." + fp if fp else "")


def rng(lo, hi, nd, sep="$--$"):
    a, b = num(lo, nd), num(hi, nd)
    return f"${a}$" if a == b else f"${a}{sep}{b}$"


class Data:
    def __init__(self, editor, camera, baselines, decode, signer, fresh=None, fresh_cfg=None, mac=None, cambase=None,
                 macref=None):
        self.missing = []
        self.mismatch = []
        self.signer = list(csv.DictReader(open(signer, newline="")))
        self.decode = {(int(r["mp"]), int(r["threads"])): r for r in csv.DictReader(open(decode, newline=""))}
        self.editor = {}
        for path in (editor, mac, macref):
            if path is None:
                continue
            for r in csv.DictReader(open(path, newline="")):
                mp = GEOMETRY_MP.get((int(r["w"]), int(r["h"])))
                if mp is None:
                    continue
                key = (r["tier"], r["host"], int(r["threads"]), int(r["zk"]), r["edit"], mp)
                if key in self.editor:
                    sys.exit(f"make_paper_numbers: editor row {key} appears twice ({path.name})")
                self.editor[key] = r
        self.fresh_note = None
        if fresh is not None:
            rows = list(csv.DictReader(open(fresh, newline="")))
            cfgs = {(r["tier"], r["host"], r["threads"]) for r in rows}
            if len(cfgs) != 1:
                sys.exit(f"make_paper_numbers: --fresh-editor must hold one (tier, host, threads) configuration, found {sorted(cfgs)}")
            n = 0
            for r in rows:
                mp = GEOMETRY_MP.get((int(r["w"]), int(r["h"])))
                if mp is not None:
                    self.editor[(*fresh_cfg, int(r["zk"]), r["edit"], mp)] = r
                    n += 1
            t, h, th = cfgs.pop()
            self.fresh_note = (f"%% Fresh run: {n} rows of {fresh.name} ({t}, {h}, {th} threads) replace the "
                               f"{'/'.join(map(str, fresh_cfg))} reference rows.\n")
        self.camera = {}
        for r in csv.DictReader(open(camera, newline="")):
            key = (int(r["mp"]), int(r["aes_ce"]), int(r["zk"]), int(r["threads"]))
            self.camera[key] = r
        self.base = {}
        for r in csv.DictReader(open(baselines, newline="")):
            self.base[(r["system"], r["edit"], r["size"], r["phase"])] = r
        self.cambase = {}
        for r in csv.DictReader(open(cambase, newline="")) if cambase is not None else ():
            key = (r["system"], r["phase"], r["size"])
            if key in self.cambase:
                sys.exit(f"make_paper_numbers: camera-baseline row {key} appears twice ({cambase.name})")
            self.cambase[key] = r

    # --- editor -------------------------------------------------------------
    def ed(self, cfg, zk, edit, mp, col):
        r = self.editor.get((*cfg, zk, edit, mp))
        if r is None:
            self.missing.append(f"editor {'/'.join(map(str, cfg))} zk={zk} {edit} {mp}MP")
            return NAN
        return float(r[col])

    def onemp_note(self):
        """Header comment on the repetition count of the 1 MP rows (resolution-scaling table)."""
        reps = sorted({r["reps"] for k, r in self.editor.items() if k[-1] == 1})
        if reps and all(x != "5" for x in reps):
            return (f"1 MP rows: medians of {'/'.join(reps)}, because ZK proofs under 0.2 s vary by up to 2x "
                    f"between jobs (rejection sampler)")
        return f"1 MP rows: medians of {'/'.join(reps) or '?'} repetitions, as for every other editor row"

    def ed_all(self, cfg, zk, mps, col, edits=EDITS):
        return [self.ed(cfg, z, e, mp, col) for z in zk for mp in mps for e in edits]

    # --- camera -------------------------------------------------------------
    def cam(self, mp, ce, zk, threads, col="median_s"):
        r = self.camera.get((mp, ce, zk, threads))
        if r is None:
            self.missing.append(f"camera {mp}MP aes_ce={ce} zk={zk} threads={threads}")
            return NAN
        return float(r[col])

    def dec(self, mp, col, threads=4):
        r = self.decode.get((mp, threads))
        if r is None or r[col] in ("", "NA"):
            self.missing.append(f"camera decode {mp}MP threads={threads} {col}")
            return NAN
        return float(r[col])

    def dec_s(self, mp, threads=4):
        """Board decode wall time (median_s): threads=1 is stock djpeg, threads=2/4 restart bands."""
        return self.dec(mp, "median_s", threads)

    def dec_rss_mib(self, mp, threads=4):
        return self.dec(mp, "peak_rss_kb", threads) / 1024.0

    # --- baselines ----------------------------------------------------------
    def bl(self, system, edit, size, phase, col):
        r = self.base.get((system, edit, size, phase))
        if r is None or r[col] in ("", "NA"):
            self.missing.append(f"baseline {system} {edit} {size} {phase} {col}")
            return NAN
        return float(r[col])

    def bl_gib(self, system, edit, size, phase="prove"):
        return self.bl(system, edit, size, phase, "peak_rss_kb") / 1024.0**2

    def bl_mib(self, system, edit, size, phase="camera"):
        return self.bl(system, edit, size, phase, "peak_rss_kb") / 1024.0

    # --- camera phases on the RK3308B board (camera-board.csv) --------------
    def cbrow(self, system, phase, size):
        r = self.cambase.get((system, phase, size))
        if r is None:
            self.missing.append(f"camera-baseline {system} {phase} {size}")
        return r

    def cb(self, system, phase, size, col):
        r = self.cbrow(system, phase, size)
        if r is None or r[col] in ("", "NA"):
            if r is not None:
                self.missing.append(f"camera-baseline {system} {phase} {size} {col}")
            return NAN
        return float(r[col])

    def cb_measured(self, system, phase, size):
        r = self.cbrow(system, phase, size)
        return None if r is None else r["measured"] == "yes"

    def cb_rss_mib(self, system, phase, size):
        """Return (peak_rss_mib, is_n1_evidence) for a camera-board.csv row."""
        r = self.cbrow(system, phase, size)
        if r is None:
            return NAN, False
        if r["measured"] == "yes":
            return self.cb(system, phase, size, "board_rss_kb") / 1024.0, False
        return self.cb(system, phase, size, "n1_rss_kb") / 1024.0, True


def coords(points, nd=2):
    """pgfplots coordinate list "(x,y) ..." (nan for a missing point)."""
    return " ".join(f"({x},{'nan' if math.isnan(y) else f'{y:.{nd}f}'})" for x, y in points)


def mn(xs):
    xs = list(xs)
    return NAN if any(math.isnan(x) for x in xs) else min(xs)


def mx(xs):
    xs = list(xs)
    return NAN if any(math.isnan(x) for x in xs) else max(xs)


def r2(x):
    """Round to the two decimals printed in the tables, so quoted ratios match the table cells."""
    return x if math.isnan(x) else float(f"{x:.2f}")


def build(d):
    macros = []  # (name, text, comment)

    def m(name, value, nd, comment, sign=False):
        assert name.isalpha(), name
        macros.append((name, num(value, nd, sign), comment))

    def mr(name, values, nd, comment):
        m(name + "Min", mn(values), nd, comment + " (min)")
        m(name + "Max", mx(values), nd, comment + " (max)")

    # ------------------------------------------------------------------ camera
    for mp in (12, 30):
        w = MP_WORD[mp]
        for ce, tag in ((1, "Ce"), (0, "NoCe")):
            t = d.cam(mp, ce, 0, 4)
            tz = d.cam(mp, ce, 1, 4)
            t1 = d.cam(mp, ce, 0, 1)
            tz1 = d.cam(mp, ce, 1, 1)
            m(f"StCam{w}{tag}", t, 2, f"A35 board 4C non-ZK {mp} MP aes_ce={ce} (s)")
            m(f"StCam{w}{tag}Fine", t, 3, f"A35 board 4C non-ZK {mp} MP aes_ce={ce} (s, 3 digits)")
            m(f"StCamZk{w}{tag}", tz, 2, f"A35 board 4C ZK {mp} MP aes_ce={ce} (s)")
            m(f"StCamZk{w}{tag}Fine", tz, 3, f"A35 board 4C ZK {mp} MP aes_ce={ce} (s, 3 digits)")
            m(f"StCamZkOvh{w}{tag}", (tz / t - 1) * 100, 1, f"ZK camera overhead {mp} MP aes_ce={ce} (%)", sign=True)
            m(f"StCam{w}{tag}OneCore", t1, 2, f"A35 board 1C non-ZK {mp} MP aes_ce={ce} (s)")
            m(f"StCamZk{w}{tag}OneCore", tz1, 2, f"A35 board 1C ZK {mp} MP aes_ce={ce} (s)")
            m(f"StCam{w}{tag}Scaling", t1 / t, 2, f"A35 board 1C/4C scaling, non-ZK {mp} MP aes_ce={ce}")
        m(f"StCap{w}", d.cam(mp, 1, 1, 4), 2, f"A35 board 4C ZK commitment {mp} MP with AES CE (s)")
        m(f"StCap{w}NoCe", d.cam(mp, 0, 1, 4), 2, f"A35 board 4C ZK commitment {mp} MP without AES CE (s)")
        rss = max(d.cam(mp, ce, zk, th, "peak_rss_mib") for ce in (0, 1) for zk in (0, 1) for th in (1, 4))
        m(f"StCamRss{w}", rss, 1, f"A35 board camera peak RSS {mp} MP incl. frame (MiB)")
        m(f"StCamRss{w}Pct", rss / CAMERA_DRAM_MIB * 100, 1, f"A35 board camera peak RSS {mp} MP as % of 512 MiB")
    for mp, w in ((12, "Twelve"), (30, "Thirty")):
        t4 = d.dec_s(mp, 4)
        t1 = d.dec_s(mp, 1)
        m(f"StDec{w}", t4, 2, f"A35 board canonical JPEG decode {mp} MP, 4 cores, restart bands (s)")
        m(f"StDec{w}OneCore", t1, 2, f"A35 board canonical JPEG decode {mp} MP, 1 core, djpeg (s)")
        m(f"StDec{w}Scaling", t1 / t4, 2, f"A35 board decode 1C/4C scaling {mp} MP")
        m(f"StDec{w}Mb", d.dec(mp, "jpeg_bytes", 4) / 1e6, 1, f"decoded JPEG size {mp} MP (MB)")
        m(f"StDecRss{w}", d.dec_rss_mib(mp, 4), 1, f"A35 board 4-core decode peak RSS {mp} MP (MiB)")
        m(f"StDecRss{w}OneCore", d.dec_rss_mib(mp, 1), 1, f"A35 board 1-core djpeg peak RSS {mp} MP (MiB)")
        m(f"StCamTotal{w}", t4 + d.cam(mp, 1, 1, 4), 2,
          f"A35 board 4-core capture (band decode + ZK commitment, CE) {mp} MP (s)")
        m(f"StCamTotal{w}NoCe", t4 + d.cam(mp, 0, 1, 4), 2,
          f"A35 board 4-core capture (band decode + ZK commitment, no CE) {mp} MP (s)")
    sig = {int(r["signer_state_bytes"]) for r in d.signer}
    if len(sig) != 1:
        sys.exit(f"make_paper_numbers: camera-signer.csv holds several signer states {sorted(sig)}")
    sig = sig.pop()
    m("StSignerStateBytes", sig, 0, "streaming signer working memory (B), every camera geometry")
    m("StSignerStateKiB", sig / 1024, 1, "streaming signer working memory (KiB)")
    m("StDecIpc", d.dec(30, "ipc", 1), 2, "A35 board decode IPC, 30 MP, 1 core (djpeg)")
    m("StDecIpcTwelve", d.dec(12, "ipc", 1), 2, "A35 board decode IPC, 12 MP, 1 core (djpeg)")
    m("StCamIpc", d.cam(30, 1, 0, 4, "ipc"), 2, "A35 board commitment IPC, 30 MP CE (4 cores)")
    m("StCamIpcNoCeTwelve", d.cam(12, 0, 0, 4, "ipc"), 2, "A35 board commitment IPC, 12 MP no-CE (4 cores)")
    m("StCamIpcNoCeThirty", d.cam(30, 0, 0, 4, "ipc"), 2, "A35 board commitment IPC, 30 MP no-CE (4 cores)")
    mr("StCamNoCeOvh", [(d.cam(mp, 0, 0, 4) / d.cam(mp, 1, 0, 4) - 1) * 100 for mp in (12, 30)], 0,
       "no-CE overhead over CE, 4C non-ZK, 12 and 30 MP (%)")

    # ------------------------------------------------------------------ editor
    A5, A2 = HEAD512, HEAD2
    for mp in (3, 12, 30):
        w = MP_WORD[mp]
        mr(f"StProve{w}", d.ed_all(A5, [0], [mp], "prove_s"), 2, f"avx512 non-ZK prove {mp} MP, seven edits (s)")
        mr(f"StRss{w}", d.ed_all(A5, [0], [mp], "peak_rss_gib"), 2, f"avx512 non-ZK RSS {mp} MP (GiB)")
        mr(f"StZkProve{w}", d.ed_all(A5, [1], [mp], "prove_s"), 2, f"avx512 ZK prove {mp} MP, seven edits (s)")
        mr(f"StZkRss{w}", d.ed_all(A5, [1], [mp], "peak_rss_gib"), 2, f"avx512 ZK RSS {mp} MP (GiB)")
    mr("StZkProve", d.ed_all(A5, [1], [12, 30], "prove_s"), 2, "avx512 ZK prove, 12 and 30 MP (s)")
    mr("StZkRss", d.ed_all(A5, [1], [12, 30], "peak_rss_gib"), 2, "avx512 ZK RSS, 12 and 30 MP (GiB)")
    mr("StZkProofKb", [b / 1e3 for b in d.ed_all(A5, [1], [12, 30], "proof_bytes")], 0, "ZK proof, 12 and 30 MP (KB)")
    mr("StProofBytes", d.ed_all(A5, [0], [12, 30], "proof_bytes"), 0, "non-ZK proof, 12 and 30 MP (B)")
    mr("StZkProofBytes", d.ed_all(A5, [1], [12, 30], "proof_bytes"), 0, "ZK proof, 12 and 30 MP (B)")
    mr("StZkSelProveThirty", d.ed_all(A5, [1], [30], "prove_s", SELECTION_EDITS), 2,
       "avx512 ZK prove 30 MP, crop/redact/crop+redact (s)")
    for e, w in (("crop", "Crop"), ("gray", "Gray"), ("blur", "Blur")):
        m(f"StZk{w}ProveThirty", d.ed(A5, 1, e, 30, "prove_s"), 2, f"avx512 ZK {e} 30 MP prove (s)")
        m(f"StZk{w}RssThirty", d.ed(A5, 1, e, 30, "peak_rss_gib"), 2, f"avx512 ZK {e} 30 MP RSS (GiB)")
        m(f"StZk{w}VerifyThirty", d.ed(A5, 1, e, 30, "verify_s"), 2, f"avx512 ZK {e} 30 MP verify (s)")
    for mp in (12, 30):
        w = MP_WORD[mp]
        mr(f"StZkOvh{w}", [r2(d.ed(A5, 1, e, mp, "prove_s")) / r2(d.ed(A5, 0, e, mp, "prove_s")) for e in EDITS], 2,
           f"avx512 ZK/non-ZK prove ratio {mp} MP, from the two-decimal table cells")
        mr(f"StAvxZkProve{w}", d.ed_all(A2, [1], [mp], "prove_s"), 2, f"avx2 ZK prove {mp} MP (s)")
        mr(f"StVerify{w}", d.ed_all(A5, [0, 1], [mp], "verify_s"), 2, f"avx512 headline verify {mp} MP, both modes (s)")
        mr(f"StVk{w}", d.ed_all(A5, [0, 1], [mp], "verify_vk_1t_s"), 2, f"avx512 1T keyed verify {mp} MP, both modes (s)")
        mr(f"StZkVerify{w}", d.ed_all(A5, [1], [mp], "verify_s"), 2, f"avx512 headline verify {mp} MP, ZK (s)")
        mr(f"StZkVk{w}", d.ed_all(A5, [1], [mp], "verify_vk_1t_s"), 2, f"avx512 1T keyed verify {mp} MP, ZK (s)")
        mr(f"StNzVk{w}", d.ed_all(A5, [0], [mp], "verify_vk_1t_s"), 2, f"avx512 1T keyed verify {mp} MP, non-ZK (s)")
    mr("StZkOvhAvx", [r2(d.ed(A2, 1, e, mp, "prove_s")) / r2(d.ed(A2, 0, e, mp, "prove_s")) for mp in (12, 30) for e in EDITS], 2,
       "avx2 ZK/non-ZK prove ratio, 12 and 30 MP, from the two-decimal table cells")
    for zk, zw in ((0, ""), (1, "Zk")):
        for e, ew in (("crop", "Crop"), ("blur", "Blur")):
            for col, cw in (("prove_s", "Prove"), ("verify_s", "Verify"), ("verify_vk_1t_s", "Vk")):
                m(f"StIsa{zw}{ew}{cw}", d.ed(ISA, zk, e, 30, col), 2, f"AVX2-only build on EPYC 9755, {e} zk={zk} 30 MP {col}")
    mr("StIsaSpeedup", [d.ed(ISA, zk, e, 30, "prove_s") / d.ed(A5, zk, e, 30, "prove_s") for zk in (0, 1) for e in ("crop", "blur")], 1,
       "AVX-512 prove speedup over the AVX2-only build, same silicon")

    # ------------------------------------------------------------------ baselines
    M1, M2, HV = "veritas-mode1", "veritas-mode2", "hyperveritas"
    m("StMOneCamRssThirty", d.bl_mib(M1, "hash", "30MP"), 0, "VerITAS M1 camera RSS 30 MP (MiB)")
    for mp in (12, 30):
        w = MP_WORD[mp]
        s = f"{mp}MP"
        m(f"StMOneProve{w}", d.bl(M1, "hash", s, "prove", "seconds"), 2, f"VerITAS M1 prove {mp} MP (s)")
        m(f"StMOneProve{w}Coarse", d.bl(M1, "hash", s, "prove", "seconds"), 1, f"VerITAS M1 prove {mp} MP (s, 1 digit)")
        m(f"StMOneRss{w}", d.bl_gib(M1, "hash", s), 2, f"VerITAS M1 RSS {mp} MP (GiB)")
        m(f"StMOneRss{w}Coarse", d.bl_gib(M1, "hash", s), 1, f"VerITAS M1 RSS {mp} MP (GiB, 1 digit)")
        m(f"StMTwoCamRss{w}", d.cb_rss_mib(M2, "commit", s)[0] / 1024, 1, f"VerITAS M2 camera RSS {mp} MP, Neoverse-N1 (GiB)")
    m2c12 = d.cb_rss_mib(M2, "commit", "12MP")[0]
    m("StMTwoCamExceed", math.floor(m2c12 / CAMERA_DRAM_MIB) if not math.isnan(m2c12) else NAN,
      0, "VerITAS M2 12 MP camera RSS (Neoverse-N1) / 512 MiB (floor)")
    mr("StMTwoRssThirtyHeavy", [d.bl_gib(M2, e, "30MP") for e in ("blur", "grayscale")], 1, "VerITAS M2 30 MP blur/gray RSS (GiB)")
    m("StHVCamRssThirty", d.cb_rss_mib(HV, "commit", "30MP")[0] / 1024, 1, "HyperVerITAS camera RSS 30 MP, Neoverse-N1 (GiB)")
    mr("StHVRssThirty", [d.bl_gib(HV, e, "30MP") for e in ("crop", "grayscale")], 1, "HyperVerITAS 30 MP RSS (GiB)")
    mr("StHVProveThirty", [d.bl(HV, e, "30MP", "prove", "seconds") for e in ("crop", "grayscale")], 1, "HyperVerITAS 30 MP prove (s)")
    mr("StHVProofThirtyMb", [d.bl(HV, e, "30MP", "prove", "proof_bytes") / 1e6 for e in ("crop", "grayscale")], 0, "HyperVerITAS 30 MP proof (MB)")
    m("StHVCropVerifyThirty", d.bl(HV, "crop", "30MP", "verify", "seconds"), 1, "HyperVerITAS 30 MP crop verify (s)")
    m("StHVGrayVerifyThirty", d.bl(HV, "grayscale", "30MP", "verify", "seconds"), 1, "HyperVerITAS 30 MP gray verify (s)")
    cam_exceed = [d.cb_rss_mib(HV, "commit", "30MP")[0], d.cb_rss_mib(M2, "commit", "30MP")[0]]
    mr("StCamExceed", [math.floor(x / CAMERA_DRAM_MIB) if not math.isnan(x) else NAN for x in cam_exceed], 0,
       "HyperVerITAS / VerITAS M2 30 MP camera RSS over 512 MiB (floor)")
    vkb = [d.bl(M1, "hash", s, "prove", "proof_bytes") / 1e3 for s in ("12MP", "30MP")]
    vkb += [d.bl(M2, e, s, "prove", "proof_bytes") / 1e3 for s in ("12MP", "30MP") for e in ("crop", "resize", "blur", "grayscale")]
    mr("StVeritasProofKb", vkb, 0, "VerITAS M1 and M2 proof, 12 and 30 MP (KB)")
    mr("StVimzProofKb", [d.bl("vimz", e, s, "prove", "proof_bytes") / 1e3 for e, s in (("crop", "1MP"), ("grayscale", "1MP"), ("crop", "4K"))], 0,
       "VIMz proof, 1 MP and 4K (KB)")
    mr("StTilesProofKb", [d.bl("tilesproof", e, s, "prove", "proof_bytes") / 1e3 for e in ("crop", "grayscale", "resize") for s in ("12MP", "30MP")], 0,
       "TilesProof proof, 12 and 30 MP (KB)")
    tp = [d.bl("tilesproof", e, "12MP", "prove", "seconds") / 3600 for e in ("crop", "grayscale", "resize")]
    mr("StTilesHoursTwelve", tp, 2, "TilesProof 12 MP prove (h)")
    tp30 = [d.bl("tilesproof", e, "30MP", "prove", "seconds") / 3600 for e in ("crop", "grayscale", "resize")]
    mr("StTilesHoursThirty", tp30, 1, "TilesProof 30 MP prove (h)")

    # ------------------------------------------------------------------ ratios
    def stele(cfg, edit, mp, col):
        return d.ed(cfg, 1, edit, mp, col)

    hv_edits = (("crop", "crop"), ("gray", "grayscale"))
    hv_speed = {e: d.bl(HV, be, "30MP", "prove", "seconds") / stele(BASE, e, 30, "prove_s") for e, be in hv_edits}
    hv_rss = [d.bl_gib(HV, be, "30MP") / stele(BASE, e, 30, "peak_rss_gib") for e, be in hv_edits]
    hv_proof = [d.bl(HV, be, "30MP", "prove", "proof_bytes") / stele(BASE, e, 30, "proof_bytes") for e, be in hv_edits]
    hv_ver = [d.bl(HV, be, "30MP", "verify", "seconds") / stele(BASE, e, 30, "verify_s") for e, be in hv_edits]
    m("StRatioHVCropProve", hv_speed["crop"], 0, "HyperVerITAS / Stele ZK crop 30 MP prove")
    m("StRatioHVGrayProve", hv_speed["gray"], 0, "HyperVerITAS / Stele ZK gray 30 MP prove")
    mr("StRatioHVProve", list(hv_speed.values()), 0, "HyperVerITAS / Stele ZK 8C/16T 30 MP prove (crop, gray)")
    for e, be in hv_edits:
        w = "Crop" if e == "crop" else "Gray"
        m(f"StHV{w}ProveThirty", d.bl(HV, be, "30MP", "prove", "seconds"), 1, f"HyperVerITAS {be} 30 MP (padded to 2^25 px) prove (s)")
        m(f"StBaseZk{w}ProveThirty", stele(BASE, e, 30, "prove_s"), 2, f"Stele ZK {e} 30 MP prove, 8C/16T (s)")
    mr("StRatioHVRss", hv_rss, 0, "HyperVerITAS / Stele ZK 8C/16T 30 MP RSS")
    mr("StRatioHVProof", hv_proof, 0, "HyperVerITAS / Stele ZK 8C/16T 30 MP proof bytes")
    mr("StRatioHVVerify", hv_ver, 0, "HyperVerITAS / Stele ZK 8C/16T 30 MP verify")
    m1_t, m1_r = d.bl(M1, "hash", "30MP", "prove", "seconds"), d.bl_gib(M1, "hash", "30MP")
    m1_speed = [m1_t / stele(BASE, e, 30, "prove_s") for e in EDITS]
    m1_rss = [m1_r / stele(BASE, e, 30, "peak_rss_gib") for e in EDITS]
    mr("StRatioMOneProve", m1_speed, 0, "VerITAS M1 hash 30 MP / Stele ZK 8C/16T seven edits prove")
    mr("StRatioMOneRss", m1_rss, 0, "VerITAS M1 hash 30 MP / Stele ZK 8C/16T seven edits RSS")
    light = (("crop", "crop"), ("resize", "resize"))
    mr("StRatioMTwoLightProve", [d.bl(M2, be, "30MP", "prove", "seconds") / stele(BASE, e, 30, "prove_s") for e, be in light], 0,
       "VerITAS M2 30 MP crop/resize / Stele ZK 8C/16T prove")
    mr("StRatioMTwoLightRss", [d.bl_gib(M2, be, "30MP") / stele(BASE, e, 30, "peak_rss_gib") for e, be in light], 0,
       "VerITAS M2 30 MP crop/resize / Stele ZK 8C/16T RSS")
    # Mode 2's blur circuit blurs only a 1 MP window of the frame, so blur enters no ratio.
    heavy = (("TwelveGray", "gray", "grayscale", 12), ("ThirtyGray", "gray", "grayscale", 30))
    hp, hr = [], []
    for w, e, be, mp in heavy:
        p = d.bl(M2, be, f"{mp}MP", "prove", "seconds") / stele(BASE, e, mp, "prove_s")
        r = d.bl_gib(M2, be, f"{mp}MP") / stele(BASE, e, mp, "peak_rss_gib")
        hp.append(p)
        hr.append(r)
        m(f"StRatioMTwo{w}Prove", p, 0, f"VerITAS M2 {be} {mp} MP / Stele ZK 8C/16T prove")
        m(f"StRatioMTwo{w}Rss", r, 0, f"VerITAS M2 {be} {mp} MP / Stele ZK 8C/16T RSS")
    for e, w in (("crop", "Crop"), ("gray", "Gray")):
        m(f"StZk{w}ProofKbThirty", d.ed(A5, 1, e, 30, "proof_bytes") / 1e3, 0, f"avx512 ZK {e} 30 MP proof (KB)")

    mr("StRatioMTwoHeavyProve", hp, 0, "VerITAS M2 12 and 30 MP gray / Stele ZK 8C/16T prove")
    mr("StRatioMTwoHeavyRss", hr, 0, "VerITAS M2 12 and 30 MP gray / Stele ZK 8C/16T RSS")

    # ------------------------------------------------------------------ secondary: 16 cores
    for mp in (12, 30):
        w = MP_WORD[mp]
        for zk, zw, zl in ((0, "", "non-ZK"), (1, "Zk", "ZK")):
            mr(f"StSec{zw}Prove{w}", d.ed_all(SEC, [zk], [mp], "prove_s"), 2, f"EPYC 9755 16-core {zl} prove {mp} MP (s)")
            mr(f"StSec{zw}Verify{w}", d.ed_all(SEC, [zk], [mp], "verify_s"), 2, f"EPYC 9755 16-core {zl} verify {mp} MP (s)")
            mr(f"StSec{zw}Rss{w}", d.ed_all(SEC, [zk], [mp], "peak_rss_gib"), 2, f"EPYC 9755 16-core {zl} RSS {mp} MP (GiB)")
    for zk, zw, zl in ((0, "", "non-ZK"), (1, "Zk", "ZK")):
        mr(f"StSec{zw}SpeedupThirty",
           [d.ed(HEAD512, zk, e, 30, "prove_s") / d.ed(SEC, zk, e, 30, "prove_s") for e in EDITS], 2,
           f"EPYC 9755 8-core / 16-core prove speedup, {zl}, 30 MP")

    # ------------------------------------------------------------------ core scaling
    for zk, zw, zl in ((0, "", "non-ZK"), (1, "Zk", "ZK")):
        for e, ew in SCALE_EDITS:
            t1 = d.ed(SCALE(1), zk, e, 30, "prove_s")
            t8 = d.ed(SCALE(8), zk, e, 30, "prove_s")
            m(f"StScale{zw}{ew}Speedup", t1 / t8, 1, f"EPYC 9755 {zl} {e} 30 MP prove speedup, 1 to 8 cores")
            m(f"StScale{zw}{ew}Eff", t1 / t8 / 8 * 100, 0, f"EPYC 9755 {zl} {e} 30 MP parallel efficiency 1 to 8 cores (%)")
            macros.append((f"StFigScale{zw}{ew}Prove",
                           coords([(c, d.ed(SCALE(c), zk, e, 30, "prove_s")) for c in SCALE_CORES]),
                           f"scaling figure: epyc9755 {zl} {e} 30 MP prove (cores, s)"))

    # ------------------------------------------------------------------ laptop tier (Apple M4 Pro)
    for mp in (12, 30):
        w = MP_WORD[mp]
        mr(f"StMacZkProve{w}", d.ed_all(MAC, [1], [mp], "prove_s"), 2, f"M4 Pro 8P ZK prove {mp} MP, seven edits (s)")
        mr(f"StMacProve{w}", d.ed_all(MAC, [0], [mp], "prove_s"), 2, f"M4 Pro 8P non-ZK prove {mp} MP, seven edits (s)")
        mr(f"StMacZkRss{w}", d.ed_all(MAC, [1], [mp], "peak_rss_gib"), 2, f"M4 Pro 8P ZK RSS {mp} MP (GiB)")
        mr(f"StMacVk{w}", d.ed_all(MAC, [0, 1], [mp], "verify_vk_1t_s"), 2, f"M4 Pro 1T keyed verify {mp} MP, both modes (s)")
    mr("StMacZkProve", d.ed_all(MAC, [1], [12, 30], "prove_s"), 2, "M4 Pro 8P ZK prove, 12 and 30 MP (s)")
    # The paper states that the macOS proofs have the x86-64 sizes; keep that claim tied to the data.
    for cfg in (MAC, MACALL):
        for zk in (0, 1):
            for mp in (12, 30):
                for e in EDITS:
                    a, b = d.ed(cfg, zk, e, mp, "proof_bytes"), d.ed(A5, zk, e, mp, "proof_bytes")
                    if not (math.isnan(a) or math.isnan(b)) and a != b:
                        sys.exit(f"make_paper_numbers: {'/'.join(map(str, cfg))} zk={zk} {e} {mp} MP proof "
                                 f"{a:.0f} B differs from the x86-64 headline {b:.0f} B")
    m("StMacZkCropProveTwelve", d.ed(MAC, 1, "crop", 12, "prove_s"), 2, "M4 Pro 8P ZK crop 12 MP prove (s)")
    m("StMacZkBlurProveThirty", d.ed(MAC, 1, "blur", 30, "prove_s"), 2, "M4 Pro 8P ZK blur 30 MP prove (s)")
    m("StZkCropProveTwelve", d.ed(A5, 1, "crop", 12, "prove_s"), 2, "avx512 ZK crop 12 MP prove (s)")
    sp = [d.ed(MACREF, 1, e, mp, "prove_s") / d.ed(MAC, 1, e, mp, "prove_s") for mp in (12, 30) for e in EDITS]
    mr("StMacZkSpeedup", sp, 1, "avx512 8C/16T at the Mac's code 2c7558fa / M4 Pro 8P ZK prove, seven edits, 12 and 30 MP")
    gain = [(d.ed(MAC, zk, e, mp, "prove_s") / d.ed(MACALL, zk, e, mp, "prove_s") - 1) * 100
            for zk in (0, 1) for mp in (12, 30) for e in EDITS]
    m("StMacAllGainMax", mx(gain), 0, "M4 Pro all 12 cores vs 8P: largest prove-time gain, both modes, 12 and 30 MP (%)")
    m("StMacAllLossMax", -mn(gain), 0, "M4 Pro all 12 cores vs 8P: largest prove-time loss, both modes, 12 and 30 MP (%)")
    m("StMacAllSlower", sum(1 for g in gain if g < 0) if not any(math.isnan(g) for g in gain) else NAN, 0,
      "M4 Pro configurations (of 28) that are slower on all 12 cores than on 8P")
    for zk, zw, zl in ((0, "", "non-ZK"), (1, "Zk", "ZK")):
        for e, ew in SCALE_EDITS:
            t1 = d.ed(MACSCALE(1), zk, e, 30, "prove_s")
            t8 = d.ed(MACSCALE(8), zk, e, 30, "prove_s")
            m(f"StMacScale{zw}{ew}Speedup", t1 / t8, 1, f"M4 Pro {zl} {e} 30 MP prove speedup, 1 to 8 threads")
            m(f"StMacScale{zw}{ew}Eff", t1 / t8 / 8 * 100, 0, f"M4 Pro {zl} {e} 30 MP parallel efficiency 1 to 8 threads (%)")
    return macros


# ---------------------------------------------------------------------- tables
def tab_camera(d):
    rows = []
    for mp in (12, 30):
        w = f"${mp}\\,\\text{{MP}}$"
        dec4 = d.dec_s(mp, 4)
        for ce, lab in ((1, "CE"), (0, "No CE")):
            t1 = d.cam(mp, ce, 0, 1)
            t4 = d.cam(mp, ce, 0, 4)
            tz4 = d.cam(mp, ce, 1, 4)
            ovh = (tz4 / t4 - 1) * 100
            zk = f"${num(tz4, 3)}$ (${num(ovh, 1, sign=True)}\\%$)"
            tot = dec4 + tz4
            rows.append(f"    {w} & {lab} & ${num(t1, 2)}$ & ${num(t4, 3)}$ & {zk} & ${num(tot, 2)}$ \\\\")
    return rows


def tab_headline(d):
    rows = []
    for mp in (12, 30):
        first = True
        for e in EDITS:
            for zk, lab in ((0, "Non-ZK"), (1, "ZK")):
                c = [d.ed(HEAD512, zk, e, mp, k) for k in ("prove_s", "verify_s", "verify_vk_1t_s")]
                c += [d.ed(HEAD2, zk, e, mp, k) for k in ("prove_s", "verify_s", "verify_vk_1t_s")]
                cells = [f"${num(x, 2)}$" for x in c]
                cells.append(f"${num(d.ed(HEAD512, zk, e, mp, 'proof_bytes') / 1e3, 1)}$")
                cells.append(f"${num(d.ed(HEAD512, zk, e, mp, 'peak_rss_gib'), 2)}$")
                res = f"{mp}\\,MP" if first else ""
                first = False
                rows.append(f"    {res} & {EDIT_LABEL[e]} & {lab} & " + " & ".join(cells) + " \\\\")
    return rows


def tab_scaling(d):
    rows = []
    for e, ew in SCALE_EDITS:
        for zk, lab in ((0, "Non-ZK"), (1, "ZK")):
            t = [d.ed(SCALE(c), zk, e, 30, "prove_s") for c in SCALE_CORES]
            sp = d.ed(SCALE(1), zk, e, 30, "prove_s") / d.ed(SCALE(8), zk, e, 30, "prove_s")
            cells = [f"${num(x, 2)}$" for x in t] + [f"${num(sp, 1)}{{\\times}}$"]
            rows.append(f"    {EDIT_LABEL[e]} & {lab} & " + " & ".join(cells) + " \\\\")
    return rows


def tab_baselines(d):
    # (label, pq, size label, edit label, system, size key, edits, camera spec, digits)
    # camera spec: (system, phase) of baselines/reference/camera-board.csv, the camera step that
    # the camera-side comparison uses (fastest variant, measured on the RK3308B board); systems
    # that do not fit 512 MiB show OOM and their Neoverse-N1 peak RSS. None (1 MP rows, which
    # the camera-side comparison does not cover) shows a dash.
    # digits: (prove, verify, proof, rss); proof unit KB unless the system is HyperVerITAS (MB).
    E3 = ["crop", "grayscale", "resize"]
    E4 = ["crop", "resize", "blur", "grayscale"]
    TP, VZ, V1 = ("tilesproof", "hash-native"), ("vimz", "hash-native"), ("veritas-mode1", "hash-4t")
    V2, HVC = ("veritas-mode2", "commit"), ("hyperveritas", "commit")
    spec = [
        ("TilesProof~\\cite{MVVZ25}", "No ($100$)", "$1\\,\\text{MP}$", "$3$ edits", "tilesproof", "1MP", E3, None, (1, 1, 1, 1)),
        ("TilesProof", "No ($100$)", "$12\\,\\text{MP}$", "$3$ edits", "tilesproof", "12MP", E3, TP, (1, 1, 1, 1)),
        ("TilesProof", "No ($100$)", "$30\\,\\text{MP}$", "$3$ edits", "tilesproof", "30MP", E3, TP, (1, 1, 1, 1)),
        ("VIMz~\\cite{DEH25}", "No ($128$)", "$1\\,\\text{MP}$", "Crop, Gray", "vimz", "1MP", ["crop", "grayscale"], None, (1, 2, 1, 2)),
        ("VIMz", "No ($128$)", "$4\\text{K}$", "Crop", "vimz", "4K", ["crop"], VZ, (1, 2, 1, 2)),
        ("VerITAS M1~\\cite{DCB25}", "FRI ($72^{*}$)", "$12\\,\\text{MP}$", "Hash only", "veritas-mode1", "12MP", ["hash"], V1, (2, 2, 1, 2)),
        ("VerITAS M1", "FRI ($72^{*}$)", "$30\\,\\text{MP}$", "Hash only", "veritas-mode1", "30MP", ["hash"], V1, (2, 2, 1, 2)),
        ("VerITAS M2~\\cite{DCB25}", "FRI ($100^{*}$)", "$12\\,\\text{MP}$", "$4$ edits", "veritas-mode2", "12MP", E4, V2, (1, 2, 0, 1)),
        ("VerITAS M2", "FRI ($100^{*}$)", "$30\\,\\text{MP}$", "$4$ edits", "veritas-mode2", "30MP", E4, V2, (1, 2, 0, 1)),
        ("HyperVerITAS~\\cite{GMS26}", "Yes ($128$)", "$12\\,\\text{MP}$", "Crop, Gray", "hyperveritas", "12MP", ["crop", "grayscale"], HVC, (1, 1, 0, 1)),
        ("HyperVerITAS", "Yes ($128$)", "$30\\,\\text{MP}$", "Crop, Gray", "hyperveritas", "30MP", ["crop", "grayscale"], HVC, (1, 1, 0, 1)),
    ]
    rows = []
    for label, pq, size_l, edit_l, sysname, size, edits, camspec, (dp, dv, dpr, dr) in spec:
        meas = None if camspec is None else d.cb_measured(*camspec, size)
        if meas is None:
            cam = "--"
        elif meas:
            t = d.cb(*camspec, size, "board_seconds")
            cam = f"${num(t, cam_nd(t))}$ / {cam_rss_cell(d.cb_rss_mib(*camspec, size)[0])}"
        else:
            cam = f"OOM / {cam_rss_cell(d.cb_rss_mib(*camspec, size)[0])}"
        pv = [d.bl(sysname, e, size, "prove", "seconds") for e in edits]
        vv = [d.bl(sysname, e, size, "verify", "seconds") for e in edits]
        if sysname == "hyperveritas":
            pr = [d.bl(sysname, e, size, "prove", "proof_bytes") / 1e6 for e in edits]
            pu = "MB"
        else:
            pr = [d.bl(sysname, e, size, "prove", "proof_bytes") / 1e3 for e in edits]
            pu = "KB"
        rv = [d.bl_gib(sysname, e, size) for e in edits]
        proof = rng(mn(pr), mx(pr), dpr)[:-1] + f"\\,\\text{{{pu}}}$"
        rss = rng(mn(rv), mx(rv), dr)[:-1] + "\\,\\text{GiB}$"
        rows.append(f"    {label} & {pq} & {size_l} & {edit_l} & {cam} & {rng(mn(pv), mx(pv), dp)} & "
                    f"{rng(mn(vv), mx(vv), dv)} & {proof} & {rss} \\\\")
    for cfg, edits, edit_l in ((BASE, EDITS, "All $7$ edits"),):
        for mp in (12, 30):
            cap = d.cam(mp, 1, 1, 4) + d.dec_s(mp, 4)  # 4-core ZK commitment (CE) + 4-core band decode on board
            rss_cam = max(d.cam(mp, ce, zk, th, "peak_rss_mib") for ce in (0, 1) for zk in (0, 1) for th in (1, 4))
            cam = f"${num(cap, 2)}$ / ${num(rss_cam, 1)}\\,\\text{{MiB}}$"
            ed_mp = edits
            pv = d.ed_all(cfg, [1], [mp], "prove_s", edits=ed_mp)
            vv = d.ed_all(cfg, [1], [mp], "verify_s", edits=ed_mp)
            pr = [b / 1e3 for b in d.ed_all(cfg, [1], [mp], "proof_bytes", edits=ed_mp)]
            rv = d.ed_all(cfg, [1], [mp], "peak_rss_gib", edits=ed_mp)
            el = "Gray" if ed_mp == ("gray",) else edit_l
            proof = rng(mn(pr), mx(pr), 0)[:-1] + "\\,\\text{KB}$"
            rss = rng(mn(rv), mx(rv), 2)[:-1] + "\\,\\text{GiB}$"
            rows.append(f"    \\textbf{{\\sys (ZK)}} & \\textbf{{Yes ($132$)}} & ${mp}\\,\\text{{MP}}$ & {el} & {cam} & "
                        f"{rng(mn(pv), mx(pv), 2)} & {rng(mn(vv), mx(vv), 2)} & {proof} & {rss} \\\\")
    return rows


def tab_intro(d):
    """Headline Section 1 comparison across camera memory/time, prover time/RAM, proof size, and PQ."""
    rows = []

    def pfmt(vals):
        lo, hi = mn(vals), mx(vals)
        if hi >= 3600:
            return rng(lo / 3600, hi / 3600, 2)[:-1] + "\\,\\text{h}$"
        if hi >= 1500:
            return rng(lo / 60, hi / 60, 1)[:-1] + "\\,\\text{min}$"
        if hi >= 1000:
            return f"${num(lo, 1)}$--${num(hi, 0)}\\,\\text{{s}}$" if lo != hi else f"${num(lo, 0)}\\,\\text{{s}}$"
        nd = 1 if hi >= 10 else 2
        return rng(lo, hi, nd)[:-1] + "\\,\\text{s}$"

    spec = [
        ("TilesProof~\\cite{MVVZ25}", "No", "$30\\,\\text{MP}$ ($3$ edits)",
         ("tilesproof", "hash-native", "30MP"), "tilesproof", "30MP", ["crop", "grayscale", "resize"], 1),
        ("VIMz~\\cite{DEH25}", "No", "$4\\text{K}$ (crop)",
         ("vimz", "hash-native", "4K"), "vimz", "4K", ["crop"], 2),
        ("VerITAS M1~\\cite{DCB25}", "FRI", "$30\\,\\text{MP}$ (hash)",
         ("veritas-mode1", "hash-4t", "30MP"), "veritas-mode1", "30MP", ["hash"], 1),
        ("VerITAS M2~\\cite{DCB25}", "FRI", "$30\\,\\text{MP}$ ($4$ edits)",
         ("veritas-mode2", "commit", "30MP"), "veritas-mode2", "30MP", ["crop", "resize", "blur", "grayscale"], 1),
        ("HyperVerITAS~\\cite{GMS26}", "Yes", "$30\\,\\text{MP}$ (crop, gray)",
         ("hyperveritas", "commit", "30MP"), "hyperveritas", "30MP", ["crop", "grayscale"], 1),
    ]
    for label, pq, res_ed, (cs, cp, csz), sysname, size, edits, dr in spec:
        meas = d.cb_measured(cs, cp, csz)
        if meas is True:
            t_cam = d.cb(cs, cp, csz, "board_seconds")
            cam_t = f"${num(t_cam, cam_nd(t_cam))}\\,\\text{{s}}$"
            rss_mib, _ = d.cb_rss_mib(cs, cp, csz)
            cam_m = cam_rss_cell(rss_mib)
        else:
            cam_t = "OOM"
            cam_m = cam_rss_cell(d.cb_rss_mib(cs, cp, csz)[0])
        pv = [d.bl(sysname, e, size, "prove", "seconds") for e in edits]
        rv = [d.bl_gib(sysname, e, size) for e in edits]
        if sysname == "hyperveritas":
            pr = [d.bl(sysname, e, size, "prove", "proof_bytes") / 1e6 for e in edits]
            pu = "MB"
        else:
            pr = [d.bl(sysname, e, size, "prove", "proof_bytes") / 1e3 for e in edits]
            pu = "KB"
        proof = rng(mn(pr), mx(pr), 0)[:-1] + f"\\,\\text{{{pu}}}$"
        rss = rng(mn(rv), mx(rv), dr)[:-1] + "\\,\\text{GiB}$"
        rows.append(f"    {label} & {pq} & {res_ed} & {cam_t} & {cam_m} & {pfmt(pv)} & {rss} & {proof} \\\\")

    cap30 = d.cam(30, 1, 1, 4) + d.dec_s(30, 4)
    rss_cam30 = max(d.cam(30, ce, zk, th, "peak_rss_mib") for ce in (0, 1) for zk in (0, 1) for th in (1, 4))
    cam_t = f"${num(cap30, 2)}\\,\\text{{s}}$"
    cam_m = f"${num(rss_cam30, 1)}\\,\\text{{MiB}}$"
    for cfg in (HEAD512,):
        pv = d.ed_all(cfg, [1], [30], "prove_s")
        rv = d.ed_all(cfg, [1], [30], "peak_rss_gib")
        pr = [b / 1e3 for b in d.ed_all(cfg, [1], [30], "proof_bytes")]
        proof = rng(mn(pr), mx(pr), 0)[:-1] + "\\,\\text{KB}$"
        rss = rng(mn(rv), mx(rv), 2)[:-1] + "\\,\\text{GiB}$"
        rows.append(f"    \\textbf{{\\sys (ZK)}} & \\textbf{{Yes}} & $30\\,\\text{{MP}}$ ($7$ edits) & {cam_t} & {cam_m} & "
                    f"{pfmt(pv)} & {rss} & {proof} \\\\")
    return rows


def tab_res_scaling(d):
    """Exact prover time (s) and peak RSS (GiB) across 1--30 MP (replaces the log-log scaling plot)."""
    def cell(v):
        if v is None:
            return "--"
        nd = 2 if v < 10 else 1
        return f"${num(v, nd)}$"

    rows = []
    bl_rows = [
        ("TilesProof (crop)", "tilesproof", "crop", ["1MP", "12MP", "30MP"]),
        ("VIMz (crop)\\textsuperscript{a}", "vimz", "crop", ["1MP", "4K", None]),
        ("VerITAS M1 (hash)", "veritas-mode1", "hash", ["1MP", "12MP", "30MP"]),
        ("VerITAS M2 (gray)", "veritas-mode2", "grayscale", ["1MP", "12MP", "30MP"]),
        ("HyperVerITAS (gray)\\textsuperscript{b}", "hyperveritas", "grayscale", ["1MP", "12MP", "30MP"]),
    ]
    for label, sysname, edit, sizes in bl_rows:
        cells = []
        for s in sizes:
            if s is None:
                cells += ["--", "--"]
            else:
                cells += [cell(d.bl(sysname, edit, s, "prove", "seconds")), cell(d.bl_gib(sysname, edit, s))]
        rows.append(f"    {label} & " + " & ".join(cells) + " \\\\")
    for label, edit in (("\\textbf{\\sys ZK (blur)}", "blur"),
                        ("\\textbf{\\sys ZK (crop)}", "crop")):
        cells = []
        for mp in (1, 12, 30):
            cells += [cell(d.ed(BASE, 1, edit, mp, "prove_s")), cell(d.ed(BASE, 1, edit, mp, "peak_rss_gib"))]
        rows.append(f"    {label} & " + " & ".join(cells) + " \\\\")
    return rows


def tab_mac(d):
    rows = []
    for mp in (12, 30):
        first = True
        for e in EDITS:
            pz, pn = d.ed(MAC, 1, e, mp, "prove_s"), d.ed(MAC, 0, e, mp, "prove_s")
            cells = [f"${num(pz, 2)}$", f"${num(pn, 2)}$", f"${num(d.ed(MACALL, 1, e, mp, 'prove_s'), 2)}$",
                     f"${num(d.ed(MACREF, 1, e, mp, 'prove_s') / pz, 1)}{{\\times}}$",
                     f"${num(d.ed(MAC, 1, e, mp, 'verify_vk_1t_s'), 2)}$",
                     f"${num(d.ed(MAC, 1, e, mp, 'peak_rss_gib'), 2)}$"]
            res = f"{mp}\\,MP" if first else ""
            first = False
            rows.append(f"    {res} & {EDIT_LABEL[e]} & " + " & ".join(cells) + " \\\\")
    return rows


# ---------------------------------------------------------------------- camera-side comparison
# Rows of baselines/reference/camera-board.csv in the camera-side comparison: the stock C2PA
# signer and, for each baseline, its most favourable camera variant (VerITAS Mode 1 split over
# 4 threads, native Rust ports of the TilesProof and VIMz Poseidon hashes), measured directly
# on the 4x Cortex-A35 RK3308B board (1.104 GHz). Systems whose Neoverse-N1 peak RSS exceeds
# 512 MiB (VerITAS Mode 2, HyperVerITAS) are recorded with measured=no, fits_512mb=no and
# their N1 peak RSS as evidence. HyperVerITAS needs power-of-two frames, so its 12 and 30 MP
# entries are 12 and 30 MP images zero-padded to 2^24 and 2^25 px (marked with a double dagger).
# (system, phase, {MP: size key}, macro word, table label, prose name, camera step)
CAMBASE_C2PA = ("c2pa-stock", "total", {12: "12MP", 30: "30MP"}, "Ctwopa", "Stock C2PA", "the stock C2PA signer",
                "SHA-256 + ECDSA")
CAMBASE_C2PA_NOCE = ("c2pa-stock", "total-noce")
CAMBASE = [
    ("veritas-mode1", "hash-4t", {12: "12MP", 30: "30MP"}, "MOne", "VerITAS M1~\\cite{DCB25}", "VerITAS Mode~1",
     "Ajtai hash"),
    ("veritas-mode2", "commit", {12: "12MP", 30: "30MP"}, "MTwo", "VerITAS M2~\\cite{DCB25}", "VerITAS Mode~2",
     "FRI commitment"),
    ("hyperveritas", "commit", {12: "12MP", 30: "30MP"}, "HV", "HyperVerITAS~\\cite{GMS26}$^{\\ddagger}$", "HyperVerITAS",
     "Brakedown commitment"),
    ("tilesproof", "hash-native", {12: "12MP", 30: "30MP"}, "Tiles", "TilesProof~\\cite{MVVZ25}", "TilesProof",
     "Poseidon tile hashes"),
    ("vimz", "hash-native", {12: "12MP", 30: "30MP"}, "Vimz", "VIMz~\\cite{DEH25}", "VIMz",
     "Poseidon row chain"),
]
CAMBASE_HV_LOG2PX = {12: 24, 30: 25}  # HyperVerITAS frame sizes behind its 12 and 30 MP columns
STELE_CAM_PHASE = {"commit-zk": 1, "commit-zk-noce": 0}  # optional stele phase -> aes_ce


def cam_nd(x):
    """Decimals of a board time in the camera-side comparison (s): 3 below 1 s, 2 below 10 s, 1 below 100 s, else 0."""
    return 3 if x < 1 else 2 if x < 10 else 1 if x < 100 else 0


def half_ulp(s):
    """Half a unit in the last printed place of a CSV number."""
    return 0.5 * 10.0 ** decimal.Decimal(s).as_tuple().exponent


def cam_rss_cell(mib, mark=""):
    if not math.isnan(mib) and mib >= 1024:
        return f"${num(mib / 1024, 1)}\\,\\text{{GiB}}{mark}$"
    return f"${num(mib, 1)}\\,\\text{{MiB}}{mark}$"


def stele_cam_board(d, mp):
    """Stele's RK3308B capture time (4-core restart-band decode + 4-core ZK commitment, AES CE):
    the camera step compared with the baselines, which hash or commit raw pixels without a decode."""
    return d.dec_s(mp, 4) + d.cam(mp, 1, 1, 4)


def cambase_fits(d, system, phase, sizes):
    flags = []
    for size in sizes.values():
        r = d.cbrow(system, phase, size)
        flags.append(None if r is None else r["fits_512mb"] == "yes")
    return None if None in flags else all(flags)


def cambase_sorted(d):
    """Baselines ordered by 12 MP board time (fitting first), then 30 MP N1 RAM for non-fitting."""
    def key(spec):
        s, p, sizes = spec[:3]
        r12 = d.cbrow(s, p, sizes[12])
        if r12 is None:
            return (2, 0.0)
        if r12["measured"] == "yes":
            t = d.cb(s, p, sizes[12], "board_seconds")
            return (0, float("inf") if math.isnan(t) else t)
        rss = d.cb(s, p, sizes[30], "n1_rss_kb")
        return (1, float("inf") if math.isnan(rss) else rss)
    return sorted(CAMBASE, key=key)


def check_cambase(d):
    """Validate camera-board.csv rows (measured/fits consistency, C2PA sums, and any Stele rows)."""
    def close(a, b, tol, what):
        if not (math.isnan(a) or math.isnan(b)) and abs(a - b) > tol + 1e-12:
            d.mismatch.append(f"camera-board.csv {what}: {a} vs {b} (tolerance {tol:.2g})")

    # If camera-board.csv happens to carry any Stele rows, ensure they do not disagree with camera-results.csv.
    for (s, p, size), r in d.cambase.items():
        if s != "stele":
            continue
        ce = STELE_CAM_PHASE.get(p)
        mp = int(size[:-2]) if size.endswith("MP") and size[:-2].isdigit() else None
        c = d.camera.get((mp, ce, 1, 4)) if ce is not None and mp is not None else None
        if c is None:
            d.mismatch.append(f"camera-board.csv unexpected stele row: {p} {size}")
            continue
        what = f"stele {p} {size}"
        if r["measured"] != "yes" or not r["board_seconds"] or not r["board_rss_kb"]:
            d.mismatch.append(f"camera-board.csv {what}: expected measured board values")
            continue
        close(float(r["board_seconds"]), float(c["median_s"]),
              half_ulp(r["board_seconds"]) + half_ulp(c["median_s"]), f"{what} board_seconds vs camera-results.csv")
        close(float(r["board_rss_kb"]) / 1024, float(c["peak_rss_mib"]),
              0.5 / 1024 + half_ulp(c["peak_rss_mib"]), f"{what} board_rss_kb vs camera-results.csv")

    used = [(s, p, size) for s, p, sizes, *_ in CAMBASE + [CAMBASE_C2PA] for size in sizes.values()]
    used += [("c2pa-stock", "total-noce", size) for size in CAMBASE_C2PA[2].values()]
    parts = {"total": ("sha256", "ecdsa-p256-sign"), "total-noce": ("sha256-noce", "ecdsa-p256-sign")}
    for s, p, size in used:
        r = d.cambase.get((s, p, size))
        if r is None:
            continue
        what = f"{s} {p} {size}"
        meas = r.get("measured")
        if meas == "yes":
            if not r.get("board_seconds") or not r.get("board_rss_kb"):
                d.mismatch.append(f"camera-board.csv {what}: measured=yes but board_seconds or board_rss_kb is empty")
                continue
            fits = float(r["board_rss_kb"]) / 1024 <= CAMERA_DRAM_MIB
            if fits != (r["fits_512mb"] == "yes"):
                d.mismatch.append(f"camera-board.csv {what}: fits_512mb={r['fits_512mb']} but board RSS {r['board_rss_kb']} kB")
            if s == "c2pa-stock" and p in parts:
                comp = [d.cbrow(s, q, size) for q in parts[p]]
                if None not in comp:
                    close(float(r["board_seconds"]), sum(float(c["board_seconds"]) for c in comp),
                          half_ulp(r["board_seconds"]) + sum(half_ulp(c["board_seconds"]) for c in comp),
                          f"{what} board_seconds vs {' + '.join(parts[p])}")
        elif meas == "no":
            if r["fits_512mb"] != "no":
                d.mismatch.append(f"camera-board.csv {what}: measured=no but fits_512mb={r['fits_512mb']}")
            if not r.get("n1_rss_kb"):
                d.mismatch.append(f"camera-board.csv {what}: measured=no without n1_rss_kb evidence")
            elif float(r["n1_rss_kb"]) / 1024 <= CAMERA_DRAM_MIB:
                d.mismatch.append(f"camera-board.csv {what}: measured=no but n1_rss_kb {r['n1_rss_kb']} kB <= 512 MiB")
        else:
            d.mismatch.append(f"camera-board.csv {what}: unexpected measured={meas!r}")


def cambase_macros(d):
    macros = []

    def m(name, value, nd, comment):
        assert name.isalpha(), name
        macros.append((name, num(value, nd), comment))

    brd = lambda s, p, size: d.cb(s, p, size, "board_seconds")
    s, p, sizes = CAMBASE_C2PA[:3]
    for mp in (12, 30):
        mw = MP_WORD[mp]
        t = brd(s, p, sizes[mp])
        m(f"StCamCtwopa{mw}", t, cam_nd(t), f"stock C2PA signer (SHA-256 CE + ECDSA P-256) {mp} MP, A35 board (s)")
        t = brd(s, CAMBASE_C2PA_NOCE[1], sizes[mp])
        m(f"StCamCtwopa{mw}NoCe", t, cam_nd(t), f"stock C2PA signer, portable SHA-256 {mp} MP, A35 board (s)")
    for s, p, sizes, w, _, name, _ in CAMBASE:
        for mp in (12, 30):
            if d.cb_measured(s, p, sizes[mp]) is not True:
                continue
            mw = MP_WORD[mp]
            t = brd(s, p, sizes[mp])
            m(f"StCamBase{w}{mw}", t, cam_nd(t), f"{name} camera {p} {sizes[mp]}, A35 board (s)")
    for mp in (12, 30):
        m(f"StCamHVMp{MP_WORD[mp]}", 2 ** CAMBASE_HV_LOG2PX[mp] / 1e6, 1,
          f"HyperVerITAS frame behind the {mp} MP column (MP, 2^{CAMBASE_HV_LOG2PX[mp]} px)")
    fits = {spec[0]: cambase_fits(d, spec[0], spec[1], spec[2]) for spec in CAMBASE}
    fit = [spec for spec in CAMBASE if fits[spec[0]]]
    nofit = [spec for spec in cambase_sorted(d) if fits[spec[0]] is False]
    ratios = []
    for mp in (12, 30):
        mw = MP_WORD[mp]
        st = stele_cam_board(d, mp)
        times = [(brd(s, p, sizes[mp]), name) for s, p, sizes, _, _, name, _ in fit]
        best = min(times, key=lambda x: (math.isnan(x[0]), x[0])) if times else (NAN, r"\textbf{??}")
        m(f"StCamBaseFitMin{mw}", best[0], cam_nd(best[0]), f"fastest baseline that fits in 512 MiB, {mp} MP, A35 board (s)")
        macros.append((f"StCamBaseFitMin{mw}Name", best[1], f"that baseline ({mp} MP)"))
        r = [t / st for t, _ in times]
        ratios += r
        m(f"StCamBaseRatio{mw}Min", mn(r), 0, f"baseline board s / Stele board capture s (decode + ZK commitment, CE), fitting baselines, {mp} MP (min)")
        m(f"StCamBaseRatio{mw}Max", mx(r), 0, f"baseline board s / Stele board capture s (decode + ZK commitment, CE), fitting baselines, {mp} MP (max)")
    m("StCamBaseRatioMin", mn(ratios), 0, "baseline board s / Stele board capture s (decode + ZK commitment, CE), fitting baselines, 12 and 30 MP (min)")
    m("StCamBaseRatioMax", mx(ratios), 0, "baseline board s / Stele board capture s (decode + ZK commitment, CE), fitting baselines, 12 and 30 MP (max)")
    m("StCamBaseFitCount", len(fit), 0, "baselines whose camera phase fits in 512 MiB at 12 and 30 MP")
    m("StCamNoFitCount", len(nofit), 0, "baselines whose camera phase exceeds 512 MiB")
    names = [spec[5] for spec in nofit]
    text = "none" if not names else names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    macros.append(("StCamNoFitNames", text, "those baselines, by 30 MP N1 RAM"))
    return macros


def tab_camera_baselines(d):
    rows = []

    def tcell(val, measured):
        if measured is False:
            return "--"
        if measured is None or math.isnan(val):
            return r"\textbf{??}"
        return f"${num(val, cam_nd(val))}$"

    def row(label, step, t12, m12, t30, m30, rss30, is_n1, fits):
        cells = [tcell(t12, m12), tcell(t30, m30)]
        yn = r"\textbf{??}" if fits is None else "Yes" if fits else "No"
        mark = "^{\\dagger}" if is_n1 else ""
        rows.append(f"    {label} & {step} & " + " & ".join(cells) + f" & {cam_rss_cell(rss30, mark)} & {yn} \\\\")

    st = {mp: stele_cam_board(d, mp) for mp in (12, 30)}
    rss = {mp: max(d.cam(mp, 1, 1, 4, "peak_rss_mib"), d.dec_rss_mib(mp, 4)) for mp in (12, 30)}
    row("\\textbf{\\sys (ZK)}", "Decode + Ajtai commit.", st[12], True, st[30], True, rss[30], False,
        None if any(math.isnan(x) for x in rss.values()) else all(x <= CAMERA_DRAM_MIB for x in rss.values()))
    for s, p, sizes, _, label, _, step in [CAMBASE_C2PA] + cambase_sorted(d):
        m12 = d.cb_measured(s, p, sizes[12])
        m30 = d.cb_measured(s, p, sizes[30])
        t12 = d.cb(s, p, sizes[12], "board_seconds") if m12 is True else NAN
        t30 = d.cb(s, p, sizes[30], "board_seconds") if m30 is True else NAN
        rss30, is_n1 = d.cb_rss_mib(s, p, sizes[30])
        row(label, step, t12, m12, t30, m30, rss30, is_n1, cambase_fits(d, s, p, sizes))
    return rows


# ---------------------------------------------------------------------- real captures
# Public C2PA sample captures (licences in corpus/SOURCES.md); table labels name the device.
REAL_IMAGES = [
    ("pixel10pro-2025aug-11excl", "Pixel~10~Pro (a)"),
    ("pixel10pro-2025sep-sparta", "Pixel~10~Pro (b)"),
    ("truepic-20230212-landscape", "Truepic"),
    ("nikon-20221019-building", "Nikon ($4{:}2{:}2$)"),
    ("leica-m11p-fw2.6.1-cc0", "Leica~M11-P"),
]
SELECTION_LIKE = ("crop", "redact", "blur")  # edits whose prover work does not depend on pixel values


def load_real(path):
    rows = list(csv.DictReader(open(path, newline="")))
    if any(r["verified"] != "true" for r in rows):
        sys.exit("make_paper_numbers: a real-image run did not verify")
    return rows


def ablation_macros(path):
    """Camera-ablation speedups (bench/reference/camera-ablation.csv, RK3308B board): the untiled
    column-block schedule (waterfall step W0) over the default A35 commitment (W8), 4 cores."""
    rows = {(r["experiment"], int(r["mp"])): r for r in csv.DictReader(open(path, newline=""))}
    out = []
    for mp, w in ((12, "Twelve"), (30, "Thirty")):
        t0 = float(rows[("waterfall-W0", mp)]["commit_4c_s"])
        t8 = float(rows[("waterfall-W8", mp)]["commit_4c_s"])
        out.append((f"StCamAblSpeedup{w}", num(t0 / t8, 1),
                    f"A35 board, 4 cores: untiled schedule / default cache-aware commitment, {mp} MP"))
    return out


def real_macros(rows):
    macros = []

    def m(name, value, nd, comment):
        assert name.isalpha(), name
        macros.append((name, num(value, nd), comment))

    real = [r for r in rows if r["input"] == "file"]
    imgs = {r["image"] for r in real}
    if imgs != {k for k, _ in REAL_IMAGES}:
        sys.exit(f"make_paper_numbers: real-image set {sorted(imgs)} differs from REAL_IMAGES")
    f = lambda rs, c: [float(r[c]) for r in rs]
    ratio = lambda rs: f(rs, "real_over_prng")
    m("StRealCaptures", len(imgs), 0, "real C2PA captures")
    m("StRealProofs", len(real), 0, "real-frame proofs (all verify)")
    m("StRealRuns", len(rows), 0, "real and pseudo-random runs (all verify)")
    mps = f(real, "mp")
    m("StRealMpMin", min(mps), 1, "smallest real capture (MP)")
    m("StRealMpMax", max(mps), 1, "largest real capture (MP)")
    sel_n = [r for r in real if r["edit"] in SELECTION_LIKE and r["zk"] == "0"]
    sel_z = [r for r in real if r["edit"] in SELECTION_LIKE and r["zk"] == "1"]
    gray = [r for r in real if r["edit"] == "gray"]
    m("StRealRatioMin", min(ratio(sel_n)), 2, "real/PRNG prove, non-ZK crop/redact/blur (min)")
    m("StRealRatioMax", max(ratio(sel_n)), 2, "real/PRNG prove, non-ZK crop/redact/blur (max)")
    m("StRealZkRatioMin", min(ratio(sel_z)), 2, "real/PRNG prove, ZK crop/redact/blur (min)")
    m("StRealZkRatioMax", max(ratio(sel_z)), 2, "real/PRNG prove, ZK crop/redact/blur (max)")
    m("StRealGrayRatioMin", min(ratio(gray)), 2, "real/PRNG prove, grayscale both modes (min)")
    m("StRealGrayRatioMax", max(ratio(gray)), 2, "real/PRNG prove, grayscale both modes (max)")
    m("StRealGrayGainMax", round((1 - min(ratio(gray))) * 100), 0, "largest grayscale speedup on real frames (%)")
    big = [r for r in real if float(r["mp"]) > 50]
    m("StRealSixtyMp", float(big[0]["mp"]), 1, "largest capture (MP)")
    m("StRealSixtyProveMin", min(f(big, "prove_s")), 2, "60 MP real prove, both modes (min, s)")
    m("StRealSixtyProveMax", max(f(big, "prove_s")), 2, "60 MP real prove, both modes (max, s)")
    m("StRealSixtyRssMin", min(f(big, "peak_rss_gib")), 2, "60 MP real peak RSS (min, GiB)")
    m("StRealSixtyRssMax", max(f(big, "peak_rss_gib")), 2, "60 MP real peak RSS (max, GiB)")
    m("StRealSixtyVerifyMax", max(f(big, "verify_s")), 2, "60 MP real verify, 16 threads (max, s)")
    m("StRealSixtyVkMax", max(f(big, "verify_vk_1t_s")), 2, "60 MP real 1T keyed verify (max, s)")
    m("StRealSixtyDecode", float(big[0]["decode_s"]), 2, "60 MP canonical decode, 1 core (s)")
    small = [r for r in real if float(r["mp"]) < 50 and r["zk"] == "1"]
    m("StRealSmallZkProveMin", min(f(small, "prove_s")), 2, "11-13 MP real ZK prove (min, s)")
    m("StRealSmallZkProveMax", max(f(small, "prove_s")), 2, "11-13 MP real ZK prove (max, s)")
    m("StRealVkMb", max(f(real, "vk_bytes")) / 1e6, 1, "largest verifier key of a derived profile (MB)")
    return macros


def tab_real(rows):
    out = []
    for img, label in REAL_IMAGES:
        rs = [r for r in rows if r["image"] == img and r["input"] == "file"]
        c = lambda col, scale=1.0: [float(r[col]) * scale for r in rs]
        cells = [
            f"${num(float(rs[0]['mp']), 1)}$",
            rng(min(c("prove_s")), max(c("prove_s")), 2),
            rng(min(c("real_over_prng")), max(c("real_over_prng")), 2),
            rng(min(c("verify_s")), max(c("verify_s")), 2),
            rng(min(c("verify_vk_1t_s")), max(c("verify_vk_1t_s")), 2),
            rng(min(c("peak_rss_gib")), max(c("peak_rss_gib")), 2),
        ]
        out.append(f"    {label} & " + " & ".join(cells) + " \\\\")
    return out


# ---------------------------------------------------------------------- additional edits
NEW_EDITS_SPEC = [
    ("Rotate $90^\\circ/180^\\circ/270^\\circ$", ("rotate90", "rotate180", "rotate270")),
    ("$4{\\times}$ downscale", ("down4",)),
    ("$8{\\times}$ downscale", ("down8",)),
    ("Crop+grayscale", ("crop_gray",)),
    ("Crop+$3{\\times}3$ blur", ("crop_blur",)),
    ("Crop+resize $1080\\text{p}$", ("crop_resize",)),
    ("Crop+$2{\\times}$ downscale", ("crop_down2",)),
    ("Crop+$4{\\times}$ downscale", ("crop_down4",)),
    ("Crop+$8{\\times}$ downscale", ("crop_down8",)),
    ("Brightness $+32$", ("tone_brightness32",)),
    ("Contrast $3/2$", ("tone_contrast3_2",)),
    ("Gamma $1/2$", ("tone_gamma1_2",)),
    ("Levels $16/235$", ("tone_levels16_235",)),
    ("Crop+contrast $3/2$", ("crop_tone_contrast3_2",)),
]
NEW_EDITS_ALL = [e for _, es in NEW_EDITS_SPEC for e in es]
NEW_EDITS_CROP_COMP = [
    "crop_gray", "crop_blur", "crop_resize", "crop_down2", "crop_down4", "crop_down8", "crop_tone_contrast3_2",
]
NEW_EDITS_TONE_FULL = ["tone_brightness32", "tone_contrast3_2", "tone_gamma1_2", "tone_levels16_235"]
NEW_EDITS_ROT = ["rotate90", "rotate180", "rotate270"]


# Tiers of the additional-edits CSV: (tier, host, hardware threads) -> macro infix. The headline
# AVX-512 rows feed the table and the StNew* macros; the AVX2 tiers feed StNewAvx*/StNewIsa*.
NEW_EDITS_TIERS = {("avx512", "epyc9755", 16): "", ("avx2", "epyc7763", 16): "Avx", ("avx2-isa", "epyc9755", 16): "Isa"}


def load_new_edits(path, d, cfg=("avx512", "epyc9755", 16), required=True):
    rows = {}
    for r in csv.DictReader(open(path, newline="")):
        if (r["tier"], r["host"], int(r["threads"] or 0)) != cfg:
            continue
        mp = GEOMETRY_MP.get((int(r["w"]), int(r["h"])))
        if mp is None:
            continue
        key = (int(r["zk"]), r["edit"], mp)
        if key in rows:
            sys.exit(f"make_paper_numbers: duplicate new-edit row {key} in {path.name}")
        rows[key] = r
    for zk in (0, 1):
        for edit in NEW_EDITS_ALL:
            for mp in (12, 30):
                if required and (zk, edit, mp) not in rows:
                    d.missing.append(f"new_edits {cfg[0]}: zk={zk} edit={edit} mp={mp}")
    return rows


def new_edits_tier_macros(ne, infix):
    """Prove and 1T keyed verify ranges of the additional edits on an AVX2 tier."""
    macros = []
    for mp, w in ((12, "Twelve"), (30, "Thirty")):
        for zk, z in ((1, "Zk"), (0, "NonZk")):
            for col, c, what in (("prove_s", "Prove", "prove"), ("verify_vk_1t_s", "Vk", "1T keyed verify")):
                xs = [float(ne[(zk, e, mp)][col]) for e in NEW_EDITS_ALL if (zk, e, mp) in ne]
                for agg, f in (("Min", min), ("Max", max)):
                    macros.append((f"StNew{infix}{z}{c}{w}{agg}", num(f(xs) if xs else NAN, 2),
                                   f"additional edits {infix} tier {mp} MP {z} {what} (s) ({agg.lower()})"))
    return macros


def new_edits_macros(ne, d):
    macros = []

    def vals(zk, edits, mps, col, scale=1.0):
        out = []
        for mp in mps:
            for e in edits:
                r = ne.get((zk, e, mp))
                if r is not None:
                    out.append(float(r[col]) * scale)
        return out

    def m(name, val, nd, comment):
        assert name.isalpha(), name
        macros.append((name, num(val, nd), comment))

    def mm(prefix, xs, nd, comment):
        m(prefix + "Min", min(xs) if xs else NAN, nd, comment + " (min)")
        m(prefix + "Max", max(xs) if xs else NAN, nd, comment + " (max)")

    for mp, w in ((12, "Twelve"), (30, "Thirty")):
        mm(f"StNewZkProve{w}", vals(1, NEW_EDITS_ALL, [mp], "prove_s"), 2, f"additional edits {mp} MP ZK prove (s)")
        mm(f"StNewZkVk{w}", vals(1, NEW_EDITS_ALL, [mp], "verify_vk_1t_s"), 2, f"additional edits {mp} MP ZK 1T keyed verify (s)")
        mm(f"StNewZkVerify{w}", vals(1, NEW_EDITS_ALL, [mp], "verify_s"), 2, f"additional edits {mp} MP ZK parallel verify (s)")
        mm(f"StNewZkRss{w}", vals(1, NEW_EDITS_ALL, [mp], "peak_rss_gib"), 2, f"additional edits {mp} MP ZK peak RSS (GiB)")
        mm(f"StNewNonZkProve{w}", vals(0, NEW_EDITS_ALL, [mp], "prove_s"), 2, f"additional edits {mp} MP non-ZK prove (s)")
    mm("StNewZkProve", vals(1, NEW_EDITS_ALL, [12, 30], "prove_s"), 2, "additional edits 12-30 MP ZK prove (s)")
    mm("StNewZkVk", vals(1, NEW_EDITS_ALL, [12, 30], "verify_vk_1t_s"), 2, "additional edits 12-30 MP ZK 1T keyed verify (s)")
    mm("StNewZkProofKb", vals(1, NEW_EDITS_ALL, [12, 30], "proof_bytes", 1e-3), 1, "additional edits 12-30 MP ZK proof (KB)")
    mm("StNewZkRss", vals(1, NEW_EDITS_ALL, [12, 30], "peak_rss_gib"), 2, "additional edits 12-30 MP ZK peak RSS (GiB)")
    mm("StNewCropCompZkProveThirty", vals(1, NEW_EDITS_CROP_COMP, [30], "prove_s"), 2, "crop compositions 30 MP ZK prove (s)")
    mm("StNewRotZkProveThirty", vals(1, NEW_EDITS_ROT, [30], "prove_s"), 2, "rotations 30 MP ZK prove (s)")
    mm("StNewToneZkProveThirty", vals(1, NEW_EDITS_TONE_FULL, [30], "prove_s"), 2, "full-frame tone curves 30 MP ZK prove (s)")
    p30 = vals(1, NEW_EDITS_ALL, [30], "prove_s")
    v30 = vals(1, NEW_EDITS_ALL, [30], "verify_vk_1t_s")
    blur_p30 = d.ed(HEAD512, 1, "blur", 30, "prove_s")
    blur_v30 = d.ed(HEAD512, 1, "blur", 30, "verify_vk_1t_s")
    m("StNewMaxRatioBlurProve", (max(p30) / blur_p30) if p30 else NAN, 1, "max 30 MP additional-edit ZK prove / headline 30 MP blur ZK prove")
    m("StNewMaxRatioBlurVk", (max(v30) / blur_v30) if v30 else NAN, 1, "max 30 MP additional-edit ZK 1T verify / headline 30 MP blur ZK 1T verify")
    return macros


def tab_new_edits(ne):
    out = []
    for label, edits in NEW_EDITS_SPEC:
        cells = []
        for mp in (12, 30):
            rs = [ne[(1, e, mp)] for e in edits if (1, e, mp) in ne]
            if not rs:
                cells += [r"\textbf{??}"] * 4
                continue
            ps = [float(r["prove_s"]) for r in rs]
            vk = [float(r["verify_vk_1t_s"]) for r in rs]
            pb = [float(r["proof_bytes"]) / 1e3 for r in rs]
            rss = [float(r["peak_rss_gib"]) for r in rs]
            cells += [rng(min(ps), max(ps), 2), rng(min(vk), max(vk), 2),
                      rng(min(pb), max(pb), 1), rng(min(rss), max(rss), 2)]
        out.append(f"    {label} & " + " & ".join(cells) + " \\\\")
    return out


# ---------------------------------------------------------------------- phone verifier tier
PHONE_DEVICES = ("pixel8a", "pixel10")
PHONE_HEADLINE_EDITS = ("crop", "redact", "crop_redact", "gray", "blur", "downscale2x", "resize")
PHONE_EXTRA_EDITS = (
    "rotate90", "down4", "down8",
    "crop_gray", "crop_blur", "crop_resize", "crop_down2",
    "tone_contrast3_2", "tone_gamma1_2", "crop_tone_contrast3_2",
)
PHONE_ALL_EDITS = PHONE_HEADLINE_EDITS + PHONE_EXTRA_EDITS
# Table rows: all seven headline edits plus full-frame contrast 3/2 (slowest additional edit;
# all ten additional edits are summarized as a range in the table note).
PHONE_EDITS_SPEC = [
    ("Crop", "crop"),
    ("Redact", "redact"),
    ("Crop+redact", "crop_redact"),
    ("Grayscale", "gray"),
    ("$3{\\times}3$ blur", "blur"),
    ("$2{\\times}$ downscale", "downscale2x"),
    ("Resize $1080\\text{p}$", "resize"),
    ("Contrast $3/2$", "tone_contrast3_2"),
]


def load_phone(path, d):
    rows = {}
    for r in csv.DictReader(open(path, newline="")):
        if r.get("verified") != "true":
            d.mismatch.append(f"phone: unverified row {r.get('log')}")
        mp = GEOMETRY_MP.get((int(r["w"]), int(r["h"])))
        if mp is None:
            continue
        key = (r["device"], int(r["zk"]), r["edit"], mp)
        if key in rows:
            sys.exit(f"make_paper_numbers: duplicate phone row {key} in {path.name}")
        rows[key] = r
    for dev in PHONE_DEVICES:
        for edit in PHONE_ALL_EDITS:
            for mp in (12, 30):
                if (dev, 1, edit, mp) not in rows:
                    d.missing.append(f"phone: device={dev} zk=1 edit={edit} mp={mp}")
    return rows


def phone_macros(ph):
    macros = []

    def m(name, val, nd, comment):
        assert name.isalpha(), name
        macros.append((name, num(val, nd), comment))

    def best_v(dev, edit, mp):
        r = ph.get((dev, 1, edit, mp))
        if r is None:
            return NAN
        return min(float(r["verify_vk_1t_pinned_s"]), float(r["verify_vk_all_s"]))

    def col_vals(dev, edits, mps, col):
        return [float(ph[(dev, 1, e, mp)][col]) for mp in mps for e in edits if (dev, 1, e, mp) in ph]

    for dev, tag in (("pixel8a", "Eight"), ("pixel10", "Ten")):
        head30 = [best_v(dev, e, 30) for e in PHONE_HEADLINE_EDITS if (dev, 1, e, 30) in ph]
        all12 = [best_v(dev, e, 12) for e in PHONE_ALL_EDITS if (dev, 1, e, 12) in ph]
        ex12 = [best_v(dev, e, 12) for e in PHONE_EXTRA_EDITS if (dev, 1, e, 12) in ph]
        ex30 = [best_v(dev, e, 30) for e in PHONE_EXTRA_EDITS if (dev, 1, e, 30) in ph]
        m(f"StPhone{tag}HeadMin", min(head30) if head30 else NAN, 2, f"{dev} 30 MP ZK faster of 1T/all verify over 7 headline edits (min, s)")
        m(f"StPhone{tag}HeadMax", max(head30) if head30 else NAN, 2, f"{dev} 30 MP ZK faster of 1T/all verify over 7 headline edits (max, s)")
        m(f"StPhone{tag}ToneBest", best_v(dev, "tone_contrast3_2", 30), 2, f"{dev} 30 MP ZK faster of 1T/all verify for contrast 3/2 (s)")
        rt = ph.get((dev, 1, "tone_contrast3_2", 30))
        m(f"StPhone{tag}ToneOneT", float(rt["verify_vk_1t_pinned_s"]) if rt else NAN, 2, f"{dev} 30 MP ZK pinned 1T verify for contrast 3/2 (s)")
        m(f"StPhone{tag}ExtraTwelveMin", min(ex12) if ex12 else NAN, 2, f"{dev} 12 MP ZK faster of 1T/all verify over 10 additional edits (min, s)")
        m(f"StPhone{tag}ExtraTwelveMax", max(ex12) if ex12 else NAN, 2, f"{dev} 12 MP ZK faster of 1T/all verify over 10 additional edits (max, s)")
        m(f"StPhone{tag}ExtraThirtyMin", min(ex30) if ex30 else NAN, 2, f"{dev} 30 MP ZK faster of 1T/all verify over 10 additional edits (min, s)")
        m(f"StPhone{tag}ExtraThirtyMax", max(ex30) if ex30 else NAN, 2, f"{dev} 30 MP ZK faster of 1T/all verify over 10 additional edits (max, s)")
        m(f"StPhone{tag}TwelveBestMin", min(all12) if all12 else NAN, 2, f"{dev} 12 MP ZK faster of 1T/all verify over 17 edits (min, s)")
        m(f"StPhone{tag}TwelveBestMax", max(all12) if all12 else NAN, 2, f"{dev} 12 MP ZK faster of 1T/all verify over 17 edits (max, s)")
        p12 = col_vals(dev, PHONE_ALL_EDITS, [12], "prove_s")
        p30 = col_vals(dev, PHONE_ALL_EDITS, [30], "prove_s")
        m(f"StPhone{tag}ProveTwelveMin", min(p12) if p12 else NAN, 2, f"{dev} 12 MP ZK prove over 17 edits (min, s)")
        m(f"StPhone{tag}ProveTwelveMax", max(p12) if p12 else NAN, 2, f"{dev} 12 MP ZK prove over 17 edits (max, s)")
        m(f"StPhone{tag}ProveThirtyMin", min(p30) if p30 else NAN, 2, f"{dev} 30 MP ZK prove over 17 edits (min, s)")
        m(f"StPhone{tag}ProveThirtyMax", max(p30) if p30 else NAN, 2, f"{dev} 30 MP ZK prove over 17 edits (max, s)")
        p_all = p12 + p30
        m(f"StPhone{tag}ProveMin", min(p_all) if p_all else NAN, 2, f"{dev} 12-30 MP ZK prove over 17 edits (min, s)")
        m(f"StPhone{tag}ProveMax", max(p_all) if p_all else NAN, 2, f"{dev} 12-30 MP ZK prove over 17 edits (max, s)")
    return macros


def tab_phone(ph):
    out = []
    for label, edit in PHONE_EDITS_SPEC:
        cells = []
        for mp in (12, 30):
            for dev in PHONE_DEVICES:
                r = ph.get((dev, 1, edit, mp))
                if r is None:
                    cells += [r"\textbf{??}", r"\textbf{??}"]
                else:
                    cells += [f"${num(float(r['verify_vk_1t_pinned_s']), 2)}$",
                              f"${num(float(r['verify_vk_all_s']), 2)}$"]
        out.append(f"    {label} & " + " & ".join(cells) + " \\\\")
    return out


# ---------------------------------------------------------------------- proof breakdown
def breakdown_macros(path):
    rows = {r["profile"]: r for r in csv.DictReader(open(path, newline=""))}
    macros = []

    def kb(name, b, comment):
        macros.append((name, num(b / 1e3, 1), comment + " (KB)"))

    def need(p):
        if p not in rows:
            sys.exit(f"make_paper_numbers: proof-breakdown.csv has no row {p}")
        return rows[p]

    crop, blur, zcrop = need("hc_crop_30mp"), need("hc_boxblur_30mp"), need("hc_crop_30mp_zk")
    i = lambda r, c: int(r[c])
    kb("StBdScOne", i(crop, "sc1"), "30 MP crop non-ZK SC_1 rounds")
    kb("StBdBridge", i(crop, "bridge"), "30 MP crop non-ZK bridge (v_w, y_v)")
    folds = [i(crop, f"fold{k}") for k in range(1, 6)]
    kb("StBdFoldMin", min(folds), "30 MP crop non-ZK fold (min)")
    kb("StBdFoldMax", max(folds), "30 MP crop non-ZK fold (max)")
    kb("StBdTerm", i(crop, "terminal"), "30 MP crop non-ZK terminal")
    macros.append(("StBdTotal", num(i(crop, "total"), 0), "30 MP crop non-ZK proof (B)"))
    kb("StBdRem", i(blur, "rem_commit"), "30 MP blur non-ZK remainder commitment u_rem")
    kb("StBdScTwo", i(blur, "sc2"), "30 MP blur non-ZK SC_2 rounds and bit-plane claims")
    kb("StBdRemBridge", i(blur, "bridge") - i(crop, "bridge"), "30 MP blur non-ZK remainder copy of the bridge")
    zf = [i(zcrop, f"fold{k}") for k in range(1, 6)]
    kb("StBdZkFoldMin", min(zf), "30 MP crop ZK folds 1-5 (min)")
    kb("StBdZkFoldMax", max(zf), "30 MP crop ZK folds 1-5 (max)")
    kb("StBdZkFoldSix", i(zcrop, "fold6"), "30 MP crop ZK fold 6")
    kb("StBdZkBridge", i(zcrop, "bridge"), "30 MP crop ZK bridge (v_w, u_alg)")
    zt = [i(r, "terminal") for r in rows.values() if r["mode"] == "zk" and r["profile"].endswith("30mp_zk")]
    kb("StBdZkTermMin", min(zt), "30 MP ZK terminal over all edits (min)")
    kb("StBdZkTermMax", max(zt), "30 MP ZK terminal over all edits (max)")
    macros.append(("StBdZkTotal", num(i(zcrop, "total"), 0), "30 MP crop ZK proof (B)"))
    return macros


def expected(d):
    """Touch every row the paper needs so that missing ones are recorded."""
    for z in (0, 1):
        for e in EDITS:
            for mp in (3, 12, 30):
                d.ed(HEAD512, z, e, mp, "prove_s")
            for mp in (12, 30):
                for cfg in (HEAD2, SEC):
                    d.ed(cfg, z, e, mp, "prove_s")
        for e in ("crop", "blur"):
            d.ed(ISA, z, e, 30, "prove_s")
            for mp in (1, 12, 30):  # columns of the resolution-scaling table
                d.ed(BASE, z, e, mp, "prove_s")
        for e, _ in SCALE_EDITS:
            for c in SCALE_CORES:
                d.ed(SCALE(c), z, e, 30, "prove_s")
            for th in MAC_SCALE_THREADS:
                d.ed(MACSCALE(th), z, e, 30, "prove_s")
        for e in EDITS:
            for mp in (12, 30):
                for cfg in (MAC, MACALL):
                    d.ed(cfg, z, e, mp, "prove_s")
    for mp in (12, 30):
        for ce in (0, 1):
            for z in (0, 1):
                for th in (1, 4):
                    d.cam(mp, ce, z, th)
        for th in (1, 4):
            d.dec_s(mp, th)
            d.dec_rss_mib(mp, th)
        d.dec(mp, "ipc", 1)
    for s, p, sizes, *_ in CAMBASE + [CAMBASE_C2PA]:
        for size in sizes.values():
            d.cbrow(s, p, size)
    for size in CAMBASE_C2PA[2].values():
        d.cbrow(*CAMBASE_C2PA_NOCE, size)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path, help="output directory")
    ap.add_argument("--check", action="store_true", help="exit 1 if any expected row is missing")
    ap.add_argument("--editor", type=Path, default=CRATE / "bench/reference/editor-results.csv")
    ap.add_argument("--camera", type=Path, default=CRATE / "bench/reference/camera-results.csv")
    ap.add_argument("--baselines", type=Path, default=CRATE / "baselines/reference/summary.csv")
    ap.add_argument("--camera-baselines", type=Path, default=CRATE / "baselines/reference/camera-board.csv",
                    help="board-measured camera phases of the baselines and stock C2PA (baselines/camera_arm_csv.py --board)")
    ap.add_argument("--decode", type=Path, default=CRATE / "bench/reference/camera-decode.csv")
    ap.add_argument("--signer", type=Path, default=CRATE / "bench/reference/camera-signer.csv")
    ap.add_argument("--mac", type=Path, default=CRATE / "bench/reference/editor-results-mac-m4pro.csv",
                    help="Apple M4 Pro editor CSV (laptop tier)")
    ap.add_argument("--mac-ref", type=Path, default=CRATE / "bench/reference/editor-results-epyc9755-2c7558fa.csv",
                    help="EPYC 9755 headline-core ZK rows at the Mac's code version (Rel. column of tab-mac)")
    ap.add_argument("--fresh-editor", type=Path, help="collect_results.py CSV of a fresh run (see above)")
    ap.add_argument("--fresh-as", choices=("head512", "head2"), default="head512")
    ap.add_argument("--ablation", type=Path, default=CRATE / "bench/reference/camera-ablation.csv",
                    help="camera-ablation waterfall on the A35 board (scripts/artifact/collect_camera_ablation.py)")
    ap.add_argument("--real", type=Path, default=CRATE / "bench/reference/real-image.csv")
    ap.add_argument("--new-edits", type=Path, default=CRATE / "bench/reference/editor-results-new-edits.csv",
                    help="additional-edits CSV (rotations, 4x/8x downscale, crop compositions, tone curves)")
    ap.add_argument("--phone", type=Path, default=CRATE / "bench/reference/phone-results.csv",
                    help="Android phone verifier CSV (scripts/artifact/collect_phone.py)")
    ap.add_argument("--breakdown", type=Path, default=CRATE / "bench/reference/proof-breakdown.csv")
    ap.add_argument("--profiles", type=Path, default=CRATE / "bench/reference/profiles-dump.json",
                    help="`stele_profiles dump` JSON")
    ap.add_argument("--ledger", type=Path, default=CRATE / "bench/reference/profiles-ledger.txt",
                    help="`stele_profiles ledger all` table (additional-edit and real-capture constants)")
    a = ap.parse_args()

    fresh_cfg = {"head512": HEAD512, "head2": HEAD2}[a.fresh_as]
    d = Data(a.editor, a.camera, a.baselines, a.decode, a.signer, a.fresh_editor, fresh_cfg, a.mac, a.camera_baselines,
             a.mac_ref)
    expected(d)
    check_cambase(d)
    macros = build(d)
    macros += cambase_macros(d)
    macros += ablation_macros(a.ablation)
    real = load_real(a.real)
    macros += real_macros(real)
    new_edits = load_new_edits(a.new_edits, d)
    macros += new_edits_macros(new_edits, d)
    for cfg, infix in NEW_EDITS_TIERS.items():
        if infix:
            macros += new_edits_tier_macros(load_new_edits(a.new_edits, d, cfg), infix)
    phone = load_phone(a.phone, d)
    macros += phone_macros(phone)
    macros += breakdown_macros(a.breakdown)
    const_macros, const_tables = paper_constants.build(paper_constants.load(a.profiles))
    macros += const_macros
    macros += paper_constants.build_ledger_macros(paper_constants.load_ledger(a.ledger))
    tables = {
        "tab-intro.tex": tab_intro(d),
        "tab-camera.tex": tab_camera(d),
        "tab-headline.tex": tab_headline(d),
        "tab-scaling.tex": tab_scaling(d),
        "tab-res-scaling.tex": tab_res_scaling(d),
        "tab-baselines.tex": tab_baselines(d),
        "tab-camera-baselines.tex": tab_camera_baselines(d),
        "tab-real.tex": tab_real(real),
        "tab-new-edits.tex": tab_new_edits(new_edits),
        "tab-phone.tex": tab_phone(phone),
        "tab-mac.tex": tab_mac(d),
        **const_tables,
    }
    missing = sorted(set(d.missing))
    for x in missing:
        print(f"missing: {x}", file=sys.stderr)
    for x in d.mismatch:
        print(f"mismatch: {x}", file=sys.stderr)
    if a.check and (missing or d.mismatch):
        print(f"make_paper_numbers: {len(missing)} expected rows missing, {len(d.mismatch)} inconsistent inputs",
              file=sys.stderr)
        sys.exit(1)

    names = [n for n, _, _ in macros]
    dup = {n for n in names if names.count(n) > 1}
    if dup:
        sys.exit(f"duplicate macro names: {sorted(dup)}")

    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "stele-numbers.tex", "w") as f:
        f.write(HEADER.replace("@ONEMP_NOTE@", d.onemp_note()))
        if d.fresh_note:
            f.write(d.fresh_note)
        for name, text, comment in macros:
            f.write(f"\\newcommand{{\\{name}}}{{{text}}}% {comment}\n")
    for fn, rows in tables.items():
        with open(a.out / fn, "w") as f:
            f.write("\n".join(rows) + "\n")
    print(f"wrote {len(macros)} macros and {len(tables)} tables to {a.out}")


if __name__ == "__main__":
    main()
