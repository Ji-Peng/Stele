#!/usr/bin/env python3
"""Expected-output verifier for Stele artifact evaluation logs.

Every expected value is read from the shipped reference data, never typed into this script:

  bench/reference/editor-results.csv   proof bytes of every registered profile the paper reports
                                       (7 edits x {non-ZK, ZK} x {3, 12, 30} MP) and the headline
                                       medians (8 cores / 16 threads, AVX-512) for the timing bands
  bench/reference/proof-breakdown.csv  per-component proof sizes (header, folds, terminal)
  bench/reference/proof-digests.csv    SHAKE256 digests of the non-ZK proofs produced with
                                       STELE_BENCH_DIGEST=1 (deterministic signing)
  bench/reference/camera-signer.csv    streaming-signer working memory per camera geometry

Check tiers:
  1. Zero tolerance (FAIL on any discrepancy):
     - verified == true for every edit run;
     - proof bytes equal the reference for the profile and geometry (ZK included: the ZK
       samplers use rejection sampling for their coins, but every serialized field has a fixed
       width, so the proof length depends only on the profile; compress_bench also asserts this
       across its repetitions);
     - per-component sizes (header, sum of folds, terminal, and every PROOF_BREAKDOWN field)
       equal proof-breakdown.csv where the profile is listed;
     - non-ZK proof digests equal proof-digests.csv where listed (the proof bytes are identical
       across ISAs, thread counts and runs under STELE_BENCH_DIGEST=1);
     - ML-DSA-65 signature 3,309 B, camera commitment 2,560 B, 64-hex camera and edit digests,
       one camera digest per camera profile;
     - camera signer working memory equals camera-signer.csv for the same geometry and ranks,
       and is below 32 KiB for every geometry;
     - optional: Module-SIS estimator against the reference grid of tools/msis_table.txt.
  2. Hardware-tolerant bands (WARN; FAIL only with --strict-perf): prove time and peak RSS
     against the headline reference median of the same profile, scaled by ISA tier and by the
     thread count of the run.

Usage:
  check_expected.py --raw-dir results/raw [--tier avx512|avx2|native|arm] [--mode quick|full]
                    [--check-msis] [--strict-perf]
"""

import argparse
import csv
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

CRATE = Path(__file__).resolve().parents[2]
REF = CRATE / "bench" / "reference"

EXACT_CAMERA_COMMITMENT_BYTES = 2_560
EXACT_MLDSA_PK_BYTES = 1_952
EXACT_MLDSA_SK_BYTES = 4_032
EXACT_MLDSA_SIG_BYTES = 3_309
MAX_STREAM_WORKING_MEM_BYTES = 32_768

# Reference configuration of the timing and memory bands: the paper's headline AVX-512 rows.
HEADLINE = ("avx512", "epyc9755", 16)
# Upper-band multipliers of the reference prove time per ISA tier (slower or older cores).
TIER_TIME_SCALE: Dict[str, float] = {"avx512": 2.0, "native": 3.0, "avx2": 4.0, "arm": 6.0}

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
RSS_RE = re.compile(r"Maximum resident set size \(kbytes\):\s*(\d+)")
PROV_KV_RE = re.compile(r"([a-zA-Z0-9_]+)=([^\s]+)")
WM_RE = re.compile(r"signer working memory:\s*(\d+)\s*bytes", re.IGNORECASE)
CAM_HDR_RE = re.compile(r"# camera_bench mp=(\S+) .*kappa=(\d+) kappa2=(\d+)")
DIGEST_RE = re.compile(r"PROOF_DIGEST edit=(\S+)(?: zk=\w+)? bytes=(\d+) shake256=([0-9a-f]{64})")
BREAKDOWN_RE = re.compile(r"PROOF_BREAKDOWN (.*)$")
MLDSA_ROW_RE = re.compile(
    r"^mldsa65,([^,]+),(\d+),([0-9.]+),([0-9.]+),([0-9.]+),(\d+),(\d+),(\d+)\s*$"
)


class Checker:
    def __init__(self, strict_perf: bool) -> None:
        self.strict_perf = strict_perf
        self.passes: List[str] = []
        self.warns: List[str] = []
        self.fails: List[str] = []

    def ok(self, msg: str) -> None:
        self.passes.append(msg)

    def warn(self, msg: str) -> None:
        (self.fails if self.strict_perf else self.warns).append(msg)

    def fail(self, msg: str) -> None:
        self.fails.append(msg)


# --------------------------------------------------------------------------- reference data
class Reference:
    def __init__(self, chk: Checker) -> None:
        # (edit_profile) -> (w, h, proof_bytes); proof bytes must agree across all reference rows.
        self.sizes: Dict[str, Tuple[str, str, int]] = {}
        # (edit_profile) -> headline row (prove_s, peak_rss_gib, threads)
        self.head: Dict[str, Dict[str, str]] = {}
        for r in csv.DictReader(open(REF / "editor-results.csv", newline="")):
            prof, b = r["edit_profile"], int(r["proof_bytes"])
            if prof.startswith("derived"):
                # Derived profiles are built per edit and geometry, so the name alone does not fix the size.
                continue
            prev = self.sizes.get(prof)
            if prev and (prev[2] != b or prev[:2] != (r["w"], r["h"])):
                chk.fail(f"editor-results.csv: {prof} has inconsistent rows ({prev} vs {r['w']}x{r['h']} {b} B)")
            self.sizes[prof] = (r["w"], r["h"], b)
            if (r["tier"], r["host"], int(r["threads"])) == HEADLINE:
                self.head[prof] = r
        self.breakdown: Dict[str, Dict[str, int]] = {}
        for r in csv.DictReader(open(REF / "proof-breakdown.csv", newline="")):
            self.breakdown[r["profile"]] = {k: int(v) for k, v in r.items() if k not in ("profile", "edit", "mode")}
            ref = self.sizes.get(r["profile"])
            if ref and ref[2] != int(r["total"]):
                chk.fail(f"reference mismatch: {r['profile']} proof-breakdown total {r['total']} != editor-results {ref[2]}")
        self.digests: Dict[str, Tuple[int, str]] = {}
        p = REF / "proof-digests.csv"
        if p.is_file():
            for r in csv.DictReader(open(p, newline="")):
                self.digests[r["edit_profile"]] = (int(r["proof_bytes"]), r["shake256"])
                ref = self.sizes.get(r["edit_profile"])
                if ref and ref[2] != int(r["proof_bytes"]):
                    chk.fail(f"reference mismatch: {r['edit_profile']} proof-digests bytes {r['proof_bytes']} != editor-results {ref[2]}")
        self.signer: Dict[Tuple[str, int, int], int] = {}
        p = REF / "camera-signer.csv"
        if p.is_file():
            for r in csv.DictReader(open(p, newline="")):
                self.signer[(r["mp"], int(r["kappa"]), int(r["kappa2"]))] = int(r["signer_state_bytes"])


def breakdown_from_line(kv: Dict[str, str]) -> Dict[str, int]:
    """Same columns as scripts/artifact/proof_breakdown.py."""
    g = lambda k: int(kv[k])
    folds = [int(x) for x in kv["folds"].strip("[]").split(",") if x]
    folds += [0] * (6 - len(folds))
    out = {
        "total": g("total"),
        "rem_commit": g("u_rem"),
        "sc2": g("sc2") + g("nu_bits"),
        "sc1": g("sc1"),
        "bridge": g("v_w") + g("y_v") + g("v_rem") + g("y_rem") + g("u_alg"),
        "terminal": g("terminal"),
    }
    for i, b in enumerate(folds, 1):
        out[f"fold{i}"] = b
    return out


# --------------------------------------------------------------------------- editor logs
def parse_compress_log(path: Path):
    text = path.read_text(encoding="utf-8", errors="replace")
    prov: Dict[str, str] = {}
    rss = RSS_RE.findall(text)
    rss_kb = max(int(x) for x in rss) if rss else None
    header: Optional[List[str]] = None
    row: Optional[Dict[str, str]] = None
    digest = None
    breakdown = None
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("# provenance "):
            prov.update(PROV_KV_RE.findall(s[len("# provenance "):]))
        elif s.startswith("edit,camera_profile,edit_profile,"):
            header = s.split(",")
        elif header is not None and row is None and s and not s.startswith("#"):
            parts = s.split(",")
            if len(parts) == len(header):
                row = dict(zip(header, parts))
        m = DIGEST_RE.search(s)
        if m:
            digest = (int(m.group(2)), m.group(3))
        m = BREAKDOWN_RE.search(s)
        if m:
            breakdown = dict(re.findall(r"(\w+)=(\[[^\]]*\]|\S+)", m.group(1)))
    return prov, row, rss_kb, digest, breakdown


def editor_logs(raw_dir: Path) -> List[Path]:
    return sorted(set(raw_dir.rglob("compress_*.log")))


def check_compress_logs(raw_dir: Path, tier: str, ref: Reference, chk: Checker) -> int:
    logs = editor_logs(raw_dir)
    if not logs:
        chk.warn(f"no compress_*.log files found in {raw_dir}")
        return 0
    cam_digests: Dict[str, str] = {}
    for log in logs:
        name = log.relative_to(raw_dir).as_posix()
        prov, row, rss_kb, digest, bd = parse_compress_log(log)
        if row is None:
            chk.fail(f"{name}: missing compress_bench CSV row (run failed?)")
            continue
        prof = row["edit_profile"]
        cam_prof = row["camera_profile"]

        if row.get("verified") == "true":
            chk.ok(f"{name}: verified=true ({prof})")
        else:
            chk.fail(f"{name}: verified={row.get('verified')!r} (expected 'true')")

        cd, ed = prov.get("camera_digest", ""), prov.get("edit_digest", "")
        if HEX64_RE.match(cd) and HEX64_RE.match(ed):
            if cam_prof in cam_digests and cam_digests[cam_prof] != cd:
                chk.fail(f"{name}: camera_digest differs from another run of {cam_prof}")
            else:
                cam_digests[cam_prof] = cd
                chk.ok(f"{name}: 256-bit camera/edit profile digests")
        else:
            chk.fail(f"{name}: missing or malformed camera_digest/edit_digest")

        c_bytes, s_bytes = int(row["camera_commitment_bytes"]), int(row["camera_sig_bytes"])
        if (c_bytes, s_bytes) == (EXACT_CAMERA_COMMITMENT_BYTES, EXACT_MLDSA_SIG_BYTES):
            chk.ok(f"{name}: camera commitment {c_bytes} B, ML-DSA-65 signature {s_bytes} B")
        else:
            chk.fail(f"{name}: commitment/signature bytes ({c_bytes}, {s_bytes}) != "
                     f"({EXACT_CAMERA_COMMITMENT_BYTES}, {EXACT_MLDSA_SIG_BYTES})")

        h_b, f_b, t_b, tot_b = (int(row[k]) for k in ("header_bytes", "folds_bytes", "terminal_bytes", "proof_bytes"))
        if h_b + f_b + t_b != tot_b or tot_b <= 0:
            chk.fail(f"{name}: proof byte sum mismatch ({h_b}+{f_b}+{t_b} != {tot_b})")

        exp = ref.sizes.get(prof)
        canonical = exp is not None and (row["w"], row["h"]) == exp[:2]
        if canonical:
            if tot_b == exp[2]:
                chk.ok(f"{name}: proof {tot_b} B = reference ({prof})")
            else:
                chk.fail(f"{name}: proof {tot_b} B != reference {exp[2]} B ({prof})")
            rb = ref.breakdown.get(prof)
            if rb is not None:
                bad = []
                if t_b != rb["terminal"]:
                    bad.append(f"terminal={t_b} (expected {rb['terminal']})")
                folds_ref = sum(rb[f"fold{i}"] for i in range(1, 7))
                if f_b != folds_ref:
                    bad.append(f"folds={f_b} (expected {folds_ref})")
                if bd is not None:
                    got = breakdown_from_line(bd)
                    bad += [f"{k}={v} (expected {rb[k]})" for k, v in got.items() if k in rb and rb[k] != v]
                if bad:
                    chk.fail(f"{name}: component sizes differ from proof-breakdown.csv: {', '.join(bad)}")
                else:
                    chk.ok(f"{name}: component sizes = proof-breakdown.csv")
        elif exp is not None:
            chk.ok(f"{name}: non-canonical geometry {row['w']}x{row['h']} for {prof}; byte sum consistent ({tot_b} B)")
        else:
            chk.ok(f"{name}: profile {prof} not in the reference; byte sum consistent ({tot_b} B)")

        if digest is not None:
            gold = ref.digests.get(prof)
            if digest[0] != tot_b:
                chk.fail(f"{name}: PROOF_DIGEST length {digest[0]} != proof bytes {tot_b}")
            elif gold is None or not canonical:
                chk.ok(f"{name}: proof digest {digest[1][:16]}... (no golden for this profile/geometry)")
            elif gold == digest:
                chk.ok(f"{name}: proof digest = golden ({digest[1][:16]}...)")
            else:
                chk.fail(f"{name}: proof digest {digest[1]} != golden {gold[1]} ({prof})")

        # Hardware-tolerant bands against the headline reference median of the same profile.
        head = ref.head.get(prof)
        if head is None or not canonical:
            continue
        prove_s = float(row["prove_s"])
        threads = max(1, int(row["threads"]))
        ref_s = float(head["prove_s"])
        hi_s = ref_s * TIER_TIME_SCALE.get(tier, 3.0) * max(1.0, HEADLINE[2] / threads) * 1.25
        if prove_s <= hi_s:
            chk.ok(f"{name}: prove {prove_s:.3f} s <= {hi_s:.2f} s (reference {ref_s:.3f} s at 16 threads)")
        else:
            chk.warn(f"{name}: prove {prove_s:.3f} s > {hi_s:.2f} s (reference {ref_s:.3f} s at 16 threads, tier={tier}, threads={threads})")
        if rss_kb is not None:
            rss_gib = rss_kb / 1024.0 ** 2
            ref_gib = float(head["peak_rss_gib"])
            hi_gib = ref_gib * 1.5 + 0.1
            if rss_gib <= hi_gib:
                chk.ok(f"{name}: peak RSS {rss_gib:.3f} GiB <= {hi_gib:.2f} GiB (reference {ref_gib:.3f} GiB)")
            else:
                chk.warn(f"{name}: peak RSS {rss_gib:.3f} GiB > {hi_gib:.2f} GiB (reference {ref_gib:.3f} GiB)")
    return len(logs)


# --------------------------------------------------------------------------- camera / micro / MSIS
def check_camera_logs(raw_dir: Path, ref: Reference, chk: Checker) -> None:
    for log in sorted(raw_dir.rglob("camera_*.log")):
        name = log.relative_to(raw_dir).as_posix()
        text = log.read_text(encoding="utf-8", errors="replace")
        m = WM_RE.search(text)
        if not m:
            chk.fail(f"{name}: missing signer working memory line")
            continue
        wm = int(m.group(1))
        if not 0 < wm < MAX_STREAM_WORKING_MEM_BYTES:
            chk.fail(f"{name}: signer working memory {wm} B not below 32 KiB")
            continue
        h = CAM_HDR_RE.search(text)
        key = (h.group(1), int(h.group(2)), int(h.group(3))) if h else None
        exp = ref.signer.get(key) if key else None
        if exp is None:
            chk.ok(f"{name}: signer working memory {wm} B (< 32 KiB)")
        elif exp == wm:
            chk.ok(f"{name}: signer working memory {wm} B = reference ({key[0]} MP)")
        else:
            chk.fail(f"{name}: signer working memory {wm} B != reference {exp} B ({key[0]} MP)")


def check_micro_logs(raw_dir: Path, chk: Checker) -> None:
    for log in sorted(raw_dir.rglob("micro_*.log")):
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            m = MLDSA_ROW_RE.match(line.strip())
            if m:
                pk, sk, sig = int(m.group(6)), int(m.group(7)), int(m.group(8))
                if (pk, sk, sig) == (EXACT_MLDSA_PK_BYTES, EXACT_MLDSA_SK_BYTES, EXACT_MLDSA_SIG_BYTES):
                    chk.ok(f"{log.name}: ML-DSA-65 sizes {pk}/{sk}/{sig} B")
                else:
                    chk.fail(f"{log.name}: ML-DSA-65 sizes ({pk}/{sk}/{sig}) != (1952/4032/3309)")


def check_msis(chk: Checker) -> None:
    """Re-run the estimator on the reference grid printed in tools/msis_table.txt."""
    table = (CRATE / "tools" / "msis_table.txt").read_text()
    head = re.search(r"^rank \| (.*)$", table, re.M)
    if not head:
        chk.fail("tools/msis_table.txt: no reference grid")
        return
    norms = [c.strip() for c in head.group(1).split("|")]
    cases = []
    for line in table.splitlines():
        m = re.match(r"^\s*(12|15|18)\s+\|(.*)$", line)
        if m:
            cells = [c.strip() for c in m.group(2).split("|")]
            for l2, cell in zip(norms, cells):
                if l2 in ("2^33", "2^36.3", "2^40") and re.match(r"^\d+/", cell):
                    b, cls, _q = cell.split("/")
                    cases.append((int(m.group(1)), l2, int(b), cls))
    if not cases:
        chk.fail("tools/msis_table.txt: reference grid has no rank 12/15/18 rows")
        return
    for rank, l2, b, cls in cases:
        proc = subprocess.run(
            [sys.executable, str(CRATE / "tools" / "msis_estimate.py"), "--rank", str(rank), "--d", "64",
             "--q", "18446744069414584289", "--l2", l2],
            capture_output=True, text=True, check=False)
        got_b = re.search(r"\bb=(\d+)", proc.stdout)
        got_c = re.search(r"classical=([0-9.]+)", proc.stdout)
        if proc.returncode == 0 and got_b and got_c and int(got_b.group(1)) == b \
                and f"{float(got_c.group(1)):.1f}" == cls:
            chk.ok(f"msis_estimate(rank={rank}, l2={l2}) = table (b={b}, classical={cls})")
        else:
            chk.fail(f"msis_estimate(rank={rank}, l2={l2}): expected b={b}/classical={cls}, got: {proc.stdout.strip()}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, default=Path("results/raw"), help="directory with raw logs (searched recursively)")
    ap.add_argument("--tier", choices=("avx512", "avx2", "native", "arm"), default="native", help="ISA tier for the timing bands")
    ap.add_argument("--mode", choices=("full", "quick"), default="full",
                    help="quick: fail when the raw directory holds no editor logs")
    ap.add_argument("--check-msis", action="store_true", help="re-run tools/msis_estimate.py on the grid of tools/msis_table.txt")
    ap.add_argument("--strict-perf", action="store_true", help="treat timing/RSS band warnings as FAIL")
    args = ap.parse_args()

    chk = Checker(strict_perf=args.strict_perf)
    ref = Reference(chk)
    if args.raw_dir.is_dir():
        n = check_compress_logs(args.raw_dir, args.tier, ref, chk)
        if args.mode == "quick" and n == 0:
            chk.fail("quick mode: no editor logs")
        check_camera_logs(args.raw_dir, ref, chk)
        check_micro_logs(args.raw_dir, chk)
    else:
        chk.fail(f"raw directory not found: {args.raw_dir}")
    if args.check_msis:
        check_msis(chk)

    print("=== Stele Expected-Output Verification ===")
    for tag, msgs in (("PASS", chk.passes), ("WARN", chk.warns), ("FAIL", chk.fails)):
        for m in msgs:
            print(f"  [{tag}] {m}")
    print(f"Summary: {len(chk.passes)} PASS, {len(chk.warns)} WARN, {len(chk.fails)} FAIL")
    return 0 if not chk.fails else 1


if __name__ == "__main__":
    raise SystemExit(main())
