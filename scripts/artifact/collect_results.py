#!/usr/bin/env python3
"""Collect compress_bench run logs into one CSV of headline editor results.

Usage: collect_results.py OUT.csv RUN_LOG [RUN_LOG ...]

Each run log is a single-run log (`compress_*.log` written by `scripts/artifact/full.sh` or a
single-run `run.log`) or a multi-bench log with "== bench <item> ==" headers
(e.g. `python3 scripts/artifact/collect_results.py bench/reference/editor-results-new-edits.csv
bench/reference/raw/newedits-*-31b5b76e.log` regenerates the additional-edit reference CSV).
The script reads the provenance block (host: the CPU model from lscpu; tier: the "stele_tier="
marker that full.sh writes, else inferred from the host), the CSV block emitted by compress_bench
(header line starting with "edit,"), and the peak RSS reported by /usr/bin/time -v. Peak RSS is
reported in GiB (KiB / 1024^2). Rows are sorted by tier, zero knowledge, resolution and edit.

When several logs measure the same (tier, node family, zk, edit, profile, geometry, thread count),
each timing column is the median across those independent jobs (each job already reports the median
of its repetitions); `runs` records how many jobs were combined and `log` lists them. Proof bytes
must agree across jobs.
"""
import csv
import re
import sys
from pathlib import Path

FIELDS = ["tier", "host", "zk", "edit", "edit_profile", "w", "h", "threads", "reps",
          "prove_s", "verify_s", "verify_vk_1t_s", "proof_bytes", "peak_rss_gib", "runs", "log"]


def cpu_label(text: str) -> str:
    """Host label from the CPU model in the run log (e.g. "epyc9755", "neoverse-n1")."""
    m = re.search(r"(?:Model name:|brand_string:)\s*(?:AMD )?(EPYC \d+|Neoverse-N1|Apple M\S+(?: \w+)?)", text)
    if m:
        return re.sub(r"\s+", "", m.group(1)).lower()
    m = re.search(r"Model name:\s*(.+)", text)
    if not m:
        return "?"
    name = re.sub(r"\((R|TM)\)|\bCPU\b|\bProcessor\b|@.*$|\d+-Core", "", m.group(1), flags=re.I)
    return re.sub(r"[^a-z0-9]+", "", name.lower()) or "?"


def tier_of(host: str, text: str) -> str:
    m = re.search(r"\bstele_tier=(\w+)", text)
    if m:
        t = m.group(1)
        if t == "native":
            t = "arm" if re.search(r"Architecture:\s*aarch64", text) else (
                "avx512" if re.search(r"\bavx512f\b", text) else "avx2")
        if t == "avx2" and host != "epyc7763":
            # The AVX2 build on an AVX-512 host is the ISA-only comparison point.
            t = "avx2-isa"
        return t
    if re.search(r"machdep\.cpu\.brand_string: Apple", text):
        return "apple"
    if host == "epyc7763":
        return "avx2"
    if "stele-target-x86-avx2" in text:
        return "avx2-isa"
    if host == "neoverse-n1":
        return "arm"
    return "avx512"


def log_name(path: Path) -> str:
    return path.parent.name if path.name == "run.log" else path.stem


def safe_int(v) -> int:
    try:
        return int(v)
    except (TypeError, ValueError):
        return 0


def canonical_edit_name(raw_edit: str, item: str, row: dict) -> str:
    """Disambiguate tone variants from a "== bench <item> ==" header."""
    if raw_edit != "tone" or not item:
        return raw_edit
    m = re.search(r"E2E_TONE=([^,\s]+)", item)
    if not m:
        return raw_edit
    spec = m.group(1)
    form, _, param = spec.partition(":")
    param = param.lstrip("+").replace("/", "_").replace("-", "m")
    name = f"tone_{form.lower()}{param}"
    has_crop = bool(re.search(r"E2E_TONE_(?:X0|Y0|W|H)=", item)) or (
        row.get("out_w") and row.get("w") and (row["out_w"] != row["w"] or row.get("out_h") != row.get("h"))
    )
    return f"crop_{name}" if has_crop else name


def parse_block(text: str, host: str, tier: str, log_id: str, item: str = ""):
    lines = text.splitlines()
    idx = [i for i, l in enumerate(lines) if l.startswith("edit,")]
    if not idx or idx[0] + 1 >= len(lines):
        return None
    header = lines[idx[0]].split(",")
    values = lines[idx[0] + 1].split(",")
    if len(values) < len(header):
        return None
    row = dict(zip(header, values))
    if not row.get("edit_profile") or not row.get("prove_s"):
        return None
    if row.get("verified") not in (None, "", "true"):
        sys.exit(f"{log_id}: unverified row for {item or row.get('edit')}: verified={row.get('verified')}")
    # macOS: the peak memory footprint (bytes) is the analogue of Linux peak RSS; macOS resident
    # size also counts freed pages that the allocator keeps mapped.
    fp = re.search(r"^\s*(\d+)\s+peak memory footprint$", text, re.M)
    rss = re.search(r"Maximum resident set size \(kbytes\): (\d+)", text)
    return {
        "tier": tier,
        "host": host,
        "zk": "1" if row.get("edit_profile", "").endswith("_zk") else "0",
        "edit": canonical_edit_name(row.get("edit", ""), item, row),
        "edit_profile": row.get("edit_profile", ""),
        "w": row.get("w", ""),
        "h": row.get("h", ""),
        "threads": row.get("threads", ""),
        "reps": row.get("reps", ""),
        "prove_s": row.get("prove_s", ""),
        "verify_s": row.get("verify_s", ""),
        "verify_vk_1t_s": row.get("verify_vk_1t_s", ""),
        "proof_bytes": row.get("proof_bytes", ""),
        "peak_rss_gib": (f"{int(fp.group(1)) / 1024**3:.3f}" if fp
                         else f"{int(rss.group(1)) / 1024**2:.3f}" if rss else ""),
        "log": log_id,
    }


def parse(path: Path):
    text = path.read_text(errors="replace")
    host = cpu_label(text)
    tier = tier_of(host, text)
    log_id = log_name(path)
    parts = re.split(r"(?m)^== bench ([^\n]+) ==\n", text)
    if len(parts) > 1:
        rows = []
        for i in range(1, len(parts), 2):
            item, body = parts[i].strip(), parts[i + 1]
            r = parse_block(body, host, tier, log_id, item=item)
            if r:
                rows.append(r)
        return rows
    r = parse_block(text, host, tier, log_id)
    return [r] if r else []


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2


def combine(group):
    if len(group) == 1:
        return dict(group[0], runs="1")
    sizes = {g["proof_bytes"] for g in group}
    if len(sizes) != 1:
        sys.exit(f"proof bytes differ across runs of {group[0]['edit_profile']}: {sizes}")
    out = dict(group[0])
    for col, fmt in (("prove_s", "{:.4f}"), ("verify_s", "{:.4f}"),
                     ("verify_vk_1t_s", "{:.4f}"), ("peak_rss_gib", "{:.3f}")):
        vals = [float(g[col]) for g in group if g.get(col)]
        out[col] = fmt.format(median(vals)) if vals else ""
    out["host"] = "+".join(sorted({g["host"] for g in group}))
    out["runs"] = str(len(group))
    out["log"] = " ".join(g["log"] for g in group)
    return out


def main() -> None:
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    logs = [Path(p) for p in sys.argv[2:]]
    parsed = []
    missing = []
    failed = []
    for p in logs:
        rs = parse(p)
        if rs:
            parsed.extend(rs)
        else:
            missing.append(p)
        if "BENCH_FAILED" in p.read_text(errors="replace"):
            failed.append(p)
    if failed or missing:
        shown = failed or missing
        names = " ".join(log_name(p) for p in shown[:10])
        suffix = f": {names}" if names else ""
        print(f"warning: {len(missing)} of {len(logs)} logs have no result row"
              f" ({len(failed)} marked BENCH_FAILED){suffix}",
              file=sys.stderr)
    groups = {}
    for r in parsed:
        key = (r["tier"], r["host"], r["zk"], r["edit"], r["edit_profile"], r["w"], r["h"], r["threads"])
        groups.setdefault(key, []).append(r)
    rows = [combine(g) for g in groups.values()]
    rows.sort(key=lambda r: (
        r["tier"], r["host"], safe_int(r["threads"]), r["zk"],
        safe_int(r["w"]) * safe_int(r["h"]), r["edit"],
    ))
    with open(sys.argv[1], "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {sys.argv[1]}")


if __name__ == "__main__":
    main()
