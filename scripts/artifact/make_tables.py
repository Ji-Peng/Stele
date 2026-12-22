#!/usr/bin/env python3
"""Parse raw Stele benchmark and baseline logs into normalized CSVs and LaTeX tables.

Reads logs from --raw-dir (default: results/raw):
  - compress_*.log : compress_bench outputs (with /usr/bin/time -v peak RSS)
  - camera_*.log   : camera_bench outputs
  - micro_*.log    : bench outputs (ML-DSA-65)
  - baseline_*.log : baselines/*/reproduce.sh outputs (RESULT,... / SKIP,...)

Writes normalized CSV files to --csv-dir and LaTeX snippets to --tex-dir.
"""

import argparse
import csv
import re
from pathlib import Path
from typing import Any, Dict, List, Optional


RSS_RE = re.compile(r"Maximum resident set size \(kbytes\):\s*(\d+)")
HOST_TIER_RE = re.compile(r"^#\s*host_provenance\b.*\b(?:stele_)?tier=([A-Za-z0-9_.-]+)")
PROV_KV_RE = re.compile(r"([a-zA-Z0-9_]+)=([^\s]+)")
CAM_ROW_RE = re.compile(r"^(signer2|fast|fastzk),(\d+),([0-9.]+),([0-9.]+),([0-9.]+)\s*$")
WM_RE = re.compile(r"working memory:\s*(\d+)\s*bytes", re.IGNORECASE)
MLDSA_ROW_RE = re.compile(
    r"^mldsa65,([^,]+),(\d+),([0-9.]+),([0-9.]+),([0-9.]+),(\d+),(\d+),(\d+)\s*$"
)


def parse_rss_kb(text: str) -> Optional[int]:
    matches = RSS_RE.findall(text)
    return max(int(x) for x in matches) if matches else None


def parse_compress_log(path: Path) -> List[Dict[str, Any]]:
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    rss_kb = parse_rss_kb(text)
    tier = "unknown"
    prov: Dict[str, str] = {}

    header: Optional[List[str]] = None
    rows: List[Dict[str, Any]] = []
    for line in lines:
        s = line.strip()
        m = HOST_TIER_RE.match(s)
        if m:
            tier = m.group(1)
            continue
        if s.startswith("# provenance "):
            for k, v in PROV_KV_RE.findall(s[len("# provenance ") :]):
                prov[k] = v
            continue
        if s.startswith("edit,camera_profile,edit_profile,"):
            header = s.split(",")
            continue
        if header is not None and s and not s.startswith("#"):
            parts = s.split(",")
            if len(parts) == len(header):
                rec = dict(zip(header, parts))
                rec["tier"] = tier
                rec["source_log"] = path.name
                rec["peak_rss_kb"] = str(rss_kb) if rss_kb is not None else ""
                rec["camera_digest"] = prov.get("camera_digest", "")
                rec["edit_digest"] = prov.get("edit_digest", "")
                rows.append(rec)
                header = None
    return rows


def parse_camera_log(path: Path) -> List[Dict[str, Any]]:
    text = path.read_text(encoding="utf-8", errors="replace")
    rss_kb = parse_rss_kb(text)
    wm_m = WM_RE.search(text)
    wm = wm_m.group(1) if wm_m else ""
    aes_mode = "no_aesce" if "no_aesce" in path.name or "no_aes_ce=1" in text else "aesce"
    rows: List[Dict[str, Any]] = []
    for line in text.splitlines():
        m = CAM_ROW_RE.match(line.strip())
        if m:
            rows.append(
                {
                    "source_log": path.name,
                    "aes_mode": aes_mode,
                    "stage": m.group(1),
                    "threads": m.group(2),
                    "median_s": m.group(3),
                    "min_s": m.group(4),
                    "max_s": m.group(5),
                    "working_memory_bytes": wm,
                    "peak_rss_kb": str(rss_kb) if rss_kb is not None else "",
                }
            )
    return rows


def parse_mldsa_log(path: Path) -> List[Dict[str, Any]]:
    text = path.read_text(encoding="utf-8", errors="replace")
    tier = "unknown"
    rows: List[Dict[str, Any]] = []
    for line in text.splitlines():
        s = line.strip()
        m = HOST_TIER_RE.match(s)
        if m:
            tier = m.group(1)
            continue
        m = MLDSA_ROW_RE.match(s)
        if m:
            rows.append(
                {
                    "source_log": path.name,
                    "tier": tier,
                    "backend": m.group(1),
                    "iters": m.group(2),
                    "keygen_med_us": m.group(3),
                    "sign_med_us": m.group(4),
                    "verify_med_us": m.group(5),
                    "pk_bytes": m.group(6),
                    "sk_bytes": m.group(7),
                    "sig_bytes": m.group(8),
                }
            )
    return rows


def parse_baseline_log(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if s.startswith("RESULT,"):
            parts = s.split(",")
            if len(parts) >= 8:
                rows.append(
                    {
                        "kind": "RESULT",
                        "system": parts[1],
                        "edit": parts[2],
                        "size": parts[3],
                        "phase": parts[4],
                        "seconds": parts[5],
                        "proof_bytes": parts[6],
                        "peak_rss_kb": parts[7],
                        "reason": "",
                        "source_log": path.name,
                    }
                )
        elif s.startswith("SKIP,"):
            parts = s.split(",", 4)
            if len(parts) >= 5:
                rows.append(
                    {
                        "kind": "SKIP",
                        "system": parts[1],
                        "edit": parts[2],
                        "size": parts[3],
                        "phase": "",
                        "seconds": "",
                        "proof_bytes": "",
                        "peak_rss_kb": "",
                        "reason": parts[4],
                        "source_log": path.name,
                    }
                )
    return rows


def write_csv(path: Path, fieldnames: List[str], rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def fmt_mib(rss_kb_str: str) -> str:
    if not rss_kb_str:
        return "--"
    try:
        return f"{int(rss_kb_str) / 1024.0:.1f}"
    except ValueError:
        return "--"


def fmt_gib(rss_kb_str: str) -> str:
    if not rss_kb_str:
        return "--"
    try:
        return f"{int(rss_kb_str) / (1024.0 * 1024.0):.2f}"
    except ValueError:
        return "--"


def render_edit_table(rows: List[Dict[str, Any]], caption: str, label: str) -> str:
    edit_order = {"crop": 0, "gray": 1, "blur": 2, "resize": 3}
    pretty_edit = {"crop": "Crop", "gray": "Grayscale", "blur": "Box blur", "resize": "Resize"}
    ordered = sorted(rows, key=lambda r: (r.get("tier", ""), edit_order.get(r["edit"], 99)))
    lines = [
        f"% Auto-generated by scripts/artifact/make_tables.py ({label})",
        r"\begin{table}[t]",
        r"\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r"Tier & Edit & Threads & Prove (s) & Verify (s) & Proof (KiB) & RSS (GiB) & OK \\",
        r"\midrule",
    ]
    for r in ordered:
        proof_kib = float(r["proof_bytes"]) / 1024.0
        ok_sym = r"\checkmark" if r.get("verified") == "true" else r"$\times$"
        lines.append(
            f"\\texttt{{{r.get('tier', 'native')}}} & {pretty_edit.get(r['edit'], r['edit'])} & "
            f"{r['threads']} & {float(r['prove_s']):.3f} & {float(r['verify_s']):.3f} & "
            f"{proof_kib:.1f} & {fmt_gib(r.get('peak_rss_kb', ''))} & {ok_sym} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    return "\n".join(lines)


def render_sizes_table(rows: List[Dict[str, Any]]) -> str:
    seen = {}
    for r in rows:
        seen[r["edit_profile"]] = r
    lines = [
        "% Auto-generated by scripts/artifact/make_tables.py (Table T-sizes)",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Exact compressed proof byte breakdown by registered edit profile.}",
        r"\label{tab:sizes}",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Profile & Header (B) & Folds (B) & Terminal (B) & Proof (B) & Cam.\ Com.\ (B) & ML-DSA (B) \\",
        r"\midrule",
    ]
    for prof_name in sorted(seen):
        r = seen[prof_name]
        prof_esc = prof_name.replace("_", r"\_")
        lines.append(
            f"\\texttt{{{prof_esc}}} & {int(r['header_bytes']):,} & {int(r['folds_bytes']):,} & "
            f"{int(r['terminal_bytes']):,} & {int(r['proof_bytes']):,} & "
            f"{int(r['camera_commitment_bytes']):,} & {int(r['camera_sig_bytes']):,} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    return "\n".join(lines)


def render_baselines_table(rows: List[Dict[str, Any]]) -> str:
    lines = [
        "% Auto-generated by scripts/artifact/make_tables.py (Table T-baselines)",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Same-hardware baseline measurements (VerITAS, HyperVerITAS, VIMz, TilesProof).}",
        r"\label{tab:baselines}",
        r"\begin{tabular}{llllrrr}",
        r"\toprule",
        r"System & Edit & Size & Phase & Time (s) & Proof (B) & RSS (MiB) \\",
        r"\midrule",
    ]
    for r in rows:
        if r["kind"] == "RESULT":
            sys_esc = r["system"].replace("_", r"\_")
            edit_esc = r["edit"].replace("_", r"\_")
            lines.append(
                f"\\texttt{{{sys_esc}}} & {edit_esc} & {r['size']} & {r['phase']} & "
                f"{r['seconds']} & {r['proof_bytes']} & {fmt_mib(r['peak_rss_kb'])} \\\\"
            )
        else:
            sys_esc = r["system"].replace("_", r"\_")
            edit_esc = r["edit"].replace("_", r"\_")
            reason_esc = r["reason"].replace("_", r"\_")
            lines.append(
                f"\\texttt{{{sys_esc}}} & {edit_esc} & {r['size']} & \\multicolumn{{4}}{{l}}{{SKIP: {reason_esc}}} \\\\"
            )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, default=Path("results/raw"), help="Directory of raw benchmark logs")
    ap.add_argument("--csv-dir", type=Path, default=Path("results/csv"), help="Output directory for normalized CSVs")
    ap.add_argument("--tex-dir", type=Path, default=Path("results/tables"), help="Output directory for LaTeX snippets")
    args = ap.parse_args()

    if not args.raw_dir.is_dir():
        print(f"make_tables.py: raw directory does not exist: {args.raw_dir}")
        return 1

    compress_rows: List[Dict[str, Any]] = []
    camera_rows: List[Dict[str, Any]] = []
    mldsa_rows: List[Dict[str, Any]] = []
    baseline_rows: List[Dict[str, Any]] = []

    for log in sorted(args.raw_dir.glob("*.log")):
        name = log.name
        if name.startswith("compress_"):
            compress_rows.extend(parse_compress_log(log))
        elif name.startswith("camera_"):
            camera_rows.extend(parse_camera_log(log))
        elif name.startswith("micro_"):
            mldsa_rows.extend(parse_mldsa_log(log))
        elif name.startswith("baseline_"):
            baseline_rows.extend(parse_baseline_log(log))

    args.csv_dir.mkdir(parents=True, exist_ok=True)
    args.tex_dir.mkdir(parents=True, exist_ok=True)
    generated: List[Path] = []

    if compress_rows:
        cols = [
            "tier", "edit", "camera_profile", "edit_profile", "w", "h", "out_w", "out_h",
            "threads", "reps", "commit_s", "apply_s", "prove_s", "serialize_s", "verify_s",
            "header_bytes", "folds_bytes", "terminal_bytes", "proof_bytes",
            "camera_commitment_bytes", "camera_sig_bytes", "peak_rss_kb",
            "verified", "camera_digest", "edit_digest", "source_log",
        ]
        p = args.csv_dir / "compress_summary.csv"
        write_csv(p, cols, compress_rows)
        generated.append(p)

        rows_30 = [r for r in compress_rows if r["w"] == "6000" and r["h"] == "5000"]
        rows_12 = [r for r in compress_rows if r["w"] == "4000" and r["h"] == "3000"]
        if rows_30:
            t30 = args.tex_dir / "table_edit30.tex"
            t30.write_text(
                render_edit_table(rows_30, r"30\,MP compressed edit proving and verification (Table T-edit30).", "tab:edit30"),
                encoding="utf-8",
            )
            generated.append(t30)
        if rows_12:
            t12 = args.tex_dir / "table_edit12.tex"
            t12.write_text(
                render_edit_table(rows_12, r"12\,MP compressed edit proving and verification (Table T-edit12).", "tab:edit12"),
                encoding="utf-8",
            )
            generated.append(t12)
        tsz = args.tex_dir / "table_sizes.tex"
        tsz.write_text(render_sizes_table(compress_rows), encoding="utf-8")
        generated.append(tsz)

    if camera_rows:
        p = args.csv_dir / "camera_summary.csv"
        write_csv(
            p,
            ["source_log", "aes_mode", "stage", "threads", "median_s", "min_s", "max_s", "working_memory_bytes", "peak_rss_kb"],
            camera_rows,
        )
        generated.append(p)

    if mldsa_rows:
        p = args.csv_dir / "mldsa_summary.csv"
        write_csv(
            p,
            ["source_log", "tier", "backend", "iters", "keygen_med_us", "sign_med_us", "verify_med_us", "pk_bytes", "sk_bytes", "sig_bytes"],
            mldsa_rows,
        )
        generated.append(p)

    if baseline_rows:
        p = args.csv_dir / "baselines_summary.csv"
        write_csv(
            p,
            ["kind", "system", "edit", "size", "phase", "seconds", "proof_bytes", "peak_rss_kb", "reason", "source_log"],
            baseline_rows,
        )
        generated.append(p)
        tb = args.tex_dir / "table_baselines.tex"
        tb.write_text(render_baselines_table(baseline_rows), encoding="utf-8")
        generated.append(tb)

    print(f"make_tables.py: generated {len(generated)} file(s):")
    for g in generated:
        print(f"  - {g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
