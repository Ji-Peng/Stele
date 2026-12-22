#!/usr/bin/env python3
"""Camera-CPU projection and direct RK3308B board analyzer for Stele's streaming signer.

Not used by the paper (the paper uses direct RK3308B board measurements via make_paper_numbers.py).

Separates measurement (scripts/artifact/bench_camera.sh) from performance modeling:
  T_A35 = T_N1 * (f_N1 / f_A35) * R_cyc

Default Cortex-A35 camera model (4x Cortex-A35 @ 1.3 GHz, Rockchip RK3308B class):
  - f_A35:        1.3 GHz (sensitivity range 1.0 - 1.5 GHz)
  - R_cyc scalar: 2.5 (sensitivity range 2.0 - 3.0)
  - R_cyc NEON:   4.0 (sensitivity range 3.0 - 4.5)

IPC sanity check (when perf stat counters are present in the ARM log):
  - IPC_N1 = instructions / cycles
  - Scalar ceiling: IPC_N1 / R_cyc_scalar <= 1.2  (A35 in-order dual-issue scalar cap)
  - NEON ceiling:   IPC_N1 / R_cyc_neon   <= 0.5  (A35 128-bit NEON issue cap)

Direct hardware mode (--board):
  - Reads direct RK3308B camera_bench logs without analytical scaling.
  - When --ref-n1-log is also given, computes empirically calibrated R_cyc.
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_F_A35_GHZ = 1.3
DEFAULT_F_A35_RANGE = (1.0, 1.5)
DEFAULT_F_N1_FALLBACK_GHZ = 2.6

R_CYC_MODELS: Dict[str, Tuple[float, float, float, float]] = {
    # mode -> (point, low, high, a35_ipc_ceiling)
    "scalar": (2.5, 2.0, 3.0, 1.2),
    "neon": (4.0, 3.0, 4.5, 0.5),
}

ROW_RE = re.compile(
    r"^(signer2|fast),(\d+),([0-9.]+),([0-9.]+),([0-9.]+)\s*$"
)
META_RE = re.compile(
    r"^#\s*camera_bench\s+mp=([0-9.]+)\s+values=(\d+)\s+m=(\d+)\s+r=(\d+)\s+kappa=(\d+)\s+kappa2=(\d+)\s+reps=(\d+)"
)
WM_RE = re.compile(r"working memory:\s*(\d+)\s*bytes", re.IGNORECASE)
FREQ_KV_RE = re.compile(r"scaling_cur_freq_(?:before|after)_khz=(\d+)")
FREQ_RAW_RE = re.compile(r"^\s*(\d{6,7})\s*$")
MAX_MHZ_RE = re.compile(r"CPU max MHz:\s*([0-9.]+)")
CYCLES_RE = re.compile(r"^\s*([0-9,]+)\s+cycles(?::[a-z]+)?\b")
INSTR_RE = re.compile(r"^\s*([0-9,]+)\s+instructions(?::[a-z]+)?\b")
TASK_CLK_RE = re.compile(r"^\s*([0-9,\.]+)\s+msec\s+task-clock\b")
RSS_RE = re.compile(r"Maximum resident set size \(kbytes\):\s*(\d+)")


def parse_camera_log(path: Path) -> Dict[str, Any]:
    text = path.read_text(encoding="utf-8", errors="replace")
    rows: List[Dict[str, Any]] = []
    meta: Dict[str, Any] = {}
    working_mem_bytes: Optional[int] = None
    freqs_khz: List[int] = []
    max_mhz: Optional[float] = None
    cycles: Optional[int] = None
    instructions: Optional[int] = None
    task_clock_ms: Optional[float] = None
    peak_rss_kb: Optional[int] = None
    no_perf = False

    for line in text.splitlines():
        s = line.strip()
        if s == "NO_PERF":
            no_perf = True
        m = META_RE.match(s)
        if m:
            meta = {
                "mp": float(m.group(1)),
                "values": int(m.group(2)),
                "m": int(m.group(3)),
                "r": int(m.group(4)),
                "kappa": int(m.group(5)),
                "kappa2": int(m.group(6)),
                "reps": int(m.group(7)),
            }
            continue
        m = WM_RE.search(s)
        if m:
            working_mem_bytes = int(m.group(1))
            continue
        m = ROW_RE.match(s)
        if m:
            rows.append(
                {
                    "stage": m.group(1),
                    "threads": int(m.group(2)),
                    "median_s": float(m.group(3)),
                    "min_s": float(m.group(4)),
                    "max_s": float(m.group(5)),
                }
            )
            continue
        m = FREQ_KV_RE.search(s)
        if m:
            freqs_khz.append(int(m.group(1)))
            continue
        m = FREQ_RAW_RE.match(line)
        if m:
            val = int(m.group(1))
            if 500_000 <= val <= 6_000_000:
                freqs_khz.append(val)
            continue
        m = MAX_MHZ_RE.search(s)
        if m:
            max_mhz = float(m.group(1))
            continue
        m = CYCLES_RE.match(line)
        if m:
            cycles = int(m.group(1).replace(",", ""))
            continue
        m = INSTR_RE.match(line)
        if m:
            instructions = int(m.group(1).replace(",", ""))
            continue
        m = TASK_CLK_RE.match(line)
        if m:
            task_clock_ms = float(m.group(1).replace(",", ""))
            continue
        m = RSS_RE.search(s)
        if m:
            peak_rss_kb = int(m.group(1))

    freq_ghz: Optional[float] = None
    freq_source = "missing"
    if freqs_khz:
        freq_ghz = (sum(freqs_khz) / len(freqs_khz)) / 1e6
        freq_source = "scaling_cur_freq"
    elif max_mhz is not None:
        freq_ghz = max_mhz / 1e3
        freq_source = "lscpu_max_mhz"

    ipc = (instructions / cycles) if (cycles and instructions) else None
    effective_ghz = (
        (cycles / (task_clock_ms * 1e6))
        if (cycles and task_clock_ms and task_clock_ms > 0)
        else None
    )
    if freq_ghz is None and effective_ghz is not None:
        freq_ghz = effective_ghz
        freq_source = "perf_cycles_per_task_clock"

    return {
        "path": str(path),
        "meta": meta,
        "working_memory_bytes": working_mem_bytes,
        "rows": rows,
        "freq_ghz": freq_ghz,
        "freq_source": freq_source,
        "perf": {
            "available": not no_perf and cycles is not None and instructions is not None,
            "cycles": cycles,
            "instructions": instructions,
            "task_clock_ms": task_clock_ms,
            "ipc": ipc,
            "effective_ghz": effective_ghz,
        },
        "peak_rss_kb": peak_rss_kb,
    }


def check_ipc_sanity(ipc_n1: Optional[float], mode: str) -> Dict[str, Any]:
    r_pt, _, _, ceiling = R_CYC_MODELS[mode]
    if ipc_n1 is None:
        return {
            "status": "UNAVAILABLE",
            "ipc_n1": None,
            "ipc_a35_est": None,
            "ceiling": ceiling,
            "note": "perf stat cycles/instructions absent in log",
        }
    ipc_a35 = ipc_n1 / r_pt
    ok = ipc_a35 <= ceiling
    return {
        "status": "PASS" if ok else "WARN",
        "ipc_n1": round(ipc_n1, 4),
        "ipc_a35_est": round(ipc_a35, 4),
        "ceiling": ceiling,
        "note": (
            f"IPC_A35={ipc_a35:.3f} <= {ceiling:.2f} ({mode} issue cap)"
            if ok
            else f"IPC_A35={ipc_a35:.3f} > {ceiling:.2f} ({mode} issue cap; review R_cyc)"
        ),
    }


def project_dataset(
    parsed: Dict[str, Any],
    label: str,
    f_n1_override: Optional[float],
    f_a35: float,
    f_a35_range: Tuple[float, float],
    default_mode: str,
) -> Dict[str, Any]:
    f_n1 = f_n1_override if f_n1_override is not None else parsed["freq_ghz"]
    freq_note = "cli_override" if f_n1_override is not None else parsed["freq_source"]
    if f_n1 is None:
        f_n1 = DEFAULT_F_N1_FALLBACK_GHZ
        freq_note = f"fallback_{DEFAULT_F_N1_FALLBACK_GHZ}GHz"

    ipc_checks = {
        mode: check_ipc_sanity(parsed["perf"]["ipc"], mode)
        for mode in ("scalar", "neon")
    }

    projected_rows: List[Dict[str, Any]] = []
    for row in parsed["rows"]:
        # StreamSigner (`signer2`) is primarily scalar/AES-CE; `fast` uses NEON/SIMD paths.
        mode = default_mode
        if default_mode == "auto":
            mode = "neon" if row["stage"] == "fast" else "scalar"
        r_pt, r_lo, r_hi, _ = R_CYC_MODELS[mode]
        t_n1 = row["median_s"]
        scale_nom = f_n1 / f_a35
        t_point = t_n1 * scale_nom * r_pt
        t_rcyc_lo = t_n1 * scale_nom * r_lo
        t_rcyc_hi = t_n1 * scale_nom * r_hi
        t_full_lo = t_n1 * (f_n1 / f_a35_range[1]) * r_lo
        t_full_hi = t_n1 * (f_n1 / f_a35_range[0]) * r_hi
        projected_rows.append(
            {
                "label": label,
                "stage": row["stage"],
                "threads": row["threads"],
                "model": mode,
                "t_n1_s": round(t_n1, 4),
                "f_n1_ghz": round(f_n1, 3),
                "f_a35_ghz": round(f_a35, 3),
                "r_cyc_point": r_pt,
                "r_cyc_range": [r_lo, r_hi],
                "t_a35_point_s": round(t_point, 4),
                "t_a35_rcyc_band_s": [round(t_rcyc_lo, 4), round(t_rcyc_hi, 4)],
                "t_a35_full_band_s": [round(t_full_lo, 4), round(t_full_hi, 4)],
            }
        )

    return {
        "mode": "projection",
        "label": label,
        "source_log": parsed["path"],
        "meta": parsed["meta"],
        "working_memory_bytes": parsed["working_memory_bytes"],
        "peak_rss_kb": parsed["peak_rss_kb"],
        "f_n1_ghz": round(f_n1, 4),
        "f_n1_source": freq_note,
        "f_a35_ghz": f_a35,
        "f_a35_range_ghz": list(f_a35_range),
        "perf": parsed["perf"],
        "ipc_sanity": ipc_checks,
        "rows": projected_rows,
    }


def analyze_board_dataset(
    board_parsed: Dict[str, Any],
    label: str,
    f_a35: float,
    ref_n1_parsed: Optional[Dict[str, Any]],
    f_n1_override: Optional[float],
) -> Dict[str, Any]:
    ref_map: Dict[Tuple[str, int], float] = {}
    f_n1: Optional[float] = None
    if ref_n1_parsed is not None:
        f_n1 = f_n1_override if f_n1_override is not None else (ref_n1_parsed["freq_ghz"] or DEFAULT_F_N1_FALLBACK_GHZ)
        for r in ref_n1_parsed["rows"]:
            ref_map[(r["stage"], r["threads"])] = r["median_s"]

    measured_f_a35 = board_parsed["freq_ghz"] if board_parsed["freq_ghz"] is not None else f_a35
    out_rows: List[Dict[str, Any]] = []
    for row in board_parsed["rows"]:
        key = (row["stage"], row["threads"])
        t_board = row["median_s"]
        entry: Dict[str, Any] = {
            "label": label,
            "stage": row["stage"],
            "threads": row["threads"],
            "model": "direct_rk3308b",
            "t_a35_measured_s": round(t_board, 4),
            "t_a35_min_s": round(row["min_s"], 4),
            "t_a35_max_s": round(row["max_s"], 4),
            "f_a35_ghz": round(measured_f_a35, 3),
        }
        if key in ref_map and ref_map[key] > 0 and f_n1:
            r_emp = (t_board / ref_map[key]) * (measured_f_a35 / f_n1)
            entry["t_n1_s"] = round(ref_map[key], 4)
            entry["f_n1_ghz"] = round(f_n1, 3)
            entry["r_cyc_empirical"] = round(r_emp, 3)
        out_rows.append(entry)

    return {
        "mode": "board",
        "label": label,
        "source_log": board_parsed["path"],
        "meta": board_parsed["meta"],
        "working_memory_bytes": board_parsed["working_memory_bytes"],
        "peak_rss_kb": board_parsed["peak_rss_kb"],
        "f_a35_ghz": round(measured_f_a35, 4),
        "perf": board_parsed["perf"],
        "rows": out_rows,
    }


def render_latex(datasets: List[Dict[str, Any]]) -> str:
    lines = [
        "% Auto-generated by scripts/artifact/project_camera.py (Table T-camera)",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Camera-side 30\,MP streaming Ajtai commitment latency (4-core ARM envelope).}",
        r"\label{tab:camera}",
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"AES Path & Stage & Threads & Host (s) & Cortex-A35 (s) & Band / Emp.\ $R_{\text{cyc}}$ \\",
        r"\midrule",
    ]
    for ds in datasets:
        for r in ds["rows"]:
            aes_lbl = "AES-CE" if r["label"] == "aesce" else "No-CE (portable)"
            if ds["mode"] == "board":
                host_s = f"{r['t_n1_s']:.3f}" if "t_n1_s" in r else "--"
                a35_s = f"{r['t_a35_measured_s']:.3f}"
                extra = f"$R_{{\\text{{emp}}}}={r['r_cyc_empirical']:.2f}$" if "r_cyc_empirical" in r else "measured"
            else:
                host_s = f"{r['t_n1_s']:.3f}"
                a35_s = f"{r['t_a35_point_s']:.3f}"
                lo, hi = r["t_a35_rcyc_band_s"]
                extra = f"[{lo:.3f}, {hi:.3f}]"
            lines.append(
                f"{aes_lbl} & \\texttt{{{r['stage']}}} & {r['threads']} & {host_s} & {a35_s} & {extra} \\\\"
            )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", required=True, type=Path, help="Primary camera_bench log (AES-CE or RK3308B board)")
    ap.add_argument("--log-no-ce", type=Path, default=None, help="Optional STELE_NO_AES_CE=1 camera_bench log")
    ap.add_argument("--board", action="store_true", help="Direct Rockchip RK3308B hardware measurement mode")
    ap.add_argument("--ref-n1-log", type=Path, default=None, help="Optional Neoverse-N1 reference log for empirical R_cyc in --board mode")
    ap.add_argument("--mode", choices=("auto", "scalar", "neon"), default="auto", help="R_cyc model selection (auto: scalar for signer2, neon for fast)")
    ap.add_argument("--f-n1", type=float, default=None, help="Override host ARM frequency f_N1 in GHz")
    ap.add_argument("--f-a35", type=float, default=DEFAULT_F_A35_GHZ, help="Target Cortex-A35 frequency in GHz (default: 1.3)")
    ap.add_argument("--f-a35-min", type=float, default=DEFAULT_F_A35_RANGE[0], help="Sensitivity lower bound for f_A35 (GHz)")
    ap.add_argument("--f-a35-max", type=float, default=DEFAULT_F_A35_RANGE[1], help="Sensitivity upper bound for f_A35 (GHz)")
    ap.add_argument("--out-json", type=Path, default=None, help="Optional JSON output path")
    ap.add_argument("--out-tex", type=Path, default=None, help="Optional LaTeX table output path")
    args = ap.parse_args()

    inputs: List[Tuple[str, Path]] = [("aesce", args.log)]
    if args.log_no_ce is not None:
        inputs.append(("no_aesce", args.log_no_ce))

    ref_parsed = parse_camera_log(args.ref_n1_log) if args.ref_n1_log else None
    datasets: List[Dict[str, Any]] = []

    for label, path in inputs:
        if not path.is_file():
            print(f"project_camera.py: file not found: {path}", file=sys.stderr)
            return 2
        parsed = parse_camera_log(path)
        if not parsed["rows"]:
            print(f"project_camera.py: no camera_bench rows found in {path}", file=sys.stderr)
            return 1
        if args.board:
            ds = analyze_board_dataset(parsed, label, args.f_a35, ref_parsed, args.f_n1)
        else:
            ds = project_dataset(
                parsed,
                label,
                args.f_n1,
                args.f_a35,
                (args.f_a35_min, args.f_a35_max),
                args.mode,
            )
        datasets.append(ds)

    for ds in datasets:
        wm = ds["working_memory_bytes"]
        wm_str = f"{wm} B ({wm / 1024:.2f} KiB)" if wm is not None else "unknown"
        print(f"=== Camera Analysis [{ds['mode']}] ({ds['label']}) : {ds['source_log']} ===")
        print(f"Working memory: {wm_str} | Peak RSS: {ds['peak_rss_kb'] or 'NA'} KiB")
        if ds["mode"] == "projection":
            print(
                f"Clock ratio: f_N1={ds['f_n1_ghz']:.3f} GHz ({ds['f_n1_source']}) / "
                f"f_A35={ds['f_a35_ghz']:.3f} GHz (band {ds['f_a35_range_ghz'][0]:.2f}-{ds['f_a35_range_ghz'][1]:.2f} GHz)"
            )
            for m_name, chk in ds["ipc_sanity"].items():
                print(f"  IPC sanity [{m_name}]: {chk['status']} -- {chk['note']}")
            print(f"{'stage':<10} {'th':>3} {'model':<8} {'T_N1(s)':>9} {'T_A35(s)':>9} {'R_cyc band(s)':>18} {'full band(s)':>18}")
            for r in ds["rows"]:
                r_band = f"[{r['t_a35_rcyc_band_s'][0]:.3f}, {r['t_a35_rcyc_band_s'][1]:.3f}]"
                f_band = f"[{r['t_a35_full_band_s'][0]:.3f}, {r['t_a35_full_band_s'][1]:.3f}]"
                print(
                    f"{r['stage']:<10} {r['threads']:>3} {r['model']:<8} "
                    f"{r['t_n1_s']:>9.4f} {r['t_a35_point_s']:>9.4f} {r_band:>18} {f_band:>18}"
                )
        else:
            print(f"Direct RK3308B board frequency: {ds['f_a35_ghz']:.3f} GHz")
            print(f"{'stage':<10} {'th':>3} {'T_A35(s)':>10} {'min(s)':>9} {'max(s)':>9} {'R_cyc_emp':>10}")
            for r in ds["rows"]:
                remp = f"{r['r_cyc_empirical']:.3f}" if "r_cyc_empirical" in r else "NA"
                print(
                    f"{r['stage']:<10} {r['threads']:>3} {r['t_a35_measured_s']:>10.4f} "
                    f"{r['t_a35_min_s']:>9.4f} {r['t_a35_max_s']:>9.4f} {remp:>10}"
                )
        print()

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(datasets, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote JSON: {args.out_json}")

    if args.out_tex is not None:
        args.out_tex.parent.mkdir(parents=True, exist_ok=True)
        args.out_tex.write_text(render_latex(datasets), encoding="utf-8")
        print(f"Wrote LaTeX: {args.out_tex}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
