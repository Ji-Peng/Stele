#!/usr/bin/env python3
"""Collect Android phone verifier/prover stdout logs into bench/reference/phone-results.csv.

Usage:
  python3 scripts/artifact/collect_phone.py OUT.csv DEVICE_DIR [DEVICE_DIR ...]

Example:
  python3 scripts/artifact/collect_phone.py bench/reference/phone-results.csv \
    bench/reference/raw-phone/pixel8a-31b5b76e \
    bench/reference/raw-phone/pixel10-31b5b76e

Each DEVICE_DIR holds device.txt (model, soc, CPU frequencies, pin_1t core) and per-edit
<profile>-<edit>.stdout files written by compress_bench (ZK mode; prove uses all cores,
verify_vk_1t_s is pinned to the fastest core via STELE_BENCH_VERIFY_CPU, verify_vk_all_s
uses all cores; medians of 5 after 1 warm-up).
"""
import csv
import re
import sys
from pathlib import Path

FIELDS = [
    "device",
    "soc",
    "zk",
    "edit",
    "w",
    "h",
    "threads",
    "prove_s",
    "verify_vk_1t_pinned_s",
    "verify_vk_all_s",
    "proof_bytes",
    "verified",
    "log",
]


def parse_device(dir_path: Path) -> tuple[str, str]:
    dev_file = dir_path / "device.txt"
    if not dev_file.is_file():
        sys.exit(f"collect_phone: missing {dev_file}")
    first = dev_file.read_text(errors="replace").splitlines()[0]
    m_model = re.search(r"\bmodel=(.+?)\s+soc=", first)
    m_soc = re.search(r"\bsoc=(.+?)\s+mfr=", first)
    if not m_model or not m_soc:
        sys.exit(f"collect_phone: cannot parse model/soc from {dev_file}: {first!r}")
    device = re.sub(r"\s+", "", m_model.group(1)).lower()
    soc = m_soc.group(1).strip()
    return device, soc


def canonical_edit(row: dict, text: str) -> str:
    raw = row.get("edit", "")
    if raw != "tone":
        return raw
    m_curve = re.search(r"^#\s*tone\s+curve=([^\s]+)", text, re.M)
    if not m_curve:
        return raw
    form, _, param = m_curve.group(1).partition(":")
    param = param.lstrip("+").replace("/", "_").replace("-", "m")
    name = f"tone_{form.lower()}{param}"
    cropped = row.get("out_w") != row.get("w") or row.get("out_h") != row.get("h")
    return f"crop_{name}" if cropped else name


def parse_stdout(path: Path, device: str, soc: str) -> dict:
    text = path.read_text(errors="replace")
    lines = text.splitlines()
    idx = [i for i, l in enumerate(lines) if l.startswith("edit,")]
    if len(idx) != 1 or idx[0] + 1 >= len(lines):
        sys.exit(f"collect_phone: expected one CSV block in {path}")
    header = lines[idx[0]].split(",")
    values = lines[idx[0] + 1].split(",")
    if len(values) < len(header):
        sys.exit(f"collect_phone: truncated CSV row in {path}")
    row = dict(zip(header, values))
    if row.get("verified") != "true":
        sys.exit(f"collect_phone: unverified row in {path}: verified={row.get('verified')!r}")
    zk = "1" if row.get("edit_profile", "").endswith("_zk") else "0"
    return {
        "device": device,
        "soc": soc,
        "zk": zk,
        "edit": canonical_edit(row, text),
        "w": row["w"],
        "h": row["h"],
        "threads": row["threads"],
        "prove_s": row["prove_s"],
        "verify_vk_1t_pinned_s": row["verify_vk_1t_s"],
        "verify_vk_all_s": row["verify_vk_all_s"],
        "proof_bytes": row["proof_bytes"],
        "verified": row["verified"],
        "log": f"{path.parent.name}/{path.name}",
    }


def main() -> None:
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    out_path = Path(sys.argv[1])
    rows = []
    for raw_dir in sys.argv[2:]:
        d = Path(raw_dir)
        device, soc = parse_device(d)
        stdouts = sorted(d.glob("*.stdout"))
        if not stdouts:
            sys.exit(f"collect_phone: no *.stdout files in {d}")
        for p in stdouts:
            rows.append(parse_stdout(p, device, soc))
    rows.sort(key=lambda r: (r["device"], int(r["zk"]), int(r["w"]) * int(r["h"]), r["edit"]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {out_path}")


if __name__ == "__main__":
    main()
