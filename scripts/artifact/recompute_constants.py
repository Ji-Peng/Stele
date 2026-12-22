#!/usr/bin/env python3
"""Recompute the paper's security constants from the profile parameters of the code.

Inputs: the JSON export of every registered profile (`stele_profiles dump`; built and run with
cargo unless --json is given). Outputs (under --out, default results/constants):

  msis.csv      every Module-SIS instance of every profile with beta_SVP and Core-SVP bits from
                tools/msis_estimate.py, cross-checked against the in-crate estimate and against
                tools/msis_table.txt;
  arity.csv     per-profile arities, r_0, M_ck (ZK and non-ZK), log2 K-hat;
  ledger.csv    per-tier knowledge-error terms (root PIOP numerator, sum of norm sum-check
                sizes, M_ck / |C_acc|) and the checkpoint knowledge error eps_ck, which is
                also the interactive knowledge error (the case of no oracle query);
  report.txt    the worst-case tables (tab:msis, tab:app-arity) regenerated from the above,
                and, with --paper, a cell-by-cell diff against the paper's LaTeX tables and
                in-text constants, plus the ZK ledger (tab:app-zk-ledger): the ideal-cipher
                JL row against its formula and both totals against the sum of the rows.

Usage:
  python3 scripts/artifact/recompute_constants.py [--json profiles.json] [--paper <paper dir>]
                                                 [--out results/constants] [--strict]
"""

import argparse
import os
import csv
import json
import math
import re
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

CRATE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CRATE / "tools"))
import msis_estimate as me  # noqa: E402

P = 18_446_744_069_414_584_289
D = 64
LOGQ, EXACT_Q = me.number(str(P))
P_ACC = 0.4209694136  # certified lower bound on Pr[c in C_acc] (src/challenge.rs)
LOG2_CACC = 64 * math.log2(5) + math.log2(P_ACC)
EPS_JL_ZK = 2.0 ** -155.574  # no-wrap JL error per ZK level under the ideal-cipher keystream
EPS_JL_NONZK = 2.0 ** -239.99  # modular JL error per non-ZK level under the same keystream
GATE_B = 500


def log2_sum(terms):
    return math.log2(sum(terms))


def load_profiles(args):
    if args.json:
        return json.loads(Path(args.json).read_text())
    cmd = ["cargo", "run", "--release", "--locked", "--quiet", "--bin", "stele_profiles", "--", "dump"]
    out = subprocess.run(cmd, cwd=CRATE, check=True, capture_output=True, text=True).stdout
    return json.loads(out)


def load_ledger_text(args):
    if args.ledger:
        return Path(args.ledger).read_text()
    if args.json:
        p = CRATE / "bench" / "reference" / "profiles-ledger.txt"
        return p.read_text() if p.is_file() else ""
    cmd = ["cargo", "run", "--release", "--locked", "--quiet", "--bin", "stele_profiles", "--", "ledger", "all"]
    return subprocess.run(cmd, cwd=CRATE, check=True, capture_output=True, text=True).stdout


REAL_GEOMS = {"9504x6320", "4128x2752", "4080x3072", "4032x3024"}


def parse_ledger_rows(ledger_text):
    """Parse `stele_profiles ledger all` table and recompute exact unrounded bounds from integer columns."""
    q = float(P)
    cacc = 2.0 ** LOG2_CACC
    rows = []
    for line in ledger_text.splitlines():
        if not line.startswith("| ") or line.startswith("| edit ") or line.startswith("|---"):
            continue
        c = [x.strip() for x in line.strip("|").split("|")]
        if len(c) < 15:
            continue
        edit, geom, mode = c[0], c[1], c[2]
        zk = mode == "ZK"
        group = "reg" if edit.startswith("hc_") else ("real" if geom in REAL_GEOMS else "bench")
        r_v, r_rem, r0 = int(c[4]), int(c[5]), int(c[6])
        ar = [int(x) for x in c[7].split(",")]
        m_ck = int(c[8])
        if zk:
            if m_ck != r0 + 2 * sum(ar) + 7:
                raise ValueError(f"ledger {edit}/{geom} ZK: M_ck={m_ck} != r0 + 2*sum(ar) + 7")
            log2_k_hat = 8.0 + math.log2(14) + math.log2(1 + r0) + sum(math.log2(1 + 2 * r) for r in ar)
            eps_ck = m_ck / cacc + 7.0 * EPS_JL_ZK + 7.0 * (q**-3 + q**-4) + 2048.0 / (q**4 - 1.0)
        else:
            rem = m_ck - r0 - 2 * sum(ar)
            if rem <= 0 or rem % 2 != 0:
                raise ValueError(f"ledger {edit}/{geom} non-ZK: invalid terminal remainder {rem}")
            rt = rem // 2
            log2_k_hat = 7.0 + math.log2(1 + r0) + math.log2(1 + 2 * rt) + sum(math.log2(1 + 2 * r) for r in ar)
            eps_ck = m_ck / cacc + 6.0 * EPS_JL_NONZK + 6.0 * (q**-3 + q**-4) + 2048.0 / (q**4)
        eps_max_num = max(r0, 2 * max(ar), 10)
        log2_eps_max = math.log2(eps_max_num) - LOG2_CACC
        log2_eps_ck = math.log2(eps_ck)
        printed_k, printed_emax, printed_eck = float(c[9]), float(c[11]), float(c[12])
        if abs(log2_k_hat - printed_k) > 0.0051:
            raise ValueError(f"ledger {edit}/{geom}: exact log2_K_hat={log2_k_hat:.6f} vs printed {printed_k}")
        if abs(log2_eps_max - printed_emax) > 0.00051:
            raise ValueError(f"ledger {edit}/{geom}: exact log2_eps_max={log2_eps_max:.6f} vs printed {printed_emax}")
        if abs(log2_eps_ck - printed_eck) > 0.00051:
            raise ValueError(f"ledger {edit}/{geom}: exact log2_eps_ck={log2_eps_ck:.6f} vs printed {printed_eck}")
        rows.append({
            "edit": edit, "geometry": geom, "zk": zk, "group": group,
            "r_v": r_v, "r_rem": r_rem, "r0": r0, "arities": ar, "M_ck": m_ck,
            "log2_K_hat": log2_k_hat, "eps_max_num": eps_max_num,
            "log2_eps_max": log2_eps_max, "log2_eps_ck": log2_eps_ck,
            "zero_abort": c[13], "digest": c[14],
        })
    return rows


def check_ledger(ledger_text, macros, problems, lines):
    """Cross-check derived-profile (new edits + 60 MP real capture) macros against exact ledger bounds."""
    if not ledger_text:
        return
    rows = parse_ledger_rows(ledger_text)
    bad = [r for r in rows if r["zk"] and not r["zero_abort"].endswith("(ok)")]
    if bad:
        problems.append(f"ledger: {len(bad)} ZK profiles failed zero-abort gate")
    bench = [r for r in rows if r["group"] == "bench"]
    bz = [r for r in bench if r["zk"]]
    bn = [r for r in bench if not r["zk"]]
    sixty = {(r["edit"], r["zk"]): r for r in rows if r["geometry"] == "9504x6320"}
    fdec = lambda x: f"{math.floor(x * 100 + 1e-12) / 100:.2f}"
    cdec = lambda x: f"{math.ceil(x * 100 - 1e-12) / 100:.2f}"

    # Exact integer checks
    int_checks = {
        "StKsNewRzeroMax": max(r["r0"] for r in bench),
        "StKsNewMckZkMax": max(r["M_ck"] for r in bz),
        "StKsNewMckNonZkMax": max(r["M_ck"] for r in bn),
        "StKsSixtyRzeroGray": sixty[("gray", True)]["r0"],
        "StKsSixtyRzeroBlur": sixty[("blur", True)]["r0"],
        "StKsSixtyMckZkGray": sixty[("gray", True)]["M_ck"],
        "StKsSixtyMckZkBlur": sixty[("blur", True)]["M_ck"],
        "StKsSixtyMckNonZkGray": sixty[("gray", False)]["M_ck"],
        "StKsSixtyMckNonZkBlur": sixty[("blur", False)]["M_ck"],
    }
    for name, exact in int_checks.items():
        got = macros.get(name)
        if got != str(exact):
            problems.append(f"ledger macro \\{name}: paper {got!r} exact {exact}")

    # Upper bounds 2^x (printed x must satisfy x >= exact and equal ceil_dec(exact, 2))
    ub_checks = {
        "StKsNewKhatZkMax": max(r["log2_K_hat"] for r in bz),
        "StKsNewKhatNonZkMax": max(r["log2_K_hat"] for r in bn),
        "StKsSixtyKhatNonZkMax": max(sixty[(e, False)]["log2_K_hat"] for e in ("gray", "blur")),
    }
    for name, exact in ub_checks.items():
        got = macros.get(name)
        exp = cdec(exact)
        if got is None or float(got) < exact or got != exp:
            problems.append(f"ledger upper bound \\{name}: paper {got!r} exact {exact:.6f} (expected {exp})")

    # Error bounds 2^-x (printed x must satisfy x <= -exact and equal floor_dec(-exact, 2))
    err_checks = {
        "StKsNewEpsMax": max(r["log2_eps_max"] for r in bench),
        "StKsNewEpsCkZk": max(r["log2_eps_ck"] for r in bz),
        "StKsNewEpsCkNonZk": max(r["log2_eps_ck"] for r in bn),
        "StKsSixtyEpsMaxGray": sixty[("gray", True)]["log2_eps_max"],
        "StKsSixtyEpsMaxBlur": sixty[("blur", True)]["log2_eps_max"],
        "StKsSixtyEpsCkZkGray": sixty[("gray", True)]["log2_eps_ck"],
        "StKsSixtyEpsCkZkBlur": sixty[("blur", True)]["log2_eps_ck"],
        "StKsSixtyEpsCkNonZkGray": sixty[("gray", False)]["log2_eps_ck"],
        "StKsSixtyEpsCkNonZkBlur": sixty[("blur", False)]["log2_eps_ck"],
        "StKsSixtyEpsCkGray": max(sixty[("gray", True)]["log2_eps_ck"], sixty[("gray", False)]["log2_eps_ck"]),
        "StKsSixtyEpsCkBlur": max(sixty[("blur", True)]["log2_eps_ck"], sixty[("blur", False)]["log2_eps_ck"]),
    }
    for name, exact in err_checks.items():
        got = macros.get(name)
        exp = fdec(-exact)
        if got is None or float(got) > -exact or got != exp:
            problems.append(f"ledger error bound \\{name}: paper 2^-{got} exact 2^{exact:.6f} (expected {exp})")

    lines.append(
        f"ledger all: {len(rows)} profiles checked, zero-abort rejections: {len(bad)}, "
        f"bench max r0={int_checks['StKsNewRzeroMax']} nonZK K^=2^{cdec(ub_checks['StKsNewKhatNonZkMax'])} "
        f"(exact {ub_checks['StKsNewKhatNonZkMax']:.4f}), "
        f"60MP gray/blur M_ck_ZK={int_checks['StKsSixtyMckZkGray']}/{int_checks['StKsSixtyMckZkBlur']} "
        f"eps_ck<2^-{fdec(-err_checks['StKsSixtyEpsCkGray'])}/2^-{fdec(-err_checks['StKsSixtyEpsCkBlur'])}"
    )


def tier(p):
    return {8192: "30mp", 4096: "12mp", 1024: "3mp"}.get(p["camera"]["m"], f"m{p['camera']['m']}")


# ---------------------------------------------------------------------------------------------
# Module-SIS
# ---------------------------------------------------------------------------------------------

def estimate(rank, radius):
    st, b, w, _ld, _n = me.estimate(rank, D, LOGQ, math.log2(radius), None, exact_q=EXACT_Q,
                                    exact_beta=Decimal(int(radius)))
    return (b, w) if st == "ok" else (None, None)


def msis_rows(profiles):
    rows = []
    for p in profiles:
        for inst in p["msis"]:
            b, w = estimate(inst["rank"], inst["l2_radius"])
            rows.append({
                "profile": p["name"], "tier": tier(p), "zk": p["zk"], "kind": p["kind"],
                "matrix": inst["name"], "rank": inst["rank"], "width": inst["width"],
                "l2_radius": int(inst["l2_radius"]), "b": b, "w": w, "b_rust": inst["b_rust"],
                "classical": None if b is None else 0.292 * b,
                "quantum": None if b is None else 0.265 * b,
            })
    return rows


def check_msis_table(rows, problems):
    table = CRATE / "tools" / "msis_table.txt"
    if not table.is_file():
        return
    shipped = {}
    for line in table.read_text().splitlines():
        m = me.TABLE_ROW.match(line)
        if m:
            prof, mat, rank, width, rad, b, _w = m.groups()
            shipped[(prof, mat)] = (int(rank), int(width), int(rad), int(b))
    for r in rows:
        key = (r["profile"], r["matrix"])
        got = (r["rank"], r["width"], r["l2_radius"], r["b"])
        if key not in shipped:
            problems.append(f"msis_table.txt: missing row {key}")
        elif shipped[key] != got:
            problems.append(f"msis_table.txt: {key} shipped {shipped[key]} recomputed {got}")
    if len(shipped) != len(rows):
        problems.append(f"msis_table.txt: {len(shipped)} rows shipped, {len(rows)} recomputed")


def group(rows, pred):
    g = [r for r in rows if pred(r)]
    if not g:
        return None
    return {
        "rank": (min(r["rank"] for r in g), max(r["rank"] for r in g)),
        "width": (min(r["width"] for r in g), max(r["width"] for r in g)),
        "radius": max(r["l2_radius"] for r in g),
        "b": min(r["b"] for r in g),
        "n": len(g),
    }


def base(name):
    return name.split("|")[0]


S_JL = math.sqrt(128.0 / 27.37)


def two_sided_rows(profiles):
    """Two-sided camera collision instances: A_0 at 8*Gamma*Z_{0,v}, [B_v|.] at 2*W_0."""
    out = []
    for p in profiles:
        w0 = p["root"]["beta_0"] * (1.0 if p["zk"] else S_JL)
        z0 = math.sqrt(1.0 + p["root"]["split_base_v"] ** 2) * w0
        cam = p["camera"]
        for name, rank, width, rad in (
            ("cam_A0_2s", cam["kappa"], cam["m"], math.ceil(8 * 27 * z0)),
            ("cam_Bv_2s", cam["kappa2"], 8 * cam["kappa"] * cam["r"] + cam["m_cam_blind"], math.ceil(2 * w0)),
        ):
            b, _ = estimate(rank, rad)
            out.append({"profile": p["name"], "tier": tier(p), "zk": p["zk"], "kind": p["kind"],
                        "matrix": name, "rank": rank, "width": width, "l2_radius": rad, "b": b})
    return out


def body_msis_groups(rows, two):
    """Rows of tab:msis in Section 6 (worst case over the 30 MP ZK edits), keyed by row label."""
    z = [r for r in rows if r["tier"] == "30mp" and r["zk"]]
    n = [r for r in rows if r["tier"] == "30mp" and not r["zk"]]
    z2 = [r for r in two if r["tier"] == "30mp" and r["zk"]]
    outer = lambda r: re.match(r"fold\d_[BD]", r["matrix"]) is not None
    return [
        (("A_0", "1s"), group(z, lambda r: r["matrix"] == "cam_A0")),
        (("B_v", "1s"), group(z, lambda r: base(r["matrix"]) == "cam_Bv")),
        (("A_0", "2s"), group(z2, lambda r: r["matrix"] == "cam_A0_2s")),
        (("B_v", "2s"), group(z2, lambda r: r["matrix"] == "cam_Bv_2s")),
        (("mathrm{alg}",), group(z, lambda r: base(r["matrix"]) == "ed_Dalg")),
        (("A_{\\mathrm{rem}}",), group(z, lambda r: r["matrix"] == "ed_Arem")),
        (("Root outers",), group(z, lambda r: base(r["matrix"]) in ("ed_Dw", "ed_Brem", "ed_Drem"))),
        (("Fold 1",), group(z, lambda r: r["matrix"] == "fold1_A")),
        (("Folds 2",), group(z, lambda r: r["matrix"] in ("fold2_A", "fold3_A", "fold4_A", "fold5_A"))),
        (("Fold 6",), group(z, lambda r: r["matrix"] == "fold6_A")),
        (("Fold outers",), group(z, outer)),
        (("Term", "A_t"), group(z, lambda r: base(r["matrix"]) == "term_A")),
        (("Term", "D_t"), group(z, lambda r: base(r["matrix"]) == "term_D")),
        (("Non-ZK min",), group(n, lambda r: True)),
    ]


# ---------------------------------------------------------------------------------------------
# Arities, extraction counts, and the knowledge-error ledger
# ---------------------------------------------------------------------------------------------

def arity_row(p):
    r_v = p["camera"]["r"]
    r_rem = p["rem"]["r_rem"] if p["rem"] else 0
    r0 = r_v + r_rem
    ar = [l["r"] for l in p["levels"]]
    rt = p["terminal"]["r_term"]
    if p["zk"]:
        m_ck = r0 + sum(2 * r for r in ar) + 7
        k_hat = 8 + math.log2(14) + math.log2(1 + r0) + sum(math.log2(1 + 2 * r) for r in ar)
    else:
        m_ck = r0 + sum(2 * r for r in ar) + 2 * rt
        k_hat = 7 + math.log2(1 + r0) + math.log2(1 + 2 * rt) + sum(math.log2(1 + 2 * r) for r in ar)
    root_num = 5 * p["ell_w_max"] + 2 * p["ell_v"] + 2 * (p["rem"]["l_planes"] if p["rem"] else 0)
    root_num += 3 if p["zk"] else -1
    return {
        "profile": p["name"], "tier": tier(p), "kind": p["kind"], "zk": p["zk"],
        "r_v": r_v, "r_rem": r_rem, "r0": r0, "arities": ",".join(map(str, ar)), "r_term": rt,
        "M_ck": m_ck, "log2_K_hat": k_hat,
        "ell_v": p["ell_v"], "ell_w_max": p["ell_w_max"],
        "L": p["rem"]["l_planes"] if p["rem"] else 0, "root_piop_num": root_num,
        "sum_ell_norm": sum(p["ell_norms"]) if p["zk"] else 0,
    }


def ledger(arows, zk, tier_filter=None):
    rows = [a for a in arows if a["zk"] == zk and (tier_filter is None or a["tier"] == tier_filter)]
    q4 = float(P) ** 4
    root_num = max(a["root_piop_num"] for a in rows)
    m_ck = max(a["M_ck"] for a in rows)
    cacc = 2.0 ** LOG2_CACC
    if zk:
        sum_ell = max(a["sum_ell_norm"] for a in rows)
        norm_num = 7 * 6 + 3 * sum_ell
        terms = {
            "root_piop": root_num / (q4 - 1),
            "sc_norm_schnorr": norm_num / (q4 - 1),
            "jl_nowrap": 7 * EPS_JL_ZK,
            "affine_lifts": 7 * float(P) ** -3,
            "rq_aggregation": 7 * float(P) ** -4,
            "extraction": m_ck / cacc,
        }
        extra = {"sum_ell_norm": sum_ell, "norm_num": norm_num}
    else:
        terms = {
            "root_piop": root_num / q4,
            "jl_agg": 6 * EPS_JL_NONZK,
            "affine_lifts": 6 * float(P) ** -3,
            "rq_aggregation": 6 * float(P) ** -4,
            "extraction": m_ck / cacc,
        }
        extra = {}
    return {
        "zk": zk, "tier": tier_filter or "all", "root_num": root_num, "M_ck": m_ck,
        "log2_K_hat_max": max(a["log2_K_hat"] for a in rows),
        "log2_terms": {k: math.log2(v) for k, v in terms.items()},
        "log2_eps_ck": math.log2(sum(terms.values())),
        "log2_eps_max": math.log2(max(max(a["r0"] for a in rows), 2 * max(int(x) for a in rows for x in a["arities"].split(",")), 10) / cacc),
        **extra,
    }


# ---------------------------------------------------------------------------------------------
# ZK root mask block and terminal response caps
# ---------------------------------------------------------------------------------------------

FQ4_PER_RING = 16  # F_{q^4} scalars packed per ring element (src/rel.rs)
BYTE_DIGITS = 8  # base-256 digits of one packed mask ring element
ROOT_BLIND_BITS = 8  # blinding width of the root mask commitment (src/compress.rs)
TERM_MU_HAT_RINGS = 64  # digits of the 8 cross-term mask ring elements (8 digits each)
# Cap multipliers of the terminal responses (src/fold.rs, ZkTerminalParams::checked_bounds):
# l2 cap t * sqrt(d) * sigma on (z_s, z_{r,t}, z_mu, z_{r,mu}) and l_inf cap 15 * sigma on each.
CAP_T_S, CAP_T_RT, CAP_T_MU, CAP_T_RMU = 27 / 25, 9 / 8, 1163 / 1000, 139 / 125
CAP_C_INF = 15


def ceil_log2(n):
    return (n - 1).bit_length()


def crt_blind_cols(kappa, ell_b):
    return -(-(64 * kappa + 162) // ell_b)


def log2_l2_tail(t, d):
    """log2 of (t e^{(1 - t^2)/2})^d, the bound on Pr[||z||_2 >= t sqrt(d) sigma], z <- D_sigma^d."""
    return d * (math.log(t) + (1 - t * t) / 2) / math.log(2)


def log2_linf_tail(c, d):
    """log2 of 2 d e^{-c^2/2}, the bound on Pr[||z||_inf > c sigma], z <- D_sigma^d."""
    return (math.log(2 * d) - c * c / 2) / math.log(2)


def zk_shape(p):
    """Root mask counts and terminal widths of a ZK profile, with the two cap-tail bounds."""
    root, rem = p["root"], p["rem"]
    k_alg = (1 + 2 * p["ell_v"]) + (4 + 3 * root["ell_norm_0"])
    if rem:
        ell_w = 6 + ceil_log2(rem["m_rem"]) + ceil_log2(rem["r_plane"])
        k_alg += 4 + 3 * ell_w + rem["l_planes"]
    m_alg = -(-k_alg // FQ4_PER_RING)
    width = {base(i["name"]): i["width"] for i in p["msis"]}
    if width["ed_Dalg"] != BYTE_DIGITS * m_alg + crt_blind_cols(root["kappa_alg"], ROOT_BLIND_BITS):
        raise SystemExit(f"{p['name']}: K_alg = {k_alg} disagrees with the width of [D_alg | D_alg,blind]")
    m_term = p["terminal"]["m_term"]
    m_bt = width["term_A"] - m_term
    m_bmu = width["term_D"] - TERM_MU_HAT_RINGS
    d_s, d_rt, d_mu, d_rmu = D * m_term, D * m_bt, D * TERM_MU_HAT_RINGS, D * m_bmu
    cap1 = [log2_l2_tail(CAP_T_S, d_s), log2_l2_tail(CAP_T_RT, d_rt),
            log2_linf_tail(CAP_C_INF, d_s), log2_linf_tail(CAP_C_INF, d_rt)]
    cap2 = [log2_l2_tail(CAP_T_MU, d_mu), log2_l2_tail(CAP_T_RMU, d_rmu),
            log2_linf_tail(CAP_C_INF, d_mu), log2_linf_tail(CAP_C_INF, d_rmu)]
    return {
        "profile": p["name"], "tier": tier(p), "kind": p["kind"],
        "K_alg": k_alg, "M_alg": m_alg, "m_term": m_term, "m_bt": m_bt, "m_bmu": m_bmu,
        "log2_cap1": log2_sum(2.0 ** x for x in cap1), "log2_cap2": log2_sum(2.0 ** x for x in cap2),
        "log2_cap2_terms": cap2,
        "rej1_draws": D * (m_term + m_bt),
    }


# ---------------------------------------------------------------------------------------------
# Paper parsing
# ---------------------------------------------------------------------------------------------

GEN_DIR = None  # paper/generated, set by main() when --paper is given


def table_body(tex, label):
    i = tex.find("label = {" + label + "}")
    if i < 0:
        return None
    j = tex.find("\\end{talltblr}", i)
    k = tex.find("]{", i)
    body = tex[k:j]
    # Tables whose data rows are generated (\LoadGenRows{name} ... \GenRows) read them from
    # generated/<name>.tex, so the diff covers what the paper actually prints.
    start = tex.rfind("\\begin{table", 0, i)
    load = re.search(r"\\LoadGenRows\{([^}]+)\}", tex[start:i])
    if "\\GenRows" in body and load and GEN_DIR is not None:
        body = body.replace("\\GenRows", (GEN_DIR / f"{load.group(1)}.tex").read_text())
    rows = [r.strip() for r in body.split("\\\\")]
    rows = [r for r in rows if "&" in r]
    return [[c.strip() for c in r.split("&")] for r in rows[1:]]  # drop header


def nums(cell):
    """All numbers in a LaTeX cell, with {,} separators, ranges, and a{\\times}10^{e} handled."""
    c = cell.replace("{,}", "").replace("$", "").replace("\\text{--}", " - ").replace("--", " - ")
    c = re.sub(r"([0-9.]+)\s*\{\\times\}\s*10\^\{(-?\d+)\}", r"\1e\2", c)
    c = c.replace("{+}", "")
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?(?:e-?\d+)?", c)]


def fmt_sig(x, sig=3):
    return float(f"{x:.{sig - 1}e}")


def close(paper, got, kind):
    if kind == "int":
        return int(round(paper)) == int(got)
    if kind == "sci":
        return abs(paper - got) <= 0.5 * 10 ** (math.floor(math.log10(abs(got))) - 2) + 1e-9 * abs(got)
    if kind.startswith("dec"):
        d = int(kind[3:])
        return abs(paper - got) <= 0.5 * 10 ** -d + 1e-12
    raise ValueError(kind)


def range_ok(paper, lo, hi, kind):
    """A paper range [a, b] must equal [lo, hi]; a single paper value must equal lo == hi."""
    if len(paper) == 2:
        return close(paper[0], lo, kind) and close(paper[1], hi, kind)
    if len(paper) == 1:
        return close(paper[0], hi, kind) and lo == hi
    return False


def diff_body_msis(tex, groups, problems, lines):
    rows = table_body(tex, "tab:msis")
    if rows is None:
        problems.append("paper: tab:msis not found")
        return
    used = set()
    for keys, g in groups:
        match = [i for i, c in enumerate(rows) if i not in used and all(k in c[0] for k in keys)]
        label = " ".join(keys)
        lines.append(f"tab:msis {label}: rank {g['rank']} width {g['width']} radius {g['radius']:.3e} b {g['b']} q {0.265 * g['b']:.1f}")
        if not match:
            problems.append(f"tab:msis: no row for {label} (recomputed rank {g['rank']} width {g['width']} radius {g['radius']:.3e} b {g['b']})")
            continue
        i = match[0]
        used.add(i)
        cells = rows[i]
        pr, pw, prad, bq = (nums(c) for c in cells[1:5])
        if not range_ok(pr, *g["rank"], "int"):
            problems.append(f"tab:msis {label} rank: paper {pr} recomputed {g['rank']}")
        if not range_ok(pw, *g["width"], "int"):
            tag = " (paper lists the maximum only)" if len(pw) == 1 and pw[0] == g["width"][1] else ""
            problems.append(f"tab:msis {label} width: paper {pw} recomputed {g['width']}{tag}")
        if not (len(prad) == 1 and close(prad[0], g["radius"], "sci")):
            problems.append(f"tab:msis {label} radius: paper {prad} recomputed {g['radius']:.3e}")
        if not (len(bq) >= 2 and int(bq[0]) == g["b"] and close(bq[1], 0.265 * g["b"], "dec1")):
            problems.append(f"tab:msis {label} beta/Q-bits: paper {bq} recomputed {g['b']} / {0.265 * g['b']:.2f}")
    for i, c in enumerate(rows):
        if i not in used:
            problems.append(f"tab:msis: paper row not matched: {c[0]}")


def diff_arity(tex, arows, problems, lines):
    rows = table_body(tex, "tab:app-arity")
    if rows is None:
        problems.append("paper: tab:app-arity not found")
        return
    kinds = {"Crop": "crop", "Grayscale": "gray", "Box blur": "blur", "Resize": "resize",
             "Downscale": "downscale2x", "2x downscale": "downscale2x",
             "$2{\\times}$ downscale": "downscale2x"}
    by = {(a["kind"], a["zk"]): a for a in arows if a["tier"] == "30mp"}
    seen = set()
    for cells in rows:
        kind = kinds.get(cells[0].strip())
        if kind is None:
            problems.append(f"tab:app-arity: unknown row {cells[0]}")
            continue
        seen.add(kind)
        z, n = by[(kind, True)], by[(kind, False)]
        exp = [z["r0"], *map(int, z["arities"].split(",")), z["M_ck"], z["log2_K_hat"], n["M_ck"]]
        got = [nums(c.replace("{\\times}", "")) for c in cells[1:]]
        flat = [x for g in got for x in g]
        kinds_ = ["int"] * 8 + ["dec2", "int"]
        if len(flat) != len(exp) or not all(close(a, b, k) for a, b, k in zip(flat, exp, kinds_)):
            problems.append(f"tab:app-arity {cells[0]}: paper {flat} recomputed {[round(x, 2) for x in exp]}")
    for k in ("downscale2x",):
        if k not in seen:
            problems.append(f"tab:app-arity: no row for 30 MP {k} (ZK r0={by[(k, True)]['r0']}, M_ck={by[(k, True)]['M_ck']}, log2 K-hat={by[(k, True)]['log2_K_hat']:.2f}, non-ZK M_ck={by[(k, False)]['M_ck']})")


def check_text(tex_all, arows, rows, problems, lines):
    """In-text constants: M_ck and K-hat maxima, and beta_SVP >= 500 for every matrix."""
    claims = [
        (r"M_\{\\mathrm\{ck\}\}\^\{\\mathrm\{ZK\}\} := [^$]*?\\le (\d+)", max(a["M_ck"] for a in arows if a["zk"]), "M_ck^ZK (all)"),
        (r"M_\{\\mathrm\{ck\}\}\^\{\\mathrm\{NonZK\}\} := [^$]*?\\le (\d+)", max(a["M_ck"] for a in arows if not a["zk"]), "M_ck^NonZK (all)"),
        (r"\\widehat\{K\}_\{\\mathrm\{ZK\}\} := [^$]*?< 2\^\{([0-9.]+)\}", max(a["log2_K_hat"] for a in arows if a["zk"]), "log2 K-hat ZK (all)"),
        (r"\\widehat\{K\}_\{\\mathrm\{NonZK\}\} := [^$]*?< 2\^\{([0-9.]+)\}", max(a["log2_K_hat"] for a in arows if not a["zk"]), "log2 K-hat non-ZK (all)"),
    ]
    for pat, val, label in claims:
        m = re.search(pat, tex_all)
        if not m:
            lines.append(f"text: {label}: pattern not found (recomputed {val})")
            continue
        pv = float(m.group(1))
        lines.append(f"text: {label}: paper {pv} recomputed {val:.4f}" if isinstance(val, float) else f"text: {label}: paper {pv} recomputed {val}")
        if isinstance(val, float):
            if pv < val:
                problems.append(f"text {label}: paper bound {pv} below recomputed {val:.4f}")
        elif int(pv) != val:
            tag = "conservative" if pv > val else "UNDERSTATED"
            problems.append(f"text {label}: paper {int(pv)} recomputed {val} ({tag})")
    # Section 6 states beta_SVP >= 500 for the 30 MP table and "every 12 and 3 MP matrix";
    # together these claim it for every matrix of every registered profile.
    n_all = len(rows)
    weak = [r for r in rows if r["b"] is None or r["b"] < 500]
    lines.append(f"text: matrices across all registered profiles: {n_all}, below beta_SVP 500: {len(weak)}")
    for r in weak[:5]:
        problems.append(f"text: {r['profile']} {r['matrix']} has beta_SVP {r['b']} < 500, contradicting Section 6")
    if not re.search(r"Every \$12\$ and \$3\\,\\text\{MP\}\$ matrix(?: \(camera matrices at one-sided radii\)|, one-sided for cameras,)? also has \$\\beta_\{\\mathrm\{SVP\}\} \\ge 500\$", tex_all):
        problems.append("text: the Section 6 sentence on 12 and 3 MP matrices (beta_SVP >= 500) is missing")


def check_two_sided(sec6, two, problems, lines):
    """Two-sided camera collision claims of Section 6: the 30 MP beta_SVP range (non-ZK to ZK)
    of A_0 at 8*Gamma*Z_{0,v} and of [B_v|.] at 2*W_0. A missing sentence is a mismatch."""
    pats = {
        "cam_A0_2s": r"\$A_0\$(?::| gives) \$\\beta_\{\\mathrm\{SVP\}\} = (\d+)(?:\\text\{--\}|--)(\d+)\$",
        "cam_Bv_2s": r"B_\{v,\\mathrm\{blind\}\}\]\$(?::| gives) \$(\d+)(?:\\text\{--\}|--)(\d+)\$",
    }
    for name, pat in pats.items():
        exp = sorted(min(r["b"] for r in two if r["matrix"] == name and r["zk"] == zk and r["tier"] == "30mp")
                     for zk in (True, False))
        m = re.search(pat, sec6)
        lines.append(f"two-sided {name}: recomputed 30 MP range {exp}")
        if not m:
            problems.append(f"text: two-sided {name} claim not found in Section 6")
            continue
        got = [int(m.group(1)), int(m.group(2))]
        if got != exp:
            problems.append(f"text two-sided {name}: paper {got} recomputed {exp}")


def log2_frac(x):
    """log2 of a positive Fraction, exact enough for big-integer numerators and denominators."""
    return math.log2(x.numerator) - math.log2(x.denominator)


def eps_ic(q_ro, q_e, q_p):
    """Ideal-cipher JL hop of the ZK proof: switching all 7 levels from the real AES-256 keys to
    fresh distinct-block keystreams and back (lem:app-rom-prog(2))."""
    from fractions import Fraction
    m_ro = q_ro + 12_000 * q_p
    return (Fraction(15 * math.comb(m_ro, 4), 2 ** 768)
            + 18 * q_p * (Fraction(3 * m_ro, 2 ** 512) + Fraction(8 * q_e + 45_000 * q_p, 2 ** 256)))


def check_zk_ledger(app, problems, lines):
    """tab:app-zk-ledger: the ideal-cipher row against its formula, and both printed totals
    against the sum of the printed rows. A printed 2^-x is an upper bound, so x may not exceed
    the computed exponent and must stay within 1e-5 of it."""
    body = table_body(app, "tab:app-zk-ledger")
    if body is None:
        problems.append("tab:app-zk-ledger not found")
        return
    exp = lambda cell: float(re.search(r"2\^\{-([0-9.]+)\}", cell).group(1))
    rows, totals = [], {}
    for r in body:
        if "Total" in r[0]:
            totals["prov" if "prov" in r[0] else "zk"] = exp(r[-1])
        else:
            rows.append((r[0].replace("$", ""), r[1], exp(r[-1])))

    def bound_ok(name, paper_x, true_x):
        lines.append(f"zk ledger {name}: paper 2^-{paper_x}, computed 2^-{true_x:.7f}")
        if paper_x > true_x + 1e-9 or true_x - paper_x > 1e-5:
            problems.append(f"zk ledger {name}: paper 2^-{paper_x} vs computed 2^-{true_x:.7f}")

    ic = [x for i, step, x in rows if "Ideal-cipher" in step]
    if len(ic) != 1:
        problems.append("zk ledger: expected one ideal-cipher JL row")
    else:
        bound_ok("eps_IC(2^128, 2^96, 1)", ic[0], -log2_frac(eps_ic(2 ** 128, 2 ** 96, 1)))
    zk_x = -log2_sum([2.0 ** -x for i, step, x in rows if "Camera" not in step])
    prov_x = -log2_sum([2.0 ** -x for _, _, x in rows])
    for key, true_x in (("zk", zk_x), ("prov", prov_x)):
        if key not in totals:
            problems.append(f"zk ledger: total eps_{key} row missing")
            continue
        bound_ok(f"total eps_{key}", totals[key], true_x)
        if true_x <= 139.27:
            problems.append(f"zk ledger: total eps_{key} 2^-{true_x:.6f} does not meet the headline 2^-139.27")


def load_macros(path):
    """Macros of the generated number file (name -> replacement text)."""
    if not path.is_file():
        return {}
    pat = re.compile(r"^\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}%", re.M)
    return {m.group(1): m.group(2) for m in pat.finditer(path.read_text())}


def expand(macros, tex):
    """Replace generated macros by their text, so in-text claims can be compared as numbers."""
    return re.sub(r"\\([A-Za-z]+)", lambda m: macros.get(m.group(1), m.group(0)), tex)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", help="profile JSON from `stele_profiles dump` (default: run it)")
    ap.add_argument("--ledger", help="ledger table from `stele_profiles ledger all` (default: profiles-ledger.txt with --json, else run it)")
    ap.add_argument("--paper", nargs="?",
                    const=os.environ.get("STELE_PAPER_DIR", str(CRATE.parents[1] / "paper" / CRATE.name)),
                    help="paper LaTeX directory containing sections/*.tex (bare flag: $STELE_PAPER_DIR, "
                         "else the paper sources next to the repository)")
    ap.add_argument("--out", default=str(CRATE / "results" / "constants"))
    ap.add_argument("--strict", action="store_true", help="exit 1 on any mismatch")
    args = ap.parse_args()

    profiles = load_profiles(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    problems, lines = [], []

    rows = msis_rows(profiles)
    for r in rows:
        if r["b"] is None or r["b"] < GATE_B:
            problems.append(f"MSIS gate: {r['profile']}/{r['matrix']} b={r['b']}")
        if r["b"] != r["b_rust"]:
            problems.append(f"estimators disagree: {r['profile']}/{r['matrix']} python b={r['b']} rust b={r['b_rust']}")
    check_msis_table(rows, problems)
    with open(out / "msis.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    arows = [arity_row(p) for p in profiles]
    with open(out / "arity.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(arows[0].keys()))
        w.writeheader()
        w.writerows(arows)

    ledgers = [ledger(arows, zk, t) for zk in (True, False) for t in ("30mp", "12mp", "3mp", None)]
    with open(out / "ledger.csv", "w", newline="") as f:
        keys = ["zk", "tier", "root_num", "norm_num", "sum_ell_norm", "M_ck", "log2_K_hat_max",
                "log2_eps_ck", "log2_eps_max"]
        w = csv.writer(f)
        w.writerow(keys + ["log2_terms"])
        for l in ledgers:
            w.writerow([l.get(k, "") for k in keys] + [json.dumps({k: round(v, 4) for k, v in l["log2_terms"].items()})])

    lines.append(f"|C_acc| > 2^{LOG2_CACC:.5f}")
    for l in ledgers:
        lines.append(
            f"ledger zk={l['zk']} tier={l['tier']}: root={l['root_num']} norm={l.get('norm_num', '-')} "
            f"M_ck={l['M_ck']} log2K^={l['log2_K_hat_max']:.2f} "
            f"eps_ck<2^{l['log2_eps_ck']:.3f} eps_max<2^{l['log2_eps_max']:.3f}")
    lines.append("profile, r0, arities, M_ck, log2 K-hat (ZK and non-ZK, every tier):")
    for a in arows:
        lines.append(f"  {a['profile']:26s} r0={a['r0']:4d} r=[{a['arities']}] M_ck={a['M_ck']} log2K^={a['log2_K_hat']:.2f} root={a['root_piop_num']} sum_ell_norm={a['sum_ell_norm']}")

    zshape = [zk_shape(p) for p in profiles if p["zk"]]
    for key in ("K_alg", "M_alg", "m_term", "m_bt", "m_bmu", "rej1_draws"):
        v = [z[key] for z in zshape]
        v30 = [z[key] for z in zshape if z["tier"] == "30mp"]
        lines.append(f"zk {key}: all tiers [{min(v)}, {max(v)}], 30 MP [{min(v30)}, {max(v30)}]")
    for k in ("log2_cap1", "log2_cap2"):
        lines.append(f"zk terminal cap tail {k}: < 2^{max(z[k] for z in zshape):.4f} (all tiers)")
    two = two_sided_rows(profiles)
    body_groups = body_msis_groups(rows, two)
    for zk in (True, False):
        for name in ("cam_A0_2s", "cam_Bv_2s"):
            g = [r for r in two if r["zk"] == zk and r["matrix"] == name]
            g30 = [r for r in g if r["tier"] == "30mp"]
            lines.append(f"two-sided {name} zk={zk}: 30 MP min b={min(r['b'] for r in g30)}, all tiers b in [{min(r['b'] for r in g)}, {max(r['b'] for r in g)}]")
    if args.paper:
        global GEN_DIR
        sec = Path(args.paper) / "sections"
        GEN_DIR = Path(args.paper) / "generated"
        macros = load_macros(GEN_DIR / "stele-numbers.tex")
        app = expand(macros, (sec / "a-proofs.tex").read_text())
        sec6 = expand(macros, (sec / "06-security.tex").read_text())
        tex_all = "\n".join(expand(macros, p.read_text()) for p in sorted(sec.glob("*.tex")))
        diff_body_msis(sec6, body_groups, problems, lines)
        diff_arity(app, arows, problems, lines)
        check_text(tex_all, arows, rows, problems, lines)
        check_two_sided(sec6, two, problems, lines)
        check_zk_ledger(app, problems, lines)
        check_ledger(load_ledger_text(args), macros, problems, lines)

    report = "\n".join(lines + ["", f"MISMATCHES ({len(problems)}):"] + [f"  - {p}" for p in problems]) + "\n"
    (out / "report.txt").write_text(report)
    sys.stdout.write(report)
    return 1 if (args.strict and problems) else 0


if __name__ == "__main__":
    raise SystemExit(main())
