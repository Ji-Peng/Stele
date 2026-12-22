"""Protocol constants of the Stele paper, derived from the profile parameters of the code.

Called by make_paper_numbers.py. The input is the JSON export of every registered profile
(`cargo run --release --locked --bin stele_profiles -- dump`, committed as
bench/reference/profiles-dump.json). The arity, extraction-count and knowledge-error formulas
are those of recompute_constants.py, which also checks the Module-SIS table of the paper.

Outputs:
  macros                  \\StKs* constants quoted in the security section and appendices
  tab-arity.tex           data rows of tab:app-arity (30 MP, one row per edit family)

Every bound is rounded in the safe direction: an upper bound 2^{-x} on an error prints x rounded
down, and an upper bound 2^{x} on an extractor run count prints x rounded up.
"""

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recompute_constants as rc  # noqa: E402

ARITY_ROWS = [  # (kind in the profile dump, row label); redaction rows equal the crop row
    ("crop", "Crop"),
    ("gray", "Grayscale"),
    ("blur", "Box blur"),
    ("resize", "Resize"),
    ("downscale2x", "$2{\\times}$ downscale"),
]
KIND_WORD = {"crop": "crop", "gray": "grayscale", "blur": "box blur", "resize": "resize",
             "downscale2x": "$2{\\times}$ downscale", "redact": "redaction", "crop_redact": "crop-then-redact"}


def floor_dec(x, d):
    s = math.floor(x * 10**d + 1e-9) / 10**d
    return f"{s:.{d}f}"


def ceil_dec(x, d):
    s = math.ceil(x * 10**d - 1e-9) / 10**d
    return f"{s:.{d}f}"


def sep(n):
    """Integer with {,} thousands separators for LaTeX math mode."""
    return f"{n:,}".replace(",", "{,}")


def err_exp(log2_value, d):
    """Exponent x of an upper bound 2^{-x} on 2^{log2_value} (x rounded down)."""
    return floor_dec(-log2_value, d)


def load(path):
    return json.loads(Path(path).read_text())


def load_ledger(path):
    """Parse `stele_profiles ledger all` and recompute exact unrounded bounds from integer columns."""
    rows = rc.parse_ledger_rows(Path(path).read_text())
    if not rows:
        raise SystemExit(f"paper_constants: no ledger rows parsed from {path}")
    bad = [r for r in rows if r["zk"] and not r["zero_abort"].endswith("(ok)")]
    if bad:
        raise SystemExit(f"paper_constants: ledger has ZK profiles failing zero-abort gate: {bad[:3]}")
    return rows


def build_ledger_macros(ledger_rows):
    """Derived-profile constants from exact ledger integers (new edits + 60 MP real captures)."""
    m = []

    def mac(name, text, comment):
        assert name.isalpha(), name
        m.append((name, text, comment))

    bench = [r for r in ledger_rows if r["group"] == "bench"]
    bz = [r for r in bench if r["zk"]]
    bn = [r for r in bench if not r["zk"]]
    if not bz or not bn:
        raise SystemExit("paper_constants: ledger missing additional-edit benchmark rows")

    mac("StKsNewRzeroMax", str(max(r["r0"] for r in bench)), "max r_0 over additional-edit benchmark profiles (12-30 MP)")
    mac("StKsNewMckZkMax", str(max(r["M_ck"] for r in bz)), "max ZK M_ck over additional-edit benchmark profiles")
    mac("StKsNewMckNonZkMax", str(max(r["M_ck"] for r in bn)), "max non-ZK M_ck over additional-edit benchmark profiles")
    mac("StKsNewKhatZkMax", ceil_dec(max(r["log2_K_hat"] for r in bz), 2), "max log2 K-hat ZK over additional-edit benchmark profiles")
    mac("StKsNewKhatNonZkMax", ceil_dec(max(r["log2_K_hat"] for r in bn), 2), "max log2 K-hat non-ZK over additional-edit benchmark profiles")
    mac("StKsNewEpsMax", err_exp(max(r["log2_eps_max"] for r in bench), 2), "additional-edit eps_max < 2^-x")
    mac("StKsNewEpsCkZk", err_exp(max(r["log2_eps_ck"] for r in bz), 2), "additional-edit ZK eps_ck < 2^-x")
    mac("StKsNewEpsCkNonZk", err_exp(max(r["log2_eps_ck"] for r in bn), 2), "additional-edit non-ZK eps_ck < 2^-x")

    sixty = {(r["edit"], r["zk"]): r for r in ledger_rows if r["geometry"] == "9504x6320"}
    for edit, tag in (("gray", "Gray"), ("blur", "Blur")):
        rz = sixty[(edit, True)]
        rn = sixty[(edit, False)]
        mac(f"StKsSixtyRzero{tag}", str(rz["r0"]), f"60 MP real-capture {edit} r_0")
        mac(f"StKsSixtyMckZk{tag}", str(rz["M_ck"]), f"60 MP real-capture {edit} ZK M_ck")
        mac(f"StKsSixtyMckNonZk{tag}", str(rn["M_ck"]), f"60 MP real-capture {edit} non-ZK M_ck")
        mac(f"StKsSixtyEpsMax{tag}", err_exp(rz["log2_eps_max"], 2), f"60 MP real-capture {edit} eps_max < 2^-x")
        mac(f"StKsSixtyEpsCkZk{tag}", err_exp(rz["log2_eps_ck"], 2), f"60 MP real-capture {edit} ZK eps_ck < 2^-x")
        mac(f"StKsSixtyEpsCkNonZk{tag}", err_exp(rn["log2_eps_ck"], 2), f"60 MP real-capture {edit} non-ZK eps_ck < 2^-x")
        mac(f"StKsSixtyEpsCk{tag}", err_exp(max(rz["log2_eps_ck"], rn["log2_eps_ck"]), 2),
            f"60 MP real-capture {edit} eps_ck < 2^-x (either mode)")
    mac("StKsSixtyKhatNonZkMax", ceil_dec(max(sixty[(e, False)]["log2_K_hat"] for e in ("gray", "blur")), 2),
        "60 MP real-capture max log2 K-hat non-ZK")
    return m


def build(profiles):
    """Return (macros, tables): macros as (name, text, comment), tables as {file: rows}."""
    arows = [rc.arity_row(p) for p in profiles]
    n30 = [a for a in arows if not a["zk"] and a["tier"] == "30mp"]
    lz = rc.ledger(arows, True, "30mp")
    ln = rc.ledger(arows, False, "30mp")
    allz = [a for a in arows if a["zk"]]
    alln = [a for a in arows if not a["zk"]]
    cacc = rc.LOG2_CACC

    six = {int(a["arities"].split(",")[5]) for a in allz}
    if len(six) != 1:
        raise SystemExit(f"paper_constants: ZK profiles disagree on r_6: {sorted(six)}")
    n6 = [p["levels"][5]["n_out"] for p in profiles if p["zk"] and rc.tier(p) == "30mp"]

    def argmax(rows, key):
        return KIND_WORD[max(rows, key=lambda a: a[key])["kind"]]

    eps_max_num = max(max(a["r0"] for a in arows), 2 * max(int(x) for a in arows for x in a["arities"].split(",")), 10)
    m = []

    def mac(name, text, comment):
        assert name.isalpha(), name
        m.append((name, text, comment))

    mac("StKsCacc", floor_dec(cacc, 5), "log2 |C_acc| lower bound")
    mac("StKsMckZk", str(max(a["M_ck"] for a in allz)), "max ZK M_ck over all profiles")
    mac("StKsMNonZk", str(max(a["M_ck"] for a in alln)), "max non-ZK M_ck over all profiles")
    mac("StKsMNonZkEdit", argmax(n30, "M_ck"), "edit attaining the max non-ZK M_ck at 30 MP")
    mac("StKsKhatZk", ceil_dec(max(a["log2_K_hat"] for a in allz), 2), "log2 K-hat ZK upper bound (all profiles)")
    mac("StKsKhatZkEdit", argmax(allz, "log2_K_hat"), "edit attaining the max ZK K-hat")
    mac("StKsKhatNonZk", ceil_dec(max(a["log2_K_hat"] for a in alln), 2), "log2 K-hat non-ZK upper bound (all profiles)")
    mac("StKsRootZk", str(lz["root_num"]), "ZK root PIOP numerator (30 MP)")
    mac("StKsRootNonZk", str(ln["root_num"]), "non-ZK root PIOP numerator (30 MP)")
    mac("StKsSumEllNorm", str(lz["sum_ell_norm"]), "max sum of ell_norm over the 30 MP ZK profiles")
    mac("StKsNormNum", str(lz["norm_num"]), "ZK SC_norm + Schnorr numerator 42 + 3 sum ell_norm")
    mac("StKsFldZk", str(lz["root_num"] + lz["norm_num"]), "ZK field numerator (root + SC_norm)")
    mac("StKsEpsMaxNum", str(eps_max_num), "epsilon_max numerator max(r0, 2 max_l r_l, 10)")
    mac("StKsEpsMax", err_exp(lz["log2_eps_max"], 3), "epsilon_max < 2^-x")
    mac("StKsEpsMaxShort", err_exp(lz["log2_eps_max"], 2), "epsilon_max < 2^-x (2 digits)")
    mac("StKsEpsIntNonZk", err_exp(ln["log2_eps_ck"], 2),
        "non-ZK interactive knowledge error < 2^-x (the checkpoint error without oracle queries)")
    mac("StKsExtNonZk", err_exp(ln["log2_terms"]["extraction"], 3), "M_ck^NonZK / |C_acc| < 2^-x")
    mac("StKsExtNonZkFine", err_exp(ln["log2_terms"]["extraction"], 4), "same, 4 digits")
    mac("StKsCkExtZkFine", err_exp(math.log2(max(a["M_ck"] for a in allz)) - cacc, 4), "M_ck^ZK / |C_acc| < 2^-x")
    mac("StKsEpsCkZk", err_exp(lz["log2_eps_ck"], 3), "ZK Fiat-Shamir checkpoint error < 2^-x")
    mac("StKsEpsCkZkShort", err_exp(lz["log2_eps_ck"], 2), "same, 2 digits")
    mac("StKsEpsCkNonZk", err_exp(ln["log2_eps_ck"], 2), "non-ZK Fiat-Shamir checkpoint error < 2^-x")
    mac("StKsAritySix", str(six.pop()), "ZK arity of Fold 6 (every profile)")
    mac("StKsNsixMin", f"{min(n6)}", "ZK Fold 6 output length N_6 at 30 MP (min)")
    mac("StKsNsixMax", f"{max(n6)}", "ZK Fold 6 output length N_6 at 30 MP (max)")

    # ZK root mask block, terminal widths, and the cap tails of the two terminal responses.
    zs = [rc.zk_shape(p) for p in profiles if p["zk"]]
    for key, name, what in (("m_term", "Mterm", "ZK terminal chunk width m_term"),
                            ("K_alg", "Kalg", "ZK root mask scalars K_alg"),
                            ("M_alg", "Malg", "ZK root mask ring elements M_alg")):
        mac(f"StKs{name}Min", sep(min(z[key] for z in zs)), f"{what} (min, all profiles)")
        mac(f"StKs{name}Max", sep(max(z[key] for z in zs)), f"{what} (max, all profiles)")
    mt30 = [z["m_term"] for z in zs if z["tier"] == "30mp"]
    mac("StKsMtermMinThirty", sep(min(mt30)), "ZK terminal chunk width m_term at 30 MP (min)")
    mac("StKsMtermMaxThirty", sep(max(mt30)), "ZK terminal chunk width m_term at 30 MP (max)")
    if len({z["m_bt"] for z in zs}) != 1:
        raise SystemExit("paper_constants: ZK profiles disagree on the terminal blinding width")
    draws = max(z["rej1_draws"] for z in zs)
    if math.log2(draws + 1) - 184 >= -169.3:
        raise SystemExit("paper_constants: Rej_1 trial sampler bound 2^-169.3 no longer holds")
    mac("StKsMbt", sep(zs[0]["m_bt"]), "ZK terminal blinding width m_bt (every profile)")
    mac("StKsRejOneDraws", sep(draws), "Gaussian draws per response-step-1 Rej_1 trial (max)")
    mac("StKsRejOneDrawsCoin", sep(draws + 1), "same plus the rejection coin")
    mac("StKsEpsCapOne", err_exp(max(z["log2_cap1"] for z in zs), 2), "terminal cap tail, response step 1 < 2^-x")
    mac("StKsEpsCapTwo", err_exp(max(z["log2_cap2"] for z in zs), 2), "terminal cap tail, response step 2 < 2^-x")
    mac("StKsEpsCapTwoLead", err_exp(max(z["log2_cap2_terms"][1] for z in zs), 3),
        "leading term of the step-2 cap tail (l2 tail of z_{r,mu}) < 2^-x")

    # Non-ZK witness lengths quoted in the construction appendix (30 MP).
    nrem = [p["root"]["n_0"] for p in profiles if not p["zk"] and rc.tier(p) == "30mp" and p["rem"]]
    nfive = [p["levels"][4]["n_out"] for p in profiles if not p["zk"] and rc.tier(p) == "30mp"]
    mac("StKsNzeroRemMin", sep(min(nrem)), "non-ZK root length N_0 of the remainder edits at 30 MP (min)")
    mac("StKsNzeroRemMax", sep(max(nrem)), "non-ZK root length N_0 of the remainder edits at 30 MP (max)")
    mac("StKsNfiveMin", sep(min(nfive)), "non-ZK Fold 5 output length N_5 at 30 MP (min)")
    mac("StKsNfiveMax", sep(max(nfive)), "non-ZK Fold 5 output length N_5 at 30 MP (max)")

    by = {(a["kind"], a["zk"]): a for a in arows if a["tier"] == "30mp"}
    arity = []
    for kind, label in ARITY_ROWS:
        z, n = by[(kind, True)], by[(kind, False)]
        arity.append(f"    {label} & ${z['r0']}$ & ${z['arities']}$ & ${z['M_ck']}$ & "
                     f"${z['log2_K_hat']:.2f}$ & ${n['M_ck']}$ \\\\")

    return m, {"tab-arity.tex": arity}
