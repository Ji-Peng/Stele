"""Usage: python3 dump_instances.py instances.json

Dump every Stele Module-SIS instance (one-sided, two-sided, editor, fold, terminal) to JSON,
tagged with the tab:msis row it belongs to (30 MP ZK worst case) or 'Non-ZK min'."""
import json, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts' / 'artifact'))
import recompute_constants as rc
prof = json.load(open(ROOT / 'bench' / 'reference' / 'profiles-dump.json'))
rows = rc.msis_rows(prof); two = rc.two_sided_rows(prof)
base = rc.base
outer = lambda r: re.match(r"fold\d_[BD]", r["matrix"]) is not None
preds = [
 ("Cam A0, 1s", lambda r: r["matrix"] == "cam_A0"),
 ("Cam Bv, 1s", lambda r: base(r["matrix"]) == "cam_Bv"),
 ("Cam A0, 2s", lambda r: r["matrix"] == "cam_A0_2s"),
 ("Cam Bv, 2s", lambda r: r["matrix"] == "cam_Bv_2s"),
 ("Root [D_alg|.]", lambda r: base(r["matrix"]) == "ed_Dalg"),
 ("Root A_rem", lambda r: r["matrix"] == "ed_Arem"),
 ("Root outers", lambda r: base(r["matrix"]) in ("ed_Dw", "ed_Brem", "ed_Drem")),
 ("Fold 1 A_1", lambda r: r["matrix"] == "fold1_A"),
 ("Folds 2-5 A_l", lambda r: r["matrix"] in ("fold2_A", "fold3_A", "fold4_A", "fold5_A")),
 ("Fold 6 A_6", lambda r: r["matrix"] == "fold6_A"),
 ("Fold outers", outer),
 ("Term [A_t|.]", lambda r: base(r["matrix"]) == "term_A"),
 ("Term [D_t|.]", lambda r: base(r["matrix"]) == "term_D"),
]
out = []
for r in rows + two:
    g = None
    if r["tier"] == "30mp" and r["zk"]:
        for lab, f in preds:
            if f(r): g = lab; break
    elif r["tier"] == "30mp" and not r["zk"]:
        g = "Non-ZK 2s" if r["matrix"].endswith("_2s") else "Non-ZK min"
    out.append(dict(profile=r["profile"], tier=r["tier"], zk=r["zk"], matrix=r["matrix"], rank=r["rank"],
                    width=r["width"], radius=int(r["l2_radius"]), b_ours=r["b"], group=g))
json.dump(out, open(sys.argv[1], 'w'), indent=0)
print(len(out), len({(o['rank'], o['width'], o['radius']) for o in out}))
