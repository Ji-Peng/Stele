#!/usr/bin/env python3
"""Collect the per-component proof sizes that compress_bench prints (PROOF_BREAKDOWN lines).

Usage: python3 scripts/artifact/proof_breakdown.py <log> [<log> ...] > bench/reference/proof-breakdown.csv

Columns (bytes, from the proof serializer): rem_commit = u_rem; sc2 = SC_2 round messages plus
the bit-plane claims nu; sc1 = SC_1 round messages; bridge = the bridge openings v_w, y_v, v_rem,
y_rem (plus the ZK algebraic-mask commitment u_alg); fold1..fold6 (fold6 only in ZK); terminal.
The raw serializer fields follow. Every row satisfies total = rem_commit + sc2 + sc1 + bridge +
sum(folds) + terminal.
"""

import re
import sys

LINE = re.compile(r"PROOF_BREAKDOWN (.*)$")


def main():
    rows = {}
    for path in sys.argv[1:]:
        for line in open(path, encoding="utf-8", errors="replace"):
            m = LINE.search(line)
            if not m:
                continue
            kv = dict(re.findall(r"(\w+)=(\[[^\]]*\]|\S+)", m.group(1)))
            g = lambda k: int(kv[k])
            folds = [int(x) for x in kv["folds"].strip("[]").split(",") if x]
            folds += [0] * (6 - len(folds))
            rem = g("u_rem")
            sc2 = g("sc2") + g("nu_bits")
            sc1 = g("sc1")
            bridge = g("v_w") + g("y_v") + g("v_rem") + g("y_rem") + g("u_alg")
            total = g("total")
            assert total == rem + sc2 + sc1 + bridge + sum(folds) + g("terminal"), line
            rows[kv["profile"]] = [kv["profile"], kv["edit"], "zk" if kv["zk"] == "true" else "nonzk",
                                   total, rem, sc2, sc1, bridge, *folds, g("terminal"),
                                   g("u_rem"), g("sc2"), g("nu_bits"), g("sc1"), g("v_w"), g("y_v"),
                                   g("v_rem"), g("y_rem"), g("u_alg"), g("sc_norm_in_folds_terminal")]
    print("profile,edit,mode,total,rem_commit,sc2,sc1,bridge,fold1,fold2,fold3,fold4,fold5,fold6,terminal,"
          "u_rem,sc2_rounds,nu_bits,sc1_rounds,v_w,y_v,v_rem,y_rem,u_alg,sc_norm_in_folds_terminal")
    for k in sorted(rows):
        print(",".join(map(str, rows[k])))


if __name__ == "__main__":
    main()
