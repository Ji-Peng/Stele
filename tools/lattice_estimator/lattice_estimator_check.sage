# Cross-check Stele's Module-SIS instances against malb/lattice-estimator.
# Usage: sage lattice_estimator_check.sage instances.json out.json [all|groups]
# LATTICE_ESTIMATOR: path to a clone of https://github.com/malb/lattice-estimator
# (checked at commit 1d5c3f5c2365ea41c536805626d3f937c4412e55 with SageMath 9.5).
import sys, json, time, os
sys.path.insert(0, os.environ.get('LATTICE_ESTIMATOR', 'lattice-estimator'))
from estimator import SIS, RC
from estimator.reduction import ADPS16
from sage.all import oo, log
q = 18446744069414584289; D = 64
inst = json.load(open(sys.argv[1])); mode = sys.argv[3] if len(sys.argv) > 3 else 'all'
if mode == 'groups':
    # worst instance (min b_ours, then max radius) of every tab:msis row
    best = {}
    for r in inst:
        g = r['group']
        if g is None: continue
        k = (r['b_ours'], -r['radius'])
        if g not in best or k < best[g][0]: best[g] = (k, r)
    todo = [v[1] for v in best.values()]
else:
    todo = inst
uniq = {}
for r in todo: uniq.setdefault((r['rank'], r['width'], r['radius']), r)
def bits(c): return float(log(c['rop'], 2)) if c['rop'] != oo else float('inf')
res = {}
Q = ADPS16(mode="quantum")
for i, (key, r) in enumerate(sorted(uniq.items())):
    rank, width, rad = key
    P = SIS.Parameters(n=D*rank, q=q, length_bound=rad, m=D*width, norm=2)
    t = time.time(); e = {}
    c = SIS.lattice(P, red_cost_model=RC.ADPS16)            # = SIS.estimate.rough
    e['adps_beta'] = int(c['beta']); e['adps_d'] = int(c['d']); e['adps_c'] = bits(c)
    e['adps_q'] = bits(SIS.lattice(P, red_cost_model=Q))
    c = SIS.lattice(P)                                      # default = SIS.estimate (MATZOV)
    e['matzov_beta'] = int(c['beta']); e['matzov'] = bits(c)
    if mode == 'groups':
        for name, m in (('BDGL16', RC.BDGL16), ('Kyber', RC.Kyber), ('GJ21', RC.GJ21), ('ChaLoy21_q', RC.ChaLoy21), ('ADPS16_paranoid', ADPS16(mode='paranoid'))):
            e[name] = bits(SIS.lattice(P, red_cost_model=m))
    e['secs'] = time.time() - t
    res['%d,%d,%d' % key] = e
    print(i, key, r['b_ours'], e, flush=True)
json.dump(res, open(sys.argv[2], 'w'), indent=0)
