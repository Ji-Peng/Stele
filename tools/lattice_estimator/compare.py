"""Usage: python3 compare.py instances.json out.json -- compare estimator block sizes with ours."""
import json, sys, collections
inst = json.load(open(sys.argv[1])); res = json.load(open(sys.argv[2]))
d = collections.Counter(); worst = None; mins = {}
for r in inst:
    e = res['%d,%d,%d' % (r['rank'], r['width'], r['radius'])]
    delta = e['adps_beta'] - r['b_ours']; d[delta] += 1
    if e['matzov_beta'] != e['adps_beta']: print('beta differs across models', r)
    k = (r['zk'], r['matrix'].endswith('_2s'))
    if k not in mins or e['adps_beta'] < mins[k][0]: mins[k] = (e['adps_beta'], e['adps_q'], e['matzov'], r['profile'], r['matrix'])
    if delta: print('DELTA', delta, r, e)
print('delta histogram (estimator beta - ours):', dict(d))
for k, v in sorted(mins.items()): print('min zk=%s twosided=%s:' % k, v)
# over all one-sided/editor/fold/terminal (not 2s)
one = [(res['%d,%d,%d' % (r['rank'], r['width'], r['radius'])], r) for r in inst if not r['matrix'].endswith('_2s')]
print('one-sided all tiers: min beta', min(e['adps_beta'] for e, r in one), 'min matzov bits %.2f' % min(e['matzov'] for e, r in one),
      'min ADPS-q %.2f' % min(e['adps_q'] for e, r in one), 'min ADPS-c %.2f' % min(e['adps_c'] for e, r in one))
