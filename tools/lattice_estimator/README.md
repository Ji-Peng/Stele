# Cross-check with the lattice estimator

Reruns every Module-SIS instance of the paper (all 42 registered profiles, 1,059 instances) through
[malb/lattice-estimator](https://github.com/malb/lattice-estimator) and compares the block sizes
with `tools/msis_estimate.py`. Each module instance is the unstructured SIS instance
`SIS.Parameters(n=64*rank, q=2^64-2^32-31, m=64*width, length_bound=l2 radius, norm=2)`.

```bash
python3 dump_instances.py instances.json
LATTICE_ESTIMATOR=/path/to/lattice-estimator sage lattice_estimator_check.sage instances.json out.json all   # ~1 h
python3 compare.py instances.json out.json
```

`groups` instead of `all` runs only the worst instance of each `tab:msis` row, under five more
cost models (minutes). Reference result (`reference-table.md`, estimator commit 1d5c3f5c, SageMath 9.5):
the ADPS16 block size equals ours on 737 instances and is one lower on 322 (δ^(d−1) at one
dimension versus δ^d minimised over integer d); none is below 500. The estimator's default
(MATZOV) model gives at least 171.3 classical bits.
