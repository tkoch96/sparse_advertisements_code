import pickle, sys
NR = 30000.0
from helpers.constants import is_no_route
def load(tag):
	return pickle.load(open('cache/popp_failure_latency_comparison_testing_feature-actual-3_{}.pkl'.format(tag), 'rb'))
A, B = load(sys.argv[1]), load(sys.argv[2])
for k in ('pop_failures_latency_optimal_specific', 'popp_failures_latency_optimal_specific'):
	for s in A[k][0]:
		if s == 'sparse': continue
		da = {(str(t[2]), str(t[3])): t for t in A[k][0][s]}; db = {(str(t[2]), str(t[3])): t for t in B[k][0][s]}
		fl1 = [c for c in da if (da[c][4] == NR) != (db[c][4] == NR)]
		fl2 = [c for c in da if (da[c][5] == NR) != (db[c][5] == NR)]
		t1 = [c for c in da if is_no_route(da[c][4]) != is_no_route(db[c][4])]; t2 = [c for c in da if is_no_route(da[c][5]) != is_no_route(db[c][5])]
		big = [c for c in da if abs(da[c][4] - db[c][4]) > 1e-2 or abs(da[c][5] - db[c][5]) > 1e-2]
		mx = max([max(abs(da[c][4] - db[c][4]), abs(da[c][5] - db[c][5])) for c in da] or [0])
		print('{:<40s} {:<16s} users {} | reference == sentinel flips {} (volume {:.4f}) | strategy == sentinel flips {} | with is_no_route(): flips {} / {} | differences above 0.01 ms {} | largest difference {:.3g} ms'.format(
			k, s, len(da), len(fl1), sum(da[c][1] for c in fl1), len(fl2), len(t1), len(t2), len(big), mx))
		for c in fl1[:2]: print('    ', c, 'ref A', repr(float(da[c][4])), 'ref B', repr(float(db[c][4])), 'new A', repr(float(da[c][5])), 'new B', repr(float(db[c][5])))
