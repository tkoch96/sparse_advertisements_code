"""Compare the failure-evaluation pickles of two paper-table runs of actual-3 (the seam equality hunt,
docs/onnet/DRYRUN.md "2026-12-16: paper-table equality").

  python experiments/onnet/compare_failure_pickles.py TAG_A TAG_B              per strategy: tuples, differing latencies, volume sums
  python experiments/onnet/compare_failure_pickles.py TAG_A TAG_B --sentinels  where the no-route sentinel flips between the runs
Reads cache/popp_failure_latency_comparison_testing_feature-actual-3_<TAG>.pkl (run from the repository root).
"""
import pickle, sys, hashlib
import numpy as np
NR = 30000.0


def load(tag):
	return pickle.load(open('cache/popp_failure_latency_comparison_testing_feature-actual-3_{}.pkl'.format(tag), 'rb'))


def tuples(A, B):
	print('keys', len(A), sorted(k for k in A if 'adv' in str(k))[:6])
	for s in A['adv'][0]:
		a, b = np.asarray(A['adv'][0][s]), np.asarray(B['adv'][0][s])
		print('adv', s, a.shape, 'equal' if a.shape == b.shape and np.array_equal(a, b) else 'DIFFERENT', hashlib.sha1(a.tobytes()).hexdigest()[:10], hashlib.sha1(b.tobytes()).hexdigest()[:10])
	for k in ('pop_failures_latency_optimal_specific', 'popp_failures_latency_optimal_specific', 'pop_failures_latency_optimal'):
		for s in A[k][0]:
			ta, tb = A[k][0][s], B[k][0][s]
			if not ta: continue
			da = {(str(t[2]), str(t[3])): t for t in ta}; db = {(str(t[2]), str(t[3])): t for t in tb}
			common = set(da) & set(db)
			nb = sum(1 for c in common if abs(da[c][4] - db[c][4]) > 1e-9)      # best_perf (reference)
			nn = sum(1 for c in common if abs(da[c][5] - db[c][5]) > 1e-9)      # new_perf (strategy under failure)
			nv = sum(1 for c in common if abs(da[c][1] - db[c][1]) > 1e-12)
			wa = sum(t[1] * t[5] for t in ta if t[5] < 1e5); wb = sum(t[1] * t[5] for t in tb if t[5] < 1e5)
			ra = sum(t[1] * t[4] for t in ta if t[4] < 1e5); rb = sum(t[1] * t[4] for t in tb if t[4] < 1e5)
			print('{:<40s} {:<16s} tuples {} / {} common {} | reference latency differs {} | strategy latency differs {} | volume differs {} | sum vol*new {:.6f} vs {:.6f} | sum vol*ref {:.6f} vs {:.6f}'.format(
				k, s, len(ta), len(tb), len(common), nb, nn, nv, wa, wb, ra, rb))
			if k.startswith('pop_failures_latency_optimal_specific') and (nb or nn) and s == 'anycast':
				ex = [c for c in common if abs(da[c][4] - db[c][4]) > 1e-9 or abs(da[c][5] - db[c][5]) > 1e-9][:4]
				for c in ex: print('   ', c, 'A', da[c][:2], da[c][4:6], 'B', db[c][:2], db[c][4:6])


def sentinels(A, B):
	from helpers.constants import is_no_route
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


if __name__ == '__main__':
	A, B = load(sys.argv[1]), load(sys.argv[2])
	(sentinels if '--sentinels' in sys.argv[3:] else tuples)(A, B)
