import pickle, sys, numpy as np, hashlib
def load(tag):
	return pickle.load(open('cache/popp_failure_latency_comparison_testing_feature-actual-3_{}.pkl'.format(tag), 'rb'))
A, B = load(sys.argv[1]), load(sys.argv[2])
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
