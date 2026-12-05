"""Replay a recorded sequence of frozen_prefix training solves through the
persistent LP (core/frozen_prefix_persistent.py), offline and deterministic.

Record on a real run with  SCULPTOR_FROZEN_PREFIX_RECORD=<dir>  (one worker's
first SCULPTOR_FROZEN_PREFIX_RECORD_N solves land in <dir>/w<pid>/). Then

    python unit_tests/replay_frozen_prefix.py <dir>/w<pid> [n_solves]

REPLAY_OUT=<file.npy> saves each solve's objective and reported diagnostics, to
compare two strategies solve by solve. REPLAY_TIME_LIMIT overrides the limit.

prints CPU per solve split into data / LP edit / HiGHS / readout, simplex
iterations, and the worst difference from the objective recorded live. Use it
to compare update strategies (environment knobs of the persistent LP) on the
workload that production actually sees.
"""
import glob
import os
import pickle
import sys
import time
import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np   # noqa: E402


def load_model(d):
	from core import frozen_prefix_persistent as fpp
	m = pickle.load(open(os.path.join(d, 'model.pkl'), 'rb'))
	st = m['stub']
	sas = types.SimpleNamespace(**{k: v for k, v in st.items() if k != 'L'})
	sas.whole_deployment_ug_to_ind = {u: i for i, u in enumerate(sas.whole_deployment_ugs)}
	sas.popp_to_ind = {p: i for i, p in enumerate(sas.popps)}
	sas.whole_deployment_ug_perfs = None
	sas._fp_lat_matrix = (None, st['L'])
	return fpp._PersistentFrozenLP(sas, m['n_prefixes'], m['scenarios'], m['lv']), sas


def load_solve(fn, sas):
	z = np.load(fn)
	adv = np.unpackbits(z['adv'])[:int(np.prod(z['adv_shape']))].reshape(z['adv_shape']).astype(float)
	ugs, popps = sas.whole_deployment_ugs, sas.popps
	rti = {}
	for p in z['prefixes'].tolist():
		ui, pi = z['u{}'.format(p)], z['p{}'.format(p)]
		ok = (ui >= 0) & (pi >= 0)
		rti[p] = {ugs[u]: popps[q] for u, q in zip(ui[ok].tolist(), pi[ok].tolist())}
	return rti, adv, bool(z['solved']), float(z['objective'])


def main():
	d = sys.argv[1]
	files = sorted(glob.glob(os.path.join(d, 'solve*.npz')))
	if len(sys.argv) > 2:
		files = files[:int(sys.argv[2])]
	m, sas = load_model(d)
	m.objective_only = os.environ.get('REPLAY_OBJECTIVE_ONLY', '0') == '1'
	tot = 0.0; worst = 0.0; its = []; per = []; bad = 0; objs = []; keys = ('objective', 'frozen_prefix_normal_lat', 'frozen_prefix_fail_lat_mean', 'frozen_prefix_fail_no_route_frac', 'frozen_prefix_fail_overflow_frac', 'frozen_prefix_normal_overflow_frac')
	for fn in files:
		rti, adv, solved, obj = load_solve(fn, sas)
		if os.environ.get('REPLAY_TIME_LIMIT'):
			m.time_limit = float(os.environ['REPLAY_TIME_LIMIT'])
		t = time.process_time()
		r = m.solve(rti, adv)
		if os.environ.get('REPLAY_TIME_LIMIT') and not r.get('solved') and bad == 0:
			print('FIRST FAILURE at solve {} after {:.1f}s of cumulative solve cpu, status {}, highs run time {:.1f}'.format(
				len(per), tot, r.get('frozen_prefix_persistent_status'), m.h.getRunTime()), flush=True)
		dt = time.process_time() - t
		tot += dt; per.append(dt)
		its.append(int(m.h.getInfo().simplex_iteration_count))
		objs.append([float(r.get(k, np.nan)) for k in keys])
		if bool(r.get('solved')) != solved:
			bad += 1
			if bad <= 5:
				print('MISMATCH at {}: live solved={} replay={} status={} compactions={} cols={}'.format(
					os.path.basename(fn), solved, r.get('solved'), r.get('frozen_prefix_persistent_status'),
					getattr(m, 'n_compactions', '-'), m.h.getNumCol()), flush=True)
		elif solved:
			worst = max(worst, abs(r['objective'] - obj) / max(1.0, abs(obj)))
	n = len(files); per = np.asarray(per) * 1e3; its = np.asarray(its)
	print('REPLAY {} solves | cpu per solve mean {:.0f} ms median {:.0f} p90 {:.0f} (after the first: mean {:.0f}) | simplex its mean {:.0f} median {:.0f} | '
		  'worst objective diff vs live {:.1e} | solved-flag mismatches {}'.format(
			  n, per.mean(), np.median(per), np.percentile(per, 90), per[1:].mean() if n > 1 else 0, its.mean(), np.median(its), worst, bad))
	if os.environ.get('REPLAY_OUT'):
		np.save(os.environ['REPLAY_OUT'], np.asarray(objs))
	return per, its


if __name__ == '__main__':
	main()
