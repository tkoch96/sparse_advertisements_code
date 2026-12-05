"""Invariant checker for the on-Internet path (tests, and at runtime with
SCULPTOR_ONNET_CHECK_INVARIANTS=1; =2 raises on the first violation).

After a measurement round these must hold:
  D  driver parent tracker (sas.parent_tracker)
  P  what the driver ships to workers (calc_cache['parents_on'])
  W  what each worker holds (compact CSR or the legacy dict)
  R  preference edges in the measurement wrapper's graph
  S  edges implied by the measurement store's rows (measured, not low-confidence)
  D == P == W_i for every worker;  R is a subset of D;  S is a subset of R;
  no edge mentions a UG or ingress that no longer exists.
In fake mode with a world given: every edge agrees with the true priorities and every stored
row equals the world's truth (only expected to hold with imperfections off).
"""
import os, pickle


def _og(ug):
	return (ug[0], int(ug[1]))


def driver_edges(sas):
	return set((_og(ug), tuple(b), tuple(r)) for (ug, b, r), on in sas.parent_tracker.items() if on)


def shipped_edges(sas):
	return set((_og(ug), tuple(b), tuple(r)) for ug, inner in sas.calc_cache.all_caches['parents_on'].items()
		for (b, r) in inner)


def wrapper_edges(rw):
	return set((ug, tuple(popp), tuple(par)) for ug, nodes in rw.measured_prefs.items()
		for popp, node in nodes.items() for par in node.parents)


def store_edges(rw, min_confidence=None):
	from core import measurement_store as ms
	if rw.run_dir is None or not ms.Measurement_Store.exists_in(rw.run_dir):
		return None, None
	st = ms.Measurement_Store.for_run_dir(rw.run_dir, readonly=True)
	advs = st.advertisements()
	edges, rows = set(), []
	for adv, ug, winner, method, conf in st.observations():
		perfs = rw.ug_perfs.get(ug)
		if perfs is None or winner not in perfs:
			continue
		rows.append((advs[adv], ug, winner, method, conf))
		if method == 'deduced' or (min_confidence is not None and conf is not None and conf < min_confidence):
			continue
		aset = set(advs[adv])
		for beaten in perfs:
			if beaten != winner and beaten in aset:
				edges.add((ug, beaten, winner))
	st.close()
	return edges, rows


def worker_edges(sas):
	"""{worker_i: set of edges} decoded with the DRIVER's index maps, or {} without workers."""
	wm = getattr(sas, 'worker_manager', None)
	if wm is None:
		return {}
	out = {}
	rets = wm.send_receive_workers(pickle.dumps(('get_parent_tracker', None)))
	ugs, popps = sas.whole_deployment_ugs, sas.popps
	for worker_i, ret in rets.items():
		if not isinstance(ret, tuple):
			out[worker_i] = 'ERROR: {!r}'.format(ret)
			continue
		csr, legacy_keys, n_ug, n_popp = ret
		if n_ug != len(ugs) or n_popp != len(popps):
			out[worker_i] = 'ERROR: worker deployment {}x{} != driver {}x{}'.format(n_ug, n_popp, len(ugs), len(popps))
			continue
		edges = set((_og(ug), tuple(b), tuple(r)) for ug, b, r in legacy_keys)
		if csr is not None:
			parents, offsets, rows = csr
			for j, parenti in enumerate(parents):
				for ui, childi in rows[offsets[j]:offsets[j + 1]]:
					edges.add((_og(ugs[int(ui)]), tuple(popps[int(childi)]), tuple(popps[int(parenti)])))
		out[worker_i] = edges
	return out


def check(sas, world=None, with_workers=True, raise_on_fail=False):
	rw = sas.rw_measure_wrapper
	D, P, R = driver_edges(sas), shipped_edges(sas), wrapper_edges(rw)
	from core import onnet_flags as of
	S, rows = store_edges(rw, of.env_float('SCULPTOR_ONNET_MIN_EDGE_CONFIDENCE'))
	W = worker_edges(sas) if with_workers else {}
	alive = lambda e: e[0] in rw.ug_perfs and e[1] in rw.ug_perfs[e[0]] and e[2] in rw.ug_perfs[e[0]]
	res = {
		'driver_edges': len(D), 'shipped_edges': len(P), 'wrapper_edges': len(R),
		'store_edges': None if S is None else len(S), 'n_workers': len(W),
		'driver_ne_shipped': len(D ^ P),
		'workers_ne_shipped': {w: (e if isinstance(e, str) else len(e ^ P)) for w, e in W.items()},
		'wrapper_not_in_driver': len(R - D),
		'store_not_in_wrapper': None if S is None else len(S - R),
		'dead_edges_driver': sum(1 for e in D if not alive(e)),
		'dead_edges_shipped': sum(1 for e in P if not alive(e)),
	}
	problems = []
	if res['driver_ne_shipped']: problems.append('driver != shipped')
	if any(v for v in res['workers_ne_shipped'].values()): problems.append('worker != shipped')
	if res['wrapper_not_in_driver']: problems.append('wrapper edge missing from driver')
	if res['store_not_in_wrapper']: problems.append('store edge missing from wrapper')
	if res['dead_edges_driver'] or res['dead_edges_shipped']: problems.append('edge for deleted UG/ingress')
	if world is not None:
		def true_edge(e):
			prio = world.prios.get(e[0], {})
			return e[1] in prio and e[2] in prio and prio[e[2]] < prio[e[1]]
		res['driver_edges_wrong'] = sum(1 for e in D if not true_edge(e))
		res['shipped_edges_wrong'] = sum(1 for e in P if not true_edge(e))
		res['wrapper_edges_wrong'] = sum(1 for e in R if not true_edge(e))
		if rows is not None:
			res['store_rows'] = len(rows)
			res['store_rows_wrong'] = sum(1 for popps, ug, winner, method, conf in rows
				if winner not in set(world.truth_for(popps, ip) for ip in world.ug_to_ip.get(ug, [])))
		res['truth_violations'] = res['driver_edges_wrong'] + res['shipped_edges_wrong'] + res['wrapper_edges_wrong'] + res.get('store_rows_wrong', 0)
	res['problems'] = problems
	res['ok'] = len(problems) == 0
	if raise_on_fail and not res['ok']:
		raise AssertionError('on-Internet invariants violated: {} {}'.format(problems, res))
	return res


def runtime_check(sas, where):
	"""Called by the solver after a measurement round when SCULPTOR_ONNET_CHECK_INVARIANTS is set."""
	mode = os.environ.get('SCULPTOR_ONNET_CHECK_INVARIANTS', '0')
	if mode not in ('1', '2') or getattr(sas, 'simulated', True) or hasattr(sas, 'worker_i'):
		return None
	world = None
	if os.environ.get('SCULPTOR_FAKE_TESTBED', '0') == '1':
		from core import fake_testbed as ft
		world = ft.get_world()
	res = check(sas, world=world, raise_on_fail=(mode == '2'))
	res['where'] = where
	res['iter'] = getattr(sas, 'iter', None)
	if not hasattr(sas, 'invariant_log'):
		sas.invariant_log = []
	sas.invariant_log.append(res)
	print('[onnet-invariants] {} iter={} ok={} D={} P={} R={} S={} problems={}'.format(where, res['iter'], res['ok'],
		res['driver_edges'], res['shipped_edges'], res['wrapper_edges'], res['store_edges'], res['problems']), flush=True)
	return res
