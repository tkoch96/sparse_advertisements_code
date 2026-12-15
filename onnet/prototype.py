"""The 2024 prototype deployments (actual_first/second/third_prototype: real RIPE Atlas probes as
user groups) as deployments the emulator, the shim and the dry run can route.

The prototype deployment is loaded exactly as in 2024 (same user groups, ingresses, latencies),
except that client reachability comes from the recorded data and is never measured again. What an
emulated deployment additionally needs is the truth the testbed would reveal: each user group's
preference order over its ingresses. That order is built from what the 2024 runs MEASURED:

  * every advertisement recorded in the run directories of that prototype (measure-output csv:
    advertisement -> client address -> ingress it arrived through) is an observation "among these
    ingresses, this user group chose that one" (several clients of one user group: majority);
  * starting from the order the deployment was built with (the 2024 random draw, which decides every
    pair the measurements say nothing about), observations are applied in time order, repeatedly:
    whenever the order disagrees with an observation, the observed winner is moved in front of the
    ingress the order would have chosen. Later observations therefore win over earlier contradicting
    ones (routing changed during the weeks of the runs), and the passes stop when nothing moves.

`report` says how many recorded observations the final order reproduces.
"""
import os, glob, collections

RUNS_ENV = 'SCULPTOR_ONNET_2024_RUNS'            # directory holding the 2024 run directories
RUN_DIRS = {
	'actual_first_prototype': ['1712246873-actual_first_prototype-sparse', '1712340117-actual_first_prototype-sparse', '1712342469-actual_first_prototype-sparse', '1712506662-actual_first_prototype-sparse'],
	'actual_second_prototype': ['1712535530-actual_second_prototype-sparse', '1713752460-actual_second_prototype-sparse'],
	'actual_third_prototype': ['1712535530-actual_second_prototype-sparse', '1713752460-actual_second_prototype-sparse', '1714269920-actual_third_prototype-sparse'],
}


def is_prototype(name):
	return name in RUN_DIRS


def runs_root():
	return os.environ.get(RUNS_ENV) or os.path.join(os.path.expanduser('~'), 'sparse_advertisements_code', 'runs')


def measure_output_files(name, root=None):
	root = root or runs_root()
	fns = []
	for d in RUN_DIRS[name]:
		for sub in ('', 'sparse', 'painter', 'None'):
			fns += glob.glob(os.path.join(root, d, sub, '*measure*output*.csv'))
	return sorted(set(fns), key=lambda f: (os.path.getmtime(f), f))


def recorded_observations(fns):
	"""[(time, advertisement (sorted tuple of (site, peer)), {client address: (site, peer)}, file)] in time order."""
	out = []
	for fn in fns:
		cur = None
		for line in open(fn):
			f = line.rstrip("\n").split(",")
			if '/' in f[0]:
				popps = tuple(sorted(tuple(x.split('-', 1)) for x in f[1].split('--') if x))
				cur = [None, popps, {}, fn] if popps else None
				if cur is not None:
					out.append(cur)
			elif cur is not None and len(f) >= 5:
				if cur[0] is None:
					try:
						cur[0] = int(float(f[1]))
					except ValueError:
						cur[0] = 0
				cur[2][f[2]] = (f[3], f[4])
	out = [o for o in out if o[2]]
	for o in out:
		o[0] = o[0] or 0
	out.sort(key=lambda o: (o[0], o[3]))
	return [tuple(o) for o in out]


def ug_observations(dep, obs):
	"""Per user group: [(advertisement as a frozenset restricted to nothing, winner)] in time order."""
	ip_to_ug = {ip: ug for ug, ips in dep['ug_to_ip'].items() for ip in ips}
	per_ug = collections.defaultdict(list)
	st = collections.Counter()
	for t, popps, rows, fn in obs:
		A = frozenset(popps)
		votes = collections.defaultdict(collections.Counter)
		for ip, w in rows.items():
			ug = ip_to_ug.get(ip)
			if ug is None:
				st['rows_of_clients_not_in_the_deployment'] += 1
				continue
			votes[ug][w] += 1
		for ug, c in votes.items():
			w = sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
			if len(c) > 1:
				st['user_group_observations_with_disagreeing_clients'] += 1
			if w not in A:
				st['winner_not_in_the_advertisement'] += 1
				continue
			if w not in dep['ug_perfs'][ug]:
				st['winner_is_an_ingress_the_deployment_has_no_latency_for'] += 1
				continue
			per_ug[ug].append((A, w))
			st['observations'] += 1
	return per_ug, st


def _best(order_pos, A, popps_of_ug):
	best = None
	for p in A:
		if p in popps_of_ug and (best is None or order_pos[p] < order_pos[best]):
			best = p
	return best


def fit_order(initial, observations, max_passes=50):
	"""initial: {ingress: priority (0 = most preferred)}; observations: [(advertisement, winner)].
	Returns ({ingress: priority}, n_reproduced, passes)."""
	order = sorted(initial, key=lambda p: (initial[p], p))
	known = set(order)
	passes = 0
	best = None
	for passes in range(1, max_passes + 1):
		moved = False
		pos = {p: i for i, p in enumerate(order)}
		for A, w in observations:
			b = _best(pos, A, known)
			if b != w:
				order.remove(w)
				order.insert(order.index(b), w)
				pos = {p: i for i, p in enumerate(order)}
				moved = True
		ok = sum(1 for A, w in observations if _best(pos, A, known) == w)
		if best is None or ok > best[1]:
			best = (dict(pos), ok)             # contradicting observations never settle: keep the best pass
		if not moved:
			break
	return best[0], best[1], passes


def emulated_from_2024(dep, name, root=None, verbose=True):
	"""The prototype deployment `dep` (as load_actual_deployment returns it) turned into an emulated
	deployment whose ground truth is the 2024 measured catchments. Returns the new deployment; the
	report is in deployment['prototype_2024']."""
	fns = measure_output_files(name, root)
	obs = recorded_observations(fns)
	per_ug, st = ug_observations(dep, obs)
	out = dict(dep)
	pri = {}
	n_ok = n_obs = 0
	passes = collections.Counter()
	for ug in dep['ugs']:
		o = per_ug.get(ug, [])
		pri[ug], ok, k = fit_order(dep['ingress_priorities'][ug], o)
		n_ok += ok; n_obs += len(o); passes[k] += 1
	out['ingress_priorities'] = pri
	if 'whole_deployment_ingress_priorities' in dep:
		w = dict(dep['whole_deployment_ingress_priorities'])
		w.update(pri)
		out['whole_deployment_ingress_priorities'] = w
	out['simulated'] = True
	rep = {'prototype': name, 'measure_output_files': len(fns), 'recorded_advertisements': len(obs),
		'recorded_rows': sum(len(o[2]) for o in obs), 'user_groups': len(dep['ugs']),
		'user_groups_with_observations': sum(1 for ug in dep['ugs'] if per_ug.get(ug)),
		'observations_used': n_obs, 'observations_reproduced': n_ok,
		'fraction_reproduced': round(n_ok / float(max(1, n_obs)), 5), 'max_passes': max(passes) if passes else 0}
	rep.update({k: v for k, v in st.items() if k != 'observations'})
	out['prototype_2024'] = rep
	if verbose:
		print("[prototype] {}: ground truth from the 2024 measurements: {}".format(name, rep), flush=True)
	return out
