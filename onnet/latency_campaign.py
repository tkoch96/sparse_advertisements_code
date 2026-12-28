"""python -m onnet latency --plan PLAN.json --out DIR      latency from targets to ingresses

A latency campaign measures, for a list of advertisements, the round-trip time from each target to
the site it enters through. It is NOT part of SCULPTOR's optimisation: it produces the per-ingress
latency data set that deployments are built from.

It adds no measurement path of its own. The advertisements go through the same call SCULPTOR's
"learn the preferences" step uses, Advertisement_Experiments.conduct_measurements_to_prefix_popps_ripe,
with no RIPE Atlas probes (pinger only). So the round runner (journal, damping waits, dead-man timer,
withdraw on exit), the community realiser, the pinger and the live / dry-run / shim backends are the
ones every other on-Internet run uses; the backend is chosen exactly as for `python -m onnet run`.

PLAN.json: [{"popps": [[site, peer], ...], "clients": [ip, ...] or "@FILE"}, ...]   one entry per advertisement.
An advertisement should reach each of its clients through one ingress only (a single ingress, or
ingresses with disjoint customer cones): the pinger reports the SITE a reply arrives at, so a client
is attributed to the advertisement's ingress at that site.

Outputs in DIR:
  pings.csv      t,adv,client,site,rtt_ms            every ping that came back
  latency.csv    adv,client,site,peers,n,min_ms,min_first3_ms,median_ms,spread_ms,n_sites,min_minus_tunnel_ms
  summary.json   per advertisement and overall: asked, answered, response rate, repeatability
The pinger's own file (latency_by_dst.csv, the 2024 format) is written next to them.
"""
import os, sys, json, csv, argparse
import numpy as np


def summarise(plan, pings, tunnel_ms=None):
	"""pings: one {client: [(site, rtt_s, t_end), ...]} per advertisement. Returns (ping rows, latency rows, summary)."""
	ping_rows, lat_rows, per_adv = [], [], []
	d3 = []; spreads = []
	for i, (adv, got) in enumerate(zip(plan, pings)):
		peers_at = {}
		for site, peer in adv['popps']:
			peers_at.setdefault(site, []).append(str(peer))
		n_ans = 0
		for client in sorted(adv['clients']):
			by_site = {}
			for site, rtt, t in sorted(got.get(client, []), key=lambda x: x[2]):
				ping_rows.append((int(t), i, client, site, round(1000.0 * rtt, 3)))
				by_site.setdefault(site, []).append(1000.0 * rtt)
			if not by_site:
				continue
			n_ans += 1
			# the site most replies arrived at (a client answering at two sites is reported, not hidden)
			site = max(by_site, key=lambda s: len(by_site[s]))
			v = by_site[site]
			tun = (tunnel_ms or {}).get((client, site, round(min(v) / 1000.0, 4)))
			row = (i, client, site, "-".join(sorted(peers_at.get(site, []))), len(v), round(min(v), 3), round(min(v[:3]), 3),
				round(float(np.median(v)), 3), round(max(v) - min(v), 3), len(by_site), '' if tun is None else round(min(v) - tun, 3))
			lat_rows.append(row)
			if len(v) >= 5:
				d3.append(min(v[:3]) - min(v)); spreads.append(max(v) - min(v))
		per_adv.append({'adv': i, 'n_ingresses': len(adv['popps']), 'asked': len(adv['clients']), 'answered': n_ans,
			'response_rate': round(n_ans / float(max(1, len(adv['clients']))), 4)})
	q = lambda a, p: None if not a else round(float(np.percentile(a, p)), 3)
	asked = sum(a['asked'] for a in per_adv); ans = sum(a['answered'] for a in per_adv)
	summary = {'advertisements': len(plan), 'asked': asked, 'answered': ans, 'response_rate': round(ans / float(max(1, asked)), 4),
		'clients_with_5_or_more_pings': len(d3),
		'min_of_first_3_minus_min_of_all_ms': {'median': q(d3, 50), 'p90': q(d3, 90), 'max': q(d3, 100)},
		'spread_max_minus_min_ms': {'median': q(spreads, 50), 'p90': q(spreads, 90), 'max': q(spreads, 100)},
		'clients_answering_at_more_than_one_site': sum(1 for r in lat_rows if r[9] > 1),
		'per_advertisement': per_adv}
	return ping_rows, lat_rows, summary


def load_plan(fn):
	"""A plan's "clients" may be "@FILE" (one address per line): every advertisement that names the same file
	shares one list, so "ping every target through every ingress" does not repeat the list per advertisement."""
	plan, files = json.load(open(fn)), {}
	for adv in plan:
		c = adv['clients']
		if isinstance(c, str) and c.startswith('@'):
			if c not in files:
				files[c] = sorted(set(l.strip() for l in open(os.path.expanduser(c[1:])) if l.strip()))
			adv['clients'] = files[c]
	return plan


def run(plan, out_dir, propagate_time=None):
	# the same class, chosen the same way, as SCULPTOR's measurement wrapper uses
	from core.realworld_measure_wrapper import Advertisement_Experiments
	os.makedirs(out_dir, exist_ok=True)
	ae = Advertisement_Experiments('vultr', 'null', quickinit=False)
	prefix_popps = [[(str(p[0]), str(p[1])) for p in adv['popps']] for adv in plan]
	clients = [sorted(adv['clients']) for adv in plan]
	kw = {} if propagate_time is None else {'propagate_time': propagate_time}
	_info, _atlas, pings = ae.conduct_measurements_to_prefix_popps_ripe(prefix_popps, clients, [[] for _ in plan],
		os.path.join(out_dir, 'latency_by_dst.csv'), **kw)
	# the pinger's own file holds, per (client, site, minimum raw round trip), the round trip with the tunnel latency
	# of that round removed: carry that correction into the summary rows
	tunnel_ms = {}
	fn = os.path.join(out_dir, 'latency_by_dst.csv')
	if os.path.exists(fn):
		for f in csv.reader(open(fn)):
			if len(f) >= 6:
				tunnel_ms[(f[2], f[3], round(float(f[4]), 4))] = 1000.0 * (float(f[4]) - float(f[5]))
	ping_rows, lat_rows, summary = summarise(plan, pings, tunnel_ms)
	status = getattr(ae, 'last_round_status', None)
	if status is not None:
		summary['not_measured'] = [{'adv': i, 'reason': s.get('reason')} for i, s in enumerate(status) if not s.get('ok')]
	with open(os.path.join(out_dir, 'pings.csv'), 'w') as f:
		w = csv.writer(f); w.writerow(['t', 'adv', 'client', 'site', 'rtt_ms']); w.writerows(ping_rows)
	with open(os.path.join(out_dir, 'latency.csv'), 'w') as f:
		w = csv.writer(f); w.writerow(['adv', 'client', 'site', 'peers', 'n', 'min_ms', 'min_first3_ms', 'median_ms', 'spread_ms', 'n_sites', 'min_minus_tunnel_ms'])
		w.writerows(lat_rows)
	json.dump(summary, open(os.path.join(out_dir, 'summary.json'), 'w'), indent=1)
	return summary


def make_plan(out_fn, per_ingress=0, exclude_providers=False):
	"""The 2024 planner (get_advertisements_prioritized) on the state directory in effect, with targets attached.
	Announces nothing. Clients per advertisement: up to `per_ingress` responsive addresses per ingress, taken from
	the client networks the planner maps to that ingress (providers: from all client networks)."""
	import random
	from core.realworld_measure_wrapper import Advertisement_Experiments
	random.seed(31415)
	ae = Advertisement_Experiments('vultr', 'null', quickinit=False)
	ae.check_construct_client_to_peer_mapping(forceparse=True)
	advs = ae.get_advertisements_prioritized(exclude_providers=exclude_providers)
	all_clients = [c for cs in ae.asn_to_clients.values() for c in cs]
	plan = []
	if per_ingress <= 0:
		# no limit (Tom 2026-12-28): every advertisement pings every responsive target; what routes through one of
		# its ingresses answers. "mapped" keeps the planner's client networks per ingress, for attribution.
		tfn = os.path.splitext(out_fn)[0] + '.targets.txt'
		open(tfn, 'w').write("\n".join(sorted(set(all_clients))) + "\n")
		plan = [{'popps': [list(p) for p in adv], 'clients': '@' + tfn} for adv in advs]
		advs = []
	for adv in advs:
		clients = set()
		for popp in adv:
			if popp in ae.provider_popps:
				pool = all_clients
			else:
				pool = [c for asn in ae.popp_to_clientasn.get(popp, []) for c in ae.asn_to_clients.get(asn, [])]
			clients.update(random.sample(pool, min(per_ingress, len(pool))))
		plan.append({'popps': [list(p) for p in adv], 'clients': sorted(clients)})
	json.dump(plan, open(out_fn, 'w'))
	n_pref = max(1, len(ae.available_prefixes))
	return {'advertisements': len(plan), 'rounds': -(-len(plan) // n_pref), 'ingresses': sum(len(a['popps']) for a in plan),
		'ingresses_known': len(ae.popps), 'largest_advertisement': max([len(a['popps']) for a in plan] or [0]),
		'clients_per_advertisement_median': len(set(all_clients)) if per_ingress <= 0 else int(np.median([len(a['clients']) for a in plan] or [0]))}


def main(argv=None):
	ap = argparse.ArgumentParser(prog='python -m onnet latency', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument('--plan', required=True)
	ap.add_argument('--out', default=None)
	ap.add_argument('--propagate-s', type=float, default=None)
	ap.add_argument('--make-plan', action='store_true', help='write PLAN from the planner and exit; announces nothing')
	ap.add_argument('--per-ingress', type=int, default=0, help='targets per ingress in the plan; 0 (default) = every responsive target for every advertisement')
	a = ap.parse_args(argv)
	if a.make_plan:
		print("[latency] plan: {}".format(json.dumps(make_plan(a.plan, a.per_ingress))))
		return 0
	plan = load_plan(a.plan)
	s = run(plan, a.out, a.propagate_s)
	print("[latency] {} advertisements, {} of {} targets answered ({:.1%})".format(s['advertisements'], s['answered'], s['asked'], s['response_rate']))
	print("[latency] min of first 3 pings minus min of all, ms: {}".format(s['min_of_first_3_minus_min_of_all_ms']))
	print("[latency] spread over a target's pings, ms: {}".format(s['spread_max_minus_min_ms']))
	for x in s.get('not_measured', []):
		print("[latency] advertisement {} NOT measured: {}".format(x['adv'], x['reason']))
	return 0


if __name__ == '__main__':
	sys.exit(main())
