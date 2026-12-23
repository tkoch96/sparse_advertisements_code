"""Replay the testbed calls of a finished fake-real run under a different testbed-time model.

The solver's sequence of measurement requests does not depend on how long the testbed takes, so
the recorded sequence (ledger.jsonl: advertisements, clients, compute time before each call) can
be re-timed without re-solving: other damping intervals, prefixes per round, Atlas cap, client
sampling, injected faults with the robust runner, a cut-off iteration. No Ray, seconds per replay.

  python tests_onnet/campaign_replay.py runs/<name>_tb [--durations JSON] [--config JSON] [--robust]
         [--max-iter N] [--client-frac F] [--label L]
Approximations: with faults, an advertisement the robust runner gives up on is added to the next
call (in a live run the solver would ask again when it next needs it); client sampling keeps a
deterministic fraction of the clients of every request and assumes the rest would be deduced.
"""
import os, sys, json, shutil, argparse, tempfile, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('SCULPTOR_FAKE_TESTBED', '1')
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)


def replay(src_tb, durations=None, config=None, robust=False, max_iter=None, client_frac=1.0, keep_dir=None):
	from onnet import fake_testbed as ft
	ledger = ft.load_ledger(src_tb)
	final = json.load(open(os.path.join(src_tb, 'clock.json')))
	tb = keep_dir or tempfile.mkdtemp(prefix='onnet_replay_')
	os.makedirs(tb, exist_ok=True)
	shutil.copy(os.path.join(src_tb, 'world.pkl'), tb)
	cfg = json.load(open(os.path.join(src_tb, 'config.json')))
	cfg.update(config or {})
	cfg['durations'] = dict(cfg.get('durations') or {}, **(durations or {}))
	cfg.setdefault('virtual_time_limit_days', 400.0)
	json.dump(cfg, open(os.path.join(tb, 'config.json'), 'w'))
	old_dir, old_rob = os.environ.get('SCULPTOR_FAKE_TESTBED_DIR'), os.environ.get('SCULPTOR_ONNET_ROBUST_ROUNDS')
	os.environ['SCULPTOR_FAKE_TESTBED_DIR'] = tb
	os.environ['SCULPTOR_ONNET_ROBUST_ROUNDS'] = '1' if robust else '0'
	try:
		ft.reset_world()
		w = ft.get_world()
		ae = ft.Fake_Advertisement_Experiments()
		ae.ilgar_prober = ft.Fake_Ilgar_Prober()
		popp_lat_fn = os.path.join(tb, 'replay_out.csv')
		prev_compute, carry, n_calls, n_iter_last = 0.0, [], 0, None
		def keep(client):
			if client_frac >= 1.0:
				return True
			return int(hashlib.md5(client.encode()).hexdigest()[:6], 16) / float(0xffffff) < client_frac
		def call(advs, clients):
			probes = [[w.probe_of_24[ft.ip32_to_24(c)] for c in cs] for cs in clients]
			w.clock.sleep(w.dur['wrapper_pause_s'], 'wrapper_pause')
			ae.conduct_measurements_to_prefix_popps_ripe(advs, clients, probes, popp_lat_fn, propagate_time=w.dur['propagate_s'])
			st = ae.last_round_status
			return [] if st is None else [(advs[i], clients[i]) for i, s in enumerate(st) if not s['ok']]
		for rec in ledger:
			it = (rec.get('context') or {}).get('iter')
			if max_iter is not None and it is not None and it > max_iter:
				break
			w.clock.sleep(max(0.0, rec['seconds'].get('compute', 0.0) - prev_compute), 'compute')
			prev_compute = rec['seconds'].get('compute', 0.0)
			advs = [[tuple(p) for p in a] for a in rec['advs']] + [a for a, _ in carry]
			clients = [[c for c in cs if keep(c)] for cs in rec['clients']] + [c for _, c in carry]
			carry = call(advs, clients)
			n_calls += 1; n_iter_last = it
		tries = 0
		while carry and tries < 5:
			carry = call([a for a, _ in carry], [c for _, c in carry]); tries += 1; n_calls += 1
		if max_iter is None:
			w.clock.sleep(max(0.0, final['seconds'].get('compute', 0.0) - prev_compute), 'compute')
		w.clock._compute_mark = __import__('time').perf_counter()
		out = w.clock.summary()
		out.update(calls_replayed=n_calls, never_measured=len(carry), last_iter=n_iter_last,
			total_hours=out['testbed_hours'], robust=robust)
		return out
	finally:
		ft.reset_world()
		for k, v in (('SCULPTOR_FAKE_TESTBED_DIR', old_dir), ('SCULPTOR_ONNET_ROBUST_ROUNDS', old_rob)):
			if v is None: os.environ.pop(k, None)
			else: os.environ[k] = v
		if keep_dir is None:
			shutil.rmtree(tb, ignore_errors=True)


if __name__ == '__main__':
	ap = argparse.ArgumentParser()
	ap.add_argument('tb')
	ap.add_argument('--durations', default='{}')
	ap.add_argument('--config', default='{}')
	ap.add_argument('--robust', action='store_true')
	ap.add_argument('--max-iter', type=int, default=None)
	ap.add_argument('--client-frac', type=float, default=1.0)
	a = ap.parse_args()
	print(json.dumps(replay(a.tb, json.loads(a.durations), json.loads(a.config), a.robust, a.max_iter, a.client_frac), indent=1))
