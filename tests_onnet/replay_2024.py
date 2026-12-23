"""replay_2024.py --prototype actual_third_prototype --src <copy of a 2024 run sub-directory> --out <dir>

Feeds the Atlas hop lists and pinger results the 2024 run stored (tmp_ripe_results-*.pkl) through
TODAY's parser (core.realworld_measure_wrapper ... parse_from_results_fn, peering_measurements' AS
utilities) and compares, client by client, the ingress it derives with the one the 2024 run wrote
to its measure-output csv. Runs inside the dry run's namespace; the source directory must be a COPY
(the parser's AS-number cache and this script write next to their inputs).
"""
import os, sys, json, glob, argparse, collections, shutil, time
ap = argparse.ArgumentParser()
ap.add_argument('--prototype', default='actual_third_prototype')
ap.add_argument('--src', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--ip-to-asn', default=os.path.expanduser('~/peering_measurements/cache/ip_to_asn.csv'), help='the 2024 IP-to-AS cache (read only)')
ap.add_argument('--probes', default='', help='the 2024 probe snapshot (default: cache/active_probes_20240426.json)')
ap.add_argument('--max-files', type=int, default=0)
args = ap.parse_args()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
if os.environ.get('PYTHONHASHSEED') is None:
	os.execve(sys.executable, [sys.executable, '-W', 'ignore'] + sys.argv, dict(os.environ, PYTHONHASHSEED='0'))
from onnet.dryrun import sandbox as sb_mod
iso = sb_mod.assert_isolated()
os.environ['SCULPTOR_DEPLOYMENT_SEED'] = '31415'
os.environ['SCULPTOR_ONNET_CLIENT_REACHABILITY'] = 'recorded'
# the 2024 run had already seen every probe answer in earlier run directories; replaying one directory on
# its own must not delete the probes whose first advertisement here has no Atlas result
os.environ.setdefault('SCULPTOR_ONNET_PROBE_MISS_LIMIT', '1000000000')
os.environ.setdefault('SCULPTOR_LP_BACKEND', 'flow')
for k in ('SCULPTOR_MEASUREMENT_BACKEND', 'SCULPTOR_FAKE_TESTBED', 'SCULPTOR_SEAM_EMULATOR'):
	os.environ.pop(k, None)
import numpy as np
from onnet import fake_testbed as ft
from core.deployment_setup import load_actual_deployment
from onnet import prototype as proto

out = os.path.abspath(args.out)
if os.path.isdir(out):
	shutil.rmtree(out)
os.makedirs(out)
np.random.seed(31415)
real = load_actual_deployment(args.prototype)
em = proto.emulated_from_2024(real, args.prototype, verbose=False)
world_dir = os.path.join(out, 'world')
ft.make_fake_real_deployment(em, world_dir, config={}, dpsize='dryrun-' + args.prototype)
sb = os.path.join(out, 'sandbox')
sb_mod.build(sb, world_dir, overrides={})
os.environ['SCULPTOR_ONNET_BACKEND'] = 'dryrun'
os.environ['SCULPTOR_DRYRUN_DIR'] = sb
# the parser needs the AS of every REAL hop of 2024: the 2024 cache, added to the sandbox's own copy
dst = os.path.join(sb, 'pm_state', 'cache', 'ip_to_asn.csv')
n_as = 0
with open(dst, 'a') as f:
	for i, line in enumerate(open(args.ip_to_asn)):
		if i and line.strip():
			f.write(line if line.endswith("\n") else line + "\n"); n_as += 1
from onnet import real_testbed as backend
backend.prepare()
os.environ['SCULPTOR_ONNET_PROBE_SNAPSHOT'] = os.path.abspath(args.probes or os.path.join(ROOT, 'cache', 'active_probes_20240426.json'))
from core.realworld_measure_wrapper import RealWorld_Measure_Wrapper
rw_dir = os.path.join(out, 'rw'); os.makedirs(rw_dir)
rw = RealWorld_Measure_Wrapper(rw_dir, real)
rw.check_load_ae()
if os.environ.get('REPLAY_DEBUG'):
	import pickle
	x = pickle.load(open(sorted(glob.glob(os.path.join(args.src, '*ripe_results*.pkl')))[0], 'rb'))
	ae = rw.ae
	for popps, cs, rr, pr in list(zip(x[0], x[1], x[3], x[4]))[:4]:
		c = collections.Counter()
		for cl in cs:
			if cl not in ae.ip_to_ug: c['not_a_client_of_the_deployment'] += 1; continue
			try: pid = ae.client_to_ripe_probe(cl)
			except KeyError: c['no_probe_for_client'] += 1; continue
			c['has_trace' if pid in rr[0] else 'no_trace'] += 1
			c['has_ping' if cl in pr else 'no_ping'] += 1
		print('DEBUG', len(popps), len(cs), dict(c), 'probe key type', type(next(iter(rr[0]), None)).__name__, flush=True)


def read_measure_output(fn):
	"""{advertisement: {client: (site, peer)}}"""
	ret, cur = {}, None
	for line in open(fn):
		f = line.rstrip("\n").split(",")
		if '/' in f[0] and len(f) == 2:
			cur = ret.setdefault(tuple(sorted(tuple(x.split('-', 1)) for x in f[1].split('--') if x)), {})
		elif cur is not None and len(f) >= 5:
			cur[f[2]] = (f[3], f[4])
	return ret


recorded = {}
for fn in glob.glob(os.path.join(args.src, '*measure*output*.csv')):
	for adv, rows in read_measure_output(fn).items():
		recorded.setdefault(adv, {}).update(rows)
pkls = sorted(glob.glob(os.path.join(args.src, '*ripe_results*.pkl')))
if args.max_files:
	pkls = pkls[:args.max_files]
st = collections.Counter(); diffs = collections.Counter(); errors = []
t0 = time.time()
import contextlib
for k, pk in enumerate(pkls):
	tmp = os.path.join(out, 'replayed-{}.csv'.format(k))
	try:
		with open(os.path.join(out, 'parser_stdout.log'), 'a') as lf, contextlib.redirect_stdout(lf):
			rw.ae.load_all_info(pk, tmp)
	except Exception as e:
		st['files_the_parser_failed_on'] += 1
		errors.append('{}: {}: {}'.format(os.path.basename(pk), type(e).__name__, str(e)[:200]))
		continue
	st['files'] += 1
	for adv, rows in read_measure_output(tmp).items():
		rec = recorded.get(adv)
		if rec is None:
			st['advertisements_without_a_2024_record'] += 1
			continue
		st['advertisements'] += 1
		for c in set(rows) | set(rec):
			a, b = rows.get(c), rec.get(c)
			if a is None:
				st['clients_only_in_2024_record'] += 1
			elif b is None:
				st['clients_only_in_replay'] += 1
			elif a == b:
				st['same_ingress'] += 1
			elif a[0] == b[0]:
				st['same_site_other_peer'] += 1; diffs[(b, a)] += 1
			else:
				st['other_site'] += 1; diffs[(b, a)] += 1
both = st['same_ingress'] + st['same_site_other_peer'] + st['other_site']
res = {'prototype': args.prototype, 'src': args.src, 'pickles': len(pkls), 'ip_to_asn_rows_added': n_as, 'isolation': iso,
	'counts': dict(st), 'clients_in_both': both, 'fraction_same_ingress': round(st['same_ingress'] / float(max(1, both)), 5),
	'most_common_differences_2024_then_today': [[list(k[0]), list(k[1]), v] for k, v in diffs.most_common(8)],
	'parser_errors': errors[:5], 'wall_s': round(time.time() - t0, 1)}
json.dump(res, open(os.path.join(out, 'replay_result.json'), 'w'), indent=1)
print('REPLAY_2024', json.dumps(res))
