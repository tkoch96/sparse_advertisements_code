"""Shared by the dry-run drivers in tests_onnet/."""
import os, glob, pickle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def pin_sites(n_sites, seed, n_ugs=0):
	"""The site draw of 'actual-N' depends on the machine (NumPy stream x candidate order): pin the
	sites to those of the cached deployment for this seed, so every backend and every machine runs
	the same deployment. Sets SCULPTOR_POPS; returns the cache file used (or None)."""
	if os.environ.get('SCULPTOR_POPS'):
		return None
	for fn in sorted(glob.glob(os.path.join(ROOT, 'cache', 'deployments', 'actual_deployment_cache_*_seed{}.pkl'.format(seed)))):
		codes = os.path.basename(fn)[len('actual_deployment_cache_'):].split('_seed')[0].split('-')
		if len(codes) != n_sites or 'apnic' in fn or 'ripe' in fn:
			continue
		dep = pickle.load(open(fn, 'rb'))
		pops = sorted(set(p[0] for p in dep['popps']))
		if len(pops) != n_sites and len(dep.get('pop_to_loc', {})) == n_sites:
			pops = sorted(dep['pop_to_loc'])       # sites without a peering in the data still name the deployment
		if n_ugs and len(dep['ugs']) != n_ugs:
			continue                               # several cached deployments of this size: the caller names one by its user groups
		if len(pops) == n_sites:
			os.environ['SCULPTOR_POPS'] = ",".join(pops)
			return fn
	return None


if __name__ == "__main__":
	import sys
	pin_sites(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3] else 0)
	print(os.environ.get("SCULPTOR_POPS", ""))
