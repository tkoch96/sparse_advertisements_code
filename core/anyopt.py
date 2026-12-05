"""AnyOpt baseline: independent anycast clouds under the shared measurement budget.

This is THE AnyOpt implementation used by solve_anyopt (default since 2026-12-05, Tom). The two earlier ones are kept
for reference only in old_scripts/anyopt_legacy_v1_random_configs.py (the original, whose two inverted comparisons made it
keep the worst random configuration and never add a peer) and old_scripts/anyopt_legacy_v2_per_prefix.py (per-prefix
procedure that configures each prefix for what the others left over, with no measurement budget). Every paper-table cell
solved before 2026-12-05 used the original; see docs/onnet/PORT_NOTES.md.

Chosen by Tom 2026-12-05 ("independent random"): multiple prefixes, a measurement budget, and NOT PAINTER's
idea of configuring each prefix for what the others left over.

Setting (AnyOpt paper, SIGCOMM'21, S2.2): a service announces several anycast prefixes, each hosted by its own
subset of sites (an "anycast cloud"; Akamai DNS: 24 prefixes, each on ~30 of a few hundred sites, i.e. ~10%).
AnyOpt "assists the problem of optimally configuring an anycast cloud".

Here:
  * column 0 is plain anycast from every ingress, as for every other strategy;
  * every other prefix is its own cloud on a RANDOM subset of sites (SCULPTOR_ANYOPT_CLOUD_FRAC of the sites,
    default 0.10, at least 2 sites);
  * AnyOpt's procedure runs on each cloud ALONE: sample transit-provider subsets and keep the best, test each peer
    by itself on top ("one-pass"), then add beneficial peers largest catchment first while latency still drops.
    A cloud is scored only by its own mean latency (users it does not reach are charged the all-ingress anycast
    mean, so an almost-empty cloud is not "perfect"). It knows nothing about the other prefixes;
  * users then take their best prefix, as for every other strategy;
  * budget: at most P*(P-1) single-prefix experiments in total (P = number of prefixes), the same as the
    P measurements x (P-1) non-anycast columns SCULPTOR and PAINTER get (helpers.constants.resolve_probe_budget).
    One experiment = one distinct single-prefix configuration whose catchment is looked up. Per cloud: ~1/6 on
    provider subsets, ~2/3 of the rest on one-pass peer tests (a random sample of that cloud's peers), the
    remainder on the greedy re-checks.

Not from the paper (disclose): oracle routing (true catchments instead of pairwise-preference prediction, which
favours AnyOpt); the random site subsets; the budget split.

Driver-side only (no Ray workers).
"""
import os, copy
import numpy as np
from core.optimal_adv_wrapper import Optimal_Adv_Wrapper
from helpers.helpers import *
from helpers.constants import NO_ROUTE_PENALTY_MS

_EPS = 1e-9


class Anyopt_Adv_Solver(Optimal_Adv_Wrapper):
	def __init__(self, *args, **kwargs):
		super().__init__(*args, **kwargs)
		self.solution_type = 'anyopt'
		self.cloud_frac = float(os.environ.get('SCULPTOR_ANYOPT_CLOUD_FRAC', '0.10'))
		self.rng_seed = int(os.environ.get('SCULPTOR_ANYOPT_SEED', '31415'))

	def _col(self, active):
		key = tuple(sorted(int(i) for i in active))
		hit = self._cache.get(key)
		if hit is None:
			a = np.zeros((self.n_popp, self.n_prefixes)); a[list(key), 0] = 1
			rti, _ = self.calculate_ground_truth_ingress(a, do_cache=False)
			lats = np.full(self.n_ug, np.inf); ing = np.full(self.n_ug, -1, dtype=np.int64)
			for ug, ingress in rti.get(0, {}).items():
				ui = self.ug_to_ind.get(ug)
				if ui is not None:
					lats[ui] = self.ug_perfs[ug][ingress]; ing[ui] = self.popp_to_ind[ingress]
			hit = self._cache[key] = (lats, ing)
			self.n_experiments += 1
		return hit

	def _alone(self, c):
		lats, _ = self._col(c); ok = np.isfinite(lats)
		if not ok.any():
			return -1e9
		served = float(np.sum(self.ug_vols[ok]))
		return float(-(np.sum(lats[ok] * self.ug_vols[ok]) + (self._tot - served) * self._anycast_mean) / self._tot)

	def solve(self):
		save_verb = copy.copy(self.verbose)
		self.verbose = False
		rng = np.random.RandomState(self.rng_seed)
		P = self.n_prefixes
		self._cache = {}; self.n_experiments = 0
		self._tot = float(np.sum(self.ug_vols))
		prov_all = [self.popp_to_ind[p] for p in self.provider_popps]
		peer_all = [self.popp_to_ind[p] for p in get_difference(self.popps, self.provider_popps)]
		allc = list(range(self.n_popp))
		l0, _ = self._col(allc); self.n_experiments = 0  # the anycast column is every strategy's, not charged
		self._anycast_mean = float(np.sum(np.where(np.isfinite(l0), l0, float(NO_ROUTE_PENALTY_MS)) * self.ug_vols) / self._tot)

		budget = P * (P - 1)
		per = budget // max(1, P - 1)
		pops = sorted(set(p[0] for p in self.popps))
		n_sites = min(len(pops), max(2, int(round(self.cloud_frac * len(pops)))))
		cols = [allc]
		log = []
		for prefi in range(1, P):
			sites = set(rng.choice(pops, size=n_sites, replace=False))
			prov = [i for i in prov_all if self.popps[i][0] in sites]
			peers = [i for i in peer_all if self.popps[i][0] in sites]
			left = per
			cur_c, cur_s = [], -np.inf
			if prov:
				for _ in range(min(max(1, per // 6), left)):
					c = list(rng.choice(prov, size=rng.randint(len(prov)) + 1, replace=False))
					b = self.n_experiments; s = self._alone(c); left -= (self.n_experiments - b)
					if s > cur_s:
						cur_c, cur_s = c, s
			order = list(peers); rng.shuffle(order)
			n_one = min(len(order), (2 * max(0, left)) // 3)
			ben = []
			for pi in order[:n_one]:
				b = self.n_experiments; s = self._alone(cur_c + [pi]); left -= (self.n_experiments - b)
				if s > cur_s + _EPS:
					_, ing = self._col(cur_c + [pi])
					ben.append((float(np.sum(self.ug_vols[ing == pi])), s - cur_s, pi))
			kept = 0
			for catch, _, pi in sorted(ben, key=lambda x: (-x[0], -x[1], x[2])):
				if left <= 0:
					break
				b = self.n_experiments; s = self._alone(cur_c + [pi]); left -= (self.n_experiments - b)
				if s > cur_s + _EPS:
					cur_c, cur_s = cur_c + [pi], s; kept += 1
			cols.append(cur_c)
			log.append({'prefix': prefi, 'sites': sorted(sites), 'n_providers': len(prov), 'n_peers': len(peers),
				'n_on': len(cur_c), 'n_peers_kept': kept})

		adv = np.zeros((self.n_popp, P))
		for pi, c in enumerate(cols):
			adv[list(c), pi] = 1
		self.log_clouds = log
		self.log_v4 = log  # old name, kept for scripts written on 2026-12-05
		self.path_measures = int(np.ceil(self.n_experiments / max(1, P - 1)))
		print("AnyOpt (independent clouds): {} prefixes, {} sites per cloud of {}, {} experiments (budget {}), "
			"{} entries on".format(P, n_sites, len(pops), self.n_experiments, budget, int(adv.sum())), flush=True)
		try:
			self.obj = self.measured_objective(adv, use_resilience=False)
		except Exception:
			self.obj = None
		self.optimization_advertisement = adv
		self.optimization_advertisement_representation = {}
		for poppi, prefi in zip(*np.where(threshold_a(adv))):
			self.optimization_advertisement_representation[self.popps[poppi], prefi] = None
		self.advs = adv
		self.verbose = save_verb


# name used by scripts written while this was "v4"
Anyopt_v4_Adv_Solver = Anyopt_Adv_Solver
