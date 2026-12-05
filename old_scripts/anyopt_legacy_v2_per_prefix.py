# LEGACY (moved out of core/ on 2026-12-05): superseded by core/anyopt.py; kept for reference and for reproducing old numbers.
# Not imported by the solver. Run from the repo root so `core` and `helpers` resolve.
"""AnyOpt baseline, v2: closer to the SIGCOMM'21 paper than core/anyopt.py.

Paper (Zhang et al., "AnyOpt: Predicting and Optimizing IP Anycast
Performance"), per prefix:
  S3.4/S5  transit-only configuration: enumerate site/provider subsets
           OFFLINE (exhaustively when small, otherwise as many as a budget
           allows) and keep the lowest mean-RTT one.
  S4.4     "one-pass": from that configuration enable ONE peer at a time,
           record its catchment and the change in mean latency, disable it.
           Peers that reduce latency are "beneficial".
  S4.4     greedy: rank beneficial peers by one-pass catchment size, add
           them largest first, keep each only if mean latency still drops.

What v2 changes relative to core/anyopt.py:
  1. provider subsets are enumerated when they fit the budget (else sampled),
     one prefix at a time, instead of 100 random whole advertisements; comparisons use one quantity (uncapacitated latency
     benefit, higher is better) throughout, so the v1 sign bug cannot recur.
  2. the greedy peer-combination step exists (v1 enabled every individually
     beneficial peer at once).
  3. measurement count follows the paper: one experiment per provider pair
     plus one per peer per prefix.

What is NOT from the paper (our extension, must be disclosed):
  * multiple prefixes. The paper optimises one anycast prefix. Here column 0
    stays plain anycast (as for every other strategy) and the paper's
    procedure is run once per remaining prefix, each time maximising the
    benefit left over given the prefixes already chosen.
  * oracle routing. Catchments come from ground truth rather than from
    pairwise-preference prediction (favours AnyOpt).
  * the greedy step re-evaluates the true latency of each cumulative peer
    set instead of the paper's conservative "whole one-pass catchment
    switches" estimate (also favours AnyOpt; consistent with the oracle).

Knobs: SCULPTOR_ANYOPT_MAX_CONFIGS (default 100) provider subsets scored in
TOTAL, split evenly across prefixes (v1 also scored 100). SCULPTOR_ANYOPT_CAPACITY (default 0): 0 = the paper's core
uncapacitated mean-RTT model (S3.4), the default per Tom 2026-11-13 (the
Appendix B load constraints are not peer reviewed); 1 = score with the
deployment's real link capacities.
Selected by SCULPTOR_ANYOPT_VERSION=2 in solve_anyopt.
"""
import itertools, math, os, copy
import numpy as np
from core.optimal_adv_wrapper import Optimal_Adv_Wrapper
from helpers.helpers import *

_EPS = 1e-9


class Anyopt_v2_Adv_Solver(Optimal_Adv_Wrapper):
	def __init__(self, *args, **kwargs):
		super().__init__(*args, **kwargs)
		self.solution_type = 'anyopt'
		self.max_configs = int(os.environ.get('SCULPTOR_ANYOPT_MAX_CONFIGS', '100'))
		self.capacity_aware = os.environ.get('SCULPTOR_ANYOPT_CAPACITY', '0') == '1'

	def _provider_subsets(self, provider_inds):
		"""All non-empty provider subsets if they fit this prefix's share of
		the budget, else that many distinct random ones (uniform over subset
		size, like v1). max_configs is the TOTAL across prefixes (Tom
		2026-11-13: ~100 comparisons, as v1 used; more is wasted compute on
		large deployments), split evenly."""
		n = len(provider_inds)
		if n == 0:
			return [], True
		budget = max(1, self.max_configs // max(1, self.n_prefixes - 1))
		if n < 60 and 2**n - 1 <= budget:
			subsets = [list(c) for r in range(1, n + 1)
				for c in itertools.combinations(provider_inds, r)]
			return subsets, True
		seen = {}
		tries = 0
		while len(seen) < budget and tries < 20 * budget:
			tries += 1
			size = np.random.randint(n) + 1
			sub = tuple(sorted(np.random.choice(provider_inds, size=size, replace=False)))
			seen[sub] = None
		return [list(s) for s in seen], False

	def solve(self):
		save_verb = copy.copy(self.verbose)
		self.verbose = False

		# Score = latency benefit (-mean latency); higher is better. The
		# paper's core model is uncapacitated (SPLPO, S3.4) and Appendix B
		# adds per-site load constraints; self.capacity_aware picks which.
		#
		# The uncapacitated score is computed in closed form (every user takes
		# its lowest-latency prefix; no LP), NOT by handing an inflated-capacity
		# deployment to get_ground_truth_latency_benefit_mp: that method's
		# serial fallback (no Ray workers, which is how the table pipeline runs
		# anyopt) ignores the deployment argument and silently uses the real
		# capacities. Closed form is also far cheaper on large deployments.
		dep = self.output_deployment()
		col_lat_cache = {}
		def col_lats(a, prefi):
			key = tuple(np.where(a[:, prefi])[0])
			try:
				return col_lat_cache[key]
			except KeyError:
				pass
			rti, _ = self.calculate_ground_truth_ingress(a)
			lats = np.full(self.n_ug, np.inf)
			for ug, ingress in rti.get(prefi, {}).items():
				ui = self.ug_to_ind.get(ug)
				if ui is not None:
					lats[ui] = self.ug_perfs[ug][ingress]
			col_lat_cache[key] = lats
			return lats
		def uncap_score(a):
			best = np.min(np.stack([col_lats(a, pi) for pi in range(a.shape[1])
				if a[:, pi].any()]), axis=0)
			ok = np.isfinite(best)
			return float(-np.sum(best[ok] * self.ug_vols[ok]) / np.sum(self.ug_vols[ok]))
		def score(advs):
			# [onnet r4] optional hook: learn the catchments of a whole list of candidates in one
			# batch (ten per testbed round) before scoring them one by one. Absent by default.
			_pf = getattr(self, '_prefetch_hook', None)
			if _pf is not None:
				_pf([threshold_a(a) for a in advs])
			if not self.capacity_aware:
				return [uncap_score(threshold_a(a)) for a in advs]
			return [float(r) for r in self.get_ground_truth_latency_benefit_mp(advs, dep)]

		provider_inds = [self.popp_to_ind[p] for p in self.provider_popps]
		peer_popps = list(get_difference(self.popps, self.provider_popps))
		peer_inds = [self.popp_to_ind[p] for p in peer_popps]

		adv = np.zeros((self.n_popp, self.n_prefixes))
		adv[:, 0] = 1  # anycast prefix, as for every other strategy
		cur = score([adv])[0]

		self.log_v2 = []
		for prefi in range(1, self.n_prefixes):
			info = {'prefix': prefi, 'score_before': cur}

			## ---- transit-only configuration: offline enumeration ----
			subsets, exhaustive = self._provider_subsets(provider_inds)
			info['n_configs'] = len(subsets); info['exhaustive'] = exhaustive
			if len(subsets) > 0:
				cands = []
				for sub in subsets:
					c = adv.copy(); c[sub, prefi] = 1
					cands.append(c)
				rets = score(cands)
				besti = int(np.argmax(rets))
				adv = cands[besti]
				cur = rets[besti]
			info['n_providers_on'] = int(adv[provider_inds, prefi].sum()) if provider_inds else 0
			info['score_transit'] = cur

			## ---- one-pass: each peer alone on top of the transit config ----
			beneficial = []
			if len(peer_inds) > 0:
				cands = []
				for pi in peer_inds:
					c = adv.copy(); c[pi, prefi] = 1
					cands.append(c)
				rets = score(cands)
				for pi, popp, c, r in zip(peer_inds, peer_popps, cands, rets):
					if r > cur + _EPS:
						# catchment of this peer on this prefix in its one-pass test
						rti, _ = self.calculate_ground_truth_ingress(c, do_cache=False)
						catch = sum(self.whole_deployment_ug_to_vol.get(ug, 0)
							for ug, ingress in rti.get(prefi, {}).items() if ingress == popp)
						beneficial.append((catch, r - cur, pi))
			info['n_beneficial'] = len(beneficial)

			## ---- greedy: largest catchment first, keep if latency still drops ----
			n_kept = 0
			for catch, _, pi in sorted(beneficial, key=lambda x: (-x[0], -x[1], x[2])):
				c = adv.copy(); c[pi, prefi] = 1
				r = score([c])[0]
				if r > cur + _EPS:
					adv = c; cur = r; n_kept += 1
			info['n_peers_kept'] = n_kept
			info['score_after'] = cur
			self.log_v2.append(info)
			print("AnyOpt v2 prefix {}: {} provider configs ({}), {} providers on, "
				"{} beneficial peers, {} kept, latency {:.3f} -> {:.3f}".format(
				prefi, info['n_configs'], 'exhaustive' if exhaustive else 'sampled',
				info['n_providers_on'], info['n_beneficial'], n_kept,
				-info['score_before'], -cur), flush=True)

		# Paper's BGP experiment count: one per provider pair (preferences are
		# learned once and reused for every prefix) + one per peer per prefix.
		# Divided by n_prefixes like v1, since experiments on different
		# prefixes can run at the same time.
		n_exp = math.comb(len(provider_inds), 2) + len(peer_inds) * (self.n_prefixes - 1)
		self.path_measures = int(math.ceil(n_exp / self.n_prefixes))

		self.obj = self.measured_objective(adv, use_resilience=False)
		self.optimization_advertisement = adv
		self.optimization_advertisement_representation = {}
		for poppi, prefi in zip(*np.where(threshold_a(adv))):
			self.optimization_advertisement_representation[self.popps[poppi], prefi] = None
		self.advs = adv
		self.verbose = save_verb
