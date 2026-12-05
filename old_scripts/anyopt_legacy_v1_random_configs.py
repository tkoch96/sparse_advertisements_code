# LEGACY (moved out of core/ on 2026-12-05): superseded by core/anyopt.py; kept for reference and for reproducing old numbers.
# Not imported by the solver. Run from the repo root so `core` and `helpers` resolve.
"""AnyOpt baseline strategy.

Implements `Anyopt_Adv_Solver`, the AnyOpt baseline SCULPTOR is compared
against. AnyOpt does monte-carlo random search over advertisement
matrices; for each sampled advertisement, it estimates the expected
latency benefit and keeps the best one seen.

Invoked from `Sparse_Advertisement_Wrapper.solve_anyopt` in
sparse_advertisements_v3.py. Runs in a forked subprocess concurrently
with sparse training (see `_PARALLEL_STRATEGY_NAMES`).
"""
import numpy as np,time, tqdm, copy, os
from core.optimal_adv_wrapper import Optimal_Adv_Wrapper
from helpers.helpers import *

class Anyopt_Adv_Solver(Optimal_Adv_Wrapper):
	### Solves for optimal advertisement using ideas from here
	## https://dl.acm.org/doi/pdf/10.1145/3452296.3472935
	def __init__(self, *args, **kwargs):
		super().__init__(*args,**kwargs)
		self.solution_type = 'anyopt'

		self.n_montecarlo = 100#1000

	def solve(self):
		## First, anyopt learns all the pairwise preferences from every client to every transit
		## provider. anyopt then solve for the optimal subset of those popps to enable using monte-carlo?
		## i.e., simulate 1000 scenarios and pick the best one
		## Then add remaining non-transit popps one by one (randomly). If popp reduces latency,
		## keep it. ('one-pass' approach). We randomly choose the prefix against which to
		## measure the peer

		# assume apriori that we predict provider catchments with 100% confidence,
		# since anyopt has a methodology that works pretty well
		
		save_verb = copy.copy(self.verbose)
		self.verbose = False

		choice_arr = list(range(self.n_provider_popps))
		_ANYOPT_FIX = os.environ.get('SCULPTOR_ANYOPT_FIX', '0') == '1'

		best_adv = None
		
		all_advs = []
		for test_i in tqdm.tqdm(range(self.n_montecarlo),desc="Measuring anyopt providers."):
			random_adv = np.zeros((self.n_popp, self.n_prefixes-1))
			for prefi in range(self.n_prefixes-1):
				randomly_active = np.random.choice(choice_arr, 
					size=np.random.randint(self.n_provider_popps)+1,replace=False)
				randomly_active = [self.provider_popps[ra] for ra in randomly_active]
				randomly_active = np.array([self.popp_to_ind[ra] for ra in randomly_active])
				random_adv[randomly_active, prefi] = 1
			random_adv = np.concatenate([np.ones((self.n_popp,1)), random_adv],axis=1)
			all_advs.append(random_adv)

		dep = self.output_deployment()
		dep['link_capacities'] = {popp:10000 for popp in dep['popps']}
		# [onnet r4] optional batching hook, see core/anyopt_v2.py; absent by default
		_pf = getattr(self, '_prefetch_hook', None)
		if _pf is not None:
			_pf(all_advs)
		all_rets = self.get_ground_truth_latency_benefit_mp(all_advs, dep)
		for random_adv,this_adv_obj in zip(all_advs, all_rets):
			if best_adv is None:
				best_adv = random_adv
				best_obj = this_adv_obj
			# these scores are BENEFITS (-latency, higher is better), so '<'
			# keeps the worst candidate. SCULPTOR_ANYOPT_FIX=1 keeps the best;
			# default off preserves the behaviour of every run to date.
			if (this_adv_obj > best_obj) if _ANYOPT_FIX else (this_adv_obj < best_obj):
				best_adv = random_adv
				best_obj = this_adv_obj

		self.stop = False
		self.rolling_delta = 10
		self.iter = 0
		non_transit_popps = list(get_difference(self.popps, self.provider_popps))
		np.random.shuffle(non_transit_popps)
		popp_i = 0
		keep_popp = []
		## pairwise comparisons among transit, and then measuring each peer separately
		self.path_measures = (int(np.log2(self.n_provider_popps))  + \
			len(non_transit_popps)) // self.n_prefixes
		popps_to_prefs = {}
		if _ANYOPT_FIX:
			# best_obj above is a benefit (negative) while obj_after below is
			# an objective (positive, lower better), so the unfixed test never
			# passes. Compare against the same quantity instead.
			best_obj = self.measured_objective(best_adv, use_resilience=False,
				mode='best')
		_predrawn = None
		if _pf is not None:
			# the per-peer tests are independent of each other: draw their prefixes up front (same
			# RNG order as the loop below would use) so all of them can be learned in batches
			_predrawn = [1+np.random.randint(self.n_prefixes-1) for _ in non_transit_popps]
			_cands = []
			for _popp, _pref in zip(non_transit_popps, _predrawn):
				_c = best_adv.copy(); _c[self.popp_to_ind[_popp], _pref] = 1
				_cands.append(_c)
			_pf(_cands)
		for popp_i, popp in tqdm.tqdm(enumerate(non_transit_popps),
			desc="Anyopt assessing peers"):
			popp = non_transit_popps[popp_i]
			popp_pref = _predrawn[popp_i] if _predrawn is not None else 1+np.random.randint(self.n_prefixes-1)
			popps_to_prefs[popp] = popp_pref
			# In practice we could parallelize this across prefixes
			# but for now it's easier to implement this way (code reuse)
			best_adv[self.popp_to_ind[popp],popp_pref] = 1
			obj_after = self.measured_objective(best_adv, use_resilience=False,
				mode='best')
			if obj_after < best_obj:
				keep_popp.append(popp)
			best_adv[self.popp_to_ind[popp],popp_pref] = 0

		## "one - pass" method
		for popp in keep_popp:
			best_adv[self.popp_to_ind[popp],popps_to_prefs[popp]] = 1
		self.obj = self.measured_objective(best_adv,
			use_resilience=False) # technically this is a measurement, uncounted

		self.optimization_advertisement = best_adv
		self.optimization_advertisement_representation = {}
		for poppi,prefi in zip(*np.where(threshold_a(self.optimization_advertisement))):
			self.optimization_advertisement_representation[self.popps[poppi], prefi] = None

		self.advs = best_adv


		self.verbose = save_verb

