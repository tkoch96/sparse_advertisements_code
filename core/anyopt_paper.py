"""AnyOpt as published (Zhang et al., "AnyOpt: Predicting and Optimizing IP Anycast Performance", SIGCOMM 2021).

The paper configures ONE anycast prefix: which sites and transit providers announce it. Steps, as implemented here:

  1. Pairwise transit experiments. For every pair of transit PROVIDERS (an AS, not a site/AS pair) announce the
     prefix through one ingress of each and record which provider every client enters through.
  2. Routing model. Each client gets a total preference order over providers from its pairwise wins. Which site of
     the chosen provider it enters is NOT measured: it is taken to be the client's lowest-RTT site of that provider
     (the paper's approximation of the provider's intra-AS routing).
  3. Offline search. The model predicts every client's ingress and latency for any transit configuration; the
     configuration with the lowest predicted mean latency is chosen (exhaustively when the space is small).
  4. One-pass peer tests. On top of the chosen transit configuration enable ONE peer at a time and measure its
     catchment and the mean latency. Peers that lower the measured mean latency are "beneficial".
  5. Greedy peer selection without further experiments: beneficial peers are taken largest one-pass catchment
     first, and a peer is kept if the mean latency ESTIMATED under the all-switch assumption (every client of its
     one-pass catchment moves to it) drops.
  6. The final configuration is announced and measured once.

Every measurement goes through calculate_ground_truth_ingress, i.e. the emulator in simulation and the measurement
wrapper (testbed, or its dry-run shim) in real mode -- the same single call every other strategy uses.

Departures that the testbed forces, to be stated wherever results are reported:
  * The paper repeats each provider pair with the announcement order reversed, because BGP breaks ties on route age.
    The measurement wrapper identifies an advertisement by its ingress set, so the reversed repetition cannot be
    expressed; `experiments['pairwise_paper']` reports the doubled count for comparison.
  * The measurement wrapper answers an advertisement without announcing it when earlier measurements already
    determine it. `experiments` therefore gives what the procedure ASKS for; what reached the testbed is the
    testbed's own count.
  * The other strategies get n_prefixes prefixes; AnyOpt uses one (column 0), the rest stay empty.

Knobs: SCULPTOR_ANYOPT_PAPER_EXHAUSTIVE_BITS (default 17): enumerate all transit configurations when there are at
most this many transit ingresses, otherwise sample SCULPTOR_ANYOPT_PAPER_SAMPLES (default 20000) and hill-climb.
"""
import os, copy, itertools, math
import numpy as np
from core.optimal_adv_wrapper import Optimal_Adv_Wrapper
from helpers.helpers import *

_EPS = 1e-9
UNROUTED_MS = 1000.0     # predicted latency of a client the configuration leaves without a route
COLS_PER_CALL = 10       # advertisements handed to one measurement call


class Anyopt_Paper_Adv_Solver(Optimal_Adv_Wrapper):
	def __init__(self, *args, **kwargs):
		super().__init__(*args, **kwargs)
		self.solution_type = 'anyopt'
		self.exhaustive_bits = int(os.environ.get('SCULPTOR_ANYOPT_PAPER_EXHAUSTIVE_BITS', '17'))
		self.n_samples = int(os.environ.get('SCULPTOR_ANYOPT_PAPER_SAMPLES', '20000'))
		self.rng = np.random.RandomState(int(os.environ.get('SCULPTOR_ANYOPT_SEED', '31415')))

	# ------------------------------------------------------------------ measurement
	def _measure_sets(self, sets):
		"""sets: list of sorted tuples of ingress indices. Returns {set: {ug: ingress popp}} (measured catchments)."""
		out = {}
		todo = [s for s in dict.fromkeys(sets) if s not in self._meas]
		for i in range(0, len(todo), COLS_PER_CALL):
			batch = todo[i:i + COLS_PER_CALL]
			sup = np.zeros((self.n_popp, len(batch)))
			for c, s in enumerate(batch):
				sup[list(s), c] = 1
			rti, _ = self.calculate_ground_truth_ingress(sup, do_cache=False)
			for c, s in enumerate(batch):
				self._meas[s] = dict(rti.get(c, {}))
				self.experiments['asked'] += 1
		for s in sets:
			out[s] = self._meas[s]
		return out

	def _lats_of(self, catch):
		"""Per-user-group latency vector of a measured catchment {ug: popp} (UNROUTED_MS where it has none)."""
		lats = np.full(self.n_ug, UNROUTED_MS)
		for ug, popp in catch.items():
			ui = self.ug_to_ind.get(ug)
			if ui is not None and popp in self.ug_perfs[ug]:
				lats[ui] = self.ug_perfs[ug][popp]
		return lats

	def _mean(self, lats):
		return float(np.sum(lats * self.ug_vols) / np.sum(self.ug_vols))

	# ------------------------------------------------------------------ routing model
	def _fit_model(self, transit_inds):
		"""Pairwise provider experiments -> per-client total order over providers."""
		providers = sorted(set(self.popps[i][1] for i in transit_inds))
		pidx = {p: k for k, p in enumerate(providers)}
		# latency matrix over transit ingresses (inf = the client has no route through it)
		L = np.full((self.n_ug, len(transit_inds)), np.inf)
		for c, i in enumerate(transit_inds):
			popp = self.popps[i]
			for ug in self.ugs:
				v = self.ug_perfs[ug].get(popp)
				if v is not None:
					L[self.ug_to_ind[ug], c] = v
		prov_of_col = np.array([pidx[self.popps[i][1]] for i in transit_inds])
		# one representative ingress per provider: the one most clients have a route through
		rep = {}
		for p in providers:
			cols = [c for c in range(len(transit_inds)) if prov_of_col[c] == pidx[p]]
			rep[p] = transit_inds[max(cols, key=lambda c: (int(np.isfinite(L[:, c]).sum()), -c))]
		pairs = list(itertools.combinations(providers, 2))
		sets = [tuple(sorted((rep[p], rep[q]))) for p, q in pairs]
		self.experiments['pairwise'] = len(pairs)
		self.experiments['pairwise_paper'] = 2 * len(pairs)
		meas = self._measure_sets(sets)
		wins = np.zeros((self.n_ug, len(providers)))
		n_obs = 0
		for (p, q), s in zip(pairs, sets):
			for ug, popp in meas[s].items():
				ui = self.ug_to_ind.get(ug)
				if ui is None:
					continue
				# informative only for a client that could have used either provider's ingress
				if self.popps[rep[p]] in self.ug_perfs[ug] and self.popps[rep[q]] in self.ug_perfs[ug]:
					wins[ui, pidx[popp[1]]] += 1
					n_obs += 1
		# total order: more pairwise wins first; ties by the client's best RTT through that provider
		best_rtt = np.full((self.n_ug, len(providers)), np.inf)
		for k in range(len(providers)):
			cols = np.where(prov_of_col == k)[0]
			best_rtt[:, k] = np.min(L[:, cols], axis=1)
		order_key = -wins * 1e6 + np.where(np.isfinite(best_rtt), best_rtt, 1e5)
		rank = np.argsort(np.argsort(order_key, axis=1), axis=1)       # rank[ug, provider], 0 = most preferred
		self.model = {'providers': providers, 'transit_inds': list(transit_inds), 'L': L, 'prov_of_col': prov_of_col,
			'rank': rank, 'rep': rep, 'n_pairwise_observations': n_obs}

	def predict(self, cols_on):
		"""Model's prediction for a transit configuration (boolean mask over the model's transit ingresses):
		(chosen column per client, -1 = no route; latency per client)."""
		m = self.model
		L = np.where(cols_on[None, :], m['L'], np.inf)
		routed = np.isfinite(L)
		# rank of each column's provider for each client; unusable columns pushed to the end
		R = np.where(routed, m['rank'][:, m['prov_of_col']], 10**6)
		best_rank = R.min(axis=1)
		in_best = routed & (R == best_rank[:, None])
		Lb = np.where(in_best, L, np.inf)
		choice = np.argmin(Lb, axis=1)
		lat = Lb[np.arange(self.n_ug), choice]
		none = ~np.isfinite(lat)
		return np.where(none, -1, choice), np.where(none, UNROUTED_MS, lat)

	def _search_transit(self):
		n = len(self.model['transit_inds'])
		def score(mask):
			return self._mean(self.predict(mask)[1])
		best_mask, best = None, np.inf
		if n <= self.exhaustive_bits:
			self.search = {'mode': 'exhaustive', 'configurations': 2**n - 1}
			for code in range(1, 2**n):
				mask = np.array([(code >> b) & 1 for b in range(n)], dtype=bool)
				s = score(mask)
				if s < best - _EPS:
					best, best_mask = s, mask
		else:
			self.search = {'mode': 'sampled+hillclimb', 'configurations': self.n_samples}
			for _ in range(self.n_samples):
				mask = self.rng.rand(n) < self.rng.rand()
				if not mask.any():
					continue
				s = score(mask)
				if s < best - _EPS:
					best, best_mask = s, mask
			improved = True
			while improved:
				improved = False
				for b in range(n):
					mask = best_mask.copy(); mask[b] = not mask[b]
					if mask.any():
						s = score(mask); self.search['configurations'] += 1
						if s < best - _EPS:
							best, best_mask, improved = s, mask, True
		return best_mask, best

	# ------------------------------------------------------------------ the procedure
	def solve(self):
		save_verb = copy.copy(self.verbose)
		self.verbose = False
		self._meas = {}
		self.experiments = {'asked': 0}
		transit_inds = sorted(self.popp_to_ind[p] for p in self.provider_popps)
		peer_inds = sorted(self.popp_to_ind[p] for p in get_difference(self.popps, self.provider_popps))
		log = self.log_paper = {'n_transit_ingresses': len(transit_inds), 'n_peer_ingresses': len(peer_inds)}

		config = ()
		if len(transit_inds) > 0:
			## 1+2. pairwise experiments, routing model
			self._fit_model(transit_inds)
			log['n_providers'] = len(self.model['providers'])
			## 3. offline search over transit configurations
			mask, pred = self._search_transit()
			config = tuple(sorted(self.model['transit_inds'][c] for c in np.where(mask)[0]))
			log['search'] = self.search
			log['transit_config_size'] = len(config)
			log['predicted_transit_latency'] = pred
			## the chosen transit configuration, measured (the baseline the peer tests are compared with)
			base_catch = self._measure_sets([config])[config]
			self.experiments['transit_config'] = 1
			base_lats = self._lats_of(base_catch)
			log['measured_transit_latency'] = self._mean(base_lats)
			# how well the model predicted it
			choice, _ = self.predict(mask)
			agree = agree_p = tot = 0.0
			for ug, popp in base_catch.items():
				ui = self.ug_to_ind.get(ug)
				if ui is None: continue
				v = self.ug_vols[ui]; tot += v
				if choice[ui] >= 0:
					pred_popp = self.popps[self.model['transit_inds'][choice[ui]]]
					agree += v * (pred_popp == popp); agree_p += v * (pred_popp[1] == popp[1])
			log['transit_prediction'] = {'catchment_accuracy': agree / max(tot, _EPS), 'provider_accuracy': agree_p / max(tot, _EPS),
				'latency_error_ms': pred - log['measured_transit_latency']}
		else:
			base_lats = np.full(self.n_ug, UNROUTED_MS)
			log['measured_transit_latency'] = self._mean(base_lats)
		cur_lats, cur = base_lats, self._mean(base_lats)

		## 4. one-pass: each peer alone on top of the transit configuration
		tests = {pi: tuple(sorted(config + (pi,))) for pi in peer_inds}
		meas = self._measure_sets(list(tests.values()))
		self.experiments['peer_one_pass'] = len(peer_inds)
		beneficial = []
		for pi in peer_inds:
			catch = meas[tests[pi]]
			m = self._mean(self._lats_of(catch))
			if m < cur - _EPS:
				mine = [ug for ug, popp in catch.items() if popp == self.popps[pi] and ug in self.ug_to_ind]
				vol = float(sum(self.ug_vols[self.ug_to_ind[ug]] for ug in mine))
				beneficial.append((vol, cur - m, pi, mine))
		log['n_beneficial_peers'] = len(beneficial)

		## 5. greedy, no experiments: largest one-pass catchment first, all-switch assumption
		kept = []
		for vol, _, pi, mine in sorted(beneficial, key=lambda x: (-x[0], -x[1], x[2])):
			est = cur_lats.copy()
			for ug in mine:
				est[self.ug_to_ind[ug]] = self.ug_perfs[ug][self.popps[pi]]
			m = self._mean(est)
			if m < cur - _EPS:
				cur_lats, cur = est, m
				kept.append(pi)
		log['n_peers_kept'] = len(kept)
		log['estimated_final_latency'] = cur

		## 6. the final configuration, measured
		final = tuple(sorted(config + tuple(kept)))
		adv = np.zeros((self.n_popp, self.n_prefixes))
		if len(final) > 0:
			adv[list(final), 0] = 1
			final_catch = self._measure_sets([final])[final]
			self.experiments['final_config'] = 1
			log['measured_final_latency'] = self._mean(self._lats_of(final_catch))
			log['final_estimate_error_ms'] = cur - log['measured_final_latency']
		self.experiments['total'] = sum(v for k, v in self.experiments.items() if k in ('pairwise', 'transit_config', 'peer_one_pass', 'final_config'))
		self.experiments['total_paper'] = self.experiments['total'] + self.experiments.get('pairwise', 0)
		log['experiments'] = dict(self.experiments)
		print("AnyOpt (paper): {} providers, {} pairwise experiments, transit configuration of {} ingresses "
			"(predicted {:.2f} ms, measured {:.2f} ms), {} peers tested, {} beneficial, {} kept, final measured {} ms; {} experiments".format(
			log.get('n_providers', 0), self.experiments.get('pairwise', 0), len(config), log.get('predicted_transit_latency', float('nan')),
			log['measured_transit_latency'], len(peer_inds), len(beneficial), len(kept),
			'{:.2f}'.format(log['measured_final_latency']) if 'measured_final_latency' in log else 'n/a', self.experiments['total']), flush=True)

		self.path_measures = int(self.experiments['total'])
		self.obj = self.measured_objective(adv, use_resilience=False)
		self.optimization_advertisement = adv
		self.optimization_advertisement_representation = {}
		for poppi, prefi in zip(*np.where(threshold_a(adv))):
			self.optimization_advertisement_representation[self.popps[poppi], prefi] = None
		self.advs = adv
		self.verbose = save_verb
