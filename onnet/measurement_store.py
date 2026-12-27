"""Plain measurement store for the on-Internet path (prototype, SCULPTOR_MEAS_STORE=1).

Replaces "re-parse every tmp_ripe_results-*.pkl through the PEERING object on every start"
with one sqlite file per run directory:

  obs     one row per (advertisement hash, UG): winning popp, inference method, confidence,
          measured RTT, timestamp, source file, and how many clients voted
  advs    advertisement hash -> the advertised popps (so a hash is never parsed back from text)
  events  ordered deployment mutations the parser issued (add_ug_perf / del_client / ...)
  kv      small parser state that the legacy replay rebuilt implicitly
          (which probes / clients have ever answered, which probes had a bad traceroute)
  sources files already ingested (makes ingest idempotent)

Reading needs only sqlite3 + the deployment's ug_perfs: no testbed object, no IP->ASN table.
Only stdlib imports here on purpose.
"""
import os, sqlite3, json, hashlib, time

FLAG = 'SCULPTOR_MEAS_STORE'
STORE_BASENAME = 'measurement_store.sqlite'


def enabled():
	return os.environ.get(FLAG, '0') == '1'


def adv_key(popps):
	"""Stable short key of an advertisement (set of popps)."""
	txt = ",".join("-".join((str(p[0]), str(p[1]))) for p in sorted((str(p[0]), str(p[1])) for p in popps))
	return hashlib.sha1(txt.encode()).hexdigest()[:20]


def _ug_key(ug):
	return json.dumps([ug[0], int(ug[1])] if not isinstance(ug[1], str) else [ug[0], ug[1]])


def _ug_from_key(s):
	a = json.loads(s)
	return (a[0], a[1])


SCHEMA = """
CREATE TABLE IF NOT EXISTS advs (adv TEXT PRIMARY KEY, popps TEXT NOT NULL, n_popps INTEGER);
CREATE TABLE IF NOT EXISTS obs (
	adv TEXT NOT NULL, ug TEXT NOT NULL, pop TEXT NOT NULL, peer TEXT NOT NULL,
	method TEXT, confidence REAL, rtt_ms REAL, n_votes INTEGER, n_clients INTEGER,
	t INTEGER, source TEXT, seq INTEGER,
	PRIMARY KEY (adv, ug));
CREATE TABLE IF NOT EXISTS events (seq INTEGER PRIMARY KEY AUTOINCREMENT, t INTEGER, source TEXT, call TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT);
CREATE TABLE IF NOT EXISTS sources (source TEXT PRIMARY KEY, size INTEGER, mtime REAL, n_obs INTEGER, t_ingest REAL);
"""


class Measurement_Store:
	def __init__(self, path, readonly=False):
		self.path = path
		if readonly:
			self.db = sqlite3.connect('file:{}?mode=ro'.format(path), uri=True)
		else:
			d = os.path.dirname(path)
			if d and not os.path.exists(d):
				os.makedirs(d)
			self.db = sqlite3.connect(path)
			self.db.executescript(SCHEMA)
		self._seq = self.db.execute("SELECT COALESCE(MAX(seq),0) FROM obs").fetchone()[0]

	@classmethod
	def for_run_dir(cls, run_dir, readonly=False):
		return cls(os.path.join(run_dir, STORE_BASENAME), readonly=readonly)

	@staticmethod
	def exists_in(run_dir):
		return run_dir is not None and os.path.exists(os.path.join(run_dir, STORE_BASENAME))

	def close(self):
		self.db.commit()
		self.db.close()

	# ---------------- writing ----------------
	def add_advertisement(self, popps):
		k = adv_key(popps)
		pl = sorted((str(p[0]), str(p[1])) for p in popps)
		self.db.execute("INSERT OR IGNORE INTO advs VALUES (?,?,?)", (k, json.dumps(pl), len(pl)))
		return k

	def add_observation(self, popps, ug, winner, method=None, confidence=None, rtt_ms=None,
			n_votes=1, n_clients=1, t=None, source=None):
		k = self.add_advertisement(popps)
		self._seq += 1
		self.db.execute("INSERT OR REPLACE INTO obs VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
			(k, _ug_key(ug), str(winner[0]), str(winner[1]), method, confidence, rtt_ms, n_votes, n_clients,
			int(t if t is not None else time.time()), source, self._seq))

	def add_observations(self, popps, rows, t=None, source=None):
		"""Bulk form: rows = [(ug, winner, method, confidence, rtt_ms, n_votes, n_clients), ...]."""
		k = self.add_advertisement(popps)
		t = int(t if t is not None else time.time())
		out = []
		for ug, winner, method, conf, rtt, n_votes, n_clients in rows:
			self._seq += 1
			out.append((k, _ug_key(ug), str(winner[0]), str(winner[1]), method, conf, rtt, n_votes, n_clients, t, source, self._seq))
		self.db.executemany("INSERT OR REPLACE INTO obs VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", out)
		return len(out)

	def add_events(self, calls, t=None, source=None):
		for call in calls:
			self.db.execute("INSERT INTO events (t, source, call) VALUES (?,?,?)",
				(int(t if t is not None else time.time()), source, json.dumps(_jsonable(call))))

	def set_state(self, key, value):
		self.db.execute("INSERT OR REPLACE INTO kv VALUES (?,?)", (key, json.dumps(value)))

	def get_state(self, key, default=None):
		row = self.db.execute("SELECT v FROM kv WHERE k=?", (key,)).fetchone()
		return default if row is None else json.loads(row[0])

	def mark_source(self, source, n_obs):
		try:
			st = os.stat(source)
			size, mtime = st.st_size, st.st_mtime
		except OSError:
			size, mtime = None, None
		self.db.execute("INSERT OR REPLACE INTO sources VALUES (?,?,?,?,?)", (os.path.basename(source), size, mtime, n_obs, time.time()))

	def has_source(self, source):
		return self.db.execute("SELECT 1 FROM sources WHERE source=?", (os.path.basename(source),)).fetchone() is not None

	def commit(self):
		self.db.commit()

	# ---------------- reading ----------------
	def n_obs(self):
		return self.db.execute("SELECT COUNT(*) FROM obs").fetchone()[0]

	def n_advs(self):
		return self.db.execute("SELECT COUNT(*) FROM advs").fetchone()[0]

	def lookup(self, popps):
		"""Exact hit: {ug: winner popp} for this exact advertisement, or None."""
		rows = self.db.execute("SELECT ug,pop,peer FROM obs WHERE adv=?", (adv_key(popps),)).fetchall()
		if not rows:
			return None
		return {_ug_from_key(u): (pop, peer) for u, pop, peer in rows}

	def lookup_with_provenance(self, popps):
		rows = self.db.execute("SELECT ug,pop,peer,method,confidence,rtt_ms,t,source FROM obs WHERE adv=?",
			(adv_key(popps),)).fetchall()
		return {_ug_from_key(r[0]): {'winner': (r[1], r[2]), 'method': r[3], 'confidence': r[4], 'rtt_ms': r[5],
			't': r[6], 'source': r[7]} for r in rows}

	def advertisements(self):
		return {k: [tuple(p) for p in json.loads(pl)] for k, pl in self.db.execute("SELECT adv,popps FROM advs")}

	def observations(self, min_confidence=None):
		"""Yields (adv key, ug, winner, method, confidence) in insertion order."""
		q = "SELECT adv,ug,pop,peer,method,confidence FROM obs"
		if min_confidence is not None:
			q += " WHERE confidence IS NULL OR confidence >= {}".format(float(min_confidence))
		for adv, u, pop, peer, method, conf in self.db.execute(q + " ORDER BY seq"):
			yield adv, _ug_from_key(u), (pop, peer), method, conf

	def events(self):
		return [_from_jsonable(json.loads(c)) for (c,) in self.db.execute("SELECT call FROM events ORDER BY seq")]

	def method_histogram(self):
		return dict(self.db.execute("SELECT COALESCE(method,'?'), COUNT(*) FROM obs GROUP BY method").fetchall())


def _jsonable(call):
	out = []
	for x in call:
		if isinstance(x, tuple):
			out.append({'t': [(_jsonable_scalar(y)) for y in x]})
		else:
			out.append(_jsonable_scalar(x))
	return out

def _jsonable_scalar(x):
	try:
		import numpy as np
		if isinstance(x, np.generic):
			return x.item()
	except ImportError:
		pass
	return x

def _from_jsonable(call):
	return tuple(tuple(x['t']) if isinstance(x, dict) else x for x in call)


# --------------------------------------------------------------------------------------
# Rebuilding the routing-preference model from the store (no testbed object involved)
# --------------------------------------------------------------------------------------
def load_into_wrapper(store, rw, min_confidence=None):
	"""Populate a RealWorld_Measure_Wrapper from a store.

	Equivalent, for information that was already inferred, to what reload_info() rebuilds by
	replaying pickles: rw.prefix_popps_to_catchments (exact-hit cache) and the
	parent/child preference graph rw.measured_prefs (deduction via limit_potential_popps).
	Returns (routed_through_ingress, actives) in reload_info()'s format.
	Caller applies store.events() to the deployment first.
	"""
	from core.realworld_measure_wrapper import popps_to_hash
	advs = store.advertisements()
	deduced_edges = os.environ.get('SCULPTOR_MEAS_STORE_DEDUCED_EDGES', '0') == '1'
	routed_through_ingress, actives, uid_of = {}, {}, {}
	ug_perfs, mp, cache = rw.ug_perfs, rw.measured_prefs, rw.prefix_popps_to_catchments
	adv_sets = {}
	low = getattr(rw, 'low_confidence_rows', None)
	rw.knowledge_version = getattr(rw, 'knowledge_version', 0) + 1
	for adv, ug, winner, method, conf in store.observations():
		perfs = ug_perfs.get(ug)
		if perfs is None or winner not in perfs:
			continue   # UG or ingress since deleted
		popps = advs[adv]
		try:
			uid = uid_of[adv]
		except KeyError:
			uid = uid_of[adv] = len(uid_of)
			routed_through_ingress[uid] = {}
			actives[uid] = tuple(popps)
			adv_sets[adv] = (set(popps), popps_to_hash(popps))
		aset, ptoh = adv_sets[adv]
		try:
			cache[ptoh][ug] = winner
		except KeyError:
			cache[ptoh] = {ug: winner}
		if method == 'deduced' and not deduced_edges:
			# answered by deduction at the time: keep the exact-hit answer, but (like the legacy
			# replay) do not turn it into new preference edges
			continue
		if min_confidence is not None and conf is not None and conf < min_confidence:
			# low-confidence inference: keep the exact-hit answer, add no preference edges
			if low is not None:
				low.setdefault(ptoh, set()).add(ug)
			continue
		routed_through_ingress[uid][ug] = winner
		nodes = mp[ug]
		wnode = nodes[winner]
		for beaten in perfs:
			if beaten != winner and beaten in aset:
				bnode = nodes[beaten]
				bnode.parents[winner] = wnode
				wnode.children[beaten] = bnode
	# [onnet r4] columns the testbed recorded as "no route" for the only clients they asked (kv 'no_route_columns',
	# written by RealWorld_Measure_Wrapper._store_write_measurement) are exact hits even when they have no rows at
	# all: without the entry the wrapper would announce them again in every process.
	for entry in store.get_state('no_route_columns', []) or []:
		try:
			popps = [tuple(map(str, p)) for p in entry.get('popps', [])]
		except Exception:
			continue
		if popps:
			cache.setdefault(popps_to_hash(popps), {})
	return routed_through_ingress, actives
